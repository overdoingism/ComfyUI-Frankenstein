# linear.py - 量化 Linear：frankenstein-wmma 的 frank_v2 epilogue 版（fp8 e4m3 或 int8）＋ linear_quant.hip 的輸入準備
# 本檔由 Claude（AI）撰寫，2026-12-02（由早期的 fp8 Linear 原型改寫：改用直接輸出 bf16／f16 的 kernel、加 int8）。
#
#   y = x·Wᵀ + b（x：[..., K]，W：[M, K]，bf16 或 f16），有損：
#   - 權重逐列（輸出通道）、activation 逐 token 量化；縮放＝amax／qmax（fp8：448，e4m3 RNE；int8：127，就近取偶）。
#   - frank_fp8_gemm_T／frank_i8_gemm_T：out[n][m] = round_T(fma(alpha[m]·Σ A·B, s_tok[n], bias[m]))，直接寫進輸出 tensor
#     （frankenstein-wmma docs\ABI.md「Output epilogue」）。
#   - 權重每次呼叫都重新量化（ComfyUI-GGUF 每次也重新反量化，權重不常駐）。
#   - 量化（每列縮放＋量化＋片段排列）預設用合成的 kernel（lq_fused_*，x 只讀一次；12-03），和分開的兩個 kernel
#     （lq_row_scale＋lq_*_frag）逐位元相同。K > 16384 時用分開的。環境變數 FRANKEN_LQ_FUSED=0：一律用分開的（載入時讀一次）；
#     QuantLinear.fused 可以在執行中切換（A/B 量測用）。
#   - int8 加區塊 Hadamard 旋轉（12-06，有損；linear(..., rot=128／256)、prepare_weight(..., rot=…)）：x 與 W 都沿 K 每 rot 個值
#     做未正規化的 Walsh–Hadamard 再逐列量化（lq_fused_i8r*，x 只讀一次）。(x·Ĥ)·(W·Ĥ)ᵀ＝rot·x·Wᵀ，activation 的 s_tok 乘 1／rot 抵掉。
#     條件：K 是 rot 的倍數且 K ≤ 16384（rot_supported）。參考實作 ref_fwht。
import ctypes
import math
import os

import torch

from . import hip

QMAX = {"fp8": 448.0, "int8": 127.0}
FUSED_NC = (4, 8, 16)                      # lq_fused_* 的 NC（每個 thread 最多幾組 16 個值）：K ≤ 1024·NC
FUSED = os.environ.get("FRANKEN_LQ_FUSED", "1") != "0"
FLT_MAX = 3.4028234663852886e38
_TAG = {torch.bfloat16: "bf16", torch.float16: "f16"}
ROT_BLOCKS = (128, 256)                    # int8 的區塊 Hadamard 的寬度


def rot_supported(k, rot):
    """K 能不能做寬 rot 的旋轉（lq_fused_i8r*：K 是 rot 的倍數、K ≤ 1024·16）。"""
    return rot in ROT_BLOCKS and k > 0 and k % rot == 0 and k <= 1024 * FUSED_NC[-1]


class _EpiArgs(ctypes.Structure):          # frank_v2 epilogue 版的 64-byte 參數（docs\ABI.md「Output epilogue」）
    _fields_ = [("out", ctypes.c_void_p), ("bias", ctypes.c_void_p), ("a", ctypes.c_void_p), ("b", ctypes.c_void_p),
                ("alpha", ctypes.c_void_p), ("s_tok", ctypes.c_void_p),
                ("m", ctypes.c_uint32), ("n", ctypes.c_uint32), ("k", ctypes.c_uint32), ("scale", ctypes.c_float)]


assert ctypes.sizeof(_EpiArgs) == 64


def pad64(r):
    return (r + 63) // 64 * 64


class QuantLinear:
    def __init__(self):
        hip.require_gfx1201()
        self.lq = hip.Module("linear_quant.co")
        self.gemm = {}
        for fmt, stem, sym in (("fp8", "frank_v2", "frank_fp8_gemm"), ("int8", "frank_v2_i8", "frank_i8_gemm")):
            for dt, t in _TAG.items():
                self.gemm[(fmt, dt)] = hip.Module("%s_%s.co" % (stem, t)).fn("%s_%s" % (sym, t))
        self.fused = FUSED

    @staticmethod
    def supported(x, w, bias=None):
        return (x.is_cuda and w.is_cuda and x.dtype in _TAG and w.dtype == x.dtype and w.dim() == 2
                and x.shape[-1] == w.shape[1] and w.shape[1] % 64 == 0 and w.shape[0] % 4 == 0
                and 128 * w.shape[0] * 2 < 2 ** 31
                and (bias is None or (bias.dtype == x.dtype and tuple(bias.shape) == (w.shape[0],))))

    # ------------------------------------------------------------ 輸入準備
    def row_scale(self, x, qmax):
        """x：[R, K] 連續 → (inv f32 [R], s f32 [R])。"""
        r, k = x.shape
        inv = torch.empty(r, dtype=torch.float32, device=x.device)
        s = torch.empty(r, dtype=torch.float32, device=x.device)
        if r:
            hip.launch(self.lq.fn("lq_row_scale_" + _TAG[x.dtype]), ((r + 7) // 8, 1, 1), 256,
                       [ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(inv.data_ptr()), ctypes.c_void_p(s.data_ptr()),
                        ctypes.c_uint32(r), ctypes.c_uint32(k), ctypes.c_float(qmax)])
        return inv, s

    def quant_frag(self, x, inv, fmt):
        """x：[R, K] 連續（K % 64 == 0）→ 片段排列的 uint8 [pad64(R)·K]（fp8 e4m3 或 int8 的位元）。"""
        r, k = x.shape
        rp = pad64(r)
        frag = torch.empty(rp * k, dtype=torch.uint8, device=x.device)
        name = "lq_%s_frag_%s" % ("i8" if fmt == "int8" else "fp8", _TAG[x.dtype])
        hip.launch(self.lq.fn(name), (k // 64, rp // 64, 1), 256,
                   [ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(inv.data_ptr()), ctypes.c_void_p(frag.data_ptr()),
                    ctypes.c_uint32(r), ctypes.c_uint32(k)])
        return frag

    def quantize_fused(self, x, fmt):
        """x：[R, K] 連續（K % 64 == 0）→ (frag, inv, s)，一個 kernel（x 只讀一次）。K > 16384 時回 None。"""
        r, k = x.shape
        nc = next((n for n in FUSED_NC if k <= 1024 * n), None)
        if nc is None:
            return None
        rp = pad64(r)
        inv = torch.empty(r, dtype=torch.float32, device=x.device)
        s = torch.empty(r, dtype=torch.float32, device=x.device)
        frag = torch.empty(rp * k, dtype=torch.uint8, device=x.device)
        if rp:
            name = "lq_fused_%s_%s_%d" % ("i8" if fmt == "int8" else "fp8", _TAG[x.dtype], nc)
            hip.launch(self.lq.fn(name), (rp // 4, 1, 1), 256,
                       [ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(inv.data_ptr()), ctypes.c_void_p(s.data_ptr()),
                        ctypes.c_void_p(frag.data_ptr()), ctypes.c_uint32(r), ctypes.c_uint32(k), ctypes.c_float(QMAX[fmt])])
        return frag, inv, s

    def quantize(self, x, fmt):
        """[R, K] → (frag, inv, s)。權重與 activation 共用（都是逐列）。"""
        if self.fused:
            got = self.quantize_fused(x, fmt)
            if got is not None:
                return got
        inv, s = self.row_scale(x, QMAX[fmt])
        return self.quant_frag(x, inv, fmt), inv, s

    def quantize_rot(self, x, rot, sfac=1.0):
        """x：[R, K] 連續（bf16／f16）→ (frag, inv, s)：沿 K 每 rot 個值做未正規化的 Hadamard、逐列量化成 int8，
        s＝(1／inv)·sfac。一個 kernel（x 只讀一次）。不支援的 K 回 None。"""
        r, k = x.shape
        if not rot_supported(k, rot):
            return None
        nc = next(n for n in FUSED_NC if k <= 1024 * n)
        rp = pad64(r)
        inv = torch.empty(r, dtype=torch.float32, device=x.device)
        s = torch.empty(r, dtype=torch.float32, device=x.device)
        frag = torch.empty(rp * k, dtype=torch.uint8, device=x.device)
        if rp:
            name = "lq_fused_i8r%d_%s_%d" % (rot, _TAG[x.dtype], nc)
            hip.launch(self.lq.fn(name), (rp // 4, 1, 1), 256,
                       [ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(inv.data_ptr()), ctypes.c_void_p(s.data_ptr()),
                        ctypes.c_void_p(frag.data_ptr()), ctypes.c_uint32(r), ctypes.c_uint32(k), ctypes.c_float(sfac)])
        return frag, inv, s

    def prepare_weight(self, w, fmt, rot=0):
        """權重 → (a_frag, alpha)。rot：int8 的區塊 Hadamard 的寬度（0＝不旋轉）。"""
        if rot:
            if fmt != "int8":
                raise ValueError("rotation is for int8 only")
            got = self.quantize_rot(w.contiguous(), rot, 1.0)
            if got is None:
                raise ValueError("K=%d does not support rotation %d" % (w.shape[1], rot))
            return got[0], got[2]
        a_frag, _, alpha = self.quantize(w.contiguous(), fmt)
        return a_frag, alpha

    # ------------------------------------------------------------ Linear
    def gemm_epi(self, out, a_frag, b_frag, alpha, s_tok, bias, m, n, k, fmt, scale=1.0):
        args = _EpiArgs(out.data_ptr(), bias.data_ptr() if bias is not None else 0, a_frag.data_ptr(), b_frag.data_ptr(),
                        alpha.data_ptr(), s_tok.data_ptr() if s_tok is not None else 0, m, n, k, scale)
        hip.launch_packed(self.gemm[(fmt, out.dtype)], (math.ceil(m / 128) * math.ceil(n / 128), 1, 1), 128, args)

    def linear(self, x, w=None, bias=None, fmt="fp8", prepared=None, rot=0):
        """y＝x·Wᵀ＋bias。rot（int8 才可以）：x 與 W 都做寬 rot 的區塊 Hadamard；prepared 要是同樣 rot 準備的權重。"""
        shp = x.shape
        x2 = x.reshape(-1, shp[-1]).contiguous()
        n, k = x2.shape
        if rot and (fmt != "int8" or not rot_supported(k, rot)):
            raise ValueError("rotation %d not supported for %s, K=%d" % (rot, fmt, k))
        if prepared is None:
            prepared = self.prepare_weight(w, fmt, rot)
        a_frag, alpha = prepared
        m = alpha.shape[0]
        if bias is not None:
            bias = bias.contiguous()
        out = torch.empty((n, m), dtype=x.dtype, device=x.device)
        if n:
            if rot:
                b_frag, _, s_tok = self.quantize_rot(x2, rot, 1.0 / rot)
            else:
                b_frag, _, s_tok = self.quantize(x2, fmt)
            self.gemm_epi(out, a_frag, b_frag, alpha, s_tok, bias, m, n, k, fmt)
        return out.reshape(*shp[:-1], m)


# ------------------------------------------------------------ 參考實作（torch，用來逐位元比對）
def ref_scales(x, qmax):
    # 不能寫 qmax / amax：torch 的「純量 / tensor」是 reciprocal()*qmax，捨入兩次；torch.div 才是 IEEE 除法
    amax = x.abs().amax(dim=1).float()
    inv = torch.where(amax > 0, torch.div(torch.full_like(amax, qmax), amax), torch.ones_like(amax))
    inv = torch.where(torch.isinf(inv), torch.full_like(inv, FLT_MAX), inv)
    return inv, torch.div(torch.ones_like(inv), inv)


def ref_quant(x, inv, fmt):
    """[R, K] → uint8 [R, K]（e4m3 或 int8 的位元）。"""
    y = x.float() * inv[:, None]
    if fmt == "int8":
        return torch.round(y).clamp(-127, 127).to(torch.int8).view(torch.uint8)
    return y.clamp(-QMAX["fp8"], QMAX["fp8"]).to(torch.float8_e4m3fn).view(torch.uint8)


def ref_fwht(x, b):
    """[R, K] → f32 [R, K]：沿 K 每 b 個值做未正規化的 Walsh–Hadamard（Sylvester 的順序：y[j]＝Σ (−1)^popcount(i&j)·x[i]）。
    蝶形由低位元到高位元、每步 (a, c) → (a＋c, a−c)，和 kernel（quant_pack.h 的 fwht16xNL）的順序相同，逐位元相同。"""
    r, k = x.shape
    y = x.float().reshape(r * k // b, b)
    h = 1
    while h < b:
        z = y.view(-1, b // (2 * h), 2, h)
        a, c = z[:, :, 0, :], z[:, :, 1, :]
        y = torch.stack((a + c, a - c), dim=2).reshape(-1, b)
        h *= 2
    return y.reshape(r, k)


def ref_frag(q):
    """uint8 [R, K]（列優先）→ 片段排列（一維，R 補到 64 的倍數，補的列為 0）。"""
    r, k = q.shape
    rp = pad64(r)
    if rp != r:
        q = torch.nn.functional.pad(q, (0, 0, 0, rp - r))
    return q.reshape(rp // 64, 16, 4, k // 64, 2, 2, 16).permute(0, 3, 4, 2, 5, 1, 6).contiguous().view(-1)


def ref_epilogue(d, s_tok, bias, dtype):
    """out = round_T(fma(d, s_tok, bias))：bf16＝f32 的 fma 後 RNE；f16＝精確值一次捨入（numpy 的 float64→float16）。"""
    y = d.double() * s_tok.double()[:, None]                   # 乘積在 f64 裡是精確的
    if bias is not None:
        y = y + bias.double()
    if dtype == torch.float16:
        import numpy as np
        return torch.from_numpy(y.cpu().numpy().astype(np.float16)).to(d.device)
    return y.float().to(dtype)


def ref_i8_d(a_q, b_q, alpha):
    """int8：d = alpha[m]·float(Σ A·B)（整數和在 f64 裡是精確的；float() 就近取偶；乘法一次捨入）。"""
    acc = b_q.view(torch.int8).double() @ a_q.view(torch.int8).double().t()
    return alpha[None, :] * acc.float()
