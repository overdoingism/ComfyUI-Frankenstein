# weight.py - 權重每次 forward 的準備，合成一趟（kernels\weight_prep.hip）：LoRA 套用、GGUF 反量化＋LoRA、GGUF（＋LoRA）→ fp8／int8 片段
# 本檔由 Claude（AI）撰寫，2026-12-03。數值和「先反量化、再照 ComfyUI 套 LoRA、再 linear.QuantLinear.prepare_weight」逐位元相同。
#
# LoRA 的數值照 ComfyUI（weight_adapter\lora.py）：diff＝up@down（f32，由呼叫端用 torch.mm 算）；
#   w ← T(float(w) ＋ float(T(diff·s)))，s＝strength·alpha（Python float，傳進 kernel 時轉 f32，和 torch 的純量乘法相同）。
#
#   lora_apply(w, diff, s) → bool            w（f16／bf16、GPU、連續）就地套一個 LoRA；不支援時回 False（w 不動）
#   dequantize_lora(raw, qtype, numel, compute_dtype, out_dtype, diff, s) → tensor 或 None
#   prepare_gguf(raw, qtype, rows, k, compute_dtype, out_dtype, fmt, diff=None, s=0.0, rot=0) → (frag, alpha) 或 None
#     ＝ linear.QuantLinear.prepare_weight(反量化（＋LoRA）的權重, fmt, rot)；fmt：fp8／int8；
#     rot（12-06，int8 才可以）：量化前沿 K 做寬 rot 的區塊 Hadamard（有損；k 要是 rot 的倍數）
#   不支援的情況回 None／False，由呼叫端走原本的路徑。
import ctypes

import torch

from . import gguf as cg
from . import hip

_CODE = {torch.float16: 0, torch.bfloat16: 1}
_PAIRS = {(0, 0), (0, 1), (1, 1)}                 # （計算型別, 輸出型別）：預設（f16 計算）與 dequant_dtype＝target
_WQ = {"fp8": "fp8", "int8": "i8"}
WQ_MAXK = 16384
_MOD = None


def _mod():
    global _MOD
    if _MOD is None:
        hip.require_gfx1201()
        _MOD = hip.Module("weight_prep.co")
    return _MOD


def _aligned(t, n=16):
    return t.data_ptr() % n == 0


def _diff_ok(diff, numel, device):
    return (diff is not None and diff.dtype == torch.float32 and diff.is_cuda and diff.device == device
            and diff.is_contiguous() and diff.numel() == numel and _aligned(diff))


def lora_apply(w, diff, s):
    if (w.dtype not in _CODE or not w.is_cuda or not w.is_contiguous() or not _aligned(w)
            or not _diff_ok(diff, w.numel(), w.device) or w.numel() >= 2 ** 32):
        return False
    n = w.numel()
    if n:
        hip.launch(_mod().fn("lora_apply_o%d" % _CODE[w.dtype]), ((n + 2047) // 2048, 1, 1), 256,
                   [ctypes.c_void_p(w.data_ptr()), ctypes.c_void_p(diff.data_ptr()), ctypes.c_float(s), ctypes.c_uint32(n)])
    return True


def dequantize_lora(raw, qtype, numel, compute_dtype, out_dtype, diff, s):
    fmt = cg.FORMATS.get(int(qtype))
    if fmt is None or out_dtype not in _CODE or not raw.is_cuda or not _diff_ok(diff, numel, raw.device):
        return None
    prefix, bs, ts, _ = fmt
    if int(qtype) == cg.BF16:
        kernel, nwg = "gguf_bf16_lora_o%d" % _CODE[out_dtype], (numel + 2047) // 2048
        if raw.numel() * raw.element_size() != numel * 2 or raw.data_ptr() % 2:
            return None
        n_arg = numel
    else:
        if compute_dtype not in _CODE or (_CODE[compute_dtype], _CODE[out_dtype]) not in _PAIRS:
            return None
        kernel = "%s_lora_c%d_o%d" % (prefix, _CODE[compute_dtype], _CODE[out_dtype])
        if numel % bs or raw.data_ptr() % 4:
            return None
        nblk = numel // bs
        if raw.numel() * raw.element_size() != nblk * ts:
            return None
        nwg, n_arg = (nblk + 2048 // bs - 1) // (2048 // bs), nblk
    if not raw.is_contiguous() or numel >= 2 ** 32:
        return None
    out = torch.empty(numel, dtype=out_dtype, device=raw.device)
    if numel:
        hip.launch(_mod().fn(kernel), (nwg, 1, 1), 256,
                   [ctypes.c_void_p(raw.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_uint32(n_arg),
                    ctypes.c_void_p(diff.data_ptr()), ctypes.c_float(s)])
    return out


def prepare_supported(qtype, rows, k, compute_dtype, out_dtype, fmt, rot=0):
    """prepare_gguf 能不能處理這個權重（不看資料本身）。"""
    f = cg.FORMATS.get(int(qtype))
    return (f is not None and int(qtype) != cg.BF16 and fmt in _WQ and out_dtype in _CODE and compute_dtype in _CODE
            and (_CODE[compute_dtype], _CODE[out_dtype]) in _PAIRS
            and 0 < k <= WQ_MAXK and k % 64 == 0 and k % f[1] == 0 and rows > 0 and rows % 4 == 0
            and 128 * rows * 2 < 2 ** 31
            and (rot == 0 or (fmt == "int8" and rot in _ROT_NL and k % rot == 0)))


_ROT_NL = {128: 8, 256: 16}                       # 區塊 Hadamard 的寬度 → 每組幾個 lane（wq_*_i8r 的 nl）


def prepare_gguf(raw, qtype, rows, k, compute_dtype, out_dtype, fmt, diff=None, s=0.0, rot=0):
    if (not prepare_supported(qtype, rows, k, compute_dtype, out_dtype, fmt, rot) or not raw.is_cuda
            or not raw.is_contiguous()):
        return None
    prefix, bs, ts, _ = cg.FORMATS[int(qtype)]
    if raw.data_ptr() % 4 or raw.numel() * raw.element_size() != rows * (k // bs) * ts:
        return None
    if diff is not None and not _diff_ok(diff, rows * k, raw.device):
        return None
    rp = (rows + 63) // 64 * 64
    frag = torch.empty(rp * k, dtype=torch.uint8, device=raw.device)
    alpha = torch.empty(rows, dtype=torch.float32, device=raw.device)
    name = "wq_%s_%s%s_c%d_o%d%s" % (prefix[5:], _WQ[fmt], "r" if rot else "", _CODE[compute_dtype], _CODE[out_dtype],
                                      "_lora" if diff is not None else "")
    args = [ctypes.c_void_p(raw.data_ptr()), ctypes.c_void_p(frag.data_ptr()), ctypes.c_void_p(alpha.data_ptr()),
            ctypes.c_uint32(rows), ctypes.c_uint32(k),
            ctypes.c_void_p(diff.data_ptr() if diff is not None else 0), ctypes.c_float(s)]
    if rot:
        args.append(ctypes.c_uint32(_ROT_NL[rot]))
    hip.launch(_mod().fn(name), (rp, 1, 1), 256, args)
    return frag, alpha


# ------------------------------------------------------------ 參考實作（torch，照 ComfyUI 的運算；用來逐位元比對）
def ref_lora(w, diff, s):
    """w ← w ＋ (s·diff).type(w.dtype)（ComfyUI weight_adapter\\lora.py 的運算順序）；回傳新的 tensor。"""
    w = w.clone()
    w += (s * diff).type(w.dtype)
    return w
