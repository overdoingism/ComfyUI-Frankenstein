# attention.py - 注意力前向（kernels\attn_fwd.hip）：一般精度（f16／bf16 輸入，f32 累加與 softmax）
# 本檔由 Claude（AI）撰寫，2026-12-03。
#
#   supported(q, k, v, attn_mask, dropout_p, is_causal, min_seq, min_kv, dims) → bool
#                                     這個 kernel 能不能算（不能就由呼叫端走原本的路徑）
#   forward(q, k, v, scale=None, out=None, p_f16=False, p_mode="round") → o
#                                     ＝ torch 的 scaled_dot_product_attention（不帶 mask）
#     p_f16（實驗，12-03）：bf16 輸入時 P、V 用 f16 做 PV
#     p_mode（12-08，P 轉成 16 位元的方式；見 kernels\attn_fwd.hip 的檔頭）：
#       "round"：就近取偶（原本的做法）。
#       "offset"：P 是 f16 時（f16 輸入、或 bf16 輸入＋p_f16）先乘 2^15 再轉，很小的 P 不落在 f16 的次正規數；
#                 沒有 P 落在次正規數的列，輸出和 "round" 逐位元相同。
#       "trunc"：只供測試，bf16 輸入、p_f16=False、head dim 128：bf16 的 P 朝零捨入（PyTorch 的 SDPA（AOTriton）
#                在 bf16 上的做法）。f16 輸入沒有這個變體，照 "round"。
#
# q：(B, H, Sq, D)，k、v：(B, H, Skv, D)，D＝128 或 64（64：12-03 加，sdxl），同型別（f16 或 bf16）、同一張卡。
# Skv 任意（≥ 1，12-03 起；不滿一塊的 key 在 kernel 裡遮掉）：min_kv 預設和 min_seq 相同（v1 的範圍，只接長的自注意力），
# 交叉注意力（kv 短）由呼叫端給 min_kv＝1。各維的 stride 任意（元素為單位、
# 8 的倍數、最後一維連續）、起點對齊 16 bytes：ComfyUI 傳進來的是 (B, S, H, D) 記憶體的 view，直接可以用。
# 輸出：(B, Sq, H, D) 的記憶體、回傳 (B, H, Sq, D) 的 view（和 torch 的 AOTriton 路徑一樣，ComfyUI 之後的
# transpose＋reshape 不用複製）。
import ctypes
import math

import torch

from . import hip

DIMS = (128, 64)                                  # 支援的 head dim
MIN_SEQ = 1024                                    # 設計的範圍 v1：Sq、Skv 都至少 1024（短的交給 torch）
_DT = {torch.float16: "f16", torch.bfloat16: "bf16"}
_LOG2E = 1.4426950408889634
QWG = 128                                         # 每個 workgroup 的 query 數（8 個 wave × 16）
_MOD = None
_FN = {}                                          # (dtype, p_f16, d, p_mode) → kernel
P_MODES = ("round", "offset", "trunc")


class _Args(ctypes.Structure):                    # kernel 的參數區塊（kernels\attn_fwd.hip 的 ATTN_ARGS，C 的對齊）
    _fields_ = ([(n, ctypes.c_void_p) for n in ("q", "k", "v", "o")] + [("sq", ctypes.c_int), ("skv", ctypes.c_int)]
                + [(t + s, ctypes.c_longlong) for t in "qkvo" for s in ("sb", "sh", "ss")] + [("c", ctypes.c_float)])


def _mod():
    global _MOD
    if _MOD is None:
        hip.require_gfx1201()
        _MOD = hip.Module("attn_fwd.co")
    return _MOD


def _layout_ok(t):
    return t.stride(-1) == 1 and all(s % 8 == 0 for s in t.stride()[:-1]) and t.data_ptr() % 16 == 0


def supported(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, min_seq=MIN_SEQ, min_kv=None, dims=DIMS):
    """min_seq：q 至少幾個 token；min_kv：kv 至少幾個（None＝和 min_seq 相同）；dims：接受的 head dim。"""
    if attn_mask is not None or dropout_p != 0.0 or is_causal:
        return False
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4 or q.dtype not in _DT:
        return False
    if k.dtype != q.dtype or v.dtype != q.dtype or not q.is_cuda or k.device != q.device or v.device != q.device:
        return False
    b, h, sq, d = q.shape
    if d not in DIMS or d not in dims or k.shape != (b, h, k.shape[2], d) or v.shape != k.shape:
        return False
    skv = k.shape[2]
    min_kv = min_seq if min_kv is None else min_kv
    if sq < max(min_seq, 1) or skv < max(min_kv, 1) or sq >= 2 ** 31 or skv >= 2 ** 31 or h > 65535 or b > 65535:
        return False
    return _layout_ok(q) and _layout_ok(k) and _layout_ok(v)


def kernel_name(dtype, d, p_f16=False, p_mode="round"):
    """這組設定用的 kernel 名稱（不合的組合丟 ValueError）。"""
    if p_mode not in P_MODES:
        raise ValueError("p_mode must be one of %s, not %r" % (P_MODES, p_mode))
    pf = bool(p_f16) and dtype == torch.bfloat16
    if p_mode == "trunc" and dtype != torch.bfloat16:
        p_mode = "round"                          # f16 輸入沒有截斷的變體
    if p_mode == "offset" and dtype == torch.bfloat16 and not pf:
        raise ValueError("p_mode='offset' needs an f16 P (f16 input, or bf16 input with p_f16=True)")
    if p_mode == "trunc" and (pf or d != 128):
        raise ValueError("p_mode='trunc' is only for bf16 input with p_f16=False and head dim 128")
    return ("attn_fwd_" + _DT[dtype] + ("_pf16" if pf else "") + ("_px" if p_mode == "offset" else "")
            + ("_ptrunc" if p_mode == "trunc" else "") + ("_d64" if d == 64 else ""))


def forward(q, k, v, scale=None, out=None, p_f16=False, p_mode="round"):
    """呼叫前先用 supported(...) 檢查（這裡不再檢查）。out：(B, H, Sq, D) 的 view，可以給，預設新配 (B, Sq, H, D)。
    p_f16（實驗，只影響 bf16 輸入）：P 與 V 用 f16 做 PV（attn_fwd_bf16_pf16；V 超過 ±65504 的會飽和）。
    p_mode：P 轉成 16 位元的方式（見檔頭）。"""
    b, h, sq, d = q.shape
    skv = k.shape[2]
    if out is None:
        out = torch.empty((b, sq, h, d), dtype=q.dtype, device=q.device).permute(0, 2, 1, 3)
    if b == 0 or h == 0:
        return out
    if scale is None:
        scale = 1.0 / math.sqrt(d)
    key = (q.dtype, bool(p_f16), d, p_mode)
    fn = _FN.get(key)
    if fn is None:
        fn = _FN[key] = _mod().fn(kernel_name(q.dtype, d, p_f16, p_mode))
    # 參數打包成一個 struct 一次建好（12-03：原本每個參數一個 ctypes 物件，送出一次多約 4 µs）
    qs, ks, vs, os_ = q.stride(), k.stride(), v.stride(), out.stride()
    args = _Args(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), sq, skv,
                 qs[0], qs[1], qs[2], ks[0], ks[1], ks[2], vs[0], vs[1], vs[2], os_[0], os_[1], os_[2], scale * _LOG2E)
    hip.launch_packed(fn, ((sq + QWG - 1) // QWG, h, b), 256, args)
    return out
