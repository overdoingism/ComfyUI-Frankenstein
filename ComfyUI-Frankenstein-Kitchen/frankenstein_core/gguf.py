# gguf.py - GGUF 量化權重的 GPU 反量化（kernels\gguf_dequant.hip），和 ComfyUI-GGUF 的 dequant.py 逐位元相同
# 本檔由 Claude（AI）撰寫，2026-12-02。
#
# dequantize(raw, qtype, numel, compute_dtype, out_dtype)：
#   raw：量化區塊的位元組（GPU 上、連續、起點 4-byte 對齊），numel：輸出的元素數。
#   compute_dtype：ComfyUI-GGUF 的計算型別（dequant_dtype 為 None 時就是 f16）；BF16 格式一律以 f32 計算（同 dequant.py）。
#   out_dtype：最後轉成的型別。不支援的情況回傳 None，由呼叫端走原本的路徑。
import ctypes

import torch

from . import hip

# GGMLQuantizationType 的值 → (kernel 名稱前綴, 每區塊的值數, 每區塊的位元組數, 名稱)
FORMATS = {
    2: ("gguf_q40", 32, 18, "Q4_0"),
    3: ("gguf_q41", 32, 20, "Q4_1"),
    6: ("gguf_q50", 32, 22, "Q5_0"),
    7: ("gguf_q51", 32, 24, "Q5_1"),
    8: ("gguf_q80", 32, 34, "Q8_0"),
    10: ("gguf_q2k", 256, 84, "Q2_K"),
    11: ("gguf_q3k", 256, 110, "Q3_K"),
    12: ("gguf_q4k", 256, 144, "Q4_K"),
    13: ("gguf_q5k", 256, 176, "Q5_K"),
    14: ("gguf_q6k", 256, 210, "Q6_K"),
    20: ("gguf_iq4nl", 32, 18, "IQ4_NL"),
    23: ("gguf_iq4xs", 256, 136, "IQ4_XS"),
    30: ("gguf_bf16", 1, 2, "BF16"),
}
BF16 = 30
_VALUES_PER_WG = 2048                       # 每個 workgroup（256 threads × 8 個值）
_CODE = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}
_MOD = None


def _mod():
    global _MOD
    if _MOD is None:
        hip.require_gfx1201()
        _MOD = hip.Module("gguf_dequant.co")
    return _MOD


def supports(qtype):
    try:
        return int(qtype) in FORMATS
    except (TypeError, ValueError):
        return False


def name(qtype):
    return FORMATS[int(qtype)][3]


def dequantize(raw, qtype, numel, compute_dtype, out_dtype):
    fmt = FORMATS.get(int(qtype))
    if fmt is None or out_dtype not in _CODE or not raw.is_cuda:
        return None
    prefix, bs, ts, _ = fmt
    if int(qtype) == BF16:
        kernel = "%s_o%d" % (prefix, _CODE[out_dtype])
    elif compute_dtype in _CODE:
        kernel = "%s_c%d_o%d" % (prefix, _CODE[compute_dtype], _CODE[out_dtype])
    else:
        return None
    if numel % bs or not raw.is_contiguous() or raw.data_ptr() % 4:
        return None
    nblk = numel // bs
    if raw.numel() * raw.element_size() != nblk * ts or numel >= 2 ** 32:
        return None
    out = torch.empty(numel, dtype=out_dtype, device=raw.device)
    if nblk:
        per_wg = _VALUES_PER_WG // bs
        hip.launch(_mod().fn(kernel), ((nblk + per_wg - 1) // per_wg, 1, 1), 256,
                   [ctypes.c_void_p(raw.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_uint32(nblk)])
    return out
