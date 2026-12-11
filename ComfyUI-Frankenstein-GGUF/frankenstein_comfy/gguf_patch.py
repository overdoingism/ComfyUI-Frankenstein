# gguf_patch.py - 把 ComfyUI-GGUF 的 dequantize_tensor 換成走 frankenstein_core.gguf（GPU kernel，逐位元相同）的版本
# 本檔由 Claude（AI）撰寫，2026-12-02。
#
# - ComfyUI-GGUF 執行期的反量化是 ops.py 的 GGMLLayer.get_weight → dequantize_tensor（ops.py 以
#   from .dequant import dequantize_tensor 取得，所以 dequant 與 ops 兩個模組的名稱都要換）。
# - 支援的格式、資料在 GPU 上、型別合適時走 frankenstein_core.gguf；其餘（CPU 上的載入、F16/F32/BF16、未支援的格式）呼叫原本的函式。
# - 計算型別照 ComfyUI-GGUF 的規則：dequant_dtype 為 None → f16（區塊裡的 d 是 f16，.to(None) 不變）；
#   "target" → dtype（dtype 也是 None 時一樣是 f16）；其他 → 那個 dtype。輸出型別：dtype（None 時＝計算型別）。
# - force_torch()：給 A/B 量測用，期間一律走原本的函式。
import logging

import torch

from ..frankenstein_core import gguf as cg
from . import gguf_mods

_ORIG = None
_FORCE_TORCH = 0
_SEEN = set()


def _compute_dtype(qtype, dtype, dequant_dtype):
    if int(qtype) == cg.BF16:                       # dequantize_blocks_BF16 不看 dtype，一律回傳 f32
        return torch.float32
    if dequant_dtype == "target":
        dequant_dtype = dtype
    return torch.float16 if dequant_dtype is None else dequant_dtype


def install():
    global _ORIG
    if _ORIG is not None:
        return True
    dq = gguf_mods.get("dequant")                   # 本 repo 的 ComfyUI-GGUF（12-06 起 fork 進來）
    ops = gguf_mods.get("ops")
    if dq is None or ops is None:
        return False
    orig = dq.dequantize_tensor
    if ops.dequantize_tensor is not orig:
        raise RuntimeError("ComfyUI-GGUF ops.dequantize_tensor is not dequant.dequantize_tensor (already patched?)")

    def dequantize_tensor(tensor, dtype=None, dequant_dtype=None):
        qtype = getattr(tensor, "tensor_type", None)
        if _FORCE_TORCH <= 0 and qtype is not None and cg.supports(qtype) and tensor.is_cuda:
            ct = _compute_dtype(qtype, dtype, dequant_dtype)
            od = ct if dtype is None else dtype
            oshape = getattr(tensor, "tensor_shape", tensor.shape)
            numel = 1
            for s in oshape:
                numel *= int(s)
            out = cg.dequantize(tensor.data, qtype, numel, ct, od)
            if out is not None:
                key = (int(qtype), str(ct), str(od))
                if key not in _SEEN:
                    _SEEN.add(key)
                    logging.info("[Frankenstein] GGUF %s -> %s (compute %s) on GPU", cg.name(qtype), od, ct)
                return out.reshape(oshape)
        return orig(tensor, dtype, dequant_dtype)

    dq.dequantize_tensor = dequantize_tensor
    ops.dequantize_tensor = dequantize_tensor
    _ORIG = orig
    logging.info("[Frankenstein] ComfyUI-GGUF dequantize_tensor -> GPU kernels for %s",
                 ", ".join(f[3] for f in cg.FORMATS.values()))
    return True


def installed():
    return _ORIG is not None


def force_torch_wrapper(executor, *args, **kwargs):
    global _FORCE_TORCH
    _FORCE_TORCH += 1
    try:
        return executor(*args, **kwargs)
    finally:
        _FORCE_TORCH -= 1
