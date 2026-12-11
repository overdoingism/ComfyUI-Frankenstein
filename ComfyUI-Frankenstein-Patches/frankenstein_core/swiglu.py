# swiglu.py - SwiGLU 一趟算完（kernels\swiglu.hip），和 PyTorch 的 silu(gate).mul_(up) 逐位元相同
# 本檔由 Claude（AI）撰寫，2026-12-09。
#
# swiglu(x)：x 是 [..., 2n] 的 bf16／f16（GPU、連續），gate, up = x.chunk(2, -1)，回傳 silu(gate) * up（[..., n]，新配置）。
#   同 torch.nn.functional.silu(gate).mul_(up)：中間的 silu 照 PyTorch 捨入成 bf16／f16 再乘。一個 kernel、不同步、
#   不另配暫存（PyTorch 原本要讀寫兩趟）。
#   不支援的情況回傳 None，由呼叫端走原本的路徑：不是 bf16／f16、不在 GPU、不連續、最後一維不是 16 的倍數、
#   位址沒有 16 bytes 對齊、元素太多（每 8 個輸出一個 thread，超過 2^31 個 thread）、需要梯度。
import ctypes

import torch

from . import hip

_NAME = {torch.bfloat16: "swiglu_bf16", torch.float16: "swiglu_f16"}
_MOD = None
_FN = {}


def _mod():
    global _MOD
    if _MOD is None:
        hip.require_gfx1201()
        _MOD = hip.Module("swiglu.co")
    return _MOD


def load():
    """載入 code object（不支援的 GPU 會丟例外）。"""
    for dt, name in _NAME.items():
        if dt not in _FN:
            _FN[dt] = _mod().fn(name)


def supported(x):
    if not isinstance(x, torch.Tensor) or x.dtype not in _NAME or not x.is_cuda or x.dim() < 1:
        return False
    if x.requires_grad and torch.is_grad_enabled():
        return False
    w = x.shape[-1]
    if w % 16 or not x.is_contiguous() or x.data_ptr() % 16:
        return False
    return x.numel() // 16 < 2 ** 31 - 256


def swiglu(x):
    if not supported(x):
        return None
    n = x.shape[-1] // 2
    y = torch.empty(x.shape[:-1] + (n,), dtype=x.dtype, device=x.device)
    rows = x.numel() // (2 * n) if n else 0
    nv = n // 8
    total = rows * nv
    if total:
        fn = _FN.get(x.dtype)
        if fn is None:
            load()
            fn = _FN[x.dtype]
        hip.launch(fn, ((total + 255) // 256, 1, 1), 256,
                   [ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(y.data_ptr()), ctypes.c_uint64(2 * n),
                    ctypes.c_uint32(n), ctypes.c_uint32(nv), ctypes.c_uint32(total)])
    return y
