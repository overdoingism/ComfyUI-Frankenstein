# kitchen_backend.py - comfy-kitchen 的後端「frankenstein」：gfx1201 上用 frankenstein_core 的 kernel 實作 kitchen 的運算
# 本檔由 Claude（AI）撰寫，2026-12-04（MiniMax H3 文字編碼器的 NVFP4 反量化合成一個 kernel）。
#
# - 經 kitchen 的 registry.register 登記，排在優先順序的最前面；不改 comfy-kitchen 的任何檔案。
#   kitchen 依優先順序挑「有這個運算、參數符合限制」的後端；這裡沒接手的情況（kernel 不支援的輸入）交給
#   kitchen 原本會選的下一個後端（_next），和沒裝本插件時相同。
# - 目前的運算：
#   - dequantize_nvfp4（frankenstein_core.nvfp4，和 eager 版逐位元相同）。
#     這台的 ComfyUI 原本走 eager（HIP 後端沒有這個運算，cuda／triton 被 ComfyUI 關掉）：十來個 torch 運算、
#     中間有 int32 的索引與輸出大小的暫存；h3 文字編碼器（NVFP4，算 f32）每次編碼約 1.4 s 花在這裡。
#   - rms_rope_split_half(_)、rms_rope(_)（2026-12-06，frankenstein_core.rope）：
#     head dim 64 的 RMSNorm＋RoPE，和 kitchen 的 HIP 版逐位元相同。kitchen 在 head dim 64 是一列一個 64 執行緒的
#     block（H3 影片 VAE 的形狀約 98 GB/s），這裡一個 wave 一列。
#     2026-12-09 加 head dim 128（H3 DiT 的 q、k）：和 kitchen 的 wave32 版逐位元相同；這裡每個 lane 一次讀寫兩個元素、
#     一個 wave 連續處理幾列，DiT 的形狀約 4.1 ms（kitchen 8～11 ms）。
#     不支援的輸入（head dim 不是 64／128、head dim 128 的最後一維不連續或沒對齊、split half 的 rot_dim 不是 4 的倍數等）
#     交回 kitchen。
import logging
import threading

import torch

from ..frankenstein_core import nvfp4 as fk_nvfp4
from ..frankenstein_core import rope as fk_rope

NAME = "frankenstein"
ROPE_FUNCS = ("rms_rope_split_half", "rms_rope_split_half_", "rms_rope", "rms_rope_")
FUNCS = ("dequantize_nvfp4",) + ROPE_FUNCS
STATS = {f: {"kernel": 0, "fallback": 0, "dtypes": {}} for f in FUNCS}
_LOCK = threading.Lock()
_REG = None


def _count(func, key, dtype=None):
    with _LOCK:
        st = STATS[func]
        st[key] += 1
        if dtype is not None:
            d = str(dtype).replace("torch.", "")
            st["dtypes"][d] = st["dtypes"].get(d, 0) + 1


def _next(func, kwargs):
    """kitchen 在沒有本後端時會選的實作（照它的優先順序與限制，跳過本後端）。"""
    reg = _REG
    for name in list(reg._priority):
        if name == NAME or not reg.is_available(name) or func not in reg._capabilities.get(name, set()):
            continue
        if reg.validate_backend_for_call(name, func, kwargs).success:
            return getattr(reg._backends[name], func)
    if func == "dequantize_nvfp4":
        from comfy_kitchen.backends.eager import quantization as eq
        return getattr(eq, func)
    from comfy_kitchen.backends import eager
    return getattr(eager, func)


def dequantize_nvfp4(qx, per_tensor_scale, block_scales, output_type=torch.bfloat16, hi_first=True):
    out = fk_nvfp4.dequantize(qx, per_tensor_scale, block_scales, output_type, hi_first)
    if out is not None:
        _count("dequantize_nvfp4", "kernel", output_type)
        return out
    _count("dequantize_nvfp4", "fallback", output_type)
    kw = {"qx": qx, "per_tensor_scale": per_tensor_scale, "block_scales": block_scales, "output_type": output_type,
          "hi_first": hi_first}
    return _next("dequantize_nvfp4", kw)(**kw)


def _rope(func, split_half, inplace, q, k, freqs_cis, q_scale, k_scale, epsilon, rot_dim):
    ks = q_scale if k_scale is None else k_scale
    if inplace:                                   # 和 kitchen 的 HIP 版相同的檢查（q、k 互相重疊、寫到唯讀的參數）
        from comfy_kitchen._rope_utils import check_rope_inplace
        check_rope_inplace(q, k, readonly=(freqs_cis, q_scale, ks))
    if fk_rope.supported(q, k, freqs_cis, q_scale, ks, rot_dim, split_half):
        out = fk_rope.rms_rope(q, k, freqs_cis, q_scale, ks, epsilon, rot_dim, split_half, inplace)
        _count(func, "kernel", q.dtype)
        return out
    _count(func, "fallback", getattr(q, "dtype", None))
    kw = {"q": q, "k": k, "freqs_cis": freqs_cis, "q_scale": q_scale, "k_scale": k_scale, "epsilon": epsilon}
    if split_half:
        kw["rot_dim"] = rot_dim
    return _next(func, kw)(**kw)


def rms_rope_split_half(q, k, freqs_cis, q_scale, k_scale=None, epsilon=1e-6, rot_dim=0):
    return _rope("rms_rope_split_half", True, False, q, k, freqs_cis, q_scale, k_scale, epsilon, rot_dim)


def rms_rope_split_half_(q, k, freqs_cis, q_scale, k_scale=None, epsilon=1e-6, rot_dim=0):
    return _rope("rms_rope_split_half_", True, True, q, k, freqs_cis, q_scale, k_scale, epsilon, rot_dim)


def rms_rope(q, k, freqs_cis, q_scale, k_scale=None, epsilon=1e-6):
    return _rope("rms_rope", False, False, q, k, freqs_cis, q_scale, k_scale, epsilon, 0)


def rms_rope_(q, k, freqs_cis, q_scale, k_scale=None, epsilon=1e-6):
    return _rope("rms_rope_", False, True, q, k, freqs_cis, q_scale, k_scale, epsilon, 0)


def _constraints():
    from comfy_kitchen.constraints import ExactDims, FunctionConstraints, ParamConstraint
    floats = frozenset({torch.float32, torch.float16, torch.bfloat16})
    halfs = frozenset({torch.float16, torch.bfloat16})
    rope = FunctionConstraints(                   # 同 kitchen 的 HIP 版，x 與 freqs 只收 f16／bf16
        params={
            "q": ParamConstraint(dtypes=halfs, shape_rules=(ExactDims(4),)),
            "k": ParamConstraint(dtypes=halfs, shape_rules=(ExactDims(4),)),
            "freqs_cis": ParamConstraint(dtypes=halfs, shape_rules=(ExactDims(6),)),
            "q_scale": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(1),)),
            "k_scale": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(1),)),
        },
        default_devices=frozenset({"cuda"}),
    )
    return {
        **{f: rope for f in ROPE_FUNCS},
        "dequantize_nvfp4": FunctionConstraints(
            params={
                "qx": ParamConstraint(dtypes=frozenset({torch.uint8}), shape_rules=(ExactDims(2),)),
                "per_tensor_scale": ParamConstraint(dtypes=frozenset({torch.float32})),
                "block_scales": ParamConstraint(dtypes=frozenset({torch.float8_e4m3fn})),
                "output_type": ParamConstraint(dtypes=floats),
            },
            default_devices=frozenset({"cuda"}),
        ),
    }


def install():
    """登記到 comfy-kitchen、排到最前面。回傳 (成功, 原因)。"""
    global _REG
    import sys
    try:
        from comfy_kitchen.registry import registry
    except ImportError as ex:
        return False, "comfy_kitchen not importable (%s)" % ex
    if not getattr(torch.version, "hip", None):
        return False, "not a ROCm build of PyTorch"
    if not torch.cuda.is_available():
        return False, "no GPU"
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    if not arch.startswith("gfx1201"):
        return False, "GPU is %s (gfx1201 only)" % arch
    _REG = registry
    registry.register(name=NAME, module=sys.modules[__name__], capabilities=_constraints())
    prio = [p for p in list(registry._priority) if p != NAME]
    registry.set_priority([NAME] + prio)
    logging.info("[Frankenstein-Kitchen] comfy-kitchen backend '%s' registered for %s; priority %s",
                 NAME, ", ".join(FUNCS), [NAME] + prio)
    return True, ""


def selected(func="dequantize_nvfp4"):
    """kitchen 現在對這個運算（不驗參數）會選哪個後端。"""
    try:
        return _REG.get_capable_backend(func) if _REG is not None else None
    except Exception as ex:
        return "error: %r" % ex
