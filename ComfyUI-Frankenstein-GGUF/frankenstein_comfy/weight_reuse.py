# weight_reuse.py - 一段期間裡，同一個 GGUF Linear 的權重只準備一次（逐位元相同）
# 本檔由 Claude（AI）撰寫，2026-12-11。
#
# ComfyUI-GGUF 的 Linear 每次呼叫都重做權重的準備：反量化（＋LoRA，lora_patch 的合成 kernel）；量化 Linear 時再做
# fp8／int8 的權重準備。把一次呼叫拆成幾段的程式（例如 ComfyUI 的 MiniMax H3 在 token 多時 MLP 分兩半算）因此每段都
# 重做一次。在 scope() 期間：
# - GGMLLayer.cast_bias_weight（反量化＋LoRA 後的權重與 bias）、量化 Linear 的權重準備：同一層、同樣的 dtype／device／
#   格式第二次起直接用第一次的結果（同一個 tensor，數值不變；準備的結果每次都是新配的記憶體，不會被別層蓋掉）。
# - 範圍外照原本，每次呼叫重做。範圍內多佔的顯存＝這段期間用到的層準備好的權重（例如 H3 的 MLP：bf16 的 fc1、fc2
#   約 0.46 GB），範圍結束就放掉。
# 呼叫端不用 import 本模組：GGMLOps.Linear 的 class 屬性 franken_weight_reuse 是 scope（沒裝時沒有這個屬性）。
# 環境變數 FRANKEN_GGUF_REUSE=0：不裝（載入時讀一次，__init__.py）。
import contextlib
import logging
import threading

import torch

from . import gguf_mods

_TLS = threading.local()          # 每個執行緒自己的範圍堆疊（ComfyUI 可以同時跑幾個工作流）
STATS = {"scopes": 0, "hits": 0, "misses": 0}
_ORIG = None


@contextlib.contextmanager
def scope():
    """這段期間同一層的權重只準備一次。可以巢狀（各自一份，內層結束只放掉內層的）。"""
    st = getattr(_TLS, "stack", None)
    if st is None:
        st = _TLS.stack = []
    st.append({})
    STATS["scopes"] += 1
    try:
        yield
    finally:
        st.pop()


def active():
    return bool(getattr(_TLS, "stack", None))


def cached(key, fn):
    """範圍內：key 第一次呼叫 fn() 並記下，之後回傳同一個結果；範圍外直接呼叫 fn()。"""
    st = getattr(_TLS, "stack", None)
    if not st:
        return fn()
    d = st[-1]
    if key in d:
        STATS["hits"] += 1
        return d[key]
    v = fn()
    d[key] = v
    STATS["misses"] += 1
    return v


def install():
    """換掉 ComfyUI-GGUF 的 GGMLLayer.cast_bias_weight（範圍外直接呼叫原本的），在 GGMLOps.Linear 上掛 franken_weight_reuse。"""
    global _ORIG
    if _ORIG is not None:
        return True
    gg = gguf_mods.get("ops")
    if gg is None:
        return False
    layer = gg.GGMLLayer
    orig = layer.cast_bias_weight

    def cast_bias_weight(s, input=None, dtype=None, device=None, bias_dtype=None):
        if not getattr(_TLS, "stack", None):
            return orig(s, input, dtype, device, bias_dtype)
        d = dtype if dtype is not None else (getattr(input, "dtype", torch.float32) if input is not None else None)
        dev = device if device is not None else (input.device if input is not None else None)
        bd = bias_dtype if bias_dtype is not None else d
        return cached(("cast_bias_weight", id(s), d, dev, bd), lambda: orig(s, input, dtype, device, bias_dtype))

    layer.cast_bias_weight = cast_bias_weight
    gg.GGMLOps.Linear.franken_weight_reuse = staticmethod(scope)
    _ORIG = orig
    logging.info("[Frankenstein] GGUF Linear: weights are prepared once per layer inside a reuse scope "
                 "(used when a call is split, e.g. the MiniMax H3 MLP in two halves; FRANKEN_GGUF_REUSE=0 turns it off)")
    return True


def installed():
    return _ORIG is not None


def uninstall():
    """測試用。"""
    global _ORIG
    gg = gguf_mods.get("ops")
    if _ORIG is not None and gg is not None:
        gg.GGMLLayer.cast_bias_weight = _ORIG
        if "franken_weight_reuse" in gg.GGMLOps.Linear.__dict__:
            del gg.GGMLOps.Linear.franken_weight_reuse
    _ORIG = None
