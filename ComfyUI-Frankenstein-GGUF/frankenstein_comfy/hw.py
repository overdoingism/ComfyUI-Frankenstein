# hw.py - 這台的 GPU 能不能用本插件的 kernel；不能時本插件完全照 ComfyUI-GGUF（可獨立的模式）
# 本檔由 Claude（AI）撰寫，2026-12-07。
#
# kernel 是 gfx1201 的 code object，經 ctypes 由 ROCm 版 torch 附帶的 HIP runtime 載入。條件不合時（NVIDIA、CPU、
# 其他 AMD 架構、ComfyUI 跑在 CPU 上、FRANKEN_GGUF=0）：
# - 不裝任何勾子：反量化、LoRA、Linear 都是 ComfyUI-GGUF 原本的函式，和原版逐位元相同；
# - 本插件的節點（有損的與 A/B 的）原樣傳回模型，log 記一次；
# - 控制面（有裝的話）的區段顯示原因。
# 判斷只在第一次問的時候做一次（ComfyUI 匯入自訂節點時，裝置已經選好）。
import logging
import os

import torch

ENV = os.environ.get("FRANKEN_GGUF", "").strip()      # 載入時讀一次：0＝不用 kernel（完全照 ComfyUI-GGUF）
ARCH = "gfx1201"
_STATE = None                                         # (能不能用, 說明)
_WARNED = set()


def _device():
    """ComfyUI 用的裝置；不在 ComfyUI 裡（測試）時用 torch 目前的 GPU。"""
    try:
        import comfy.model_management as mm
        return mm.get_torch_device()
    except ImportError:
        return torch.device("cuda", torch.cuda.current_device())


def _decide():
    if ENV == "0":
        return False, "FRANKEN_GGUF=0"
    if ENV not in ("", "1"):
        logging.warning("[Frankenstein] FRANKEN_GGUF=%r not understood (0 or 1); using the GPU check", ENV)
    if not getattr(torch.version, "hip", None):
        return False, "PyTorch is not a ROCm build (torch %s)" % torch.__version__
    try:
        if not torch.cuda.is_available():
            return False, "no GPU visible to PyTorch"
        dev = _device()
        if dev.type != "cuda":
            return False, "ComfyUI runs on %s" % dev
        props = torch.cuda.get_device_properties(dev)
        arch = props.gcnArchName.split(":")[0]
    except Exception as e:                                                      # 查不到就當不能用
        return False, "cannot query the GPU (%s: %s)" % (type(e).__name__, e)
    if arch != ARCH:
        return False, "GPU %s is %s; the kernels are built for %s only" % (props.name, arch, ARCH)
    return True, "%s (%s)" % (props.name, arch)


def check():
    """(能不能用, 說明)；第一次呼叫時判斷。"""
    global _STATE
    if _STATE is None:
        _STATE = _decide()
    return _STATE


def ok():
    return check()[0]


def reason():
    return check()[1]


def pass_through(what):
    """節點用：不能用 kernel 時回 True（節點原樣傳回模型），每種節點在 log 警告一次。"""
    if ok():
        return False
    if what not in _WARNED:
        _WARNED.add(what)
        logging.warning("[Frankenstein] %s: not applied, the model is passed through unchanged (%s; this plugin works "
                        "like ComfyUI-GGUF)", what, reason())
    return True
