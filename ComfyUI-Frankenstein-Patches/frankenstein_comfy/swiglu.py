# SPDX-License-Identifier: GPL-3.0-only
#
# swiglu.py - ComfyUI 的 SwiGLU（silu(gate) * up）改成一個 kernel 一趟算完（結果逐位元相同）
# 本檔由 Claude（AI）撰寫，2026-12-09。
#
# 授權：本檔 patch ComfyUI（Comfy-Org/ComfyUI，GPL-3.0）的 comfy.ops.INPUT_ACT_EAGER["swiglu"]，所以和 ComfyUI 用同一個授權。
#   This file is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
#   License version 3 as published by the Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; without
#   even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See LICENSE.
#
# 原本：comfy.ops.linear_input_act(linear, x, "swiglu") 沒有量化權重時走 _eager_input_act → INPUT_ACT_EAGER["swiglu"]
#   ＝gate, up = x.chunk(2, -1); silu(gate).mul_(up)：兩個 kernel，silu 寫一份暫存、mul_ 再讀回來。MiniMax H3 的 DiT
#   （每個區塊的 FFN）與影片 VAE 的解碼器都走這裡。
# 做法：換掉 INPUT_ACT_EAGER["swiglu"]。x 接得下時（bf16／f16、在 GPU、連續、最後一維是 16 的倍數、不需要梯度）走
#   frankenstein_core.swiglu（frankenstein-kernels 的複本），一個 kernel 讀 gate、up 各一次、寫一次結果；中間的 silu 照
#   PyTorch 捨入，結果和原本逐位元相同（bf16、f16 的 65536 個值全部比過）。其他情況呼叫原本的函式。
#   kernel 第一次用到時才載入；不是 gfx1201（或載入失敗）時記下原因，之後都走原本的函式。
# 範圍：經 comfy.ops 的 _eager_input_act 的 SwiGLU 都涵蓋；直接引用 comfy.ops._swiglu_eager 的（例：ming_image 的 MoE）
#   不涵蓋。量化權重（comfy-kitchen 的 linear_input_act）的路徑本來就不經這裡。
# 逐位元相同，所以預設開；環境變數 FRANKEN_SWIGLU=0 不裝（載入時讀一次）。
import logging

_STATE = {"installed": False, "reason": "not installed", "fused": 0, "fallback": 0, "kernel_error": None}
_ENABLED = False
_ORIG = None
_FS = None                       # frankenstein_core.swiglu（載入成功後）；False＝不能用


def _kernel():
    global _FS
    if _FS is None:
        try:
            from ..frankenstein_core import swiglu as fs
            fs.load()
            _FS = fs
        except Exception as e:
            _FS = False
            _STATE["kernel_error"] = "%s: %s" % (type(e).__name__, e)
            logging.warning("[Frankenstein] SwiGLU kernel not available (%s); ComfyUI's SwiGLU is used",
                            _STATE["kernel_error"])
    return _FS


def swiglu(x):
    if getattr(x, "is_cuda", False):
        fs = _kernel()
        if fs:
            y = fs.swiglu(x)
            if y is not None:
                _STATE["fused"] += 1
                return y
    _STATE["fallback"] += 1
    return _ORIG(x)


swiglu._franken_swiglu = True


def install():
    global _ORIG
    import comfy.ops as ops
    table = getattr(ops, "INPUT_ACT_EAGER", None)
    if not isinstance(table, dict) or not callable(table.get("swiglu")):
        _STATE["reason"] = "comfy.ops.INPUT_ACT_EAGER['swiglu'] not found"
        return False
    if getattr(table["swiglu"], "_franken_swiglu", False):
        _STATE.update(installed=True, reason="")
        return True
    _ORIG = table["swiglu"]
    table["swiglu"] = swiglu
    _STATE.update(installed=True, reason="")
    logging.info("[Frankenstein] SwiGLU runs as one kernel (FRANKEN_SWIGLU=0 turns it off)")
    return True


def uninstall():
    """測試用：還原 comfy.ops.INPUT_ACT_EAGER['swiglu']。"""
    global _ORIG
    import comfy.ops as ops
    if _ORIG is not None and getattr(ops.INPUT_ACT_EAGER.get("swiglu"), "_franken_swiglu", False):
        ops.INPUT_ACT_EAGER["swiglu"] = _ORIG
    _ORIG = None
    _STATE.update(installed=False, reason="uninstalled")


def installed():
    return _STATE["installed"]


# ---------------------------------------------------------------- 控制面的區段（只有狀態）
def section_status():
    if _STATE["installed"]:
        text = "on — %d calls fused, %d through ComfyUI's SwiGLU" % (_STATE["fused"], _STATE["fallback"])
        if _STATE["kernel_error"]:
            text += "; kernel not available (%s)" % _STATE["kernel_error"]
    elif not _ENABLED:
        text = "off (FRANKEN_SWIGLU=0)"
    else:
        text = "not installed (%s)" % _STATE["reason"]
    return {"features": {"swiglu": _STATE["installed"]}, "swiglu": dict(_STATE), "rows": [["SwiGLU in one kernel", text]]}


def register(enabled=True):
    global _ENABLED
    _ENABLED = bool(enabled)
    from .control import registry
    registry().SECTIONS["swiglu"] = {
        "title": "SwiGLU in one kernel", "order": 32, "plugin": "ComfyUI-Frankenstein-Patches",
        "fields": [],
        "note": ("ComfyUI computes SwiGLU (used by the MiniMax H3 model and its video VAE) as silu(gate) followed by "
                 "an in-place multiply, two passes over memory. When on, bf16/f16 GPU tensors go through one kernel "
                 "that reads gate and up once and rounds the intermediate the same way, so the result is bit-identical. "
                 "On by default. Environment variable FRANKEN_SWIGLU=0 turns it off (read at startup). This file is "
                 "GPL-3.0-only, like the ComfyUI code it patches."),
        "status": section_status,
    }
    return True
