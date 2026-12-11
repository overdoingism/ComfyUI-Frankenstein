# SPDX-License-Identifier: GPL-3.0-only
#
# sigma_cpu.py - 取樣的 sigma 一律在 CPU 上算（同一個程序裡第一次跑和之後的輸出相同）
# 本檔由 Claude（AI）撰寫，2026-12-07。
#
# 授權：本檔 patch ComfyUI（Comfy-Org/ComfyUI，GPL-3.0）的 comfy.samplers.calculate_sigmas，所以和 ComfyUI 用同一個授權。
# 2026-12-07 從 ComfyUI-Frankenstein 搬到
# ComfyUI-Frankenstein-Patches（patch ComfyUI 的程式都放這個 repo，GPL-3.0-only；frankenstein_core/ 除外，見 README）。
#   This file is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
#   License version 3 as published by the Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; without
#   even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See LICENSE.
#
# 問題：ComfyUI 的 KSampler 在取樣前用 calculate_sigmas(model_sampling, scheduler, steps) 算 sigma，model_sampling 是
#   模型身上的子模組，所以在模型目前所在的裝置上算：程序裡第一次跑時模型還在 CPU（算完 sigma 才載到 GPU），之後模型常駐
#   GPU 就改在 GPU 上算。normal、sgm_uniform 經 ModelSamplingDiscrete.sigma()（log_sigmas 插值後 exp），CPU 與 GPU 的 exp
#   有些值差 1 ulp（sdxl 20 步的第 1、3 步），同一個種子第一次和之後的輸出就不同。
# 做法：換掉 comfy.samplers.calculate_sigmas。model_sampling 的 tensor 有不在 CPU 上的時候，做一份淺複本、裡面的 tensor
#   換成 CPU 上的複本，用它呼叫原本的函式；原本的子模組不動（不搬、不改）。已經都在 CPU 上就原樣呼叫。
#   這樣第二次起和第一次（CPU）相同；第一次的結果和不裝時相同。傳回的 sigma 在 CPU 上（呼叫端本來就會 .to(device)／.cpu()）。
# 範圍：經 calculate_sigmas 的都涵蓋（KSampler、KSamplerAdvanced、BasicScheduler，以及其他插件登記進 SCHEDULER_HANDLERS
#   的排程）。不涵蓋：SDTurboScheduler（直接呼叫 model_sampling.sigma）、percent_to_sigma（ControlNet、條件的時間範圍）、
#   匯入時就 from comfy.samplers import calculate_sigmas 的插件。
# 會改變第二次起的輸出（改成和第一次相同）。2026-12-09 起預設開（同一個種子不論第一次或之後都相同）：
#   環境變數 FRANKEN_SIGMA_CPU=0 不裝（載入時讀一次）。
import copy
import logging

_STATE = {"installed": False, "reason": "not installed", "calls": 0, "on_cpu_copy": 0, "passthrough": 0,
          "errors": 0, "last_error": None}
_ENABLED = False
_ORIG = None


def _off_cpu(mod):
    """mod（nn.Module）裡有沒有不在 CPU 上的 tensor（buffer、parameter、一般屬性，含子模組）。"""
    import torch
    for m in mod.modules():
        for t in list(m._buffers.values()) + list(m._parameters.values()):
            if t is not None and t.device.type != "cpu":
                return True
        for v in m.__dict__.values():
            if torch.is_tensor(v) and v.device.type != "cpu":
                return True
    return False


def _cpu_copy(mod):
    """mod 的淺複本：buffer、parameter、一般屬性的 tensor 換成 CPU 上的複本，子模組遞迴處理。原本的 mod 不動。"""
    import torch

    def cpu(t):
        return None if t is None else t.detach().to("cpu")

    new = copy.copy(mod)
    d = new.__dict__
    d["_buffers"] = {k: cpu(v) for k, v in mod._buffers.items()}
    d["_parameters"] = {k: cpu(v) for k, v in mod._parameters.items()}
    d["_modules"] = {k: (None if v is None else _cpu_copy(v)) for k, v in mod._modules.items()}
    for k, v in mod.__dict__.items():
        if torch.is_tensor(v) and v.device.type != "cpu":
            d[k] = cpu(v)
    return new


def calculate_sigmas(model_sampling, scheduler_name, steps, *args, **kwargs):
    ms = model_sampling
    _STATE["calls"] += 1
    try:
        import torch
        if isinstance(ms, torch.nn.Module) and _off_cpu(ms):
            ms = _cpu_copy(ms)
            _STATE["on_cpu_copy"] += 1
        else:
            _STATE["passthrough"] += 1
    except Exception as e:                      # 複本做不出來就照原本的路徑（和不裝相同）
        ms = model_sampling
        _STATE["errors"] += 1
        if _STATE["last_error"] is None:
            logging.exception("[Frankenstein] sigma on CPU: cannot copy model_sampling; using it as is")
        _STATE["last_error"] = "%s: %s" % (type(e).__name__, e)
    return _ORIG(ms, scheduler_name, steps, *args, **kwargs)


calculate_sigmas._franken_sigma_cpu = True


def install():
    global _ORIG
    import comfy.samplers as samplers
    fn = getattr(samplers, "calculate_sigmas", None)
    if fn is None:
        _STATE["reason"] = "comfy.samplers.calculate_sigmas not found"
        return False
    if getattr(fn, "_franken_sigma_cpu", False):
        _STATE.update(installed=True, reason="")
        return True
    _ORIG = fn
    samplers.calculate_sigmas = calculate_sigmas
    _STATE.update(installed=True, reason="")
    logging.info("[Frankenstein] sigmas are always computed on the CPU (FRANKEN_SIGMA_CPU=0 turns it off)")
    return True


def uninstall():
    """測試用：還原 comfy.samplers.calculate_sigmas。"""
    global _ORIG
    import comfy.samplers as samplers
    if _ORIG is not None and getattr(samplers.calculate_sigmas, "_franken_sigma_cpu", False):
        samplers.calculate_sigmas = _ORIG
    _ORIG = None
    _STATE.update(installed=False, reason="uninstalled")


def installed():
    return _STATE["installed"]


# ---------------------------------------------------------------- 控制面的區段（只有狀態）
def section_status():
    if _STATE["installed"]:
        text = ("on — %d calls, %d computed on a CPU copy, %d already on CPU"
                % (_STATE["calls"], _STATE["on_cpu_copy"], _STATE["passthrough"]))
        if _STATE["errors"]:
            text += "; %d fell back (%s)" % (_STATE["errors"], _STATE["last_error"])
    elif not _ENABLED:
        text = "off (FRANKEN_SIGMA_CPU=0)"
    else:
        text = "not installed (%s)" % _STATE["reason"]
    return {"features": {"sigma_cpu": _STATE["installed"]}, "sigma_cpu": dict(_STATE), "rows": [["Sigmas on CPU", text]]}


def register(enabled=True):
    global _ENABLED
    _ENABLED = bool(enabled)
    from .control import registry
    registry().SECTIONS["sigma_cpu"] = {
        "title": "Sigmas on CPU", "order": 48, "plugin": "ComfyUI-Frankenstein-Patches",
        "fields": [],
        "note": ("ComfyUI computes the sampling sigmas on the device the model is on: on the CPU the first time in a "
                 "process, on the GPU once the model stays loaded. With the normal and sgm_uniform schedulers a few "
                 "sigmas differ by 1 ulp, so the same seed gives a different image the first time. When on, sigmas are "
                 "always computed on a CPU copy of model_sampling, so later runs match the first. This changes the "
                 "output of later runs (to match the first run); on by default. Environment variable FRANKEN_SIGMA_CPU=0 turns it off "
                 "(read at startup). This file is GPL-3.0-only, like the ComfyUI code it patches."),
        "status": section_status,
    }
    return True
