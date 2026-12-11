# SPDX-License-Identifier: GPL-3.0-only
# （2026-12-07 從 ComfyUI-Frankenstein 搬來：本檔 patch ComfyUI 的程式，和 ComfyUI 用同一個授權；LICENSE）
#
# vace_skip.py - Wan VACE：strength 全為 0 時跳過 VACE 區塊（結果和照算相同）
# 本檔由 Claude（AI）撰寫，2026-12-02（上游的 issue：Comfy-Org/ComfyUI#18118）。
#
# - ComfyUI 的 VaceWanModel.forward_orig（comfy/ldm/wan/model.py）每個 forward 都跑 VACE 區塊
#   （Wan 2.1／2.2 14B 是 40 個主幹區塊外加 8 個 VACE 區塊，序列長度和主幹相同），再做 x += c_skip * strength。
#   WanVaceToVideo 的 strength 是 0 時這一項是 0，x 不變，VACE 區塊等於白算（約 1/6 的區塊計算）。
# - 做法：strength 全為 0 時，這次 forward 暫時把 vace_layers_mapping 清空（主幹的迴圈就不會呼叫 VACE 區塊），結束後還原。
#   VACE 輸入的 patch embedding（forward 開頭的一次 Conv3d）仍會算：要跳過它得換掉整個 forward_orig。
#   strength 不是 0、或是 GPU 上的 tensor（讀值要同步）時照原本的路徑。
# - 數學上相同（x + 0·c = x）；c 有 inf／NaN 時原本會變 NaN，跳過則不會。實際比對：tests/test_vace.py（CPU 小模型）
#   和 R9700 上的 wan（bf16、fp8，解碼後的影片）都逐位元相同（2026-12-02）。
# - 環境變數 FRANKEN_VACE_SKIP=0 關掉（載入時讀一次）。A/B 用：節點「Frankenstein: VACE always computed (A/B)」。
import logging

_ORIG = None
_FORCE = 0                       # > 0：A/B 節點要求照算
STATS = {"skipped": 0, "computed": 0}


def _all_zero(strengths):
    try:
        vals = list(strengths)
    except TypeError:
        vals = [strengths]
    if not vals:
        return False
    for v in vals:
        if hasattr(v, "device"):                         # tensor：只看 CPU 上的單一值，GPU 上的不讀（會同步）
            if v.device.type != "cpu" or v.numel() != 1:
                return False
            v = v.item()
        try:
            if float(v) != 0.0:
                return False
        except (TypeError, ValueError):
            return False
    return True


def install():
    global _ORIG
    if _ORIG is not None:
        return True
    try:
        import comfy.ldm.wan.model as wm
    except Exception:
        return False
    cls = getattr(wm, "VaceWanModel", None)
    if cls is None or not hasattr(cls, "forward_orig"):
        return False
    orig = cls.forward_orig

    def forward_orig(self, *args, **kwargs):
        strength = kwargs["vace_strength"] if "vace_strength" in kwargs else (args[4] if len(args) > 4 else None)
        mapping = getattr(self, "vace_layers_mapping", None)
        if _FORCE <= 0 and mapping and strength is not None and _all_zero(strength):
            STATS["skipped"] += 1
            if STATS["skipped"] == 1:
                logging.info("[Frankenstein] Wan VACE strength is 0: skipping %d VACE blocks (same result)", len(mapping))
            self.vace_layers_mapping = {}
            try:
                return orig(self, *args, **kwargs)
            finally:
                self.vace_layers_mapping = mapping
        STATS["computed"] += 1
        return orig(self, *args, **kwargs)

    cls.forward_orig = forward_orig
    _ORIG = orig
    logging.info("[Frankenstein] Wan VACE: blocks are skipped when every VACE strength is 0")
    return True


def installed():
    return _ORIG is not None


def force_compute_wrapper(executor, *args, **kwargs):
    """A/B 用：這個模型在取樣時一律照算 VACE 區塊（原本的路徑）。"""
    global _FORCE
    _FORCE += 1
    try:
        return executor(*args, **kwargs)
    finally:
        _FORCE -= 1


# ---------------------------------------------------------------- 控制面的區段（只有狀態）

_ENABLED = True                  # FRANKEN_VACE_SKIP（register() 時由 __init__ 告知，只用於顯示）


def section_status():
    on = installed()
    if on:
        text = "on — forwards: %d skipped, %d computed" % (STATS["skipped"], STATS["computed"])
    elif not _ENABLED:
        text = "off (FRANKEN_VACE_SKIP=0)"
    else:
        text = "not installed (comfy.ldm.wan.model.VaceWanModel not found)"
    return {"features": {"wan_vace_skip": on}, "wan_vace_forwards": dict(STATS), "rows": [["Wan VACE skip", text]]}


def register(enabled=True):
    global _ENABLED
    _ENABLED = bool(enabled)
    from .control import registry
    registry().SECTIONS["wan_vace"] = {
        "title": "Wan VACE skip (strength 0)", "order": 50, "plugin": "ComfyUI-Frankenstein-Patches",
        "fields": [], "note": "Bit-identical; environment variable FRANKEN_VACE_SKIP=0 turns it off (read at startup).",
        "status": section_status,
    }
    return True
