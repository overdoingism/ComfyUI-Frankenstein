# ComfyUI-Frankenstein-Kitchen - gfx1201（RDNA4）／Windows／ROCm 上的 comfy-kitchen 後端
# 本檔由 Claude（AI）撰寫，2026-12-04（comfy-kitchen 的後端，經 kitchen 的 registry.register／優先順序，不改 kitchen）。
#
# 載入時（ComfyUI 匯入這個自訂節點套件時）：
# - 向 comfy-kitchen 登記後端「frankenstein」並排在最前面（frankenstein_comfy/kitchen_backend.py）。
#   運算：dequantize_nvfp4（NVFP4 權重的反量化，一個 kernel；和 kitchen 的 eager 版逐位元相同，所以預設開）、
#   rms_rope_split_half(_)、rms_rope(_)（head dim 64／128 的 RMSNorm＋RoPE；和 kitchen 的 HIP 版逐位元相同，預設開；2026-12-06，
#   head dim 128 是 2026-12-09）。
#   kernel 不支援的輸入交回 kitchen 原本會選的後端。
#   環境變數 FRANKEN_KITCHEN=0 可以關掉（載入時讀一次）。
# - 控制面（ComfyUI-Frankenstein 的 /frankenstein/）的區段「comfy-kitchen backend」：只有狀態。
# kernel 是 frankenstein-kernels 的複本（frankenstein_core/，tools/vendor.py 複製）。
import logging
import os
import sys
import types

from .frankenstein_comfy import kitchen_backend

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
PLUGIN = "ComfyUI-Frankenstein-Kitchen"

ENABLED = os.environ.get("FRANKEN_KITCHEN", "1") != "0"
_STATE = {"installed": False, "reason": "off (FRANKEN_KITCHEN=0)"}


def _registry():
    """共用的登記處（sys.modules["frankenstein_registry"]，和 ComfyUI-Frankenstein 相同）；還沒有就建立。"""
    reg = sys.modules.get("frankenstein_registry")
    if reg is None:
        reg = types.ModuleType("frankenstein_registry")
        reg.__doc__ = "Frankenstein control-plane registry: SECTIONS = {name: section dict} (data only)."
        reg.SECTIONS = {}
        sys.modules["frankenstein_registry"] = reg
    return reg


def _status():
    stats = kitchen_backend.STATS
    st = stats["dequantize_nvfp4"]
    rk = sum(stats[f]["kernel"] for f in kitchen_backend.ROPE_FUNCS)
    rf = sum(stats[f]["fallback"] for f in kitchen_backend.ROPE_FUNCS)
    if _STATE["installed"]:
        text = ("on — dequantize_nvfp4: %d by the kernel, %d handed back (kitchen now selects: %s); "
                "rms_rope (head dim 64/128): %d by the kernel, %d handed back (kitchen now selects: %s)") % (
            st["kernel"], st["fallback"], kitchen_backend.selected(),
            rk, rf, kitchen_backend.selected("rms_rope_split_half_"))
    else:
        text = _STATE["reason"]
    detail = {f: {"kernel": stats[f]["kernel"], "fallback": stats[f]["fallback"], "dtypes": dict(stats[f]["dtypes"])}
              for f in kitchen_backend.FUNCS}
    return {"features": {"kitchen_backend": _STATE["installed"]},
            "kitchen_backend": dict(installed=_STATE["installed"], **detail),
            "rows": [["comfy-kitchen backend", text]]}


if ENABLED:
    try:
        ok, why = kitchen_backend.install()
        _STATE.update(installed=ok, reason="" if ok else "not installed (%s)" % why)
        if not ok:
            logging.info("[Frankenstein-Kitchen] backend not installed: %s", why)
    except Exception as ex:
        _STATE.update(installed=False, reason="install failed (%r)" % ex)
        logging.exception("[Frankenstein-Kitchen] backend install failed")
else:
    logging.info("[Frankenstein-Kitchen] disabled (FRANKEN_KITCHEN=0)")
try:
    _registry().SECTIONS["kitchen_backend"] = {
        "title": "comfy-kitchen backend", "order": 30, "plugin": PLUGIN, "fields": [],
        "note": ("NVFP4 dequantization in one kernel (bit-identical to comfy-kitchen's eager path); "
                 "RMSNorm+RoPE for head dim 64 and 128 (bit-identical to comfy-kitchen's HIP kernel). "
                 "Environment variable FRANKEN_KITCHEN=0 turns it off (read at startup)."),
        "status": _status,
    }
except Exception:
    logging.exception("[Frankenstein-Kitchen] cannot register the control-plane section")
