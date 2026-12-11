# gguf_mods.py - 本 repo 裡 ComfyUI-GGUF 的模組（根目錄的 dequant.py、ops.py、loader.py、nodes.py）
# 本檔由 Claude（AI）撰寫，2026-12-06。
#
# - 12-06 起 ComfyUI-GGUF（city96，Apache-2.0）fork 進本 repo；勾子（gguf_patch、lora_patch、quant_linear）只接本 repo 的這份。
#   之前是掃 sys.modules，找另外裝的 ComfyUI-GGUF（檔名結尾是 ComfyUI-GGUF/ops.py 的模組）。
# - 只查 sys.modules、不匯入：本插件的 __init__.py 先匯入 .nodes（連帶 .ops、.dequant、.loader），再裝勾子；
#   測試不執行 __init__.py 時，沒匯入就當作沒有。
import sys

# 本插件的套件名：ComfyUI 載入時是資料夾的完整路徑（"." 換成 "_x_"），所以只去掉最後一段
PKG = __name__.rsplit(".", 2)[0]


def get(name):
    """本插件的 ComfyUI-GGUF 模組（"dequant"、"ops"、"loader"、"nodes"）；還沒匯入時回 None。"""
    return sys.modules.get(PKG + "." + name)
