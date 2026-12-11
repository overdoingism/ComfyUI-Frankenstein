# ComfyUI-Frankenstein - gfx1201（RDNA4）／Windows／ROCm 上的 ComfyUI：控制面（/frankenstein/）與預先載入
# 本檔由 Claude（AI）撰寫，2026-12-02（同日
# GGUF 的部分拆成 ComfyUI-Frankenstein-GGUF、kernel 拆成 frankenstein-kernels；本插件留控制面與 ComfyUI 本體的補丁）。
# 2026-12-07：patch ComfyUI 的程式（Wan VACE 的跳過、注意力 kernel、顯存預算、卸載模型、文字編碼器
# 的顯存、sigma 一律在 CPU 上算）和它們的節點搬到 ComfyUI-Frankenstein-Patches（GPL-3.0-only，和 ComfyUI 相同）；
# 本插件留控制面與預先載入（Apache-2.0）。
#
# 載入時（ComfyUI 匯入這個自訂節點套件時）：
# - 預先載入（frankenstein_comfy/prewarm.py，2026-12-04）：伺服器開始時在背景執行緒先載入 MIOpen 的 CK 分組卷積庫、
#   做 rocBLAS 的小 GEMM，第一個工作流的第一個卷積不用再等（h3 的音訊 VAE 第一次解碼約 −15 s）。只是提早做，數值不變，
#   所以預設開。環境變數 FRANKEN_PREWARM=0 可以關掉（載入時讀一次）。掛在 aiohttp 的 app.on_startup，不改 ComfyUI 的程式。
# 控制面（frankenstein_comfy/control.py、web_api.py）：
# - 和 ComfyUI 同一個埠：網頁 /frankenstein/、API /frankenstein/api/settings、/frankenstein/api/status；
#   ComfyUI 側邊欄的 Frankenstein 面板（web/js/frankenstein.js）也用同一個 API。
# - 各插件（ComfyUI-Frankenstein-Patches 的注意力、ComfyUI-Frankenstein-GGUF 的全域量化 Linear…）註冊區段：設定存在
#   frankenstein.json，每個送進來的工作流（網頁、comfy-mcp、腳本）在排進佇列時交給各區段處理；工作流裡的節點優先由各區段
#   自己判斷。
import logging
import os

from .frankenstein_comfy import control
from .frankenstein_comfy import prewarm
from .frankenstein_comfy import web_api

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

PREWARM = os.environ.get("FRANKEN_PREWARM", "1") != "0"

if PREWARM:
    try:
        if not prewarm.install():
            logging.info("[Frankenstein] prewarm not installed: %s", prewarm._STATE["reason"])
    except Exception:
        logging.exception("[Frankenstein] prewarm install failed")
else:
    logging.info("[Frankenstein] prewarm disabled (FRANKEN_PREWARM=0)")
try:
    prewarm.register(PREWARM)          # 控制面的區段（只有狀態）
except Exception:
    logging.exception("[Frankenstein] cannot register the prewarm section")
control.install()                      # 全域設定（各插件註冊的區段）與送出工作流時的處理
try:
    web_api.install()                  # /frankenstein/ 的網頁與 API
except Exception:
    logging.exception("[Frankenstein] cannot register the /frankenstein/ routes")

WEB_DIRECTORY = "./web"
