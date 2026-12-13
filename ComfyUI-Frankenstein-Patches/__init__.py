# SPDX-License-Identifier: GPL-3.0-only
#
# ComfyUI-Frankenstein-Patches - gfx1201（RDNA4）／Windows／ROCm 上的 ComfyUI：ComfyUI 本體的補丁
# 本檔由 Claude（AI）撰寫，2026-12-07。
# 從 ComfyUI-Frankenstein 拆出：patch ComfyUI 的程式放這裡，和 ComfyUI 同一個授權（GPL-3.0-only，LICENSE）；
# 控制面（/frankenstein/ 的網頁與 HTTP API、側邊欄）與預先載入留在 ComfyUI-Frankenstein（Apache-2.0）。
# 本插件的區段向控制面註冊（sys.modules["frankenstein_registry"]）；沒裝 ComfyUI-Frankenstein 時補丁與節點照常作用，
# 只是沒有全域設定與網頁。
#
# 載入時（ComfyUI 匯入這個自訂節點套件時）：
# - Wan VACE（frankenstein_comfy/vace_skip.py，2026-12-02）：strength 全為 0 時跳過 VACE 區塊（ComfyUI 原本照算再乘 0；
#   結果相同，所以預設開）。環境變數 FRANKEN_VACE_SKIP=0 可以關掉（載入時讀一次）。
# - 注意力（frankenstein_comfy/attn_kernel.py，2026-12-03）：換掉 comfy.ops.scaled_dot_product_attention，取樣期間長的
#   自注意力走自寫的 kernel（frankenstein_core/attention.py，frankenstein-kernels 的複本）。數值和 PyTorch 不逐位元相同，
#   做的時候預設關、只在接了「Frankenstein: attention kernel」節點（或全域設定打開）時作用；2026-12-06 起預設開：
#   沒接節點的模型也走 kernel，節點（kernel＝off）與全域設定可以關掉。
#   環境變數 FRANKEN_ATTN=0：完全不裝（載入時讀一次）。
#   PV 之前 softmax 的權重 P 預設先乘 2^15 再轉 f16（p_precision＝f16_offset，2026-12-08 起）；環境變數
#   FRANKEN_ATTN_OFFSET=0 把預設改回直接轉 f16（f16，載入時讀一次）。節點與全域設定選的值優先。
#   節點與全域設定的 kernel＝amd_ck_int8（2026-12-11）：同樣的範圍改用 AMD 自己的 INT8 注意力（comfy-kitchen 的
#   comfy_kitchen.int8_attention，有損）；只有選了才用。
# - 顯存預算（frankenstein_comfy/vram_budget.py，2026-12-04）：Windows／ROCm 上，ComfyUI 決定要卸載多少模型時，空閒顯存
#   改用 WDDM 實際給這個程序的量（DXGI），不用 HIP 回報的（HIP 把自己快取的已釋放記憶體和其他程序的用量都算成空閒）。
#   只影響卸載的多寡，運算不變，所以預設開。環境變數 FRANKEN_VRAM_BUDGET=0 可以關掉（載入時讀一次）。
# - 卸載模型（frankenstein_comfy/model_move.py，2026-12-04）：Windows 上模型從 GPU 搬回主記憶體時，目的地的記憶體先由
#   幾個執行緒預先觸碰再複製（Windows 第一次寫新記憶體時逐頁的 page fault 不再串在複製裡）。複製的位元組不變，所以預設開。
#   環境變數 FRANKEN_MODEL_MOVE=0 可以關掉（載入時讀一次）。
#   2026-12-10：卸下的大模型放在一大塊 pinned 主記憶體（兩個方向都比較快；GPU 上沒被改過的權重卸載時不用複製）。
#   位元組不變，CPU 那份變成 pinned；pinned 的那塊在模型回到 GPU 時也留著。環境變數 FRANKEN_MODEL_PIN=0 關掉這部分。
#   2026-12-12：要新配的主記憶體會讓可用量低於餘量（ComfyUI 的 RAM 餘量 --cache-ram，夾在 6～9.6 GB）時，那次不 pin、也不預先觸碰。
# - 文字編碼器的顯存（frankenstein_comfy/te_stream.py，2026-12-05）：E＝為 MiniMax H3 文字編碼器的編碼預留顯存（依 token
#   與參考圖估計）；S＝載入文字編碼器時保住常駐的擴散模型、先卸閒著的模型，放不下的權重照 ComfyUI 原本的部分載入逐層搬。
#   數值不變。E 預設開、S 預設關；環境變數 FRANKEN_TE_ESTIMATE=0 關 E、
#   FRANKEN_TE_STREAM=1 開 S（載入時讀一次）。
# - sigma 一律在 CPU 上算（frankenstein_comfy/sigma_cpu.py，2026-12-07）：ComfyUI 在模型所在的裝置上算 sigma，程序裡第一次
#   （CPU）和之後（GPU）在 normal、sgm_uniform 排程差 1 ulp，同一個種子第一次的輸出不同；改成一律在 CPU 上的複本算。
#   會改變第二次起的輸出（改成和第一次相同）。2026-12-09 起預設開：環境變數 FRANKEN_SIGMA_CPU=0 關（載入時讀一次）。
# - SwiGLU 一趟算完（frankenstein_comfy/swiglu.py，2026-12-09）：comfy.ops 的 SwiGLU（silu(gate).mul_(up)，MiniMax H3 的
#   DiT 與影片 VAE）改成一個 kernel（frankenstein_core/swiglu.py），讀寫少一趟，結果逐位元相同，所以預設開。
#   環境變數 FRANKEN_SWIGLU=0 不裝（載入時讀一次）。
# - MiniMax H3 的 adaLN（frankenstein_comfy/adaln.py，2026-12-09）：DiT 區塊的 RMSNorm＋調變（scale、shift）與閘門殘差
#   改成三個 kernel（frankenstein_core/adaln.py），調變向量不再逐段轉型、讀寫少幾趟，結果逐位元相同，所以預設開。
#   ComfyUI 的 DiTBlock.forward 等原始碼和寫的時候不同就不裝。環境變數 FRANKEN_ADALN=0 不裝（載入時讀一次）。
# - MiniMax H3 的稀疏注意力分段算 qkv 時 GGUF 的權重只準備一次（frankenstein_comfy/sparse_reuse.py，2026-12-12）：
#   ComfyUI 的「Model Sparse Attention」節點把 qkv 的投影分成每 4096 列一段，GGUF 的 Linear 每段都反量化（＋LoRA）；
#   包住 h3_sparse_attention，各段共用一次準備好的權重（ComfyUI-Frankenstein-GGUF 的範圍），結果逐位元相同，所以預設開。
#   ComfyUI 的 h3_sparse_attention 原始碼和寫的時候不同就不裝。環境變數 FRANKEN_SPARSE_REUSE=0 不裝（載入時讀一次）。
# - MiniMax H3 影片 VAE 解碼的影格非同步搬回主記憶體（frankenstein_comfy/vae_out.py，2026-12-14）：每個時間區段解完的
#   影格原本同步複製進主記憶體的輸出 buffer（GPU 等著）；改成先非同步複製到 pinned 的暫存、GPU 算下一段時在 CPU 上搬，
#   結果逐位元相同，所以預設開。ComfyUI 的 decode_temporal 原始碼和寫的時候不同就不裝。
#   環境變數 FRANKEN_VAE_ASYNC_OUT=0 不裝（載入時讀一次）。
# 節點：
# - 「Frankenstein: VACE always computed (A/B)」：量測用，接了它的模型在取樣時照算 VACE 區塊（ComfyUI 原本的路徑）。
# - 「Frankenstein: attention kernel」：接了它的模型照節點的設定（kernel＝off：強制用 PyTorch；amd_ck_int8：AMD 的 INT8
#   注意力；範圍的選項）；沒接的照預設。
import logging
import os

from .frankenstein_comfy import adaln
from .frankenstein_comfy import attn_kernel
from .frankenstein_comfy import model_move
from .frankenstein_comfy import sigma_cpu
from .frankenstein_comfy import sparse_reuse
from .frankenstein_comfy import swiglu
from .frankenstein_comfy import te_stream
from .frankenstein_comfy import vace_skip
from .frankenstein_comfy import vae_out
from .frankenstein_comfy import vram_budget

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

VACE_SKIP = os.environ.get("FRANKEN_VACE_SKIP", "1") != "0"
ATTN = os.environ.get("FRANKEN_ATTN", "1") != "0"
ATTN_OFFSET = os.environ.get("FRANKEN_ATTN_OFFSET", "1") != "0"   # 預設開（2026-12-08 起，改數值）
if not ATTN_OFFSET:
    attn_kernel.set_default_p("f16")
VRAM_BUDGET = os.environ.get("FRANKEN_VRAM_BUDGET", "1") != "0"
MODEL_MOVE = os.environ.get("FRANKEN_MODEL_MOVE", "1") != "0"
MODEL_PIN = os.environ.get("FRANKEN_MODEL_PIN", "1") != "0"
TE_ESTIMATE = os.environ.get("FRANKEN_TE_ESTIMATE", "1") != "0"   # 預設開（2026-12-05 起）
TE_STREAM = os.environ.get("FRANKEN_TE_STREAM", "0") == "1"        # 預設關
SIGMA_CPU = os.environ.get("FRANKEN_SIGMA_CPU", "1") != "0"        # 預設開（2026-12-09；改第二次起的數值）
SWIGLU = os.environ.get("FRANKEN_SWIGLU", "1") != "0"              # 預設開（逐位元相同）
ADALN = os.environ.get("FRANKEN_ADALN", "1") != "0"                # 預設開（逐位元相同）
SPARSE_REUSE = os.environ.get("FRANKEN_SPARSE_REUSE", "1") != "0"  # 預設開（逐位元相同）
VAE_ASYNC_OUT = os.environ.get("FRANKEN_VAE_ASYNC_OUT", "1") != "0"  # 預設開（逐位元相同）


class FrankenVaceCompute:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "Frankenstein"
    DESCRIPTION = "A/B 量測用：這個模型在取樣時照算 Wan 的 VACE 區塊（strength 為 0 也照算，ComfyUI 原本的路徑）。"

    def patch(self, model):
        import comfy.patcher_extension as pe
        m = model.clone()
        m.add_wrapper_with_key(pe.WrappersMP.APPLY_MODEL, "franken_vace_compute", vace_skip.force_compute_wrapper)
        return (m,)


NODE_CLASS_MAPPINGS["FrankenVaceCompute"] = FrankenVaceCompute
NODE_DISPLAY_NAME_MAPPINGS["FrankenVaceCompute"] = "Frankenstein: VACE always computed (A/B)"


class FrankenAttention:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "kernel": (list(attn_kernel.NODE_KERNEL_CHOICES), {"default": "on"})},
                "optional": {"head_dim_64": (list(attn_kernel.SCOPE_CHOICES), {"default": "off"}),
                             "cross_attention": (list(attn_kernel.SCOPE_CHOICES), {"default": "off"}),
                             "p_precision": (list(attn_kernel.P_CHOICES), {"default": attn_kernel.DEFAULT_P})}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "Frankenstein"
    DESCRIPTION = ("取樣時，長的自注意力（q、kv 都至少 1024 個 token、head dim 128、f16／bf16、不帶 mask）改走自寫的注意力 "
                   "kernel（gfx1201）；其他照 PyTorch。沒接這個節點時預設也是這樣（kernel＝on、範圍的選項 off）。"
                   "和 PyTorch 不逐位元相同（f16 誤差相當、bf16 較小）。"
                   "kernel＝off：強制用 PyTorch（工作流裡接了這個節點，全域設定（/frankenstein/）就不作用）。"
                   "head_dim_64＝on：head dim 64 也走 kernel（sdxl）；cross_attention＝on：kv 短的交叉注意力"
                   "（q 仍至少 1024 個 token）也走 kernel。"
                   "p_precision：PV 之前 softmax 的權重 P 的精度。f16_offset（預設；環境變數 FRANKEN_ATTN_OFFSET=0 時預設是 f16）先乘 2^15 再轉 f16，很尖的列裡很小的權重"
                   "不落在 f16 的次正規數、不變成 0；f16 直接就近取偶（之前的預設，輸出只在那些列和 f16_offset 不同）；"
                   "bf16_trunc 只供 A/B 測試"
                   "（bf16 輸入、head dim 128：P 用 bf16、朝零捨入，同 PyTorch 的 SDPA 在 ROCm 上的做法，權重整體偏小約 0.26%）。"
                   "kernel＝amd_ck_int8：不用本插件的 kernel，改用 AMD 自己的 INT8 注意力（comfy-kitchen 的 "
                   "comfy_kitchen.int8_attention，ComfyUI 的 --use-ck-attention 用的同一個函式；Q、K、V 量化成 int8、"
                   "P 量化成 uint8，有損，長序列較快）。範圍同上（範圍的選項照用，p_precision 不用）；只有選了才用。")

    def patch(self, model, kernel, head_dim_64="off", cross_attention="off", p_precision=None):
        import comfy.patcher_extension as pe
        if kernel not in attn_kernel.KERNEL_CHOICES:
            raise ValueError("kernel must be one of %s, not %r" % (attn_kernel.KERNEL_CHOICES, kernel))
        amd = kernel == attn_kernel.AMD
        if not attn_kernel.installed():
            if kernel != "off":
                logging.warning("[Frankenstein] attention kernel node: the hook is not installed (FRANKEN_ATTN=0?); "
                                "PyTorch's attention is used")
            return (model,)
        if kernel == "on":
            attn_kernel.ensure_loaded()                 # 在節點執行時就載入 kernel，錯誤早點出現
        elif amd:
            attn_kernel.ensure_amd()                    # AMD 的 INT8 注意力：沒有時在這裡就出錯
        m = model.clone()
        m.add_wrapper_with_key(pe.WrappersMP.APPLY_MODEL, attn_kernel.WRAPPER_KEY,
                               attn_kernel.wrapper(kernel != "off", head_dim_64 == "on", cross_attention == "on",
                                                   p_precision, amd=amd))
        return (m,)


NODE_CLASS_MAPPINGS["FrankenAttention"] = FrankenAttention
NODE_DISPLAY_NAME_MAPPINGS["FrankenAttention"] = "Frankenstein: attention kernel"

if VACE_SKIP:
    try:
        if not vace_skip.install():
            logging.warning("[Frankenstein] comfy.ldm.wan.model.VaceWanModel not found; Wan VACE skip not installed")
    except Exception:
        logging.exception("[Frankenstein] Wan VACE skip install failed")
else:
    logging.info("[Frankenstein] Wan VACE skip disabled (FRANKEN_VACE_SKIP=0)")
if ATTN:
    try:
        if not attn_kernel.install():
            logging.warning("[Frankenstein] comfy.ops.scaled_dot_product_attention not found; attention kernel not installed")
    except Exception:
        logging.exception("[Frankenstein] attention kernel install failed")
else:
    logging.info("[Frankenstein] attention kernel disabled (FRANKEN_ATTN=0)")
if VRAM_BUDGET:
    try:
        if not vram_budget.install():
            logging.info("[Frankenstein] VRAM budget not installed: %s", vram_budget._STATE["reason"])
    except Exception:
        logging.exception("[Frankenstein] VRAM budget install failed")
else:
    logging.info("[Frankenstein] VRAM budget disabled (FRANKEN_VRAM_BUDGET=0)")
if MODEL_MOVE:
    try:
        if not model_move.install(pin=MODEL_PIN):
            logging.info("[Frankenstein] model unloading patch not installed: %s", model_move._STATE["reason"])
    except Exception:
        logging.exception("[Frankenstein] model unloading patch install failed")
else:
    logging.info("[Frankenstein] model unloading patch disabled (FRANKEN_MODEL_MOVE=0)")
if TE_ESTIMATE or TE_STREAM:
    try:
        te_stream.install(estimate=TE_ESTIMATE, stream=TE_STREAM)
    except Exception:
        logging.exception("[Frankenstein] text encoder memory patch install failed")
else:
    te_stream.install(estimate=False, stream=False)   # 只記下關閉的原因（控制面顯示）
if SIGMA_CPU:
    try:
        if not sigma_cpu.install():
            logging.info("[Frankenstein] sigma on CPU not installed: %s", sigma_cpu._STATE["reason"])
    except Exception:
        logging.exception("[Frankenstein] sigma on CPU install failed")
if SWIGLU:
    try:
        if not swiglu.install():
            logging.info("[Frankenstein] SwiGLU kernel not installed: %s", swiglu._STATE["reason"])
    except Exception:
        logging.exception("[Frankenstein] SwiGLU kernel install failed")
if ADALN:
    try:
        if not adaln.install():
            logging.info("[Frankenstein] adaLN kernels not installed: %s", adaln._STATE["reason"])
    except Exception:
        logging.exception("[Frankenstein] adaLN kernels install failed")
if SPARSE_REUSE:
    try:
        if not sparse_reuse.install():
            logging.info("[Frankenstein] sparse attention weight reuse not installed: %s", sparse_reuse._STATE["reason"])
    except Exception:
        logging.exception("[Frankenstein] sparse attention weight reuse install failed")
if VAE_ASYNC_OUT:
    try:
        if not vae_out.install():
            logging.info("[Frankenstein] H3 video VAE async output not installed: %s", vae_out._STATE["reason"])
    except Exception:
        logging.exception("[Frankenstein] H3 video VAE async output install failed")
try:
    swiglu.register(SWIGLU)            # 控制面的區段（只有狀態）
except Exception:
    logging.exception("[Frankenstein] cannot register the SwiGLU section")
try:
    adaln.register(ADALN)              # 控制面的區段（只有狀態）
except Exception:
    logging.exception("[Frankenstein] cannot register the adaLN section")
try:
    sparse_reuse.register(SPARSE_REUSE)   # 控制面的區段（只有狀態）
except Exception:
    logging.exception("[Frankenstein] cannot register the sparse attention weight reuse section")
try:
    vae_out.register(VAE_ASYNC_OUT)    # 控制面的區段（只有狀態）
except Exception:
    logging.exception("[Frankenstein] cannot register the H3 video VAE async output section")
try:
    sigma_cpu.register(SIGMA_CPU)      # 控制面的區段（只有狀態）
except Exception:
    logging.exception("[Frankenstein] cannot register the sigma on CPU section")
try:
    te_stream.register()               # 控制面的區段（只有狀態）
except Exception:
    logging.exception("[Frankenstein] cannot register the text encoder memory section")
try:
    model_move.register(MODEL_MOVE)    # 控制面的區段（只有狀態）
except Exception:
    logging.exception("[Frankenstein] cannot register the model unloading section")
try:
    vram_budget.register(VRAM_BUDGET)  # 控制面的區段（只有狀態）
except Exception:
    logging.exception("[Frankenstein] cannot register the VRAM budget section")
try:
    attn_kernel.register(ATTN)         # 控制面的區段（全域設定，預設 kernel＝on）
except Exception:
    logging.exception("[Frankenstein] cannot register the attention section")
try:
    vace_skip.register(VACE_SKIP)      # 控制面的區段（只有狀態）
except Exception:
    logging.exception("[Frankenstein] cannot register the Wan VACE section")
