# ComfyUI-Frankenstein-GGUF - ComfyUI-GGUF 的 fork（相容替代品），加上 gfx1201（RDNA4）／ROCm 上的 GPU kernel 與補丁
# 本檔由 Claude（AI）撰寫，2026-12-02（同日從 ComfyUI-Frankenstein 拆出 GGUF 的部分；kernel 是 frankenstein-kernels 的
# 複本 frankenstein_core\）。
# 12-06 fork ComfyUI-GGUF：city96/ComfyUI-GGUF（Apache-2.0）main 6ea2651e 併進本 repo，
# dequant.py、loader.py、nodes.py、ops.py、tools\ 照原樣；本檔合併了它的 __init__.py（註冊節點，見下面「ComfyUI-GGUF 的節點」）。
# 節點的類別名稱（UnetLoaderGGUF、CLIPLoaderGGUF…）、模組裡的名稱（IMG_ARCH_LIST、gguf_sd_loader、GGMLOps、
# GGUFModelPatcher…）都和 ComfyUI-GGUF 相同：工作流照用，其他插件照原本的方式找得到它。
# 不要和原版 ComfyUI-GGUF 一起裝：兩邊註冊同名的節點，後載入的（通常是原版）蓋掉先載入的；第一次送出工作流時查到就警告。
#
# 載入時（ComfyUI 匯入這個自訂節點套件時）在本 repo 的 ComfyUI-GGUF 上裝勾子：
# - GGUF 原生反量化：ComfyUI-GGUF 的 dequantize_tensor 改走 GPU kernel（和原本逐位元相同，所以預設開）。
#   環境變數 FRANKEN_GGUF_NATIVE=0 可以關掉（載入時讀一次）。
# - 量化 Linear 的勾子：ComfyUI-GGUF 的 Linear 掛上勾子，只有接了節點（或全域設定插入的節點）的模型在取樣時作用。
#   量化時權重準備合成一趟（GGUF →（LoRA）→ fp8／int8 片段一個 kernel，逐位元相同）；FRANKEN_QUANT_PREP=0 關（載入時讀一次）。
# - GGUF 權重上的 LoRA 合成一個 kernel（12-03，逐位元相同，所以預設開）：ComfyUI-GGUF 每次 forward 在 get_weight 裡
#   反量化再套 LoRA，改成「反量化＋乘強度、轉型、加回」一個 kernel。環境變數 FRANKEN_GGUF_LORA=0 可以關掉（載入時讀一次）。
# - 權重只準備一次的範圍（2026-12-11，frankenstein_comfy/weight_reuse.py，逐位元相同）：把一次呼叫拆成幾段的程式
#   （例如 MiniMax H3 的 MLP 分兩半）可以開一個範圍，範圍內同一層的反量化（＋LoRA）與量化 Linear 的權重準備只做一次。
#   呼叫端用 GGMLOps.Linear.franken_weight_reuse（沒裝時沒有這個屬性）。環境變數 FRANKEN_GGUF_REUSE=0 不裝（載入時讀一次）。
# 節點：
# - 「Frankenstein: quantized Linear (fp8 / int8, lossy)」：接了它的 GGUF 模型在取樣時，Linear 改走 fp8 或 int8
#   （frankenstein-wmma）。有損，所以要接了節點才作用；旁路就是原本的路徑。12-07 起節點的預設是 int8＋區塊 Hadamard 旋轉 128
#   ＋keep o（選項 rotation＝off／128／256）。
# - 「Frankenstein: GGUF dequant via torch (A/B)」：量測用，接了它的模型在取樣時改回 ComfyUI-GGUF 原本的 torch 反量化。
# - 「Frankenstein: weight prep unfused (A/B)」：量測用，接了它的模型在取樣時，權重準備照原本分開的步驟
#   （LoRA 照 ComfyUI 原本的函式；量化 Linear 的權重先反量化成 bf16／f16 再量化）。
# - 「Frankenstein: quantize unfused (A/B)」：量測用，接了它的模型在取樣時，量化 Linear 的量化照原本分開的兩個 kernel
#   （frankenstein-kernels 12-03 起預設用合成的一個 kernel，x 只讀一次，逐位元相同）。
# - 「Frankenstein: LoRA on activations (lossy)」：GGUF 模型的 LoRA 不加進權重，改成每層 y＋＝s·(x·downᵀ)·upᵀ
#   （有損，接了節點、或在控制面打開全域設定（lora_act）才作用）。
# - 「Frankenstein: LoRA up@down in bf16 (lossy)」（12-04）：GGUF 模型的 LoRA，up、down 同為 bf16／f16 時 up@down 直接用
#   這個型別相乘、f32 累加與輸出（有損，預設開；FRANKEN_LORA_BF16=0 把預設改回 f32；
#   節點或控制面的全域設定（lora_bf16）可以改，f32＝原本的做法）。
# - 「Frankenstein: int8 Hadamard rotation (lossy)」（12-06）：和「quantized Linear」的 int8 一起用，int8 的層在量化前
#   activation 與權重都沿 K 做區塊 Hadamard 旋轉（量化與權重準備的 kernel 裡做；frankenstein_comfy/rotation.py）。
#   12-07 起「quantized Linear」本身有 rotation 選項（全域設定也有）；這個節點留給之前的工作流，接了時它的寬度優先。
# 全域設定：裝了 ComfyUI-Frankenstein（控制面）時，本插件向它註冊「quant_linear」「lora_act」「lora_bf16」「gguf_dequant」四個區段
# （frankenstein_comfy/control.py）：/frankenstein/ 的網頁、HTTP API、側邊欄都看得到；工作流裡的節點優先。
# 沒裝控制面時，節點與環境變數照常可用。
# 可獨立的模式（12-07，frankenstein_comfy/hw.py）：kernel 只能在 gfx1201（ROCm 版的 torch）
# 上用。其他情況（NVIDIA、CPU、其他 AMD 架構、FRANKEN_GGUF=0）不裝任何勾子、本插件的節點原樣傳回模型，
# 整個插件和 ComfyUI-GGUF 原版相同；不需要控制面。
import logging
import os

from .frankenstein_comfy import hw
from .frankenstein_comfy import gguf_patch
from .frankenstein_comfy import control
from .frankenstein_comfy import lora_patch
from .frankenstein_comfy import quant_linear
from .frankenstein_comfy import rotation
from .frankenstein_comfy import weight_reuse

# ComfyUI-GGUF 的節點（原本的 __init__.py：不在 ComfyUI 裡時不匯入節點）
try:
    import comfy.utils  # noqa: F401
except ImportError:
    _GGUF_NODES = {}
else:
    from .nodes import NODE_CLASS_MAPPINGS as _GGUF_NODES
NODE_CLASS_MAPPINGS = dict(_GGUF_NODES)
NODE_DISPLAY_NAME_MAPPINGS = {k: v.TITLE for k, v in _GGUF_NODES.items()}

GGUF_NATIVE = os.environ.get("FRANKEN_GGUF_NATIVE", "1") != "0"
GGUF_LORA = os.environ.get("FRANKEN_GGUF_LORA", "1") != "0"
GGUF_REUSE = os.environ.get("FRANKEN_GGUF_REUSE", "1") != "0"


class FrankenGGUFTorchDequant:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "Frankenstein"
    DESCRIPTION = "A/B 量測用：這個模型在取樣時改回 ComfyUI-GGUF 原本的 torch 反量化。"

    def patch(self, model):
        if hw.pass_through("GGUF dequant via torch (A/B)"):
            return (model,)
        import comfy.patcher_extension as pe
        m = model.clone()
        m.add_wrapper_with_key(pe.WrappersMP.APPLY_MODEL, "franken_gguf_torch", gguf_patch.force_torch_wrapper)
        return (m,)


NODE_CLASS_MAPPINGS["FrankenGGUFTorchDequant"] = FrankenGGUFTorchDequant
NODE_DISPLAY_NAME_MAPPINGS["FrankenGGUFTorchDequant"] = "Frankenstein: GGUF dequant via torch (A/B)"


class FrankenLoraComfy:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "Frankenstein"
    DESCRIPTION = ("A/B 量測用：這個模型在取樣時，權重準備照原本分開的步驟：GGUF 權重上的 LoRA 照 ComfyUI 原本的函式套用；"
                   "量化 Linear 的權重先反量化、再量化（不用合成的 kernel）。")

    def patch(self, model):
        if hw.pass_through("weight prep unfused (A/B)"):
            return (model,)
        import comfy.patcher_extension as pe
        m = model.clone()
        m.add_wrapper_with_key(pe.WrappersMP.APPLY_MODEL, "franken_lora_comfy", lora_patch.force_orig_wrapper)
        return (m,)


NODE_CLASS_MAPPINGS["FrankenLoraComfy"] = FrankenLoraComfy
NODE_DISPLAY_NAME_MAPPINGS["FrankenLoraComfy"] = "Frankenstein: weight prep unfused (A/B)"


class FrankenQuantActUnfused:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "Frankenstein"
    DESCRIPTION = ("A/B 量測用：這個模型在取樣時，量化 Linear 的量化（每列縮放＋量化＋片段排列）照原本分開的兩個 kernel"
                   "（x 讀兩次），不用合成的 kernel。數值相同。")

    def patch(self, model):
        if hw.pass_through("quantize unfused (A/B)"):
            return (model,)
        import comfy.patcher_extension as pe
        m = model.clone()
        m.add_wrapper_with_key(pe.WrappersMP.APPLY_MODEL, "franken_lq_unfused", quant_linear.act_unfused_wrapper)
        return (m,)


NODE_CLASS_MAPPINGS["FrankenQuantActUnfused"] = FrankenQuantActUnfused
NODE_DISPLAY_NAME_MAPPINGS["FrankenQuantActUnfused"] = "Frankenstein: quantize unfused (A/B)"


class FrankenLoraAct:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",),
                             "lora": (list(lora_patch.ACT_MODES), {"default": "on activations"})}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "Frankenstein"
    DESCRIPTION = ("GGUF 模型的 LoRA 不加進權重，改成每層 y += s·(x·downᵀ)·upᵀ（有損：LoRA 不再和權重一起捨入；"
                   "省掉每層權重大小的 up@down 與加回）。只處理標準 LoRA（沒有 DoRA／LoCon 等）；其他照原本的路徑。"
                   "可以和「quantized Linear」一起用（fp8／int8 的權重不含 LoRA）。merged into weights＝原本的做法"
                   "（工作流裡接了這個節點，全域設定（/frankenstein/ 的 lora_act）就不作用，可以用它強制原本的做法）。")

    def patch(self, model, lora):
        if lora != "on activations" or hw.pass_through("LoRA on activations"):
            return (model,)
        if not quant_linear.install():
            raise RuntimeError("LoRA on activations: ComfyUI-GGUF is not loaded (only GGUF models are supported)")
        import comfy.patcher_extension as pe
        m = model.clone()
        m.add_wrapper_with_key(pe.WrappersMP.APPLY_MODEL, "franken_lora_act", lora_patch.act_wrapper)
        return (m,)


NODE_CLASS_MAPPINGS["FrankenLoraAct"] = FrankenLoraAct
NODE_DISPLAY_NAME_MAPPINGS["FrankenLoraAct"] = "Frankenstein: LoRA on activations (lossy)"


class FrankenLoraLowp:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",),
                             "up_down": (list(lora_patch.LOWP_MODES), {"default": "bf16/f16 inputs"})}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "Frankenstein"
    DESCRIPTION = ("GGUF 模型的標準 LoRA，up 與 down 同為 bf16（或同為 f16）時，每層的 up@down 直接用這個型別相乘、"
                   "f32 累加與輸出（不先轉 f32；快 2～4 倍）。有損：和 ComfyUI 不逐位元相同（誤差和 f32 同級）。"
                   "其他型別的 LoRA 照原本的 f32。沒接這個節點時照預設（bf16/f16 inputs；FRANKEN_LORA_BF16=0 改成 f32）"
                   "與全域設定（/frankenstein/ 的 lora_bf16）。f32＝原本的做法（和 ComfyUI 逐位元相同），用來關掉。")

    def patch(self, model, up_down):
        if hw.pass_through("LoRA up@down in bf16"):                 # 沒有合成的 LoRA 時 LoRA 本來就照 ComfyUI 的 f32
            return (model,)
        on = up_down == "bf16/f16 inputs"
        if on and not lora_patch.installed():
            logging.warning("[Frankenstein] LoRA up@down in bf16: the fused LoRA path is not installed "
                            "(FRANKEN_GGUF_LORA=0 or ComfyUI-GGUF missing); only quantized Linear layers use it")
        import comfy.patcher_extension as pe
        m = model.clone()
        m.add_wrapper_with_key(pe.WrappersMP.APPLY_MODEL, "franken_lora_lowp",
                               lora_patch.lowp_wrapper if on else lora_patch.lowp_off_wrapper)
        return (m,)


NODE_CLASS_MAPPINGS["FrankenLoraLowp"] = FrankenLoraLowp
NODE_DISPLAY_NAME_MAPPINGS["FrankenLoraLowp"] = "Frankenstein: LoRA up@down in bf16 (lossy)"


class FrankenQuantLinear:
    # 12-07 起的預設：int8＋寬 128 的區塊 Hadamard 旋轉＋keep o。rotation 是選填欄位：
    # 之前存的 API 格式工作流沒有這一欄，照預設（128）旋轉；要照 12-06 以前的一般 int8，設 rotation＝off。
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",),
                             "format": (list(quant_linear.FORMATS) + ["off"], {"default": "int8"}),
                             "attention": (list(quant_linear.ATTENTION), {"default": "keep o"})},
                "optional": {"rotation": (["off"] + [str(b) for b in rotation.BLOCKS], {"default": "128"})}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "Frankenstein"
    DESCRIPTION = ("GGUF 量化模型的 Linear 改用 frankenstein-wmma 的 fp8 或 int8 GEMM（gfx1201）。有損：權重逐通道、"
                   "activation 逐 token 量化（fp8：e4m3；int8：就近取偶到 ±127）。旁路就是原本的路徑。"
                   "attention：注意力的投影要不要量化（keep q,k：Q、K 投影維持原精度，合併的 qkv 整層保留；"
                   "keep q,k,v,o：注意力的投影全部維持原精度；keep o：只有注意力的輸出投影維持原精度）。模型的輸出層（final_layer、head、proj_out 等）"
                   "不論設定都維持原精度。rotation（只對 int8）：量化前 activation 與權重沿 K 做寬 128／256 的區塊 "
                   "Hadamard 旋轉，int8 的誤差變小；off＝一般的 int8。預設 int8＋rotation 128＋keep o。format＝off：不量化（工作流裡接了這個節點，"
                   "全域設定（/frankenstein/）就不作用，可以用 off 強制維持原精度）。")

    def patch(self, model, format, attention="keep o", rotation="128"):
        if format == "off" or hw.pass_through("quantized Linear"):
            return (model,)
        rot = 0 if rotation == "off" else int(rotation)
        if not quant_linear.install():
            raise RuntimeError("quantized Linear: ComfyUI-GGUF is not loaded (only GGUF models are supported)")
        quant_linear._engine()                                      # 在節點執行時就載入 kernel，錯誤早點出現
        import comfy.patcher_extension as pe
        dm = getattr(model.model, "diffusion_model", model.model)
        counts = quant_linear.tag_roles(dm)
        keep = quant_linear.ATTENTION[attention] | quant_linear.KEEP_ALWAYS
        kept = sum(n for r, n in counts.items() if r is not None and r in keep)
        wrap = quant_linear.wrapper(format, attention, rot)             # rotation 不合法時在這裡丟錯
        logging.info("[Frankenstein] quantized Linear: %s%s, attention=%s; GGUF Linear layers by role %s; %d kept at original "
                     "precision (output layer: %d)", format,
                     (" + Hadamard %d" % rot if rot else " (no rotation)") if format == "int8" else "", attention,
                     {r or "other": n for r, n in sorted(counts.items(), key=lambda x: x[0] or "~")}, kept,
                     counts.get("head", 0))
        m = model.clone()
        m.add_wrapper_with_key(pe.WrappersMP.APPLY_MODEL, "franken_quant_linear", wrap)
        return (m,)


NODE_CLASS_MAPPINGS["FrankenQuantLinear"] = FrankenQuantLinear
NODE_DISPLAY_NAME_MAPPINGS["FrankenQuantLinear"] = "Frankenstein: quantized Linear (fp8 / int8, lossy)"


class FrankenInt8Rotation:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",),
                             "block": ([str(b) for b in rotation.BLOCKS], {"default": "128"})}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "Frankenstein"
    DESCRIPTION = ("有損：和「quantized Linear」的 int8 一起用。int8 的層在量化前，activation 與權重都沿 K "
                   "做寬 block 的區塊 Hadamard 旋轉（y＝(x·H)·(W·H)ᵀ），離群的通道攤開後 int8 的誤差變小。"
                   "旋轉在量化與權重準備的 kernel 裡做，GEMM 不變；K 不是 block 的倍數的層照一般的 int8。"
                   "format 是 fp8 時不作用。12-07 起「quantized Linear」節點本身有 rotation 選項（預設 128）；"
                   "這個節點留給之前的工作流，接了時它的 block 優先。")

    def patch(self, model, block):
        if hw.pass_through("int8 Hadamard rotation"):
            return (model,)
        if not quant_linear.install():
            raise RuntimeError("int8 Hadamard rotation: ComfyUI-GGUF is not loaded (only GGUF models are supported)")
        import comfy.patcher_extension as pe
        m = model.clone()
        m.add_wrapper_with_key(pe.WrappersMP.APPLY_MODEL, "franken_int8_rot", rotation.wrapper(int(block)))
        logging.info("[Frankenstein] int8 Hadamard rotation: block %s", block)
        return (m,)


NODE_CLASS_MAPPINGS["FrankenInt8Rotation"] = FrankenInt8Rotation
NODE_DISPLAY_NAME_MAPPINGS["FrankenInt8Rotation"] = "Frankenstein: int8 Hadamard rotation (lossy)"

def _install_gguf_hooks():
    """在本 repo 的 ComfyUI-GGUF 上裝勾子（原生反量化、合成的 LoRA、量化 Linear）。"""
    if GGUF_NATIVE:
        try:
            if not gguf_patch.install():
                logging.warning("[Frankenstein] GGUF native dequant not installed (GGUF modules not loaded)")
        except Exception:
            logging.exception("[Frankenstein] GGUF native dequant install failed")
    if GGUF_LORA:
        try:
            if not lora_patch.install(native_dequant=GGUF_NATIVE):
                logging.warning("[Frankenstein] fused LoRA not installed (GGUF modules not loaded)")
        except Exception:
            logging.exception("[Frankenstein] fused LoRA install failed")
    try:
        quant_linear.install()     # 只掛勾子，沒接節點時不作用
    except Exception:
        logging.exception("[Frankenstein] quantized Linear hook install failed")
    if GGUF_REUSE:
        try:
            if not weight_reuse.install():   # 只在呼叫端開了範圍時作用
                logging.warning("[Frankenstein] GGUF weight reuse not installed (GGUF modules not loaded)")
        except Exception:
            logging.exception("[Frankenstein] GGUF weight reuse install failed")


_CHECKED = False


def _check_other_gguf(json_data):
    """第一次送出工作流時（所有自訂節點都已載入）查一次：另外裝的 ComfyUI-GGUF 是否蓋掉了本插件的載入節點。"""
    global _CHECKED
    if not _CHECKED:
        _CHECKED = True
        try:
            import nodes as core_nodes
            others = sorted({cls.__module__ for name, cls in core_nodes.NODE_CLASS_MAPPINGS.items()
                             if name in _GGUF_NODES and cls is not _GGUF_NODES[name]})
            if others:
                control.OTHER_GGUF[:] = others
                logging.warning("[Frankenstein] another ComfyUI-GGUF (%s) replaced this plugin's GGUF loaders: GGUF models "
                                "load through it and this plugin's GGUF kernels do not apply. This plugin is a fork of "
                                "ComfyUI-GGUF; remove or disable the other one.", ", ".join(others))
        except Exception:
            logging.exception("[Frankenstein] cannot check for another ComfyUI-GGUF")
    return json_data


if _GGUF_NODES:
    if hw.ok():
        if not GGUF_NATIVE:
            logging.info("[Frankenstein] GGUF native dequant disabled (FRANKEN_GGUF_NATIVE=0)")
        if not GGUF_LORA:
            logging.info("[Frankenstein] fused LoRA on GGUF weights disabled (FRANKEN_GGUF_LORA=0)")
        _install_gguf_hooks()
    else:
        logging.info("[Frankenstein] GPU kernels off (%s): no hooks installed, this plugin works exactly like ComfyUI-GGUF",
                     hw.reason())
    try:
        from server import PromptServer
        if getattr(PromptServer, "instance", None) is not None:      # 沒有伺服器（測試）時不查
            PromptServer.instance.add_on_prompt_handler(_check_other_gguf)
    except Exception:
        logging.exception("[Frankenstein] cannot add the check for another ComfyUI-GGUF")
try:
    control.register(gguf_native_enabled=GGUF_NATIVE)   # 控制面（ComfyUI-Frankenstein）的區段；沒裝控制面時不作用
except Exception:
    logging.exception("[Frankenstein] cannot register the control-plane sections")
