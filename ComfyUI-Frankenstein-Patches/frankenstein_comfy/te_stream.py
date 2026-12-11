# SPDX-License-Identifier: GPL-3.0-only
# （2026-12-07 從 ComfyUI-Frankenstein 搬來：本檔 patch ComfyUI 的程式，和 ComfyUI 用同一個授權；LICENSE）
#
# te_stream.py - 文字編碼器的顯存：E（H3 文字編碼器的記憶體估計）＋ S（載入文字編碼器時保住常駐的擴散模型，
# 放不下的部分照 ComfyUI 原本的部分載入，每次前向從主記憶體搬）
# 本檔由 Claude（AI）撰寫，2026-12-05。
#
# 起因：H3 ref2va（兩張參考圖、長提示詞）載入文字編碼器（15 GB）時，ComfyUI 只為編碼留了最低推論量（約 1.5 GB），
#   卸的是常駐的 H3 而不是閒著的 VAE；編碼時超出顯存、被 WDDM 換頁，5.6 分（平常約 35 s）。
#
# E：comfy.sd.CLIP.load_model 只有模型自帶 memory_estimation_function 時才為編碼預留顯存；MiniMax H3 的文字編碼器
#    （Qwen3-VL-32B 截到 50 層，NVFP4）沒有。這裡在 load_model 時補上估計：
#      估計 ＝ E_FACTOR ×（E_CONST ＋ E_PER_TOKEN × L ＋ E_PER_PATCH × P）
#    L＝編碼的 token 數（文字＋視覺），P＝視覺塔的 patch 數（每個視覺 token 4 個）。係數是 2026-12-05 量的：
#    9 組輸入（L 214～6518、P 0～16128），torch allocated 峰值的最小平方擬合（誤差 ≤ 0.03 GB）；reserved 峰值最多是
#    擬合值的 1.71 倍，所以乘 1.8。注意力走 SDPA 的 EFFICIENT（不展開 L² 的分數矩陣），沒有二次項。
#    只對 MiniMaxH3TEModel（tokens 的鍵 qwen3vl_32b）作用；自帶估計的模型照舊用它自己的。
# S：同一次 load_models_gpu 期間，
#    1. 卸載時保住目前常駐的擴散模型（comfy.model_base.BaseModel）與這個文字編碼器已經在卡上的部分，先卸其他的
#       （閒著的 VAE、別的文字編碼器）；
#    2. 決定能放多少在卡上時，空閒量也用 DXGI 的預算（vram_budget 的 scope；沒裝就照 HIP 的數字），
#       而且不套 ComfyUI 在 AMD 上的 MIN_WEIGHT_MEMORY_RATIO（0.4：空閒不夠時仍至少載入空閒的 40%，會吃掉為編碼
#       預留的量；NVIDIA 上本來就是 0）；
#    放不下的部分由 ComfyUI 原本的部分載入（lowvram）處理。
#    3. 為編碼預留的量多加 STREAM_MARGIN（1 GB）：12-05 實機（ref2va，文字編碼器常駐 13.5 GB）只用估計時，
#       編碼結束時超出預算 0.01 GB、被換頁（編碼 8.6 → 65 s）。沒算到的：載入後 DXGI 的預算本身少了 0.40 GB
#       （30.96 → 30.56，兩個 session 相同）、部分載入另外保留的暫存（0.27 GB），ComfyUI 的保留 0.7 GB 被吃光。
#    退路：保住擴散模型後，文字編碼器能常駐的量不到 FLOOR（1 GB），就照 ComfyUI 原本的做法（E 仍在）。
#    擴散模型沒有常駐、或文字編碼器已經全在卡上時，照原本的做法。
# 數值不變：只改為編碼預留多少、卸哪些模型、哪些權重放在卡上；全載與部分載入的文字編碼輸出逐位元相同
# （2026-12-05 量）。
# 開關（載入時讀一次）：FRANKEN_TE_ESTIMATE、FRANKEN_TE_STREAM，=1 開、=0 關；E 預設開、S 預設關
# （見 __init__.py）。
import contextlib
import logging

GB = 1 << 30
KB = 1 << 10
E_CONST = int(0.542 * GB)
E_PER_TOKEN = int(302.8 * KB)
E_PER_PATCH = int(32.3 * KB)
E_FACTOR = 1.8
FLOOR = 1 * GB
STREAM_MARGIN = 1 * GB
_QWEN_FACTOR = 32                      # patch 16 × 合併 2（H3 的 Qwen3-VL）
_QWEN_MIN_PIXELS, _QWEN_MAX_PIXELS = 3136, 12845056

_CFG = {"estimate": False, "stream": False}
_STATE = {"installed": False, "reason": "not installed", "loads": 0, "estimated": 0, "kept": 0, "fallback": 0,
          "last": None, "errors": 0}


def _vision_tokens(data):
    """一個視覺項目（影像 [1,H,W,C] 或兩格的影片塊 [2,H,W,C]）在語言模型裡佔的 token 數。"""
    from comfy.text_encoders.qwen_vl import smart_resize
    h, w = int(data.shape[-3]), int(data.shape[-2])
    hb, wb = smart_resize(h, w, _QWEN_FACTOR, _QWEN_MIN_PIXELS, _QWEN_MAX_PIXELS)
    return (hb // _QWEN_FACTOR) * (wb // _QWEN_FACTOR)


def count_tokens(tokens, vision_tokens=_vision_tokens):
    """tokenize 的結果 → (L, P)：各批次裡最長的那一批（H3 只有一批）。"""
    best = (0, 0)
    for batches in (tokens or {}).values():
        for batch in batches:
            n = p = 0
            for t in batch:
                tok = t[0] if isinstance(t, (tuple, list)) else t
                data = tok.get("data") if isinstance(tok, dict) else None
                if data is not None and hasattr(data, "shape") and len(data.shape) >= 3:
                    v = vision_tokens(data)
                    n += v
                    p += 4 * v
                else:
                    n += 1
            if n > best[0]:
                best = (n, p)
    return best


def estimate_bytes(n_tokens, n_patches):
    return int(E_FACTOR * (E_CONST + E_PER_TOKEN * n_tokens + E_PER_PATCH * n_patches))


def is_h3_te(cond_stage_model, tokens):
    try:
        from comfy.text_encoders import minimax
    except Exception:
        return False
    return isinstance(cond_stage_model, minimax.MiniMaxH3TEModel) and "qwen3vl_32b" in (tokens or {})


def plan(mm, base_model_cls, patcher, memory_required, free_fn):
    """S 的決定：要保住的 LoadedModel 清單與預計常駐的量；不做時回傳 (None, 原因)。
    free_fn(device)：這個裝置現在的空閒量（DXGI 修正過的 get_free_memory）。"""
    device = patcher.load_device
    if getattr(device, "type", None) != "cuda":
        return None, "not a GPU load"
    loaded = [lm for lm in mm.current_loaded_models if lm.device == device and not lm.is_dead()]
    te = [lm for lm in loaded if lm.model is patcher]
    te_loaded = te[0].model_loaded_memory() if te else 0
    if te and te_loaded >= patcher.model_size():
        return None, "text encoder already fully on the GPU"
    dits = [lm for lm in loaded if lm.model is not patcher
            and isinstance(getattr(lm.model, "model", None), base_model_cls) and lm.model_loaded_memory() > 0]
    if not dits:
        return None, "no resident diffusion model"
    others = sum(lm.model_loaded_memory() for lm in loaded if lm.model is not patcher and lm not in dits)
    extra_mem = max(mm.minimum_inference_memory(), memory_required + mm.extra_reserved_memory())
    resident = free_fn(device) + others + te_loaded - extra_mem
    if resident < FLOOR:
        return None, "only %.2f GB would stay on the GPU with the diffusion model kept" % (resident / GB)
    return {"keep": dits + te, "dits": dits, "resident": resident, "extra_mem": extra_mem, "others": others}, ""


@contextlib.contextmanager
def keeping(mm, keep):
    """這段期間 mm.free_memory 一律保住 keep 裡的模型；MIN_WEIGHT_MEMORY_RATIO 設成 0。"""
    orig_free = mm.free_memory
    orig_ratio = getattr(mm, "MIN_WEIGHT_MEMORY_RATIO", None)

    def free_memory(memory_required, device, keep_loaded=[], *args, **kwargs):
        return orig_free(memory_required, device, list(keep_loaded) + [k for k in keep if k not in keep_loaded],
                         *args, **kwargs)

    mm.free_memory = free_memory
    if orig_ratio is not None:
        mm.MIN_WEIGHT_MEMORY_RATIO = 0.0
    try:
        yield
    finally:
        mm.free_memory = orig_free
        if orig_ratio is not None:
            mm.MIN_WEIGHT_MEMORY_RATIO = orig_ratio


def _name(lm):
    m = getattr(lm.model, "model", None)
    return type(m).__name__ if m is not None else type(lm.model).__name__


def make_load_model(mm, base_model_cls, budget_scope, free_fn):
    """取代 comfy.sd.CLIP.load_model 的函式（測試可以注入假的 mm）。"""

    def load_model(self, tokens={}):
        _STATE["loads"] += 1
        rec = {}
        memory_used = 0
        m = self.cond_stage_model
        if hasattr(m, "memory_estimation_function"):
            memory_used = m.memory_estimation_function(tokens, device=self.patcher.load_device)
        elif _CFG["estimate"] and is_h3_te(m, tokens):
            try:
                n, p = count_tokens(tokens)
                memory_used = estimate_bytes(n, p)
                _STATE["estimated"] += 1
                rec.update(tokens=n, patches=p, estimate_gb=round(memory_used / GB, 2))
            except Exception as ex:
                _STATE["errors"] += 1
                logging.warning("[Frankenstein] text encoder memory estimate failed: %r", ex)
                memory_used = 0
        p_ = None
        if _CFG["stream"]:
            try:
                with budget_scope():
                    p_, why = plan(mm, base_model_cls, self.patcher, memory_used + STREAM_MARGIN, free_fn)
            except Exception as ex:
                _STATE["errors"] += 1
                logging.warning("[Frankenstein] text encoder streaming plan failed: %r", ex)
                p_, why = None, "plan failed (%r)" % ex
            if p_ is None:
                rec["stream"] = why
                if why.startswith("only"):
                    _STATE["fallback"] += 1
        if p_ is None:
            mm.load_models_gpu([self.patcher], memory_required=memory_used)
        else:
            with keeping(mm, p_["keep"]), budget_scope():
                mm.load_models_gpu([self.patcher], memory_required=memory_used + STREAM_MARGIN)
            _STATE["kept"] += 1
            rec.update(stream="kept " + ", ".join(_name(lm) for lm in p_["dits"]),
                       reserved_for_encode_gb=round((memory_used + STREAM_MARGIN) / GB, 2),
                       planned_resident_gb=round(p_["resident"] / GB, 2))
        try:
            rec["te_on_gpu_gb"] = round(self.patcher.loaded_size() / GB, 2)
            rec["te_size_gb"] = round(self.patcher.model_size() / GB, 2)
        except Exception:
            pass
        if rec:
            _STATE["last"] = rec
            if p_ is not None or "estimate_gb" in rec:
                logging.info("[Frankenstein] text encoder load: %s", rec)
        return self.patcher

    return load_model


def install(estimate=True, stream=True):
    """裝上補丁；成功回傳 True。estimate／stream 都是 False 時不裝。"""
    _CFG.update(estimate=bool(estimate), stream=bool(stream))
    if not (estimate or stream):
        _STATE["reason"] = "off (FRANKEN_TE_ESTIMATE=0, FRANKEN_TE_STREAM=0)"
        return False
    import comfy.model_base as mb
    import comfy.model_management as mm
    import comfy.sd as sd
    from . import vram_budget

    def budget_scope():
        return vram_budget.scope() if vram_budget.installed() else contextlib.nullcontext()

    def free_fn(device):
        return mm.get_free_memory(device)

    sd.CLIP.load_model = make_load_model(mm, mb.BaseModel, budget_scope, free_fn)
    _STATE.update(installed=True, reason="")
    logging.info("[Frankenstein] text encoder memory: estimate %s, keep the diffusion model and stream the rest %s "
                 "(FRANKEN_TE_ESTIMATE / FRANKEN_TE_STREAM)", "on" if estimate else "off", "on" if stream else "off")
    return True


# ---------------------------------------------------------------- 控制面的區段（只有狀態）

def section_status():
    if _STATE["installed"]:
        text = "estimate %s, stream %s — loads %d, estimated %d, kept the diffusion model %d, fell back %d" % (
            "on" if _CFG["estimate"] else "off", "on" if _CFG["stream"] else "off", _STATE["loads"],
            _STATE["estimated"], _STATE["kept"], _STATE["fallback"])
    else:
        text = _STATE["reason"]
    rows = [["Text encoder memory", text]]
    if _STATE["last"]:
        rows.append(["Last text encoder load", ", ".join("%s %s" % kv for kv in _STATE["last"].items())])
    st = {k: _STATE[k] for k in ("installed", "loads", "estimated", "kept", "fallback", "errors", "last")}
    st.update(_CFG)
    return {"features": {"te_estimate": _STATE["installed"] and _CFG["estimate"],
                         "te_stream": _STATE["installed"] and _CFG["stream"]}, "te_stream": st, "rows": rows}


def register():
    from .control import registry
    registry().SECTIONS["te_stream"] = {
        "title": "Text encoder memory", "order": 42, "plugin": "ComfyUI-Frankenstein-Patches",
        "fields": [],
        "note": ("When a text encoder is loaded: reserve VRAM for encoding the MiniMax H3 text encoder (estimate from "
                 "the token and image count), and keep a resident diffusion model on the GPU, unloading idle models "
                 "first and streaming the text encoder weights that do not fit. Computation is unchanged. Environment "
                 "variables FRANKEN_TE_ESTIMATE (default on) and FRANKEN_TE_STREAM (default off); 1 on, 0 off, read "
                 "at startup."),
        "status": section_status,
    }
    return True
