# SPDX-License-Identifier: GPL-3.0-only
# （2026-12-07 從 ComfyUI-Frankenstein 搬來：本檔 patch ComfyUI 的程式，和 ComfyUI 用同一個授權；LICENSE）
#
# attn_kernel.py - ComfyUI 的注意力改走 frankenstein-kernels 的注意力 kernel（gfx1201，一般精度）
# 本檔由 Claude（AI）撰寫，2026-12-03。
#
# 接入點：ComfyUI 的 attention_pytorch（AMD 上的預設）每次呼叫 comfy.ops.scaled_dot_product_attention（呼叫時才查模組
# 屬性），這裡把它換成一個轉接：
# - 只在「開」的取樣期間、而且 kernel 接得下時走 frankenstein_core.attention：q、kv 都至少 1024 個 token、head dim 128、
#   f16／bf16、頭數相同、不帶 mask／dropout／causal、排列合條件（影片模型的自注意力）。其他一律照原本的函式
#   （交叉注意力、文字編碼器、VAE、短序列…）。
# - 「開」：每次 apply_model 期間推一個旗標，轉接只讀這個旗標（熱路徑不讀環境變數）。
#   - 節點「Frankenstein: attention kernel」在模型上加 APPLY_MODEL 的 wrapper（key＝WRAPPER_KEY）：接了節點的模型照節點
#     （kernel＝off 強制用 PyTorch 的注意力）。
#   - 預設（12-06 起開）：沒接節點的模型，取樣時也照預設的範圍走 kernel。做法是換掉
#     comfy.model_base.BaseModel.apply_model：transformer_options 裡沒有這個節點的 wrapper、外層也沒有決定時推預設的旗標。
#     第一次用到時檢查 kernel 載得起來（gfx1201），載不起來就預設關（log 一次）。
#   - 全域設定（控制面的 attention 區段，預設 kernel＝on、範圍 off）：和預設相同時不插節點；不同時（kernel＝off，或打開
#     範圍的選項）在送出的工作流裡插入設成這個值的節點。工作流裡自己接了節點的模型以節點為準。comfy_bench 這類單次不套用
#     全域設定的請求照預設。
# - 數值和 PyTorch（AOTriton）不逐位元相同（累加順序不同）：36 筆真實 Q／K／V 上 f16 的誤差相當、bf16 較小。做的時候
#   預設關；12-06 起預設開（大形狀上每步快 15～17%，輸出對 AOTriton 約 22～23 dB）。
# - bf16 輸入用 f16 的 P（P、V 轉成 f16 做 PV；12-03 起）：h3 的真實資料上
#   誤差降到輸出捨成 bf16 的底、快約 1%；|V| 超過 65504 時飽和（h3 看到的最大值 1136）。
# - 不另外佔顯存：輸出和 PyTorch 一樣配一塊 (B, S, H, D)，沒有暫存。
# - 環境變數 FRANKEN_ATTN=0：完全不裝（載入時讀一次，__init__.py）。
# - 範圍的選項（12-03）：
#   head_dim_64＝on：head dim 64 也走 kernel（sdxl）；cross_attention＝on：kv 短的（交叉注意力，文字只有 77～512 個
#   token）也走 kernel。都預設 off（v1 的範圍：長的自注意力、head dim 128）。節點與全域設定都有這兩個欄位。
# - P 的精度（p_precision，12-08）：PV 之前，softmax 的權重 P 轉成 16 位元的方式。節點與全域設定都有這個欄位。
#   f16_offset（預設，12-08 起；環境變數 FRANKEN_ATTN_OFFSET=0 時預設改回 f16，載入時讀一次，__init__.py）：P 先乘 2^15 再轉 f16（2 的冪，精確；列總和也加乘過的值，最後相除就抵消）。沒有 P 落在
#     f16 次正規數的列，輸出和 f16 逐位元相同；有的列（很尖的列）尾端的權重留下來。h3 的真實 Q／K／V 上，權重對 f64 的
#     KL 和只有 bf16 輸出捨入時相同；注意力每次慢 0.1～0.7%。
#   f16（12-08 以前的預設）：就近取偶。很尖的列裡，比該塊最大值小 2^-14 以上的 P 落在 f16 的次正規數（有效位數變少），
#     小於約 2^-25 的變成 0。
#   bf16_trunc：只供測試（A/B）。bf16 輸入、head dim 128 時 P 用 bf16、朝零捨入，照 PyTorch 的 SDPA 在 ROCm 上
#     （AOTriton）的做法（權重整體偏小約 0.26%，輸出跟著偏小）；f16 輸入照 f16；head dim 64 不走 kernel。
# - kernel＝amd_ck_int8（2026-12-11）：不用本插件的 kernel，改用 AMD 自己的 INT8 注意力：comfy-kitchen 的
#   comfy_kitchen.int8_attention（ComfyUI 的 --use-ck-attention 用的同一個函式；Q、K、V 量化成 int8、P 量化成 uint8，
#   Q、K 先做區塊 Hadamard 旋轉）。有損，只有節點或全域設定選了才用，沒有預設開。
#   範圍和 kernel 相同（取樣時長的自注意力；範圍的兩個選項照用，P 的精度不用）。--use-ck-attention 則是程序裡所有的
#   注意力都換（交叉注意力、文字編碼器等），要重開 ComfyUI 才能換。
#   傳進去的 q、k、v、scale 和 --use-ck-attention 時 ComfyUI 傳給它的相同（attention_pytorch 已經排成
#   (B, H, S, D)），所以範圍內的每次呼叫輸出逐位元相同。
import copy
import datetime
import logging
import threading

PLUGIN = "ComfyUI-Frankenstein-Patches"
NODE_CLASS = "FrankenAttention"
WRAPPER_KEY = "franken_attention"  # 節點加的 APPLY_MODEL wrapper 的 key（預設的判斷看它）
AMD = "amd_ck_int8"              # kernel 的選項：AMD 自己的 INT8 注意力（comfy_kitchen.int8_attention），有損
KERNEL_CHOICES = ("off", "on", AMD)
NODE_KERNEL_CHOICES = ("on", "off", AMD)   # 節點的下拉選單的順序
SCOPE_CHOICES = ("off", "on")
P_CHOICES = ("f16", "f16_offset", "bf16_trunc")
_P_MODE = {"f16": "round", "f16_offset": "offset", "bf16_trunc": "trunc"}   # → frankenstein_core.attention 的 p_mode
_AMD_P = "amd"                   # scope() 的第三個元素是這個值時走 AMD 的 INT8 注意力（P 的精度不用）
DEFAULT_P = "f16_offset"         # 預設的 P 精度；FRANKEN_ATTN_OFFSET=0 時 __init__ 在載入時改成 f16（set_default_p）
FIELDS =[{"key": "kernel", "label": "Attention kernel (amd_ck_int8: AMD's own INT8 attention, lossy)",
           "choices": list(KERNEL_CHOICES), "default": "on"},
          {"key": "head_dim_64", "label": "Also head dim 64 (SDXL)", "choices": list(SCOPE_CHOICES), "default": "off"},
          {"key": "cross_attention", "label": "Also cross-attention (short kv)", "choices": list(SCOPE_CHOICES),
           "default": "off"},
          {"key": "p_precision", "label": "Softmax weights (P) before PV", "choices": list(P_CHOICES),
           "default": DEFAULT_P}]
DEFAULTS = {f["key"]: f["default"] for f in FIELDS}
NOTE = ("On by default: during sampling, long self-attention (q and kv ≥ 1024 tokens, head dim 128, f16 / bf16, no mask) "
        "uses the kernel; everything else stays on PyTorch. This setting only matters when it differs from the default: "
        "then it is applied when a workflow is queued, to every workflow sent to this ComfyUI (web UI, MCP, scripts), "
        "by inserting a “Frankenstein: attention kernel” node (kernel = off keeps PyTorch's attention). A node already in "
        "the workflow overrides it. “Also head dim 64” adds head dim 64 (SDXL); “Also cross-attention” adds a short kv "
        "(text, q still ≥ 1024 tokens). Not bit-identical to PyTorch: f16 error about the same, bf16 smaller. "
        "“Softmax weights (P) before PV”: f16_offset (the default) scales them by 2^15 before rounding to f16, so tiny "
        "weights in very peaked rows do not fall into f16 subnormals or to zero; f16 rounds them directly (the earlier "
        "default; output differs from f16_offset only in those rows; environment variable FRANKEN_ATTN_OFFSET=0 makes "
        "it the default, read at startup); "
        "bf16_trunc is for A/B tests only (bf16 input, head dim 128: weights truncated to bf16 as PyTorch's SDPA does "
        "on ROCm, which makes them about 0.26% small). "
        "kernel = amd_ck_int8 uses AMD's own INT8 attention from comfy-kitchen instead of this plugin's kernel "
        "(comfy_kitchen.int8_attention, the function ComfyUI's --use-ck-attention uses: INT8 Q / K / V and unsigned "
        "INT8 softmax weights, lossy, faster on long sequences). It is used only when chosen here or in a node, in the "
        "same scope as the kernel (the scope options apply, the P setting does not); --use-ck-attention instead "
        "switches every attention in the process and needs a restart. "
        "Environment variable FRANKEN_ATTN=0 turns it off entirely (read at startup).")
KNOWN_KWARGS = frozenset(("attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa"))
MIN_SEQ = 1024                   # q 至少幾個 token（frankenstein_core.attention.MIN_SEQ）；交叉注意力 off 時 kv 也是
CROSS_KV = MIN_SEQ               # 狀態的分類：kv 比這個短的算交叉注意力

_ORIG = None                     # 原本的 comfy.ops.scaled_dot_product_attention
_ORIG_APPLY = None               # 原本的 comfy.model_base.BaseModel.apply_model（預設用）
_APPLY_MODEL = "apply_model"     # comfy.patcher_extension.WrappersMP.APPLY_MODEL（install() 時照 ComfyUI 的值）
_FA = None                       # frankenstein_core.attention（測試可以換掉）
_FLUSH = None                    # frankenstein_core.hip.flush
_CK = None                       # comfy_kitchen.int8_attention（第一次用到 amd_ck_int8 時取；測試可以換掉）
_MODE = []                       # wrapper 的堆疊：(dims, min_kv, p_mode)＝用 kernel 的範圍與 P 的轉法，None＝節點指定不用；
                                 # 最內層為準
_RUN = None                      # 目前（最近一次）「開」的取樣的計數器
_LOCK = threading.Lock()
_ENABLED = True                  # FRANKEN_ATTN（register() 時由 __init__ 告知，只用於顯示）
_UNSET = object()
_DEFAULT = _UNSET                # 預設的範圍：_UNSET＝還沒檢查；None＝載不起來（預設關）；否則同 _MODE 的元素
_DEFAULT_WHY = None              # 預設關的原因（狀態用）


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def _fallback_info(q, k, args, kwargs):
    mask = kwargs.get("attn_mask", args[0] if args else None)
    return {"q": list(getattr(q, "shape", ())), "kv": list(getattr(k, "shape", ())), "dtype": str(getattr(q, "dtype", "?")),
            "mask": mask is not None, "positional_args": len(args),
            "other_kwargs": sorted(set(kwargs) - KNOWN_KWARGS)}


def install():
    """換掉 comfy.ops.scaled_dot_product_attention。回傳是否裝上（comfy.ops 不在時 False）。"""
    global _ORIG, _FA, _FLUSH
    if _ORIG is not None:
        return True
    try:
        import comfy.ops
    except Exception:
        return False
    orig = getattr(comfy.ops, "scaled_dot_product_attention", None)
    if orig is None:
        return False
    from ..frankenstein_core import attention as fa
    from ..frankenstein_core import hip
    _FA, _FLUSH = fa, hip.flush

    def scaled_dot_product_attention(q, k, v, *args, **kwargs):
        cfg = _MODE[-1] if _MODE else None
        if cfg is not None:
            run = _RUN
            if (not args and KNOWN_KWARGS.issuperset(kwargs)
                    and _FA.supported(q, k, v, kwargs.get("attn_mask"), kwargs.get("dropout_p", 0.0),
                                      kwargs.get("is_causal", False), min_kv=cfg[1], dims=cfg[0])):
                pm = cfg[2]
                if pm == _AMD_P:
                    # AMD 的 INT8 注意力：引數和 --use-ck-attention 時 ComfyUI 傳的相同（supported 已排除 mask）
                    out = (_CK or _load_ck())(q, k, v, scale=kwargs.get("scale"), attn_mask=None)
                else:
                    # bf16：P、V 用 f16 做 PV（f16 不受影響）；bf16_trunc（只供測試）P 用 bf16
                    out = _FA.forward(q, k, v, kwargs.get("scale"), p_f16=pm != "trunc", p_mode=pm)
                _FLUSH()                                  # 讓 kernel 馬上送給 GPU（Windows 的 PAL 會攢著）
                if run is not None:
                    run["kernel"] += 1
                    kind = "D%d %s" % (q.shape[-1], "cross" if k.shape[2] < CROSS_KV else "self")
                    if pm == _AMD_P:
                        kind += ", AMD int8"
                    elif pm != _P_MODE[DEFAULT_P]:
                        kind += ", P " + pm
                    run["kinds"][kind] = run["kinds"].get(kind, 0) + 1
                return out
            if run is not None:
                run["fallback"] += 1
                run["last_fallback"] = _fallback_info(q, k, args, kwargs)
        return orig(q, k, v, *args, **kwargs)

    comfy.ops.scaled_dot_product_attention = scaled_dot_product_attention
    _ORIG = orig
    if _install_default():
        logging.info("[Frankenstein] attention hook installed (on by default during sampling for long self-attention; "
                     "a “Frankenstein: attention kernel” node overrides it)")
    else:
        logging.warning("[Frankenstein] attention hook installed, but comfy.model_base.BaseModel.apply_model was not found: "
                        "the kernel is used only through the attention kernel node")
    return True


def _install_default():
    """換掉 comfy.model_base.BaseModel.apply_model：沒接節點的模型取樣時推預設的旗標。回傳是否裝上。"""
    global _ORIG_APPLY, _APPLY_MODEL
    if _ORIG_APPLY is not None:
        return True
    try:
        import comfy.model_base
        base = comfy.model_base.BaseModel
        orig_apply = base.apply_model
    except Exception:
        return False
    try:
        import comfy.patcher_extension as pe
        _APPLY_MODEL = pe.WrappersMP.APPLY_MODEL
    except Exception:
        pass

    def apply_model(self, *args, **kwargs):
        if not _MODE:                                     # 外層已經有決定（節點）時照外層
            to = kwargs["transformer_options"] if "transformer_options" in kwargs else (args[5] if len(args) > 5 else None)
            if not _node_decides(to):
                cfg = _default_cfg()
                if cfg is not None:
                    _begin_run()
                    _MODE.append(cfg)
                    try:
                        return orig_apply(self, *args, **kwargs)
                    finally:
                        _MODE.pop()
        return orig_apply(self, *args, **kwargs)

    base.apply_model = apply_model
    _ORIG_APPLY = orig_apply
    return True


def _node_decides(transformer_options):
    """這次 apply_model 有沒有節點加的 wrapper（ComfyUI 的 get_all_wrappers 從同一個地方取）。"""
    try:
        return bool(transformer_options.get("wrappers", {}).get(_APPLY_MODEL, {}).get(WRAPPER_KEY))
    except AttributeError:
        return False


def _default_cfg():
    """預設的範圍；第一次呼叫時檢查 kernel 載得起來（gfx1201），載不起來就預設關。"""
    global _DEFAULT, _DEFAULT_WHY
    if _DEFAULT is _UNSET:
        try:
            _FA._mod()
            _DEFAULT = scope()
        except Exception as e:
            _DEFAULT, _DEFAULT_WHY = None, "%s: %s" % (type(e).__name__, e)
            logging.warning("[Frankenstein] attention kernel cannot be loaded, so it is off by default (%s); "
                            "PyTorch's attention is used", _DEFAULT_WHY)
    return _DEFAULT


def installed():
    return _ORIG is not None


def ensure_loaded():
    """載入 kernel（節點執行時呼叫，錯誤早點出現，例如不是 gfx1201）。"""
    _FA._mod()


def _load_ck():
    """取 AMD 的 INT8 注意力（comfy_kitchen.int8_attention）；這張卡或這版 comfy-kitchen 沒有時丟 RuntimeError。"""
    global _CK
    if _CK is None:
        import comfy_kitchen
        f = getattr(comfy_kitchen, "int8_attention", None)
        avail = getattr(comfy_kitchen, "int8_attention_is_available", None)
        if f is None or avail is None or not avail():
            raise RuntimeError("AMD's INT8 attention (comfy_kitchen.int8_attention) is not available with this "
                               "comfy-kitchen / GPU")
        _CK = f
    return _CK


def ensure_amd():
    """amd_ck_int8：節點執行時先取 AMD 的 INT8 注意力，錯誤早點出現。"""
    _load_ck()


def _begin_run():
    """「開」的 apply_model：取這次取樣的計數器；prompt 換了就重新開始記。"""
    global _RUN
    pid = None
    try:
        from server import PromptServer
        pid = getattr(PromptServer.instance, "last_prompt_id", None)
    except Exception:
        pass
    with _LOCK:
        if _RUN is None or _RUN["prompt_id"] != pid:
            _RUN = {"prompt_id": pid, "started": _now(), "model_calls": 0, "kernel": 0, "kinds": {}, "fallback": 0,
                    "last_fallback": None}
        _RUN["model_calls"] += 1
        _RUN["updated"] = _now()


def set_default_p(p_precision):
    """預設的 P 精度（載入時由 __init__ 依 FRANKEN_ATTN_OFFSET 設一次）：欄位的預設、沒接節點時、節點沒選時都用它。"""
    global DEFAULT_P, _DEFAULT
    if p_precision not in _P_MODE:
        raise ValueError("p_precision must be one of %s, not %r" % (P_CHOICES, p_precision))
    DEFAULT_P = p_precision
    for f in FIELDS:
        if f["key"] == "p_precision":
            f["default"] = p_precision
    DEFAULTS["p_precision"] = p_precision
    _DEFAULT = _UNSET                                     # 預設的範圍下次用到時重算


def scope(head_dim_64=False, cross_attention=False, p_precision=None, amd=False):
    """範圍與 P 的選項 → (接受的 head dim, kv 至少幾個 token, frankenstein_core.attention 的 p_mode)。
    p_precision＝None 用預設（DEFAULT_P）。bf16_trunc 只有 head dim 128 的變體：head dim 64 照 PyTorch。
    amd＝True（amd_ck_int8）：同樣的範圍改走 AMD 的 INT8 注意力，第三個元素是 _AMD_P（P 的精度不用）。"""
    if p_precision is None:
        p_precision = DEFAULT_P
    if p_precision not in _P_MODE:
        raise ValueError("p_precision must be one of %s, not %r" % (P_CHOICES, p_precision))
    pm = _AMD_P if amd else _P_MODE[p_precision]
    dims = (128, 64) if head_dim_64 and pm != "trunc" else (128,)
    return dims, (1 if cross_attention else MIN_SEQ), pm


def wrapper(on, head_dim_64=False, cross_attention=False, p_precision=None, amd=False):
    """APPLY_MODEL 的 wrapper：on＝True 時這段期間符合條件的注意力走 kernel；False 時強制走 PyTorch。
    head_dim_64、cross_attention：範圍的選項；p_precision：P 的精度（見檔頭；None＝預設）；
    amd＝True（on 也要 True）：改走 AMD 的 INT8 注意力（amd_ck_int8）。"""
    cfg = scope(head_dim_64, cross_attention, p_precision, amd) if on else None

    def apply_model(executor, *args, **kwargs):
        if cfg is not None:
            _begin_run()
        _MODE.append(cfg)
        try:
            return executor(*args, **kwargs)
        finally:
            _MODE.pop()
    return apply_model


# ---------------------------------------------------------------- 控制面的區段

def _workflow_nodes(prompt):
    return [dict({"id": nid}, **{f["key"]: n.get("inputs", {}).get(f["key"]) for f in FIELDS})
            for nid, n in prompt.items() if isinstance(n, dict) and n.get("class_type") == NODE_CLASS]


def on_prompt(prompt, settings, info=None):
    """控制面在每個送出的工作流呼叫（單次不套用的請求不會呼叫）。就地修改 prompt；回傳摘要。"""
    from . import control
    s = dict(DEFAULTS)
    s.update({k: v for k, v in (settings or {}).items() if k in DEFAULTS})
    rec = {"global": s, "default": dict(DEFAULTS), "workflow_nodes": _workflow_nodes(prompt), "inserted": []}
    if not installed():
        rec["result"] = "not applied: the attention hook is not installed (FRANKEN_ATTN=0?)"
    elif s == DEFAULTS:
        rec["result"] = "global setting is the default (kernel on, long self-attention): nothing inserted"
    else:
        ids = control.insert_model_nodes(prompt, NODE_CLASS, dict(s),
                                         "Frankenstein: attention kernel %s (global setting)" % s["kernel"], tag="attn")
        rec["inserted"] = ids
        if ids:
            rec["result"] = "applied: inserted %d node(s)" % len(ids)
            logging.info("[Frankenstein] global setting: attention kernel %s, inserted %s", s["kernel"], ids)
        elif rec["workflow_nodes"]:
            rec["result"] = "not inserted: the workflow's own attention kernel node(s) take precedence"
        else:
            rec["result"] = "not inserted: no sampler-like node takes a MODEL input"
    rec["rows"] = [
        ["global setting", "%s (head dim 64: %s, cross-attention: %s, P: %s)"
         % (s["kernel"], s["head_dim_64"], s["cross_attention"], s["p_precision"])],
        ["workflow's own nodes", "; ".join("%s: %s" % (n["id"], n["kernel"]) for n in rec["workflow_nodes"]) or "none"],
    ]
    return rec


def section_status():
    with _LOCK:
        run = copy.deepcopy(_RUN)
    hook = installed()
    if hook:
        text = "installed"
    elif not _ENABLED:
        text = "off (FRANKEN_ATTN=0)"
    else:
        text = "not installed (comfy.ops not found)"
    rows = [["hook", text]]
    if hook:
        if _ORIG_APPLY is None:
            dtext = "off: comfy.model_base.BaseModel.apply_model not found (only the node turns it on)"
        elif _DEFAULT is _UNSET:
            dtext = "on (checked at the first sampling)"
        elif _DEFAULT is None:
            dtext = "off: the kernel cannot be loaded (%s)" % _DEFAULT_WHY
        else:
            dtext = ("on (long self-attention, head dim 128, P %s%s) for models without the attention kernel node"
                     % (DEFAULT_P, " by FRANKEN_ATTN_OFFSET=0" if DEFAULT_P == "f16" else ""))
        rows.append(["default", dtext])
    if run:
        rows.append(["last sampling with the kernel on", "prompt %s, %s – %s" % (run["prompt_id"] or "?", run["started"],
                                                                                 run.get("updated", "?"))])
        rows.append(["attention calls", "%d model calls; %d on the kernel, %d on PyTorch"
                     % (run["model_calls"], run["kernel"], run["fallback"])])
        if run.get("kinds"):
            rows.append(["on the kernel by kind", ", ".join("%s: %d" % kv for kv in sorted(run["kinds"].items()))])
        fb = run.get("last_fallback")
        if fb:
            rows.append(["last call on PyTorch", "q %s, kv %s, %s%s" % (fb["q"], fb["kv"], fb["dtype"],
                                                                         ", mask" if fb["mask"] else "")])
    else:
        rows.append(["last sampling with the kernel on", "none yet"])
    from ..frankenstein_core import hip                 # 只讀決定的結果，不載入 HIP（12-05）
    rows.append(["flush after the kernel", hip.flush_mode_text()])
    return {"features": {"attention_kernel_hook": hook,
                         "attention_kernel_default": bool(hook and _ORIG_APPLY is not None and _DEFAULT is not None)},
            "last_attention_run": run, "flush": hip.flush_mode(), "rows": rows}


def register(enabled=True):
    global _ENABLED
    _ENABLED = bool(enabled)
    from .control import registry
    registry().SECTIONS["attention"] = {
        "title": "Attention kernel (global)", "order": 30, "plugin": PLUGIN,
        "fields": copy.deepcopy(FIELDS), "note": NOTE,
        "on_prompt": on_prompt, "status": section_status,
    }
    return True
