# control.py - 本插件在 Frankenstein 控制面（ComfyUI-Frankenstein 的 /frankenstein/）上的三個區段：
#   quant_linear：全域的量化 Linear（送進 ComfyUI 的工作流自動插入「quantized Linear」節點）
#   lora_act：全域的「LoRA 作用在 activation 上」（自動插入「LoRA on activations」節點）
#   lora_bf16：全域的「LoRA 的 up@down 用 LoRA 本身的型別」（預設開；設定和預設不同時自動插入「LoRA up@down in bf16」節點）
#   gguf_dequant：GGUF 原生反量化的狀態
# 本檔由 Claude（AI）撰寫，2026-12-02（全域設定＋節點可以覆寫；控制面留在 ComfyUI-Frankenstein，本插件向它註冊區段）。
#
# 註冊介面（和 ComfyUI-Frankenstein 的 frankenstein_comfy/control.py 約定）：
# - 共用的登記處是 sys.modules["frankenstein_registry"]（誰先載入誰建立，只放資料），區段放在它的 SECTIONS（dict）。
#   兩個插件的載入順序不影響：控制面在處理請求時才讀 SECTIONS。
# - 區段是一個 dict：title、order、plugin、fields（[{key, label, choices, default}]，可以是空的）、note、
#   on_prompt(prompt, settings, info) → 摘要 dict（可以就地改 prompt；result 字串、rows 顯示用）、
#   status() → dict（features：{名稱: bool}；rows：[[標籤, 文字]] 顯示用；其他欄位照樣放進狀態 API）。
# - 設定由控制面存在 frankenstein.json、檢查值是否在 choices 裡；on_prompt 收到的是這個區段的設定。
# - 沒裝 ComfyUI-Frankenstein 時沒有人呼叫這些區段：節點與環境變數照常可用，只是沒有全域設定與網頁。
#
# quant_linear 的機制：
# - 每個送到 /prompt 的工作流（不分網頁、comfy-mcp、腳本），在每個「吃 MODEL、不輸出 MODEL」的節點（KSampler、
#   BasicGuider…）的 model 輸入前面插一個 FrankenQuantLinear。
#   - 設定在送出（排進佇列）時套用：已經排著的工作不會因為中途改設定而變。
#   - 節點真的在送出的工作流裡：切換設定後 ComfyUI 會重算（快取看得到），輸出檔內嵌的 prompt 也記得當時的設定。
#   - 工作流裡自己接了 FrankenQuantLinear 的模型（以載入器為單位）就不插：節點優先（format＝off 可以強制不量化）。
#   - 單次不套用（extra_data.frankenstein.global＝false）由控制面處理，這時不會呼叫 on_prompt。
# - 預設關（off）：量化 Linear 有損。
# - 狀態：最近一次量化取樣實際走的路徑（last_quantized_run）。
#
# lora_act 的機制同上（插入 FrankenLoraAct，lora＝on activations）：
# - 預設 merged into weights（原本的做法）：on activations 有損（LoRA 不再和權重一起捨入），照規則預設關。
# - 工作流裡自己接了 FrankenLoraAct 的模型不插（lora＝merged into weights 可以強制用原本的做法）。
# - 量化 Linear 也開著時兩個節點都插（順序不影響：各自是一個 APPLY_MODEL wrapper）。
# - 狀態：最近一次「LoRA 作用在 activation 上」的取樣，有幾層真的這樣算（last_lora_act_run）。
#
# lora_bf16 的機制（插入 FrankenLoraLowp）：
# - 預設 bf16/f16 inputs（有損；做的時候預設 f32，12-04 起預設開）：沒有節點時 lora_patch.lora_diff
#   照預設算，所以設定和預設相同時不插節點（comfy_bench 這類單次不套用的請求也照預設）。FRANKEN_LORA_BF16=0 把預設改回 f32。
# - 設定和預設不同時插一個設成這個值的節點（f32＝原本的做法，和 ComfyUI 逐位元相同）。
# - 工作流裡自己接了 FrankenLoraLowp 的模型不插（節點優先）。
# - 和 lora_act 一起開時，作用在 activation 上的層不算 up@down，這個設定只影響其餘的層。
# - 狀態：最近一次的取樣，up@down 用 LoRA 型別算了幾次、照 f32 算了幾次（型別不合／設成 f32）（last_lora_bf16_run）。
import copy
import datetime
import logging
import os
import sys
import threading
import types

PLUGIN = "ComfyUI-Frankenstein-GGUF"
NODE_CLASS = "FrankenQuantLinear"
FORMAT_CHOICES = ("off", "fp8", "int8")
ATTENTION_CHOICES = ("quantize", "keep q,k", "keep q,k,v,o", "keep o")      # 和 quant_linear.ATTENTION 相同（測試核對）
ROTATION_CHOICES = ("off", "128", "256")                        # off＋rotation.BLOCKS（測試核對）
# 12-07 起：打開時的預設是 int8 的寬 128 旋轉＋keep o（format 本身仍預設 off）
FIELDS = [
    {"key": "format", "label": "Precision", "choices": list(FORMAT_CHOICES), "default": "off"},
    {"key": "attention", "label": "Attention projections", "choices": list(ATTENTION_CHOICES), "default": "keep o"},
    {"key": "rotation", "label": "int8 Hadamard rotation", "choices": list(ROTATION_CHOICES), "default": "128"},
]
DEFAULTS = {f["key"]: f["default"] for f in FIELDS}
NOTE = ("Applied when a workflow is queued, to every workflow sent to this ComfyUI (web UI, MCP, scripts) that runs "
        "a GGUF model. A “Frankenstein: quantized Linear” node in the workflow overrides it (format = off keeps "
        "original precision). fp8 / int8 are lossy. “keep …” leaves those attention projections at "
        "original precision (keep o: the attention output projection). Rotation (int8 only) applies a block "
        "Hadamard rotation of that width before int8 quantization, which lowers the int8 error. The model's "
        "output layer (final_layer, head, proj_out …) always stays at original precision.")

LORA_NODE_CLASS = "FrankenLoraAct"
LORA_CHOICES = ("merged into weights", "on activations")       # 和節點的選項相同（測試核對）
LORA_FIELDS = [{"key": "lora", "label": "LoRA on GGUF models", "choices": list(LORA_CHOICES),
                "default": "merged into weights"}]
LORA_DEFAULTS = {f["key"]: f["default"] for f in LORA_FIELDS}
LORA_NOTE = ("Applied when a workflow is queued, to every workflow sent to this ComfyUI (web UI, MCP, scripts) that runs "
             "a GGUF model. “on activations”: standard LoRAs are applied as y += s·(x·downᵀ)·upᵀ instead of being added "
             "into the weights every step. Lossy: the LoRA is no longer rounded together with the weights. "
             "A “Frankenstein: LoRA on activations” node in the workflow overrides it (merged into weights keeps the "
             "original path).")

LOWP_NODE_CLASS = "FrankenLoraLowp"
LOWP_CHOICES = ("f32", "bf16/f16 inputs")                       # 和節點的選項相同（測試核對）
# 預設開（12-04 起）；FRANKEN_LORA_BF16=0 把預設改回 f32（載入時讀一次）。
# lora_patch.lora_diff 在沒有節點時照這個值。
LOWP_DEFAULT_ON = os.environ.get("FRANKEN_LORA_BF16", "1") != "0"


def lowp_default():
    return "bf16/f16 inputs" if LOWP_DEFAULT_ON else "f32"


LOWP_FIELDS = [{"key": "up_down", "label": "LoRA up@down on GGUF models", "choices": list(LOWP_CHOICES),
                "default": lowp_default()}]
LOWP_NOTE = ("“bf16/f16 inputs” (the default): when a standard LoRA on a GGUF model has up and down both bf16 (or both "
             "f16), up@down takes them as they are, with f32 accumulation and output, instead of converting both to f32 "
             "first (2–4× faster). Lossy: not bit-identical to ComfyUI (error in the same range as f32). Other LoRAs are "
             "unchanged. Environment variable FRANKEN_LORA_BF16=0 (read at startup) makes f32 the default. "
             "A setting other than the default is applied when a workflow is queued, to every workflow sent to this "
             "ComfyUI (web UI, MCP, scripts). A “Frankenstein: LoRA up@down in bf16” node in the workflow overrides it "
             "(f32 keeps the original path).")

_LOCK = threading.Lock()
_LAST_RUN = None
_LAST_ACT = None
_LAST_LOWP = None
_GGUF_NATIVE_ENABLED = True       # FRANKEN_GGUF_NATIVE（register() 時由 __init__ 告知，只用於顯示）
OTHER_GGUF = []                   # 另外裝的 ComfyUI-GGUF 蓋掉本插件的載入節點時，它的模組名（__init__ 在第一次送出工作流時查）


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def registry():
    """共用的登記處（sys.modules["frankenstein_registry"]）；還沒有就建立。"""
    reg = sys.modules.get("frankenstein_registry")
    if reg is None:
        reg = types.ModuleType("frankenstein_registry")
        reg.__doc__ = "Frankenstein control-plane registry: SECTIONS = {name: section dict} (data only)."
        reg.SECTIONS = {}
        sys.modules["frankenstein_registry"] = reg
    return reg


# ---------------------------------------------------------------- 插入節點

def _class_info(class_type):
    """(MODEL 型別的輸入名稱, 輸出裡有沒有 MODEL)；不認得的節點回 None。"""
    import nodes
    cls = nodes.NODE_CLASS_MAPPINGS.get(class_type)
    if cls is None:
        return None
    try:
        it = cls.INPUT_TYPES()
        names = [n for sec in ("required", "optional") for n, spec in (it.get(sec) or {}).items()
                 if isinstance(spec, (tuple, list)) and spec and spec[0] == "MODEL"]
        outs = cls.RETURN_TYPES
        return names, any(o == "MODEL" for o in (outs or ()))
    except Exception:
        return None


def insert_nodes(prompt, fmt, attention, class_info=None, rotation="128"):
    """在 API 格式的 prompt（dict，就地修改）插入 FrankenQuantLinear；回傳插入的節點 id。"""
    return insert_model_nodes(prompt, NODE_CLASS, {"format": fmt, "attention": attention, "rotation": rotation},
                              "Frankenstein: quantized Linear (global setting)", "global", class_info)


def insert_model_nodes(prompt, node_class, inputs, title, tag, class_info=None):
    """在每個「吃 MODEL、不輸出 MODEL」的節點的 MODEL 輸入前面插一個 node_class（輸入＝inputs 加上 model 連線）；
    回傳插入的節點 id（franken_<tag>_<來源>_<輸出>）。
    同一個來源（節點 id, 輸出）只插一個，多個使用者（例如 BasicGuider 與 BasicScheduler）共用。
    工作流裡自己接了 node_class 的模型（以載入器為單位）不插：節點優先。"""
    class_info = class_info or _class_info

    def is_link(v):
        return isinstance(v, (list, tuple)) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], int)

    def upstream(src):
        """沿著 MODEL 型別的輸入往上走：(路上的節點, 根＝沒有 MODEL 輸入的節點，通常是載入器)。"""
        seen, roots, stack = set(), set(), [src]
        while stack:
            nid = stack.pop()
            if nid in seen or nid not in prompt:
                continue
            seen.add(nid)
            node = prompt[nid]
            info = class_info(node.get("class_type"))
            links = [node.get("inputs", {}).get(n) for n in (info[0] if info else ())]
            links = [v for v in links if is_link(v)]
            if not links:
                roots.add(nid)
            stack.extend(v[0] for v in links)
        return seen, roots

    # 使用者自己接了節點的模型（以載入器為單位）：同一個模型的其他使用者（例如只接在 BasicGuider 前面時的
    # BasicScheduler）也不插，整個模型交給節點
    covered = set()
    for nid, node in prompt.items():
        if isinstance(node, dict) and node.get("class_type") == node_class:
            covered |= upstream(nid)[1]

    def handled_by_node(src):
        nodes_on_path, roots = upstream(src)
        return any(prompt[n].get("class_type") == node_class for n in nodes_on_path) or bool(roots & covered)

    added = {}
    for nid in list(prompt):
        node = prompt[nid]
        if not isinstance(node, dict):
            continue
        info = class_info(node.get("class_type"))
        if info is None or info[1] or not info[0]:
            continue                                    # 不認得、或本身輸出 MODEL（中間的補丁節點）、或不吃 MODEL
        for name in info[0]:
            v = node.get("inputs", {}).get(name)
            if not is_link(v) or handled_by_node(v[0]):
                continue
            key = (v[0], v[1])
            new_id = added.get(key)
            if new_id is None:
                new_id = "franken_%s_%s_%d" % (tag, str(v[0]).replace(":", "_"), v[1])
                while new_id in prompt:
                    new_id += "_"
                node_inputs = {"model": [v[0], v[1]]}
                node_inputs.update(inputs)
                prompt[new_id] = {"class_type": node_class, "inputs": node_inputs, "_meta": {"title": title}}
                added[key] = new_id
            node["inputs"][name] = [new_id, 0]
    return list(added.values())


def _workflow_nodes(prompt):
    """工作流裡自己接的 FrankenQuantLinear：[{id, format, attention, rotation}]（值是連線時照原樣；rotation 沒寫＝None，
    節點照預設）。"""
    return [{"id": nid, "format": n.get("inputs", {}).get("format"), "attention": n.get("inputs", {}).get("attention"),
             "rotation": n.get("inputs", {}).get("rotation")}
            for nid, n in prompt.items() if isinstance(n, dict) and n.get("class_type") == NODE_CLASS]


def _setting_text(fmt, attention, rotation):
    rot = ", rotation=%s" % rotation if fmt == "int8" else ""
    return "%s, attention=%s%s" % (fmt, attention, rot)


def on_prompt(prompt, settings, info=None):
    """控制面在每個送出的工作流呼叫（單次不套用的請求不會呼叫）。就地修改 prompt；回傳摘要（狀態 API 的 last_queued）。"""
    s = dict(DEFAULTS)
    s.update({k: v for k, v in (settings or {}).items() if k in DEFAULTS})
    rec = {"global": s, "workflow_nodes": _workflow_nodes(prompt), "inserted": []}
    if s["format"] == "off":
        rec["result"] = "global setting is off"
    else:
        from . import quant_linear
        if not quant_linear.install():
            rec["result"] = "not applied: ComfyUI-GGUF is not loaded"
            logging.warning("[Frankenstein] global quantized Linear is %s but ComfyUI-GGUF is not loaded; not applied",
                            s["format"])
        else:
            ids = insert_nodes(prompt, s["format"], s["attention"], rotation=s["rotation"])
            rec["inserted"] = ids
            if ids:
                rec["result"] = "applied: inserted %d node(s)" % len(ids)
                logging.info("[Frankenstein] global setting: quantized Linear %s, inserted %s",
                             _setting_text(s["format"], s["attention"], s["rotation"]), ids)
            elif rec["workflow_nodes"]:
                rec["result"] = "not inserted: the workflow's own quantized Linear node(s) take precedence"
            else:
                rec["result"] = "not inserted: no sampler-like node takes a MODEL input"
    rec["rows"] = [
        ["global setting", _setting_text(s["format"], s["attention"], s["rotation"])],
        ["workflow's own nodes", "; ".join("%s: %s" % (n["id"], _setting_text(n["format"], n["attention"],
                                                                              n["rotation"] or "default"))
                                           for n in rec["workflow_nodes"]) or "none"],
    ]
    return rec


def _lora_workflow_nodes(prompt):
    """工作流裡自己接的 FrankenLoraAct：[{id, lora}]（值是連線時照原樣）。"""
    return [{"id": nid, "lora": n.get("inputs", {}).get("lora")}
            for nid, n in prompt.items() if isinstance(n, dict) and n.get("class_type") == LORA_NODE_CLASS]


def lora_on_prompt(prompt, settings, info=None):
    """lora_act 區段：每個送出的工作流（單次不套用的請求不會呼叫）。就地修改 prompt；回傳摘要。"""
    s = dict(LORA_DEFAULTS)
    s.update({k: v for k, v in (settings or {}).items() if k in LORA_DEFAULTS})
    rec = {"global": s, "workflow_nodes": _lora_workflow_nodes(prompt), "inserted": []}
    if s["lora"] != "on activations":
        rec["result"] = "global setting is off"
    else:
        from . import quant_linear
        if not quant_linear.install():                   # activation 上的 LoRA 在量化 Linear 的勾子裡算
            rec["result"] = "not applied: ComfyUI-GGUF is not loaded"
            logging.warning("[Frankenstein] global LoRA on activations is on but ComfyUI-GGUF is not loaded; not applied")
        else:
            ids = insert_model_nodes(prompt, LORA_NODE_CLASS, {"lora": "on activations"},
                                     "Frankenstein: LoRA on activations (global setting)", "lora_act")
            rec["inserted"] = ids
            if ids:
                rec["result"] = "applied: inserted %d node(s)" % len(ids)
                logging.info("[Frankenstein] global setting: LoRA on activations, inserted %s", ids)
            elif rec["workflow_nodes"]:
                rec["result"] = "not inserted: the workflow's own LoRA on activations node(s) take precedence"
            else:
                rec["result"] = "not inserted: no sampler-like node takes a MODEL input"
    rec["rows"] = [
        ["global setting", s["lora"]],
        ["workflow's own nodes", "; ".join("%s: %s" % (n["id"], n["lora"]) for n in rec["workflow_nodes"]) or "none"],
    ]
    return rec


def _lowp_workflow_nodes(prompt):
    """工作流裡自己接的 FrankenLoraLowp：[{id, up_down}]（值是連線時照原樣）。"""
    return [{"id": nid, "up_down": n.get("inputs", {}).get("up_down")}
            for nid, n in prompt.items() if isinstance(n, dict) and n.get("class_type") == LOWP_NODE_CLASS]


def lowp_on_prompt(prompt, settings, info=None):
    """lora_bf16 區段：每個送出的工作流（單次不套用的請求不會呼叫）。就地修改 prompt；回傳摘要。
    設定和預設（lowp_default()）相同時不插節點（沒有節點時 lora_diff 本來就照預設）；不同時插一個設成這個值的節點。"""
    default = lowp_default()
    s = {"up_down": default}
    s.update({k: v for k, v in (settings or {}).items() if k in s})
    rec = {"global": s, "default": default, "workflow_nodes": _lowp_workflow_nodes(prompt), "inserted": []}
    if s["up_down"] == default:
        rec["result"] = "global setting is the default (%s): nothing inserted" % default
    else:
        ids = insert_model_nodes(prompt, LOWP_NODE_CLASS, {"up_down": s["up_down"]},
                                 "Frankenstein: LoRA up@down %s (global setting)" % s["up_down"], "lora_bf16")
        rec["inserted"] = ids
        if ids:
            rec["result"] = "applied: inserted %d node(s)" % len(ids)
            logging.info("[Frankenstein] global setting: LoRA up@down %s, inserted %s", s["up_down"], ids)
        elif rec["workflow_nodes"]:
            rec["result"] = "not inserted: the workflow's own LoRA up@down node(s) take precedence"
        else:
            rec["result"] = "not inserted: no sampler-like node takes a MODEL input"
    rec["rows"] = [
        ["global setting", s["up_down"]],
        ["workflow's own nodes", "; ".join("%s: %s" % (n["id"], n["up_down"]) for n in rec["workflow_nodes"]) or "none"],
    ]
    return rec


# ---------------------------------------------------------------- 狀態

def _prompt_id():
    try:
        from server import PromptServer
        return getattr(PromptServer.instance, "last_prompt_id", None)
    except Exception:
        return None


def act_counters():
    """「LoRA 作用在 activation 上」的取樣（每次 apply_model）取得這次的計數器 dict；prompt 換了就重新開始記。
    lora_layers 由量化 Linear 的勾子在每個真的這樣算的層加一。"""
    global _LAST_ACT
    pid = _prompt_id()
    with _LOCK:
        if _LAST_ACT is None or _LAST_ACT["prompt_id"] != pid:
            _LAST_ACT = {"prompt_id": pid, "started": _now(), "model_calls": 0, "lora_layers": 0}
        _LAST_ACT["model_calls"] += 1
        _LAST_ACT["updated"] = _now()
        return _LAST_ACT


def lowp_counters(model_call=True):
    """「up@down 用 LoRA 的型別」的計數器 dict；prompt 換了就重新開始記。節點的 wrapper 每次 apply_model 取一次
    （model_calls 加一）；沒有節點時 lora_diff 每次自己取（model_call=False）。
    lowp／f32／off 由 lora_patch.lora_diff 每次加一（f32＝型別不合、照原本的 f32 算；off＝節點或全域設定選了 f32，
    或預設是 f32）。"""
    global _LAST_LOWP
    pid = _prompt_id()
    with _LOCK:
        if _LAST_LOWP is None or _LAST_LOWP["prompt_id"] != pid:
            _LAST_LOWP = {"prompt_id": pid, "started": _now(), "model_calls": 0, "lowp": 0, "f32": 0, "off": 0}
        if model_call:
            _LAST_LOWP["model_calls"] += 1
            _LAST_LOWP["updated"] = _now()
        return _LAST_LOWP


def run_counters(fmt, attention, rot=0):
    """量化取樣時（每次 apply_model）取得這次的計數器 dict；prompt 換了就重新開始記。rot：節點的旋轉寬度（0＝off）。"""
    global _LAST_RUN
    pid = _prompt_id()
    key = _setting_text(fmt, attention, rot or "off")
    with _LOCK:
        if _LAST_RUN is None or _LAST_RUN["prompt_id"] != pid:
            _LAST_RUN = {"prompt_id": pid, "started": _now(), "configs": {}}
        c = _LAST_RUN["configs"].get(key)
        if c is None:
            c = _LAST_RUN["configs"][key] = {"model_calls": 0, "linear_quantized": 0, "linear_kept": 0,
                                             "linear_unsupported": 0}
        c["model_calls"] += 1
        _LAST_RUN["updated"] = _now()
    return c


def _not_installed(other="see the ComfyUI log"):
    """勾子沒裝時的說明：GPU 不能用 kernel 時寫原因（節點原樣傳回模型）。"""
    from . import hw
    if not hw.ok():
        return "not installed: GPU kernels unavailable (%s); the nodes pass the model through" % hw.reason()
    return "not installed (%s)" % other


def quant_linear_status():
    from . import quant_linear
    with _LOCK:
        run = copy.deepcopy(_LAST_RUN)
    hook = quant_linear.installed()
    rows = [["hook", "installed" if hook else _not_installed()]]
    if run:
        rows.append(["last quantized sampling", "prompt %s, %s – %s" % (run["prompt_id"] or "?", run["started"],
                                                                         run.get("updated", "?"))])
        for k, c in run["configs"].items():
            rows.append([k, "%d model calls; Linear: %d quantized, %d kept, %d unsupported shape"
                         % (c["model_calls"], c["linear_quantized"], c["linear_kept"], c["linear_unsupported"])])
    else:
        rows.append(["last quantized sampling", "none yet"])
    from ..frankenstein_core import hip                 # 只讀決定的結果，不載入 HIP（12-05）
    rows.append(["flush after each quantized Linear", hip.flush_mode_text()])
    return {"features": {"quantized_linear_hook": hook}, "last_quantized_run": run, "flush": hip.flush_mode(),
            "rows": rows}


def lora_act_status():
    from . import quant_linear
    with _LOCK:
        run = copy.deepcopy(_LAST_ACT)
    hook = quant_linear.installed()
    rows = [["hook", "installed" if hook else _not_installed()]]
    if run:
        rows.append(["last sampling with LoRA on activations", "prompt %s, %s – %s" % (run["prompt_id"] or "?", run["started"],
                                                                                        run.get("updated", "?"))])
        rows.append(["layers", "%d model calls; %d Linear calls with the LoRA on activations"
                     % (run["model_calls"], run["lora_layers"])])
    else:
        rows.append(["last sampling with LoRA on activations", "none yet"])
    return {"features": {"lora_act_hook": hook}, "last_lora_act_run": run, "rows": rows}


def lora_bf16_status():
    from . import lora_patch
    with _LOCK:
        run = copy.deepcopy(_LAST_LOWP)
    hook = lora_patch.installed()
    rows = [["fused LoRA", "installed" if hook else _not_installed("FRANKEN_GGUF_LORA=0, or see the ComfyUI log")],
            ["default", "bf16/f16 inputs (FRANKEN_LORA_BF16=0 makes it f32)" if LOWP_DEFAULT_ON
             else "f32 (FRANKEN_LORA_BF16=0)"]]
    if run:
        rows.append(["last sampling with LoRA up@down", "prompt %s, started %s" % (run["prompt_id"] or "?", run["started"])])
        rows.append(["up@down", "%d with bf16/f16 inputs; in f32: %d (LoRA not bf16/f16), %d (set to f32)"
                     % (run["lowp"], run["f32"], run["off"])])
    else:
        rows.append(["last sampling with LoRA up@down", "none yet"])
    return {"features": {"lora_bf16": hook}, "default": lowp_default(), "last_lora_bf16_run": run, "rows": rows}


def gguf_dequant_status():
    from . import gguf_patch, hw
    on = gguf_patch.installed()
    hw_ok, hw_reason = hw.check()
    if on:
        text = "on (GPU kernels, bit-identical to ComfyUI-GGUF)"
    elif not hw_ok:
        text = "off: GPU kernels unavailable (%s); this plugin works exactly like ComfyUI-GGUF" % hw_reason
    elif not _GGUF_NATIVE_ENABLED:
        text = "off (FRANKEN_GGUF_NATIVE=0)"
    else:
        text = "not installed (see the ComfyUI log)"
    rows = [["GPU kernels", ("available: " if hw_ok else "unavailable: ") + hw_reason], ["GGUF native dequant", text]]
    if OTHER_GGUF:
        rows.append(["GGUF loaders", "replaced by another ComfyUI-GGUF (%s): GGUF models load through it and this "
                     "plugin's GGUF kernels do not apply; remove or disable it" % ", ".join(OTHER_GGUF)])
    return {"features": {"gguf_native_dequant": on, "gpu_kernels": hw_ok, "other_gguf": list(OTHER_GGUF)}, "rows": rows}


def register(gguf_native_enabled=True):
    """把四個區段放進共用的登記處（ComfyUI-Frankenstein 的控制面讀它）。"""
    global _GGUF_NATIVE_ENABLED
    _GGUF_NATIVE_ENABLED = bool(gguf_native_enabled)
    reg = registry()
    reg.SECTIONS["quant_linear"] = {
        "title": "Quantized Linear (global)", "order": 10, "plugin": PLUGIN,
        "fields": copy.deepcopy(FIELDS), "note": NOTE,
        "on_prompt": on_prompt, "status": quant_linear_status,
    }
    reg.SECTIONS["lora_act"] = {
        "title": "LoRA on activations (global)", "order": 15, "plugin": PLUGIN,
        "fields": copy.deepcopy(LORA_FIELDS), "note": LORA_NOTE,
        "on_prompt": lora_on_prompt, "status": lora_act_status,
    }
    lowp_fields = copy.deepcopy(LOWP_FIELDS)
    lowp_fields[0]["default"] = lowp_default()
    reg.SECTIONS["lora_bf16"] = {
        "title": "LoRA up@down in bf16 (global)", "order": 16, "plugin": PLUGIN,
        "fields": lowp_fields, "note": LOWP_NOTE,
        "on_prompt": lowp_on_prompt, "status": lora_bf16_status,
    }
    reg.SECTIONS["gguf_dequant"] = {
        "title": "GGUF native dequant", "order": 20, "plugin": PLUGIN,
        "fields": [], "note": "Environment variable FRANKEN_GGUF_NATIVE=0 turns it off (read at startup).",
        "status": gguf_dequant_status,
    }
    return True
