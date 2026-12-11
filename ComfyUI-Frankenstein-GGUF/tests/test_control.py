# test_control.py - frankenstein_comfy.control（控制面的 quant_linear、gguf_dequant 區段）的檢查，不用 GPU、不用 ComfyUI
# 本檔由 Claude（AI）撰寫，2026-12-02。用法（ComfyUI 的 python，-B 不寫 .pyc）：
#   python -B tests\test_control.py [--workflows <API 格式工作流的目錄>]
# 1. insert_nodes：在吃 MODEL、不輸出 MODEL 的節點前插入 FrankenQuantLinear；同一個來源共用；工作流裡有節點的模型不插。
# 2. 選項和 quant_linear、LoRA on activations 節點一致。
# 3. on_prompt（區段）：設定 fp8 時插入；工作流的節點優先；off 時不動；ComfyUI-GGUF 沒載入時不插；部分設定補預設值。
# 4. lora_on_prompt（lora_act 區段，12-03）：同上；和量化 Linear 一起開時兩個節點都插。
# 5. 計數器：量化取樣、LoRA 作用在 activation 上的取樣；prompt 換了重新記；act_wrapper 推入／移除計數器。
#    lowp_on_prompt（lora_bf16 區段，12-04；同日改成預設開：和預設不同的設定才插節點）與 lowp_wrapper／
#    lowp_off_wrapper 的計數器同上。
# 6. register：登記處（sys.modules["frankenstein_registry"]）的區段、狀態可轉成 JSON。
# 7. tag_roles（12-06）：模型的輸出層（final_layer、head、proj_out…）的 Linear 角色是 head、不論設定都維持原精度；
#    名稱對不上時，不在重複區塊裡的 Linear 全部當 head。模組樹照 Wan（VACE）、H3 的 GGUF 與 ComfyUI 其他模型的名稱。
# 控制面本身（設定檔、HTTP API、單次不套用）的檢查在 ComfyUI-Frankenstein 的 tests\test_control.py。
import argparse
import copy
import json
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pkg = types.ModuleType("cfgg")                     # 不執行 __init__.py（那是 ComfyUI 的進入點）
pkg.__path__ = [ROOT]
sys.modules["cfgg"] = pkg

# ComfyUI 的 server.PromptServer 的替身（計數器用 last_prompt_id）
server_stub = types.ModuleType("server")


class _PS:
    last_prompt_id = None


server_stub.PromptServer = types.SimpleNamespace(instance=_PS())
sys.modules["server"] = server_stub

from cfgg.frankenstein_comfy import control  # noqa: E402
from cfgg.frankenstein_comfy import quant_linear  # noqa: E402
from cfgg.frankenstein_comfy import lora_patch  # noqa: E402
from cfgg.frankenstein_comfy import hw  # noqa: E402
from cfgg.frankenstein_comfy import rotation  # noqa: E402

hw._STATE = (True, "set by test_control")          # 不碰 GPU：狀態照「kernel 可以用」顯示（不能用的情況在 test_standalone）

# 節點資訊的替身：(MODEL 型別的輸入, 輸出有沒有 MODEL)
CLASSES = {
    "KSampler": (["model"], False), "BasicGuider": (["model"], False), "BasicScheduler": (["model"], False),
    "CFGGuider": (["model"], False),
    "UnetLoaderGGUF": ([], True), "H3ModelLoaderAny": ([], True), "CheckpointLoaderSimple": ([], True),
    "LoraLoaderModelOnly": (["model"], True), "ModelSamplingSD3": (["model"], True),
    "FrankenQuantLinear": (["model"], True), "FrankenGGUFTorchDequant": (["model"], True),
    "FrankenLoraAct": (["model"], True), "FrankenLoraLowp": (["model"], True),
}
fails = 0


def info(ct):
    return CLASSES.get(ct, ([], False))


def check(name, ok, detail=""):
    global fails
    print("%-64s %s %s" % (name, "OK" if ok else "FAIL", detail))
    if not ok:
        fails += 1


def consumers_of(prompt, nid):
    return sorted(k for k, v in prompt.items() for x in v.get("inputs", {}).values()
                  if isinstance(x, list) and len(x) == 2 and x[0] == nid)


def has_node(prompt):
    return any(v.get("class_type") == "FrankenQuantLinear" for v in prompt.values())


def test_insert(wf):
    p = wf("wan.json")
    ids = control.insert_nodes(p, "fp8", "keep q,k", info)
    check("wan: one node before KSampler", len(ids) == 1 and p["20"]["inputs"]["model"] == [ids[0], 0], str(ids))
    check("wan: inserted node reads the GGUF loader", ids and p[ids[0]]["inputs"]["model"] == ["16", 0]
          and p[ids[0]]["inputs"]["format"] == "fp8" and p[ids[0]]["inputs"]["attention"] == "keep q,k"
          and p[ids[0]]["inputs"]["rotation"] == "128")
    check("wan: loader has a single consumer (the inserted node)", consumers_of(p, "16") == ids)

    p = wf("h3.json")
    ids = control.insert_nodes(p, "int8", "quantize", info, rotation="256")
    check("h3: inserted node carries the rotation", ids and p[ids[0]]["inputs"]["rotation"] == "256")
    check("h3: one shared node for BasicGuider and BasicScheduler",
          len(ids) == 1 and p["13"]["inputs"]["model"] == [ids[0], 0] and p["18"]["inputs"]["model"] == [ids[0], 0], str(ids))
    check("h3: inserted after the LoRA", ids and p[ids[0]]["inputs"]["model"] == ["26", 0])
    check("h3: LoRA still reads the loader", p["26"]["inputs"]["model"] == ["30", 0])

    for name in ("wan_fp8.json", "h3_int8_qk.json"):
        p = wf(name)
        before = copy.deepcopy(p)
        ids = control.insert_nodes(p, "int8", "quantize", info)
        check("%s: node in workflow -> nothing inserted" % name, ids == [] and p == before)
    p = wf("wan_fp8.json")
    p["90"]["inputs"]["format"] = "off"
    before = copy.deepcopy(p)
    check("node with format=off still overrides", control.insert_nodes(p, "fp8", "quantize", info) == [] and p == before)

    p = wf("h3.json")                                  # 節點在 LoRA 前面（上游）也算
    p["90"] = {"class_type": "FrankenQuantLinear", "inputs": {"model": ["30", 0], "format": "fp8", "attention": "quantize"}}
    p["26"]["inputs"]["model"] = ["90", 0]
    check("node upstream of the LoRA overrides", control.insert_nodes(p, "int8", "quantize", info) == [])

    p = {"1": {"class_type": "UnetLoaderGGUF", "inputs": {}}, "2": {"class_type": "UnetLoaderGGUF", "inputs": {}},
         "3": {"class_type": "KSampler", "inputs": {"model": ["1", 0]}},
         "4": {"class_type": "KSampler", "inputs": {"model": ["2", 0]}},
         "5": {"class_type": "FrankenQuantLinear", "inputs": {"model": ["2", 0], "format": "off", "attention": "quantize"}},
         "6": {"class_type": "KSampler", "inputs": {"model": ["5", 0]}}}
    ids = control.insert_nodes(p, "fp8", "quantize", info)
    check("two models: only the model without a node gets one",
          ids == ["franken_global_1_0"] and p["3"]["inputs"]["model"] == [ids[0], 0]
          and p["4"]["inputs"]["model"] == ["2", 0] and p["6"]["inputs"]["model"] == ["5", 0], str(ids))
    p = {"1:2": {"class_type": "UnetLoaderGGUF", "inputs": {}}, "3": {"class_type": "KSampler", "inputs": {"model": ["1:2", 0]}}}
    ids = control.insert_nodes(p, "fp8", "quantize", info)
    check("subgraph-style id gets a colon-free new id", ids == ["franken_global_1_2_0"], str(ids))


def test_choices():
    check("choices match quant_linear", list(control.ATTENTION_CHOICES) == list(quant_linear.ATTENTION)
          and list(control.FORMAT_CHOICES) == ["off"] + list(quant_linear.FORMATS))
    check("rotation choices: off + rotation.BLOCKS",
          list(control.ROTATION_CHOICES) == ["off"] + [str(b) for b in rotation.BLOCKS])
    check("defaults: off; when on, keep o + rotation 128 (12-07)",
          control.DEFAULTS == {"format": "off", "attention": "keep o", "rotation": "128"})
    check("lora_act choices match the node", sorted(control.LORA_CHOICES) == sorted(lora_patch.ACT_MODES))
    check("lora_act default: merged into weights", control.LORA_DEFAULTS == {"lora": "merged into weights"})
    check("lora_bf16 choices match the node", sorted(control.LOWP_CHOICES) == sorted(lora_patch.LOWP_MODES))
    check("lora_bf16 default: bf16/f16 inputs (FRANKEN_LORA_BF16 not set)",
          control.LOWP_DEFAULT_ON and control.lowp_default() == "bf16/f16 inputs"
          and control.LOWP_FIELDS[0]["default"] == "bf16/f16 inputs")


def test_on_prompt(wf):
    control._class_info = info
    real_install = quant_linear.install
    quant_linear.install = lambda: True
    try:
        p = wf("wan.json")
        r = control.on_prompt(p, {"format": "fp8", "attention": "keep q,k"}, {})
        check("on_prompt: fp8 -> node inserted", has_node(p) and r["result"].startswith("applied")
              and len(r["inserted"]) == 1 and r["global"] == {"format": "fp8", "attention": "keep q,k", "rotation": "128"})
        check("on_prompt: rows for the page", isinstance(r["rows"], list) and r["rows"][0] == ["global setting", "fp8, attention=keep q,k"])
        p = wf("wan.json")
        r = control.on_prompt(p, {"format": "int8"}, {})
        check("on_prompt: partial settings -> defaults for the rest",
              r["global"] == {"format": "int8", "attention": "keep o", "rotation": "128"}
              and p[r["inserted"][0]]["inputs"]["attention"] == "keep o" and p[r["inserted"][0]]["inputs"]["rotation"] == "128")
        check("on_prompt: int8 row shows the rotation", r["rows"][0] == ["global setting", "int8, attention=keep o, rotation=128"])
        p = wf("wan.json")
        r = control.on_prompt(p, {"format": "int8", "rotation": "off"}, {})
        check("on_prompt: rotation off -> inserted node has rotation off", p[r["inserted"][0]]["inputs"]["rotation"] == "off")
        p = wf("wan_fp8.json")
        before = copy.deepcopy(p)
        r = control.on_prompt(p, {"format": "int8", "attention": "quantize"}, {})
        check("on_prompt: workflow node takes precedence", p == before and r["inserted"] == []
              and r["workflow_nodes"] == [{"id": "90", "format": "fp8", "attention": "quantize", "rotation": None}]
              and "precedence" in r["result"])
        p = wf("wan.json")
        before = copy.deepcopy(p)
        r = control.on_prompt(p, {"format": "off", "attention": "quantize"}, {})
        check("on_prompt: off -> prompt untouched", p == before and r["result"] == "global setting is off")
        quant_linear.install = lambda: False
        p = wf("wan.json")
        r = control.on_prompt(p, {"format": "fp8", "attention": "quantize"}, {})
        check("on_prompt: ComfyUI-GGUF missing -> not applied", p == before and r["result"].startswith("not applied"))
        r = control.on_prompt(wf("wan.json"), None, {})
        check("on_prompt: no settings -> defaults (off)", r["result"] == "global setting is off")
    finally:
        quant_linear.install = real_install


def nodes_of(prompt, ct):
    return [k for k, v in prompt.items() if v.get("class_type") == ct]


def test_lora_on_prompt(wf):
    control._class_info = info
    real_install = quant_linear.install
    quant_linear.install = lambda: True
    try:
        p = wf("h3.json")
        r = control.lora_on_prompt(p, {"lora": "on activations"}, {})
        ids = r["inserted"]
        check("lora_act: on -> one shared node after the LoRA", len(ids) == 1 and r["result"].startswith("applied")
              and p[ids[0]]["class_type"] == "FrankenLoraAct" and p[ids[0]]["inputs"] == {"model": ["26", 0], "lora": "on activations"}
              and p["13"]["inputs"]["model"] == [ids[0], 0] and p["18"]["inputs"]["model"] == [ids[0], 0], str(ids))
        check("lora_act: new id tagged lora_act", ids == ["franken_lora_act_26_0"], str(ids))
        check("lora_act: rows", r["rows"][0] == ["global setting", "on activations"] and r["rows"][1] == ["workflow's own nodes", "none"])
        for name in ("h3_lact.json", "h3_fp8_lact.json"):
            p = wf(name)
            before = copy.deepcopy(p)
            r = control.lora_on_prompt(p, {"lora": "on activations"}, {})
            check("lora_act: %s node takes precedence" % name, p == before and r["inserted"] == []
                  and "precedence" in r["result"] and r["workflow_nodes"][0]["lora"] == "on activations")
        p = wf("h3_lact.json")
        p["31"]["inputs"]["lora"] = "merged into weights"
        before = copy.deepcopy(p)
        r = control.lora_on_prompt(p, {"lora": "on activations"}, {})
        check("lora_act: node with merged into weights still overrides", p == before and r["inserted"] == [])
        p = wf("h3.json")
        before = copy.deepcopy(p)
        r = control.lora_on_prompt(p, {"lora": "merged into weights"}, {})
        check("lora_act: off -> prompt untouched", p == before and r["result"] == "global setting is off")
        r = control.lora_on_prompt(p, None, {})
        check("lora_act: no settings -> defaults (off)", p == before and r["result"] == "global setting is off"
              and r["global"] == {"lora": "merged into weights"})
        # 量化 Linear 也開著：控制面依 order 先呼叫 quant_linear（10）、再 lora_act（15）
        p = wf("h3.json")
        rq = control.on_prompt(p, {"format": "fp8", "attention": "quantize"}, {})
        rl = control.lora_on_prompt(p, {"lora": "on activations"}, {})
        q, l = rq["inserted"], rl["inserted"]
        check("lora_act + quant_linear: both inserted, chained", len(q) == 1 and len(l) == 1
              and p[q[0]]["inputs"]["model"] == ["26", 0] and p[l[0]]["inputs"]["model"] == [q[0], 0]
              and p["13"]["inputs"]["model"] == [l[0], 0] and p["18"]["inputs"]["model"] == [l[0], 0], "%s %s" % (q, l))
        p = wf("h3_fp8_lact.json")                     # 工作流有兩個節點：兩個全域設定都不插
        before = copy.deepcopy(p)
        rq = control.on_prompt(p, {"format": "int8", "attention": "quantize"}, {})
        rl = control.lora_on_prompt(p, {"lora": "on activations"}, {})
        check("lora_act + quant_linear: workflow nodes take precedence for both", p == before
              and rq["inserted"] == [] and rl["inserted"] == [])
        p = wf("wan.json")                             # 沒有 LoRA 的模型也插（沒有 LoRA 的層照原本的路徑，計數器看得到）
        r = control.lora_on_prompt(p, {"lora": "on activations"}, {})
        check("lora_act: wan (no LoRA) -> node inserted before KSampler", len(r["inserted"]) == 1
              and p["20"]["inputs"]["model"] == [r["inserted"][0], 0])
        quant_linear.install = lambda: False
        p = wf("h3.json")
        before = copy.deepcopy(p)
        r = control.lora_on_prompt(p, {"lora": "on activations"}, {})
        check("lora_act: ComfyUI-GGUF missing -> not applied", p == before and r["result"].startswith("not applied"))
    finally:
        quant_linear.install = real_install


def test_lowp_on_prompt(wf):
    control._class_info = info
    # 預設開：設成 f32 才插節點（關掉）
    p = wf("h3.json")
    r = control.lowp_on_prompt(p, {"up_down": "f32"}, {})
    ids = r["inserted"]
    check("lora_bf16: f32 (not the default) -> one shared node after the LoRA", len(ids) == 1
          and r["result"].startswith("applied") and p[ids[0]]["class_type"] == "FrankenLoraLowp"
          and p[ids[0]]["inputs"] == {"model": ["26", 0], "up_down": "f32"}
          and p["13"]["inputs"]["model"] == [ids[0], 0] and p["18"]["inputs"]["model"] == [ids[0], 0], str(ids))
    check("lora_bf16: new id tagged lora_bf16", ids == ["franken_lora_bf16_26_0"], str(ids))
    check("lora_bf16: rows", r["rows"][0] == ["global setting", "f32"] and r["rows"][1] == ["workflow's own nodes", "none"]
          and r["default"] == "bf16/f16 inputs")
    for v in ("bf16/f16 inputs", "f32"):
        p = wf("h3.json")
        p["90"] = {"class_type": "FrankenLoraLowp", "inputs": {"model": ["26", 0], "up_down": v}}
        p["13"]["inputs"]["model"] = ["90", 0]
        p["18"]["inputs"]["model"] = ["90", 0]
        before = copy.deepcopy(p)
        r = control.lowp_on_prompt(p, {"up_down": "f32"}, {})
        check("lora_bf16: workflow node (%s) takes precedence" % v, p == before and r["inserted"] == []
              and "precedence" in r["result"] and r["workflow_nodes"] == [{"id": "90", "up_down": v}])
    p = wf("h3.json")
    before = copy.deepcopy(p)
    r = control.lowp_on_prompt(p, {"up_down": "bf16/f16 inputs"}, {})
    check("lora_bf16: setting = default -> prompt untouched", p == before and r["inserted"] == []
          and r["result"].startswith("global setting is the default"))
    r = control.lowp_on_prompt(p, None, {})
    check("lora_bf16: no settings -> default, untouched", p == before and r["global"] == {"up_down": "bf16/f16 inputs"}
          and r["result"].startswith("global setting is the default"))
    # FRANKEN_LORA_BF16=0（預設 f32）：反過來，bf16/f16 inputs 才插
    control.LOWP_DEFAULT_ON = False
    try:
        p = wf("h3.json")
        r = control.lowp_on_prompt(p, {"up_down": "bf16/f16 inputs"}, {})
        ids = r["inserted"]
        check("lora_bf16 (default f32): bf16 -> node inserted", len(ids) == 1
              and p[ids[0]]["inputs"]["up_down"] == "bf16/f16 inputs" and r["default"] == "f32", str(ids))
        p = wf("h3.json")
        before = copy.deepcopy(p)
        r = control.lowp_on_prompt(p, None, {})
        check("lora_bf16 (default f32): no settings -> untouched", p == before and r["global"] == {"up_down": "f32"})
    finally:
        control.LOWP_DEFAULT_ON = True
    # lora_act 也開著：控制面依 order 先呼叫 lora_act（15）、再 lora_bf16（16）
    real_install = quant_linear.install
    quant_linear.install = lambda: True
    try:
        p = wf("h3.json")
        rl = control.lora_on_prompt(p, {"lora": "on activations"}, {})
        rb = control.lowp_on_prompt(p, {"up_down": "f32"}, {})
        a, b = rl["inserted"], rb["inserted"]
        check("lora_bf16 + lora_act: both inserted, chained", len(a) == 1 and len(b) == 1
              and p[a[0]]["inputs"]["model"] == ["26", 0] and p[b[0]]["inputs"]["model"] == [a[0], 0]
              and p["13"]["inputs"]["model"] == [b[0], 0], "%s %s" % (a, b))
    finally:
        quant_linear.install = real_install


def test_lowp_counters():
    server_stub.PromptServer.instance.last_prompt_id = "b1"
    seen = []

    def executor(*args, **kwargs):
        on, c = lora_patch._LOWP[-1]
        seen.append((on, c is control._LAST_LOWP, args, kwargs))
        c["lowp"] += 4                  # lora_diff 每次加一
        c["f32"] += 1
        return "out"

    out = lora_patch.lowp_wrapper(executor, 1, k=2)
    lora_patch.lowp_wrapper(executor)
    check("lowp_wrapper: (on, counter) pushed during apply_model, popped after", out == "out" and not lora_patch._LOWP
          and seen[0] == (True, True, (1,), {"k": 2}))
    c = control._LAST_LOWP
    check("lowp counters: same prompt accumulates", c["prompt_id"] == "b1" and c["model_calls"] == 2
          and c["lowp"] == 8 and c["f32"] == 2 and c["off"] == 0)
    lora_patch.lowp_off_wrapper(executor)
    check("lowp_off_wrapper: pushes off", seen[-1][0] is False and control._LAST_LOWP["model_calls"] == 3)
    c2 = control.lowp_counters(model_call=False)
    check("lowp counters without a node: same dict, model_calls unchanged", c2 is c and c["model_calls"] == 3)
    server_stub.PromptServer.instance.last_prompt_id = "b2"
    lora_patch.lowp_wrapper(executor)
    check("lowp counters: new prompt starts over", control._LAST_LOWP["prompt_id"] == "b2"
          and control._LAST_LOWP["model_calls"] == 1 and control._LAST_LOWP["lowp"] == 4)

    def boom(*a, **k):
        raise ValueError("x")
    for w in (lora_patch.lowp_wrapper, lora_patch.lowp_off_wrapper):
        try:
            w(boom)
        except ValueError:
            pass
    check("lowp wrappers: popped after an exception", not lora_patch._LOWP)


def test_act_counters():
    server_stub.PromptServer.instance.last_prompt_id = "a1"
    seen = []

    def executor(*args, **kwargs):
        seen.append((lora_patch.act_active(), lora_patch._ACT[-1] is control._LAST_ACT, args, kwargs))
        lora_patch._ACT[-1]["lora_layers"] += 3          # 勾子在每個改算 activation 的層加一
        return "out"

    out = lora_patch.act_wrapper(executor, 1, k=2)
    lora_patch.act_wrapper(executor)
    check("act_wrapper: counter pushed during apply_model, popped after", out == "out" and not lora_patch._ACT
          and seen[0] == (True, True, (1,), {"k": 2}) and not lora_patch.act_active())
    a = control._LAST_ACT
    check("act counters: same prompt accumulates", a["prompt_id"] == "a1" and a["model_calls"] == 2 and a["lora_layers"] == 6)
    server_stub.PromptServer.instance.last_prompt_id = "a2"
    lora_patch.act_wrapper(executor)
    check("act counters: new prompt starts over", control._LAST_ACT["prompt_id"] == "a2"
          and control._LAST_ACT["model_calls"] == 1 and control._LAST_ACT["lora_layers"] == 3)

    def boom(*a, **k):
        raise ValueError("x")
    try:
        lora_patch.act_wrapper(boom)
    except ValueError:
        pass
    check("act_wrapper: popped after an exception", not lora_patch._ACT)


def test_counters():
    server_stub.PromptServer.instance.last_prompt_id = "p1"
    c = control.run_counters("fp8", "quantize")
    c["linear_quantized"] += 5
    c2 = control.run_counters("fp8", "quantize")
    control.run_counters("int8", "keep q,k")
    control.run_counters("int8", "keep o", 128)
    r = control._LAST_RUN
    check("counters: same prompt and config share one counter", c is c2 and c["model_calls"] == 2 and c["linear_quantized"] == 5)
    check("counters: three configs in one prompt", r["prompt_id"] == "p1" and sorted(r["configs"]) ==
          ["fp8, attention=quantize", "int8, attention=keep o, rotation=128", "int8, attention=keep q,k, rotation=off"],
          str(sorted(r["configs"])))
    server_stub.PromptServer.instance.last_prompt_id = "p2"
    control.run_counters("fp8", "quantize")
    check("counters: new prompt starts over", control._LAST_RUN["prompt_id"] == "p2"
          and control._LAST_RUN["configs"]["fp8, attention=quantize"]["model_calls"] == 1)


def test_register():
    sys.modules.pop("frankenstein_registry", None)
    control.register(gguf_native_enabled=False)
    reg = sys.modules.get("frankenstein_registry")
    check("register: registry created", reg is not None
          and set(reg.SECTIONS) == {"quant_linear", "lora_act", "lora_bf16", "gguf_dequant"})
    q = reg.SECTIONS["quant_linear"]
    check("register: quant_linear fields", [f["key"] for f in q["fields"]] == ["format", "attention", "rotation"]
          and q["fields"][0]["choices"] == ["off", "fp8", "int8"] and q["fields"][0]["default"] == "off"
          and callable(q["on_prompt"]) and callable(q["status"]))
    st = q["status"]()
    check("register: quant_linear status", st["features"] == {"quantized_linear_hook": False}
          and st["last_quantized_run"]["prompt_id"] == "p2" and json.dumps(st) and st["rows"])
    la = reg.SECTIONS["lora_act"]
    check("register: lora_act fields", [f["key"] for f in la["fields"]] == ["lora"] and la["order"] == 15
          and la["fields"][0]["choices"] == ["merged into weights", "on activations"]
          and la["fields"][0]["default"] == "merged into weights" and callable(la["on_prompt"]) and callable(la["status"]))
    st = la["status"]()
    check("register: lora_act status", st["features"] == {"lora_act_hook": False}
          and st["last_lora_act_run"]["prompt_id"] == "a2" and json.dumps(st) and len(st["rows"]) == 3)
    lb = reg.SECTIONS["lora_bf16"]
    check("register: lora_bf16 fields", [f["key"] for f in lb["fields"]] == ["up_down"] and lb["order"] == 16
          and lb["fields"][0]["choices"] == ["f32", "bf16/f16 inputs"] and lb["fields"][0]["default"] == "bf16/f16 inputs"
          and callable(lb["on_prompt"]) and callable(lb["status"]))
    st = lb["status"]()
    check("register: lora_bf16 status", st["features"] == {"lora_bf16": False} and st["default"] == "bf16/f16 inputs"
          and st["last_lora_bf16_run"]["prompt_id"] == "b2" and json.dumps(st) and len(st["rows"]) == 4)
    st = reg.SECTIONS["gguf_dequant"]["status"]()
    check("register: gguf_dequant status (env off)",
          st["features"] == {"gguf_native_dequant": False, "gpu_kernels": True, "other_gguf": []}
          and st["rows"][0] == ["GPU kernels", "available: set by test_control"]
          and "FRANKEN_GGUF_NATIVE=0" in st["rows"][1][1] and len(st["rows"]) == 2)
    control.OTHER_GGUF[:] = ["x.ComfyUI-GGUF.nodes"]       # 另外裝的 ComfyUI-GGUF 蓋掉載入節點（12-06）
    st = reg.SECTIONS["gguf_dequant"]["status"]()
    check("register: gguf_dequant status (another ComfyUI-GGUF)", st["features"]["other_gguf"] == ["x.ComfyUI-GGUF.nodes"]
          and st["rows"][2][0] == "GGUF loaders" and "x.ComfyUI-GGUF.nodes" in st["rows"][2][1] and json.dumps(st))
    control.OTHER_GGUF[:] = []
    keep = types.ModuleType("frankenstein_registry")       # 已經有登記處（另一個插件先建立）時沿用
    keep.SECTIONS = {"other": {"title": "x"}}
    sys.modules["frankenstein_registry"] = keep
    control.register()
    check("register: existing registry reused", sys.modules["frankenstein_registry"] is keep
          and set(keep.SECTIONS) == {"other", "quant_linear", "lora_act", "lora_bf16", "gguf_dequant"})


def build_model(names, convs=()):
    """Linear 的名稱清單 → 模組樹（數字的一段：上層名稱以 blocks／layers 結尾是 ModuleList，否則 Sequential）。
    convs：放 Conv2d 的名稱（不是 Linear）。"""
    import torch
    root = torch.nn.Module()
    for name, leaf in [(n, "lin") for n in names] + [(n, "conv") for n in convs]:
        parts = name.split(".")
        cur, path = root, []
        for i, p in enumerate(parts):
            path.append(p)
            if p in cur._modules:
                cur = cur._modules[p]
                continue
            if i == len(parts) - 1:
                child = torch.nn.Linear(2, 2) if leaf == "lin" else torch.nn.Conv2d(1, 1, 1)
            elif parts[i + 1].isdigit():
                child = torch.nn.ModuleList() if p.endswith(("blocks", "layers")) else torch.nn.Sequential()
            else:
                child = torch.nn.Module()
            cur.add_module(p, child)
            cur = child
    return root


def roles_of(model):
    return {n: m._franken_role for n, m in model.named_modules() if hasattr(m, "_franken_role")}


def test_head_roles():
    check("head: ComfyUI-GGUF not loaded in this test (roles on torch.nn.Linear)", quant_linear._find_gguf_ops() is None)
    # Wan（VACE）：輸出層 head.head（這個 GGUF 是 F16）；VACE 區塊比 head 晚登記
    wan = build_model(["text_embedding.0", "text_embedding.2", "time_embedding.0", "time_embedding.2",
                       "time_projection.1", "blocks.0.self_attn.q", "blocks.0.self_attn.o", "blocks.0.cross_attn.k",
                       "blocks.0.ffn.0", "blocks.1.ffn.2", "head.head", "img_emb.proj.1",
                       "vace_blocks.0.before_proj", "vace_blocks.0.self_attn.v", "vace_blocks.0.after_proj"])
    counts = quant_linear.tag_roles(wan)
    r = roles_of(wan)
    check("head: wan -> head.head only", [n for n, v in r.items() if v == "head"] == ["head.head"] and counts["head"] == 1,
          str(counts))
    check("head: wan attention roles unchanged", r["blocks.0.self_attn.q"] == "q" and r["blocks.0.cross_attn.k"] == "k"
          and r["vace_blocks.0.self_attn.v"] == "v" and r["time_projection.1"] is None and r["img_emb.proj.1"] is None)
    # H3：輸出層 final_layer（adaln_proj.linear、video_out、audio_out）；condition_proj 等輸入側的投影照舊
    h3 = build_model(["video_patch_proj", "audio_patch_proj", "condition_proj", "time_embedder.mlp.0",
                      "token_refiner.blocks.0.attn.qkv_proj", "blocks.0.attn.qkv_proj", "blocks.0.attn.o_proj",
                      "blocks.0.mlp.fc1", "final_layer.adaln_proj.linear", "final_layer.video_out",
                      "final_layer.audio_out"])
    quant_linear.tag_roles(h3)
    r = roles_of(h3)
    check("head: h3 -> final_layer.*", sorted(n for n, v in r.items() if v == "head") ==
          ["final_layer.adaln_proj.linear", "final_layer.audio_out", "final_layer.video_out"])
    check("head: h3 other roles unchanged", r["condition_proj"] is None and r["video_patch_proj"] is None
          and r["blocks.0.attn.qkv_proj"] == "qkv" and r["token_refiner.blocks.0.attn.qkv_proj"] == "qkv"
          and r["blocks.0.attn.o_proj"] == "o")
    # Flux 類：final_layer；time_in.out_layer 不是直接子模組，不算
    flux = build_model(["img_in", "txt_in", "time_in.in_layer", "time_in.out_layer", "double_blocks.0.img_attn.qkv",
                        "single_blocks.0.linear1", "final_layer.linear", "final_layer.adaLN_modulation.1"])
    quant_linear.tag_roles(flux)
    r = roles_of(flux)
    check("head: flux-like -> final_layer.*, not time_in.out_layer", sorted(n for n, v in r.items() if v == "head") ==
          ["final_layer.adaLN_modulation.1", "final_layer.linear"] and r["time_in.out_layer"] is None)
    # 直接子模組本身是 Linear（proj_out）、norm_out 裡的 Linear；krea2 的 last；ernie 的 final_linear
    qwen = build_model(["img_in", "transformer_blocks.0.attn.to_q", "norm_out.linear", "proj_out"])
    quant_linear.tag_roles(qwen)
    r = roles_of(qwen)
    check("head: proj_out / norm_out", sorted(n for n, v in r.items() if v == "head") == ["norm_out.linear", "proj_out"]
          and r["transformer_blocks.0.attn.to_q"] == "q")
    other = build_model(["x_embedder", "layers.0.attention.qkv", "last.linear", "final_linear"])
    quant_linear.tag_roles(other)
    r = roles_of(other)
    check("head: last / final_linear", sorted(n for n, v in r.items() if v == "head") == ["final_linear", "last.linear"])
    # 名稱對不上：不在 ModuleList 裡的 Linear 全部當 head（保守）
    odd = build_model(["model_in", "blocks.0.attn.q", "blocks.0.mlp.fc", "to_pixels"])
    counts = quant_linear.tag_roles(odd)
    r = roles_of(odd)
    check("head: no name match -> fallback keeps non-block layers", sorted(n for n, v in r.items() if v == "head") ==
          ["model_in", "to_pixels"] and r["blocks.0.attn.q"] == "q" and r["blocks.0.mlp.fc"] is None, str(counts))
    # UNet 類：輸出層 out 是卷積（沒有 Linear）→ 保守處理
    unet = build_model(["time_embed.0", "input_blocks.1.1.transformer_blocks.0.attn1.to_q"], convs=["out.2"])
    quant_linear.tag_roles(unet)
    r = roles_of(unet)
    check("head: conv output layer -> fallback", r["time_embed.0"] == "head"
          and r["input_blocks.1.1.transformer_blocks.0.attn1.to_q"] == "q")
    # 作用中的設定：每個 attention 選項都保留 head；呼叫完移除
    real = control.run_counters
    control.run_counters = lambda *a: {"model_calls": 1, "linear_quantized": 0, "linear_kept": 0,
                                       "linear_unsupported": 0}
    try:
        seen = {}
        for att in quant_linear.ATTENTION:
            quant_linear.wrapper("fp8", att)(lambda: seen.__setitem__(att, quant_linear._ACTIVE[-1][1]))
        check("head: kept under every attention option", all("head" in k and quant_linear.ATTENTION[a] <= k
                                                             for a, k in seen.items()) and len(seen) == len(control.ATTENTION_CHOICES)
              and not quant_linear._ACTIVE)
    finally:
        control.run_counters = real


def test_rotation_setting():
    """12-07：量化 Linear 節點的 rotation 帶在作用中的設定裡；「int8 Hadamard rotation」節點優先；只對 int8。"""
    real = control.run_counters
    control.run_counters = lambda *a: {"model_calls": 1, "linear_quantized": 0, "linear_kept": 0,
                                       "linear_unsupported": 0}
    try:
        got = []
        quant_linear.wrapper("int8", "keep o", 128)(lambda: got.append(quant_linear._ACTIVE[-1][3]))
        quant_linear.wrapper("int8", "keep o", 0)(lambda: got.append(quant_linear._ACTIVE[-1][3]))
        quant_linear.wrapper("fp8", "keep o", 128)(lambda: got.append(quant_linear._ACTIVE[-1][3]))
        check("rotation: carried in the active setting (int8 128, int8 off, fp8 -> 0)", got == [128, 0, 0], str(got))
        check("rotation: popped afterwards", not quant_linear._ACTIVE)
        try:
            quant_linear.wrapper("int8", "keep o", 512)
            bad = False
        except ValueError:
            bad = True
        check("rotation: width 512 refused", bad)
        check("rotation: _rot_for int8 / fp8 / off", quant_linear._rot_for("int8", 128) == 128
              and quant_linear._rot_for("fp8", 128) == 0 and quant_linear._rot_for("int8", 0) == 0)
        seen = []
        rotation.wrapper(256)(lambda: seen.append((quant_linear._rot_for("int8", 128), quant_linear._rot_for("int8", 0),
                                                   quant_linear._rot_for("fp8", 128))))
        check("rotation: the rotation node's width takes precedence (int8 only)", seen == [(256, 256, 0)], str(seen))
    finally:
        control.run_counters = real


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workflows", default=os.path.join(ROOT, "..", "..", "workflows"))
    args = ap.parse_args()
    wf = lambda n: json.load(open(os.path.join(args.workflows, n), encoding="utf-8"))  # noqa: E731
    test_insert(wf)
    test_choices()
    test_on_prompt(wf)
    test_lora_on_prompt(wf)
    test_lowp_on_prompt(wf)
    test_lowp_counters()
    test_act_counters()
    test_counters()
    test_register()
    test_head_roles()
    test_rotation_setting()
    print("FAILS:", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
