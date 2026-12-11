# test_control.py - frankenstein_comfy.control（控制面）與 web_api（/frankenstein/ 的 HTTP API）的檢查，不用 GPU、不用 ComfyUI
# 本檔由 Claude（AI）撰寫，2026-12-02。用法（ComfyUI 的 python，要有 aiohttp；-B 不寫 .pyc）：
#   python -B tests\test_control.py [--workflows <API 格式工作流的目錄>] [--gguf-repo <ComfyUI-Frankenstein-GGUF 的目錄>]
#          [--patches-repo <ComfyUI-Frankenstein-Patches 的目錄>]
# 1. 登記處與區段：排序、本插件的 prewarm 區段（2026-12-07 之前用 wan_vace，那個區段搬到 ComfyUI-Frankenstein-Patches）。
# 2. 設定：依註冊的區段檢查與合併、讀檔（不在、壞掉、值不合法）、寫檔、沒註冊的區段原樣保留、晚註冊的區段。
# 3. on_prompt：補 prompt_id、依序交給各區段、單次不套用、區段出錯時還原它的修改。
# 4. 狀態：區段的欄位與狀態、features 合併、出錯的區段。
# 5. HTTP API：讀、改、不合法的值、不是 JSON、狀態、網頁、轉址。
# 6. 和 ComfyUI-Frankenstein-GGUF 的區段一起（有那個 repo 時）：全域量化 Linear 插入節點、節點優先、單次不套用；
#    LoRA 作用在 activation 上（lora_act，12-03）和量化 Linear 一起開時兩個節點都插；lora_bf16（12-04）同理
#    （lora_bf16 預設開，設成 f32 才插節點；和預設相同時不插）。
# 7. 和 ComfyUI-Frankenstein-Patches 的區段一起（有那個 repo 時；2026-12-07 拆出）：七個區段的順序與插件名稱、attention 的
#    預設值與不合法的值、kernel＝off 時插入節點、和預設相同與單次不套用時不動、每個區段的狀態都讀得到。
import argparse
import asyncio
import copy
import importlib
import json
import os
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pkg = types.ModuleType("cfk")                      # 不執行 __init__.py（那是 ComfyUI 的進入點）
pkg.__path__ = [ROOT]
sys.modules["cfk"] = pkg

# ComfyUI 的 server.PromptServer 的替身
server_stub = types.ModuleType("server")


class _PS:
    last_prompt_id = None


server_stub.PromptServer = types.SimpleNamespace(instance=_PS())
sys.modules["server"] = server_stub

from cfk.frankenstein_comfy import control  # noqa: E402
from cfk.frankenstein_comfy import prewarm  # noqa: E402
from cfk.frankenstein_comfy import web_api  # noqa: E402

fails = 0
CALLS = []


def check(name, ok, detail=""):
    global fails
    print("%-64s %s %s" % (name, "OK" if ok else "FAIL", detail))
    if not ok:
        fails += 1


def fresh_registry():
    sys.modules.pop("frankenstein_registry", None)
    CALLS.clear()


def alpha_on_prompt(prompt, settings, info):
    CALLS.append(("alpha", dict(settings), info["prompt_id"]))
    if settings["mode"] != "off":
        prompt["alpha_node"] = {"class_type": "Alpha", "inputs": {"mode": settings["mode"]}}
        return {"result": "applied", "rows": [["mode", settings["mode"]]]}
    return {"result": "off"}


def broken_on_prompt(prompt, settings, info):
    CALLS.append(("broken",))
    prompt["half_done"] = {"class_type": "X", "inputs": {}}
    raise RuntimeError("boom")


def register_fakes():
    reg = control.registry()
    reg.SECTIONS["zeta"] = {"title": "Zeta (status only)", "order": 90, "plugin": "fake",
                            "status": lambda: {"features": {"zeta": True}, "rows": [["z", "1"]]}}
    reg.SECTIONS["alpha"] = {"title": "Alpha", "order": 10, "plugin": "fake", "note": "note",
                             "fields": [{"key": "mode", "label": "Mode", "choices": ["off", "a", "b"], "default": "off"},
                                        {"key": "level", "label": "Level", "choices": ["low", "high"], "default": "low"}],
                             "on_prompt": alpha_on_prompt,
                             "status": lambda: {"features": {"alpha": True}, "rows": [["a", "ok"]], "extra": {"n": 1}}}
    reg.SECTIONS["broken"] = {"title": "Broken", "order": 20, "plugin": "fake",
                              "on_prompt": broken_on_prompt, "status": lambda: 1 / 0}


def test_registry():
    fresh_registry()
    register_fakes()
    prewarm.register(False)
    check("sections sorted by order", list(control.sections()) == ["alpha", "broken", "prewarm", "zeta"],
          str(list(control.sections())))
    check("choices/defaults only for sections with fields",
          control.choices() == {"alpha": {"mode": ["off", "a", "b"], "level": ["low", "high"]}}
          and control.defaults() == {"alpha": {"mode": "off", "level": "low"}})
    st = prewarm.section_status()
    check("prewarm section: status only", control.sections()["prewarm"]["fields"] == []
          and st["features"] == {"prewarm": False} and st["prewarm"]["installed"] is False)
    keep = control.registry()
    check("registry reused", control.registry() is keep and sys.modules["frankenstein_registry"] is keep)


def test_settings(d):
    for bad in ({"alpha": {"mode": "c"}}, {"alpha": {"speed": "a"}}, {"other": {}}, {"alpha": "a"}, ["a"],
                {"zeta": {"x": 1}}):
        err = control.validate(bad)
        check("validate: rejects %s" % json.dumps(bad), len(err) == 1, "; ".join(err))
    check("validate: accepts a partial patch", control.validate({"alpha": {"mode": "b"}}) == [])

    f = os.path.join(d, "frankenstein.json")
    check("load: missing file -> defaults", control.load(f) == {"alpha": {"mode": "off", "level": "low"}})
    json.dump({"alpha": {"mode": "a", "level": "high"}, "later": {"x": "1"}}, open(f, "w"))
    check("load: values read", control.load(f) == {"alpha": {"mode": "a", "level": "high"}})
    json.dump({"alpha": {"mode": "c", "level": "high"}}, open(f, "w"))
    check("load: invalid value -> default for that key only", control.load(f) == {"alpha": {"mode": "off", "level": "high"}})
    open(f, "w").write("{broken")
    check("load: broken file -> defaults", control.load(f) == {"alpha": {"mode": "off", "level": "low"}})
    json.dump({"alpha": {"mode": "a"}, "later": {"x": "1"}}, open(f, "w"))
    control.load(f)

    new, err = control.update_settings({"alpha": {"mode": "b"}})
    saved = json.load(open(f))
    check("update: saved to file", err == [] and new == {"alpha": {"mode": "b", "level": "low"}}
          and saved["alpha"] == {"mode": "b"}, json.dumps(saved))
    check("update: unregistered section in the file kept", saved.get("later") == {"x": "1"})
    new2, err = control.update_settings({"alpha": {"level": "max"}})
    check("update: invalid value -> error, unchanged", err and new2 == new and json.load(open(f)) == saved)
    check("update: no temp file left", not os.path.exists(f + ".tmp"))

    control.registry().SECTIONS["later"] = {"title": "Later", "order": 30,
                                            "fields": [{"key": "x", "choices": ["0", "1"], "default": "0"}]}
    check("section registered after load gets its saved value", control.get_settings()["later"] == {"x": "1"})
    del control.registry().SECTIONS["later"]


def test_on_prompt():
    control.update_settings({"alpha": {"mode": "a", "level": "high"}})
    CALLS.clear()
    p = {"1": {"class_type": "KSampler", "inputs": {}}}
    out = control.on_prompt({"prompt": p, "extra_data": {"comfy_usage_source": "comfyui-frontend"}})
    q = control._LAST_QUEUED
    check("on_prompt: prompt_id added and recorded", out.get("prompt_id") and q["prompt_id"] == out["prompt_id"])
    check("on_prompt: sections called in order with their settings",
          [c[0] for c in CALLS] == ["alpha", "broken"] and CALLS[0][1] == {"mode": "a", "level": "high"}
          and CALLS[0][2] == out["prompt_id"], str(CALLS))
    check("on_prompt: good section's change kept, broken one's undone",
          "alpha_node" in p and "half_done" not in p and set(p) == {"1", "alpha_node"}, str(sorted(p)))
    check("on_prompt: summaries recorded", q["sections"]["alpha"] == {"result": "applied", "rows": [["mode", "a"]]}
          and q["sections"]["broken"]["result"].startswith("error") and q["source"] == "comfyui-frontend"
          and q["opted_out"] is False)
    out = control.on_prompt({"prompt": {}, "prompt_id": "0f0e0d0c-0b0a-4908-8706-050403020100"})
    check("on_prompt: client prompt_id kept", out["prompt_id"] == "0f0e0d0c-0b0a-4908-8706-050403020100")

    CALLS.clear()
    before = {"1": {"class_type": "KSampler", "inputs": {}}}
    out = control.on_prompt({"prompt": copy.deepcopy(before), "extra_data": {"frankenstein": {"global": False}}})
    check("on_prompt: opt-out -> no section called, prompt untouched", CALLS == [] and out["prompt"] == before
          and control._LAST_QUEUED["opted_out"] and control._LAST_QUEUED["result"].startswith("skipped"))
    out = control.on_prompt({"prompt": "not a dict"})
    check("on_prompt: non-dict prompt ignored", out == {"prompt": "not a dict"})


def test_status():
    st = control.status()
    check("status: JSON-serializable", bool(json.dumps(st)))
    check("status: sections with titles and fields", list(st["sections"]) == ["alpha", "broken", "prewarm", "zeta"]
          and st["sections"]["alpha"]["fields"][0] == {"key": "mode", "label": "Mode", "choices": ["off", "a", "b"],
                                                        "default": "off"})
    check("status: features merged", st["features"] == {"alpha": True, "prewarm": False, "zeta": True}, str(st["features"]))
    check("status: section extras kept", st["sections"]["alpha"]["status"]["extra"] == {"n": 1})
    check("status: failing section -> error row", st["sections"]["broken"]["status"]["rows"][0][0] == "error")
    check("status: settings, choices, last_queued", st["settings"]["alpha"]["mode"] == "a"
          and st["choices"] == control.choices() and st["last_queued"]["opted_out"] is True)   # 最後一個是單次不套用


async def http_checks():
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    routes = web.RouteTableDef()
    web_api.add_routes(routes)
    app = web.Application()
    app.add_routes(routes)
    async with TestClient(TestServer(app)) as cl:
        r = await cl.get("/frankenstein/api/settings")
        b = await r.json()
        check("GET settings", r.status == 200 and b["settings"]["alpha"]["mode"] == "a"
              and b["choices"]["alpha"]["mode"] == ["off", "a", "b"])
        r = await cl.post("/frankenstein/api/settings", json={"alpha": {"mode": "b", "level": "low"}})
        b = await r.json()
        check("POST settings", r.status == 200 and b["settings"]["alpha"] == {"mode": "b", "level": "low"})
        r = await cl.post("/frankenstein/api/settings", json={"alpha": {"mode": "z"}})
        b = await r.json()
        check("POST invalid value -> 400, unchanged", r.status == 400 and "mode" in b["error"]
              and b["settings"]["alpha"]["mode"] == "b")
        r = await cl.post("/frankenstein/api/settings", data="fp8")
        check("POST non-JSON -> 400", r.status == 400)
        r = await cl.get("/frankenstein/api/status")
        b = await r.json()
        check("GET status", r.status == 200 and b["settings"]["alpha"]["mode"] == "b" and "prewarm" in b["sections"]
              and b["last_queued"] is not None)
        r = await cl.get("/frankenstein/")
        text = await r.text()
        check("GET page", r.status == 200 and r.content_type == "text/html" and "api/status" in text)
        r = await cl.get("/frankenstein", allow_redirects=False)
        check("GET /frankenstein redirects", r.status == 302 and r.headers.get("Location") == "/frankenstein/")


def has_quant_node(prompt):
    return any(v.get("class_type") == "FrankenQuantLinear" for v in prompt.values())


def test_with_gguf(repo, wf, d):
    """ComfyUI-Frankenstein-GGUF 的區段經過本插件的控制面（和 12-02 拆開前的行為相同）。"""
    gpkg = types.ModuleType("cfgg")
    gpkg.__path__ = [repo]
    sys.modules["cfgg"] = gpkg
    gctl = importlib.import_module("cfgg.frankenstein_comfy.control")
    gql = importlib.import_module("cfgg.frankenstein_comfy.quant_linear")
    classes = {"KSampler": (["model"], False), "BasicGuider": (["model"], False), "BasicScheduler": (["model"], False),
               "UnetLoaderGGUF": ([], True), "H3ModelLoaderAny": ([], True), "LoraLoaderModelOnly": (["model"], True),
               "ModelSamplingSD3": (["model"], True), "FrankenQuantLinear": (["model"], True),
               "FrankenLoraAct": (["model"], True), "FrankenLoraLowp": (["model"], True)}
    gctl._class_info = lambda ct: classes.get(ct, ([], False))
    gql.install = lambda: True

    fresh_registry()
    gctl.register()                      # GGUF 插件先載入（登記處由它建立）
    prewarm.register(False)
    f = os.path.join(d, "frankenstein-gguf.json")
    json.dump({"quant_linear": {"format": "fp8", "attention": "keep q,k"}}, open(f, "w"))  # 拆開前的設定檔
    # 舊檔沒有 rotation（CG 12-07 加的欄位）：讀進來補上預設值
    check("gguf: old settings file read",
          control.load(f)["quant_linear"] == {"format": "fp8", "attention": "keep q,k", "rotation": "128"})
    for source in ("comfyui-frontend", "comfy-cli/comfy-mcp", None):
        extra = {"comfy_usage_source": source} if source else {}
        out = control.on_prompt({"prompt": wf("wan.json"), "extra_data": extra})
        r = control._LAST_QUEUED["sections"]["quant_linear"]
        check("gguf: source %s gets a node" % source, has_quant_node(out["prompt"]) and r["result"].startswith("applied")
              and out["prompt"][r["inserted"][0]]["inputs"]["attention"] == "keep q,k")
    before = wf("wan.json")
    out = control.on_prompt({"prompt": copy.deepcopy(before), "extra_data": {"frankenstein": {"global": False}}})
    check("gguf: opt-out -> prompt untouched", out["prompt"] == before and control._LAST_QUEUED["opted_out"])
    control.on_prompt({"prompt": wf("wan_fp8.json")})
    r = control._LAST_QUEUED["sections"]["quant_linear"]
    check("gguf: workflow node takes precedence", r["inserted"] == [] and "precedence" in r["result"])
    out = control.on_prompt({"prompt": wf("h3.json")})
    ids = control._LAST_QUEUED["sections"]["quant_linear"]["inserted"]
    check("gguf: h3 one shared node", len(ids) == 1 and out["prompt"]["13"]["inputs"]["model"] == [ids[0], 0]
          and out["prompt"]["18"]["inputs"]["model"] == [ids[0], 0])
    control.update_settings({"quant_linear": {"format": "off"}})
    out = control.on_prompt({"prompt": copy.deepcopy(before)})
    check("gguf: off -> prompt untouched", out["prompt"] == before
          and control._LAST_QUEUED["sections"]["quant_linear"]["result"] == "global setting is off")
    st = control.status()
    check("gguf: status sections and features",
          list(st["sections"]) == ["quant_linear", "lora_act", "lora_bf16", "gguf_dequant", "prewarm"]
          and set(st["features"]) == {"gguf_native_dequant", "gpu_kernels", "other_gguf", "quantized_linear_hook",
                                      "lora_act_hook", "lora_bf16", "prewarm"}
          and st["choices"]["quant_linear"]["attention"] == ["quantize", "keep q,k", "keep q,k,v,o", "keep o"]
          and st["choices"]["quant_linear"]["rotation"] == ["off", "128", "256"] and json.dumps(st))
    err = control.validate({"quant_linear": {"format": "fp4"}})
    check("gguf: invalid value rejected by the control plane", len(err) == 1 and "format" in err[0])
    check("gguf: lora_act default off", control.load(os.path.join(d, "none.json"))["lora_act"] == {"lora": "merged into weights"})
    control.update_settings({"quant_linear": {"format": "fp8"}, "lora_act": {"lora": "on activations"}})
    out = control.on_prompt({"prompt": wf("h3.json")})
    sec = control._LAST_QUEUED["sections"]
    q, l = sec["quant_linear"]["inserted"], sec["lora_act"]["inserted"]
    check("gguf: lora_act + quant_linear both inserted (quant first, then LoRA)", len(q) == 1 and len(l) == 1
          and out["prompt"][q[0]]["inputs"]["model"] == ["26", 0] and out["prompt"][l[0]]["inputs"]["model"] == [q[0], 0]
          and out["prompt"]["13"]["inputs"]["model"] == [l[0], 0], "%s %s" % (q, l))
    control.on_prompt({"prompt": wf("h3_lact.json")})
    r = control._LAST_QUEUED["sections"]["lora_act"]
    check("gguf: lora_act workflow node takes precedence", r["inserted"] == [] and "precedence" in r["result"])
    err = control.validate({"lora_act": {"lora": "on"}})
    check("gguf: lora_act invalid value rejected", len(err) == 1 and "lora" in err[0])
    check("gguf: lora_bf16 default on", control.load(os.path.join(d, "none.json"))["lora_bf16"] == {"up_down": "bf16/f16 inputs"})
    control.update_settings({"quant_linear": {"format": "off"}, "lora_act": {"lora": "merged into weights"},
                             "lora_bf16": {"up_down": "bf16/f16 inputs"}})
    out = control.on_prompt({"prompt": wf("h3.json")})
    r = control._LAST_QUEUED["sections"]["lora_bf16"]
    check("gguf: lora_bf16 at the default -> nothing inserted", r["inserted"] == [] and "default" in r["result"]
          and not any(n.get("class_type") == "FrankenLoraLowp" for n in out["prompt"].values()))
    control.update_settings({"quant_linear": {"format": "off"}, "lora_act": {"lora": "on activations"},
                             "lora_bf16": {"up_down": "f32"}})
    out = control.on_prompt({"prompt": wf("h3.json")})
    sec = control._LAST_QUEUED["sections"]
    l, b = sec["lora_act"]["inserted"], sec["lora_bf16"]["inserted"]
    check("gguf: lora_act + lora_bf16 (f32) both inserted (LoRA on activations first)", len(l) == 1 and len(b) == 1
          and out["prompt"][l[0]]["inputs"]["model"] == ["26", 0] and out["prompt"][b[0]]["inputs"]["model"] == [l[0], 0]
          and out["prompt"][b[0]]["inputs"]["up_down"] == "f32"
          and out["prompt"]["13"]["inputs"]["model"] == [b[0], 0], "%s %s" % (l, b))
    err = control.validate({"lora_bf16": {"up_down": "bf16"}})
    check("gguf: lora_bf16 invalid value rejected", len(err) == 1 and "up_down" in err[0])
    control.update_settings({"quant_linear": {"format": "off"}, "lora_act": {"lora": "merged into weights"},
                             "lora_bf16": {"up_down": "bf16/f16 inputs"}})


PATCH_SECTIONS = ["attention", "swiglu", "adaln", "vram_budget", "model_move", "te_stream", "prewarm", "sigma_cpu", "wan_vace"]


def test_with_patches(repo, wf, d):
    """ComfyUI-Frankenstein-Patches 的區段經過本插件的控制面（2026-12-07 拆出；之前這些區段在本插件裡）。"""
    ppkg = types.ModuleType("cfpu")
    ppkg.__path__ = [repo]
    sys.modules["cfpu"] = ppkg
    pctl = importlib.import_module("cfpu.frankenstein_comfy.control")
    mods = {n: importlib.import_module("cfpu.frankenstein_comfy." + n)
            for n in ("vace_skip", "attn_kernel", "vram_budget", "model_move", "te_stream", "sigma_cpu", "swiglu", "adaln")}
    classes = {"KSampler": (["model"], False), "BasicGuider": (["model"], False), "BasicScheduler": (["model"], False),
               "UnetLoaderGGUF": ([], True), "H3ModelLoaderAny": ([], True), "LoraLoaderModelOnly": (["model"], True),
               "ModelSamplingSD3": (["model"], True), "FrankenAttention": (["model"], True)}
    pctl._class_info = lambda ct: classes.get(ct, ([], False))

    fresh_registry()
    prewarm.register(False)              # 本插件先載入（登記處由它建立），Patches 之後
    mods["sigma_cpu"].register(False)
    mods["swiglu"].register(True)
    mods["adaln"].register(True)
    mods["te_stream"].register()
    mods["model_move"].register(True)
    mods["vram_budget"].register(True)
    mods["attn_kernel"].register(True)
    mods["vace_skip"].register(True)
    check("patches: one shared registry", pctl.registry() is control.registry())
    names = list(control.sections())
    check("patches: sections in order", names == PATCH_SECTIONS, str(names))
    check("patches: plugin names", all(control.sections()[n]["plugin"] == "ComfyUI-Frankenstein-Patches"
                                       for n in names if n != "prewarm")
          and control.sections()["prewarm"]["plugin"] == "ComfyUI-Frankenstein")
    control.load(os.path.join(d, "frankenstein-patches.json"))
    check("patches: attention defaults seen by the control plane",
          control.defaults() == {"attention": {"kernel": "on", "head_dim_64": "off", "cross_attention": "off",
                                                 "p_precision": "f16_offset"}},
          str(control.defaults()))
    err = control.validate({"attention": {"kernel": "fast"}})
    check("patches: invalid value rejected", len(err) == 1 and "kernel" in err[0])
    ak = mods["attn_kernel"]
    saved = ak._ORIG
    ak._ORIG = object()                  # 接入點當作已裝（不碰 comfy.ops）
    try:
        before = wf("wan.json")
        out = control.on_prompt({"prompt": copy.deepcopy(before)})
        r = control._LAST_QUEUED["sections"]["attention"]
        check("patches: attention at the default -> prompt untouched", out["prompt"] == before and r["inserted"] == []
              and "default" in r["result"], r["result"])
        control.update_settings({"attention": {"kernel": "off"}})
        out = control.on_prompt({"prompt": wf("wan.json")})
        r = control._LAST_QUEUED["sections"]["attention"]
        check("patches: kernel off -> FrankenAttention (off) inserted", len(r["inserted"]) >= 1
              and all(out["prompt"][n]["class_type"] == "FrankenAttention" and out["prompt"][n]["inputs"]["kernel"] == "off"
                      for n in r["inserted"]), str(r["inserted"]))
        out = control.on_prompt({"prompt": copy.deepcopy(before), "extra_data": {"frankenstein": {"global": False}}})
        check("patches: opt-out -> prompt untouched", out["prompt"] == before and control._LAST_QUEUED["opted_out"])
        control.update_settings({"attention": {"kernel": "on"}})
    finally:
        ak._ORIG = saved
    st = control.status()
    bad = [n for n, sec in st["sections"].items()
           if any(row and row[0] == "error" for row in (sec["status"].get("rows") or []))]
    check("patches: every section's status works", bad == [] and bool(json.dumps(st)), str(bad))
    check("patches: features", {"attention_kernel_hook", "vram_budget", "model_move", "te_estimate", "prewarm",
                                "sigma_cpu", "swiglu", "adaln", "wan_vace_skip"} <= set(st["features"]), str(sorted(st["features"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workflows", default=os.path.join(ROOT, "..", "..", "workflows"))
    ap.add_argument("--gguf-repo", default=os.path.join(ROOT, "..", "ComfyUI-Frankenstein-GGUF"))
    ap.add_argument("--patches-repo", default=os.path.join(ROOT, "..", "ComfyUI-Frankenstein-Patches"))
    args = ap.parse_args()
    wf = lambda n: json.load(open(os.path.join(args.workflows, n), encoding="utf-8"))  # noqa: E731
    test_registry()
    with tempfile.TemporaryDirectory() as d:
        test_settings(d)
        test_on_prompt()
        test_status()
        asyncio.run(http_checks())
        if os.path.isfile(os.path.join(args.gguf_repo, "frankenstein_comfy", "control.py")):
            test_with_gguf(os.path.abspath(args.gguf_repo), wf, d)
        else:
            print("(ComfyUI-Frankenstein-GGUF not found at %s; skipped the combined checks)" % args.gguf_repo)
        if os.path.isfile(os.path.join(args.patches_repo, "frankenstein_comfy", "control.py")):
            test_with_patches(os.path.abspath(args.patches_repo), wf, d)
        else:
            print("(ComfyUI-Frankenstein-Patches not found at %s; skipped the combined checks)" % args.patches_repo)
    print("FAILS:", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
