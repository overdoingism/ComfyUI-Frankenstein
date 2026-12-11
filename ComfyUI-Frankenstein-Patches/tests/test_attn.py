# test_attn.py - frankenstein_comfy.attn_kernel（注意力的接入點、節點的 wrapper、全域設定的區段）的檢查，不用 GPU、不用 ComfyUI
# 本檔由 Claude（AI）撰寫，2026-12-03。用法（ComfyUI 的 python，要有 torch；-B 不寫 .pyc）：
#   python -B tests\test_attn.py
# kernel 本身的正確性在 frankenstein-kernels 的 tests\test_attention.py（GPU）。
# 1. 接入點：沒有 wrapper 時照原本的函式；wrapper(True) 期間、kernel 接得下時走 kernel（scale 照傳、之後 flush）；
#    接不下（supported 為 False）、位置參數、不認得的參數時照原本的函式並記 fallback；最內層的 wrapper 為準；
#    executor 出錯時旗標也會清掉；真的 frankenstein_core.attention.supported 對 CPU 張量回 False。
# 2. 計數器：每個 prompt 重新記；status 的 rows。
# 3. 全域設定（on_prompt）：off 不動；on 在取樣類節點前插入節點；工作流自己接了節點時不插；和量化 Linear 的節點串在一起；
#    沒裝接入點時不插。
# 4. 區段的註冊：欄位、預設 off（12-06 起 kernel 預設 on）。控制面那一側（預設值、不合法的值）在 ComfyUI-Frankenstein 的
#    tests/test_control.py。
# 12-03：範圍的選項（head_dim_64、cross_attention）傳到 supported()（dims、min_kv）；依種類的計數；全域設定插入的節點帶選項。
# 12-06（預設開）：5. 預設：BaseModel.apply_model 期間沒有節點的 wrapper 時走 kernel（transformer_options 用
#    關鍵字或位置參數）；節點的 wrapper（off／範圍）優先；外層已有決定時不推；別的 wrapper 不影響；kernel 載不起來時預設關
#    （只檢查一次）、不動計數器；出錯時旗標清掉。全域設定改成「和預設不同才插」（kernel＝off 插 off 的節點）；區段預設 on。
# 12-08：P 的精度（p_precision）：f16＝p_mode round、f16_offset＝offset（都 p_f16=True）、bf16_trunc＝trunc（p_f16=False、
#    只接 head dim 128）；不認得的值丟 ValueError；種類的計數帶 P；全域設定插入的節點帶 p_precision；區段多一個欄位。
#    同日預設改成 f16_offset：預設的 p_mode 是 offset；種類的計數在不是預設時帶 P（f16 → 「P round」）。
#    6. FRANKEN_ATTN_OFFSET=0（set_default_p("f16")）：欄位與全域設定的預設、沒接節點時、節點沒選時都改成 f16；
#    節點明確選的值照舊；全域設定和新預設相同時不插、選 f16_offset 時插；狀態寫出原因；不認得的值丟 ValueError。
# 12-11：kernel＝amd_ck_int8（AMD 的 INT8 注意力，comfy_kitchen.int8_attention）：同樣的範圍改呼叫它（q、k、v、scale 照傳，
#    mask None）、不呼叫 kernel、之後 flush；範圍的選項照用、P 的精度不用；有 mask、on＝False 照原本的函式；最內層為準；
#    comfy-kitchen 沒有或這張卡不支援時 ensure_amd() 丟 RuntimeError；種類的計數標 AMD int8；全域設定插入的節點帶它；
#    區段的 kernel 欄位多一個選項、標籤標明是 AMD 的。輸出和 --use-ck-attention 逐位元相同在 tests/test_attn_amd.py（GPU）。
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pkg = types.ModuleType("cfk")                      # 不執行 __init__.py（那是 ComfyUI 的進入點）
pkg.__path__ = [ROOT]
sys.modules["cfk"] = pkg


class _PS:
    last_prompt_id = None


server_stub = types.ModuleType("server")
server_stub.PromptServer = types.SimpleNamespace(instance=_PS())
sys.modules["server"] = server_stub

ORIG_CALLS = []


def orig_sdpa(q, k, v, *args, **kwargs):
    ORIG_CALLS.append((q, args, dict(kwargs)))
    return "orig"


comfy_stub = types.ModuleType("comfy")
comfy_stub.__path__ = []
ops_stub = types.ModuleType("comfy.ops")
ops_stub.scaled_dot_product_attention = orig_sdpa
comfy_stub.ops = ops_stub
sys.modules["comfy"] = comfy_stub
sys.modules["comfy.ops"] = ops_stub


class FakeBaseModel:                               # comfy.model_base.BaseModel：apply_model 照 ComfyUI 的方式套 wrapper
    def __init__(self, fn):
        self.fn = fn

    def apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
        ws = [w for lst in transformer_options.get("wrappers", {}).get("apply_model", {}).values() for w in lst]

        def call(i, *a, **k):
            if i == len(ws):
                return self.fn()
            return ws[i](lambda *a2, **k2: call(i + 1, *a2, **k2), *a, **k)
        return call(0, x, t)


mb_stub = types.ModuleType("comfy.model_base")
mb_stub.BaseModel = FakeBaseModel
pe_stub = types.ModuleType("comfy.patcher_extension")
pe_stub.WrappersMP = types.SimpleNamespace(APPLY_MODEL="apply_model")
comfy_stub.model_base = mb_stub
comfy_stub.patcher_extension = pe_stub
sys.modules["comfy.model_base"] = mb_stub
sys.modules["comfy.patcher_extension"] = pe_stub


def node(inputs, outputs):
    class N:
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {n: (t,) for n, t in inputs}}
        RETURN_TYPES = outputs
    return N


nodes_stub = types.ModuleType("nodes")
nodes_stub.NODE_CLASS_MAPPINGS = {
    "UnetLoaderGGUF": node([("unet_name", "STRING")], ("MODEL",)),
    "LoraLoaderModelOnly": node([("model", "MODEL"), ("lora_name", "STRING")], ("MODEL",)),
    "KSampler": node([("model", "MODEL"), ("seed", "INT")], ("LATENT",)),
    "BasicGuider": node([("model", "MODEL")], ("GUIDER",)),
    "BasicScheduler": node([("model", "MODEL")], ("SIGMAS",)),
    "FrankenAttention": node([("model", "MODEL"), ("kernel", "STRING")], ("MODEL",)),
    "FrankenQuantLinear": node([("model", "MODEL"), ("format", "STRING")], ("MODEL",)),
}
sys.modules["nodes"] = nodes_stub

from cfk.frankenstein_comfy import attn_kernel as ak  # noqa: E402
from cfk.frankenstein_comfy import control  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    print("%-70s %s %s" % (name, "OK" if ok else "FAIL", detail))
    if not ok:
        fails += 1


class FakeFA:
    def __init__(self):
        self.ok = True
        self.calls = []

    def supported(self, q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, min_seq=1024, min_kv=None, dims=(128, 64)):
        self.scope = (dims, min_kv)
        return self.ok and attn_mask is None and dropout_p == 0.0 and not is_causal

    def forward(self, q, k, v, scale=None, out=None, p_f16=False, p_mode="round"):
        self.calls.append((q, scale))
        self.p_f16 = p_f16
        self.p_mode = p_mode
        return "kernel"

    def _mod(self):
        return None


FLUSHES = []


def run_in(on, fn, prompt_id="p1", **opt):
    server_stub.PromptServer.instance.last_prompt_id = prompt_id
    return ak.wrapper(on, **opt)(lambda: fn())


class T:                                           # 只有 shape 的假張量（計數器的分類用）
    def __init__(self, *shape):
        self.shape = shape


Q, K = T(1, 2, 1024, 128), T(1, 2, 1024, 128)


def test_hook():
    print("1. 接入點")
    check("install", ak.install() and ak.installed())
    check("install 兩次", ak.install())
    real_fa = ak._FA
    sdpa = ops_stub.scaled_dot_product_attention
    check("comfy.ops 的函式換掉了", sdpa is not orig_sdpa)
    fa = FakeFA()
    ak._FA = fa
    ak._FLUSH = lambda: FLUSHES.append(1)

    ORIG_CALLS.clear()
    check("沒有 wrapper：照原本的函式", sdpa(Q, K, "v", attn_mask=None, dropout_p=0.0, is_causal=False) == "orig")
    r = run_in(True, lambda: sdpa(Q, K, "v", attn_mask=None, dropout_p=0.0, is_causal=False, scale=0.1))
    check("wrapper(True)：走 kernel", r == "kernel" and fa.calls[-1] == (Q, 0.1), str(fa.calls[-1:]))
    check("bf16 用 f16 的 P（p_f16=True）", getattr(fa, "p_f16", None) is True)
    check("走 kernel 之後 flush", len(FLUSHES) == 1)
    check("預設範圍：head dim 128、kv 至少 1024", fa.scope == ((128,), 1024), str(fa.scope))
    run_in(True, lambda: sdpa(Q, K, "v"), head_dim_64=True)
    check("head_dim_64：dims 加 64", fa.scope == ((128, 64), 1024), str(fa.scope))
    run_in(True, lambda: sdpa(Q, K, "v"), cross_attention=True)
    check("cross_attention：kv 至少 1", fa.scope == ((128,), 1), str(fa.scope))
    run_in(True, lambda: sdpa(Q, K, "v"), head_dim_64=True, cross_attention=True)
    check("兩個都開", fa.scope == ((128, 64), 1), str(fa.scope))
    run_in(True, lambda: sdpa(Q, K, "v"))
    check("P 預設 f16_offset：p_mode offset", fa.p_mode == "offset" and fa.p_f16 is True,
          "%s %s" % (fa.p_mode, fa.p_f16))
    run_in(True, lambda: sdpa(Q, K, "v"), p_precision="f16")
    check("f16：p_mode round、p_f16=True", fa.p_mode == "round" and fa.p_f16 is True, "%s %s" % (fa.p_mode, fa.p_f16))
    run_in(True, lambda: sdpa(Q, K, "v"), p_precision="f16_offset")
    check("f16_offset：p_mode offset、p_f16=True", fa.p_mode == "offset" and fa.p_f16 is True,
          "%s %s" % (fa.p_mode, fa.p_f16))
    run_in(True, lambda: sdpa(Q, K, "v"), head_dim_64=True, p_precision="bf16_trunc")
    check("bf16_trunc：p_mode trunc、p_f16=False、只接 head dim 128",
          fa.p_mode == "trunc" and fa.p_f16 is False and fa.scope == ((128,), 1024), "%s %s %s" % (fa.p_mode, fa.p_f16, fa.scope))
    try:
        ak.wrapper(True, p_precision="bf16")
        check("不認得的 p_precision：ValueError", False)
    except ValueError:
        check("不認得的 p_precision：ValueError", True)

    ck_calls = []

    def fake_ck(q, k, v, scale=None, attn_mask=None):
        ck_calls.append((q, k, v, scale, attn_mask))
        return "amd"
    ak._CK = fake_ck
    n_fa = len(fa.calls)
    FLUSHES.clear()
    r = run_in(True, lambda: sdpa(Q, K, "v", attn_mask=None, dropout_p=0.0, is_causal=False, scale=0.2), amd=True)
    check("amd：走 AMD 的 INT8 注意力（q、k、v、scale 照傳，mask None）", r == "amd" and ck_calls[-1] == (Q, K, "v", 0.2, None),
          str(ck_calls[-1:]))
    check("amd：不呼叫 kernel、之後 flush", len(fa.calls) == n_fa and len(FLUSHES) == 1)
    check("amd：範圍和 kernel 相同（head dim 128、kv 至少 1024）", fa.scope == ((128,), 1024), str(fa.scope))
    run_in(True, lambda: sdpa(Q, K, "v"), amd=True, head_dim_64=True, cross_attention=True, p_precision="bf16_trunc")
    check("amd：範圍的選項照用（P 的精度不用）", fa.scope == ((128, 64), 1) and ck_calls[-1][0] is Q, str(fa.scope))
    r = run_in(True, lambda: sdpa(Q, K, "v", attn_mask="m"), amd=True)
    check("amd：有 mask 照原本的函式", r == "orig")
    r = run_in(False, lambda: sdpa(Q, K, "v"), amd=True)
    check("amd 但 on＝False：照原本的函式", r == "orig")
    r = run_in(True, lambda: ak.wrapper(True)(lambda: sdpa(Q, K, "v")), amd=True)
    check("外層 amd、最內層 kernel：走 kernel", r == "kernel")
    real_ck_mod = sys.modules.get("comfy_kitchen")
    ck_stub = types.ModuleType("comfy_kitchen")
    ck_stub.int8_attention = fake_ck
    ck_stub.int8_attention_is_available = lambda: False
    sys.modules["comfy_kitchen"] = ck_stub
    try:
        ak._CK = None
        try:
            ak.ensure_amd()
            check("這張卡沒有 AMD 的 INT8 注意力：RuntimeError", False)
        except RuntimeError:
            check("這張卡沒有 AMD 的 INT8 注意力：RuntimeError", ak._CK is None)
        ck_stub.int8_attention_is_available = lambda: True
        ak.ensure_amd()
        check("有：取到 comfy_kitchen.int8_attention", ak._CK is fake_ck)
        ak._CK = None
        del ck_stub.int8_attention
        try:
            ak.ensure_amd()
            check("舊版 comfy-kitchen（沒有 int8_attention）：RuntimeError", False)
        except RuntimeError:
            check("舊版 comfy-kitchen（沒有 int8_attention）：RuntimeError", True)
    finally:
        if real_ck_mod is None:
            sys.modules.pop("comfy_kitchen", None)
        else:
            sys.modules["comfy_kitchen"] = real_ck_mod
        ak._CK = fake_ck
    FLUSHES.clear()
    FLUSHES.append(1)
    r = run_in(True, lambda: sdpa(Q, K, "v", attn_mask="m", dropout_p=0.0, is_causal=False))
    check("有 mask：照原本的函式", r == "orig" and ORIG_CALLS[-1][2]["attn_mask"] == "m")
    r = run_in(True, lambda: sdpa(Q, K, "v", "m"))
    check("位置參數：照原本的函式", r == "orig" and ORIG_CALLS[-1][1] == ("m",))
    r = run_in(True, lambda: sdpa(Q, K, "v", attn_mask=None, foo=1))
    check("不認得的參數：照原本的函式", r == "orig")
    r = run_in(True, lambda: sdpa(Q, K, "v", attn_mask=None, enable_gqa=True))
    check("enable_gqa（頭數由 supported 判斷）：走 kernel", r == "kernel")
    fa.ok = False
    r = run_in(True, lambda: sdpa(Q, K, "v"))
    check("supported 為 False：照原本的函式", r == "orig")
    fa.ok = True
    r = run_in(True, lambda: ak.wrapper(False)(lambda: sdpa(Q, K, "v")))
    check("最內層 wrapper(False)：照原本的函式", r == "orig")
    r = run_in(False, lambda: ak.wrapper(True)(lambda: sdpa(Q, K, "v")))
    check("最內層 wrapper(True)：走 kernel", r == "kernel")

    def boom():
        raise RuntimeError("x")
    try:
        run_in(True, boom)
    except RuntimeError:
        pass
    check("executor 出錯後旗標清掉", ak._MODE == [])
    check("之後沒有 wrapper：照原本的函式", sdpa(Q, K, "v") == "orig")

    import torch
    ak._FA = real_fa
    q = torch.zeros(1, 2, 1024, 128, dtype=torch.float16)
    r = run_in(True, lambda: sdpa(q, q, q, attn_mask=None, dropout_p=0.0, is_causal=False))
    check("真的 supported()：CPU 張量照原本的函式", r == "orig")
    ak._FA = fa

    print("2. 計數器與狀態")
    server_stub.PromptServer.instance.last_prompt_id = "p2"
    ak._RUN = None
    run_in(True, lambda: (sdpa(Q, K, "v"), sdpa(Q, K, "v", attn_mask="m")), prompt_id="p2")
    run_in(True, lambda: sdpa(Q, K, "v"), prompt_id="p2")
    run = ak._RUN
    check("同一個 prompt 累加", run["prompt_id"] == "p2" and run["model_calls"] == 2 and run["kernel"] == 2
          and run["fallback"] == 1, str({k: run[k] for k in ("model_calls", "kernel", "fallback")}))
    check("記下最後一次照原本的函式的呼叫", run["last_fallback"]["mask"] is True)
    run_in(True, lambda: sdpa(Q, K, "v"), prompt_id="p3")
    check("prompt 換了重新記", ak._RUN["prompt_id"] == "p3" and ak._RUN["kernel"] == 1)
    run_in(False, lambda: sdpa(Q, K, "v"), prompt_id="p4")
    check("wrapper(False) 不動計數器", ak._RUN["prompt_id"] == "p3")
    run_in(True, lambda: (sdpa(T(1, 2, 4096, 64), T(1, 2, 4096, 64), "v"), sdpa(T(1, 2, 4096, 64), T(1, 2, 77, 64), "v"),
                          sdpa(T(1, 2, 4096, 128), T(1, 2, 512, 128), "v"), sdpa(T(1, 2, 4096, 128), T(1, 2, 77, 128), "v")),
           prompt_id="p5", head_dim_64=True, cross_attention=True)
    check("依種類計數", ak._RUN["kinds"] == {"D64 self": 1, "D64 cross": 1, "D128 cross": 2}, str(ak._RUN["kinds"]))
    run_in(True, lambda: (sdpa(Q, K, "v"), sdpa(Q, K, "v")), prompt_id="p6", p_precision="f16")
    check("種類的計數帶 P（不是預設時）", ak._RUN["kinds"] == {"D128 self, P round": 2}, str(ak._RUN["kinds"]))
    run_in(True, lambda: sdpa(Q, K, "v"), prompt_id="p7", amd=True, p_precision="f16")
    check("種類的計數：amd 標 AMD int8（不帶 P）", ak._RUN["kinds"] == {"D128 self, AMD int8": 1}, str(ak._RUN["kinds"]))
    st = ak.section_status()
    labels = [r[0] for r in st["rows"]]
    check("status：hook、預設、取樣、呼叫數、種類", st["features"]["attention_kernel_hook"] is True
          and labels[:5] == ["hook", "default", "last sampling with the kernel on", "attention calls",
                             "on the kernel by kind"], str(labels))


def wf(with_node=None, with_quant=False):
    p = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "x.gguf"}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "l"}},
        "3": {"class_type": "BasicGuider", "inputs": {"model": ["2", 0]}},
        "4": {"class_type": "BasicScheduler", "inputs": {"model": ["2", 0]}},
        "9": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "y.gguf"}},
        "10": {"class_type": "KSampler", "inputs": {"model": ["9", 0], "seed": 1}},
    }
    if with_node:
        p["5"] = {"class_type": "FrankenAttention", "inputs": {"model": ["2", 0], "kernel": with_node}}
        p["3"]["inputs"]["model"] = ["5", 0]
    if with_quant:
        p["6"] = {"class_type": "FrankenQuantLinear", "inputs": {"model": ["2", 0], "format": "fp8"}}
        p["3"]["inputs"]["model"] = ["6", 0]
        p["4"]["inputs"]["model"] = ["6", 0]
    return p


def test_on_prompt():
    print("3. 全域設定")
    for s in ({}, {"kernel": "on"}, {"kernel": "on", "head_dim_64": "off", "cross_attention": "off"}, {"p_precision": "f16_offset"}):
        p = wf()
        before = repr(p)
        r = ak.on_prompt(p, s)
        check("和預設相同 %s：不動" % s, repr(p) == before and r["inserted"] == [] and "default" in r["result"], r["result"])
    p = wf()
    r = ak.on_prompt(p, {"kernel": "off"})
    ins = r["inserted"]
    check("off：每個模型來源插一個", len(ins) == 2, str(ins))
    a = [n for n in ins if p[n]["inputs"]["model"] == ["2", 0]]
    b = [n for n in ins if p[n]["inputs"]["model"] == ["9", 0]]
    check("BasicGuider 與 BasicScheduler 共用一個", len(a) == 1 and p["3"]["inputs"]["model"] == [a[0], 0]
          and p["4"]["inputs"]["model"] == [a[0], 0])
    check("KSampler 接到另一個", len(b) == 1 and p["10"]["inputs"]["model"] == [b[0], 0])
    check("插入的節點：kernel＝off、標題", all(p[n]["class_type"] == "FrankenAttention" and p[n]["inputs"]["kernel"] == "off"
                                         and "global" in p[n]["_meta"]["title"] for n in ins))
    p = wf()
    r = ak.on_prompt(p, {"kernel": "on", "head_dim_64": "on", "cross_attention": "on"})
    check("範圍的選項和預設不同：插 kernel＝on 的節點、帶選項",
          all(p[n]["inputs"]["kernel"] == "on" and p[n]["inputs"]["head_dim_64"] == "on"
              and p[n]["inputs"]["cross_attention"] == "on" for n in r["inserted"]) and len(r["inserted"]) == 2)
    p = wf()
    r = ak.on_prompt(p, {"head_dim_64": "on"})
    check("只開 head_dim_64：插的節點 kernel＝on、cross off",
          all(p[n]["inputs"]["kernel"] == "on" and p[n]["inputs"]["head_dim_64"] == "on"
              and p[n]["inputs"]["cross_attention"] == "off" for n in r["inserted"]) and len(r["inserted"]) == 2)
    p = wf()
    r = ak.on_prompt(p, {"p_precision": "f16"})
    check("只改 P：插的節點 kernel＝on、p_precision＝f16、範圍 off",
          all(p[n]["inputs"]["kernel"] == "on" and p[n]["inputs"]["p_precision"] == "f16"
              and p[n]["inputs"]["head_dim_64"] == "off" for n in r["inserted"]) and len(r["inserted"]) == 2
          and "P: f16)" in dict(r["rows"])["global setting"], str(dict(r["rows"])["global setting"]))
    p = wf()
    r = ak.on_prompt(p, {"kernel": "amd_ck_int8"})
    check("amd_ck_int8：插 kernel＝amd_ck_int8 的節點、標題帶它",
          all(p[n]["inputs"]["kernel"] == "amd_ck_int8" and "amd_ck_int8" in p[n]["_meta"]["title"]
              for n in r["inserted"]) and len(r["inserted"]) == 2)
    p = wf(with_node="on")
    r = ak.on_prompt(p, {"kernel": "off"})
    check("工作流自己接了節點（on）：那個模型不插，另一個插",
          p["3"]["inputs"]["model"] == ["5", 0] and p["4"]["inputs"]["model"] == ["2", 0] and len(r["inserted"]) == 1
          and p[r["inserted"][0]]["inputs"]["model"] == ["9", 0], str(r["inserted"]))
    check("摘要列出工作流自己的節點", r["workflow_nodes"] == [{"id": "5", "kernel": "on", "head_dim_64": None,
                                                              "cross_attention": None, "p_precision": None}],
          str(r["workflow_nodes"]))
    p = wf(with_quant=True)
    r = ak.on_prompt(p, {"kernel": "off"})
    a = [n for n in r["inserted"] if p[n]["inputs"]["model"] == ["6", 0]]
    check("和量化 Linear 的節點串在一起（量化 → 注意力 → 取樣）", len(a) == 1 and p["3"]["inputs"]["model"] == [a[0], 0]
          and p["4"]["inputs"]["model"] == [a[0], 0] and p["6"]["inputs"]["model"] == ["2", 0])
    saved = ak._ORIG
    ak._ORIG = None
    p = wf()
    before = repr(p)
    r = ak.on_prompt(p, {"kernel": "off"})
    check("沒裝接入點：不插", repr(p) == before and "not installed" in r["result"])
    ak._ORIG = saved


def test_register():
    print("4. 區段的註冊")
    sys.modules.pop("frankenstein_registry", None)
    ak.register(True)
    sec = control.registry().SECTIONS.get("attention")
    check("區段：欄位 kernel（預設 on）、head_dim_64、cross_attention（預設 off）、p_precision（預設 f16_offset）", sec is not None
          and [f["key"] for f in sec["fields"]] == ["kernel", "head_dim_64", "cross_attention", "p_precision"]
          and [f["default"] for f in sec["fields"]] == ["on", "off", "off", "f16_offset"]
          and sec["fields"][0]["choices"] == ["off", "on", "amd_ck_int8"]
          and all(f["choices"] == ["off", "on"] for f in sec["fields"][1:3])
          and sec["fields"][3]["choices"] == ["f16", "f16_offset", "bf16_trunc"])
    check("kernel 欄位的標籤標明 amd_ck_int8 是 AMD 的", "AMD" in sec["fields"][0]["label"]
          and "amd_ck_int8" in sec["fields"][0]["label"], sec["fields"][0]["label"])
    check("區段：plugin、on_prompt、status", sec["plugin"] == "ComfyUI-Frankenstein-Patches"
          and sec["on_prompt"] is ak.on_prompt and sec["status"] is ak.section_status)
    # 控制面看得到的預設值、不合法的值被擋：2026-12-07 拆 repo 後在 ComfyUI-Frankenstein 的 tests/test_control.py
    # （和本插件的區段一起）檢查


def node_opts(*wrappers, other=False):
    w = {"franken_attention": list(wrappers)} if wrappers else {}
    if other:
        w["someone_else"] = [lambda executor, *a, **k: executor(*a, **k)]
    return {"wrappers": {"apply_model": w}}


def test_default():
    print("5. 預設（沒接節點時）")
    sdpa = ops_stub.scaled_dot_product_attention
    fa = ak._FA
    check("BaseModel.apply_model 換掉了", FakeBaseModel.apply_model is not ak._ORIG_APPLY and ak._ORIG_APPLY is not None)
    ak._DEFAULT = ak._UNSET
    server_stub.PromptServer.instance.last_prompt_id = "d1"
    m = FakeBaseModel(lambda: sdpa(Q, K, "v"))
    r = m.apply_model("x", "t", transformer_options={})
    check("沒有節點：走 kernel", r == "kernel" and ak._RUN["prompt_id"] == "d1" and ak._RUN["kernel"] == 1)
    check("預設範圍：head dim 128、kv 至少 1024", fa.scope == ((128,), 1024), str(fa.scope))
    check("第一次用到時檢查過（預設開、P 照 f16_offset）", ak._DEFAULT == ((128,), 1024, "offset") and fa.p_mode == "offset",
          str(ak._DEFAULT))
    r = m.apply_model("x", "t", None, None, None, {})
    check("transformer_options 用位置參數：走 kernel", r == "kernel" and ak._RUN["model_calls"] == 2)
    r = m.apply_model("x", "t")
    check("沒有 transformer_options：走 kernel", r == "kernel")
    r = m.apply_model("x", "t", transformer_options=node_opts(other=True))
    check("別的 wrapper 不影響：走 kernel", r == "kernel")
    r = m.apply_model("x", "t", transformer_options=node_opts(ak.wrapper(False)))
    check("節點 kernel＝off：照原本的函式", r == "orig")
    r = m.apply_model("x", "t", transformer_options=node_opts(ak.wrapper(True, head_dim_64=True)))
    check("節點帶範圍：照節點的範圍", r == "kernel" and fa.scope == ((128, 64), 1024), str(fa.scope))
    r = m.apply_model("x", "t", None, None, None, node_opts(ak.wrapper(False)))
    check("節點（位置參數的 transformer_options）kernel＝off：照原本的函式", r == "orig")
    r = ak.wrapper(False)(lambda: m.apply_model("x", "t", transformer_options={}))
    check("外層已經決定（off）：裡面的 apply_model 不推預設", r == "orig")
    check("之後旗標清掉", ak._MODE == [])
    check("apply_model 外：照原本的函式", sdpa(Q, K, "v") == "orig")

    def boom():
        raise RuntimeError("x")
    try:
        FakeBaseModel(boom).apply_model("x", "t", transformer_options={})
    except RuntimeError:
        pass
    check("出錯後旗標清掉", ak._MODE == [])
    st = ak.section_status()
    check("status：預設開", st["features"]["attention_kernel_default"] is True
          and dict(st["rows"])["default"].startswith("on"), str(dict(st["rows"]).get("default")))

    class BadFA(FakeFA):
        def _mod(self):
            self.mods = getattr(self, "mods", 0) + 1
            raise RuntimeError("frankenstein-kernels: gfx1201 only, got gfx1100")
    bad = BadFA()
    ak._FA = bad
    ak._DEFAULT = ak._UNSET
    ak._RUN = None
    r = m.apply_model("x", "t", transformer_options={})
    r2 = m.apply_model("x", "t", transformer_options={})
    check("kernel 載不起來：預設關、照原本的函式", r == "orig" and r2 == "orig" and ak._DEFAULT is None)
    check("只檢查一次", bad.mods == 1, str(bad.mods))
    check("預設關時不動計數器", ak._RUN is None)
    st = ak.section_status()
    check("status：預設關與原因", st["features"]["attention_kernel_default"] is False
          and "gfx1100" in dict(st["rows"])["default"], str(dict(st["rows"]).get("default")))
    r = m.apply_model("x", "t", transformer_options=node_opts(ak.wrapper(True)))
    check("預設關時節點 on 仍然走 kernel 的轉接", r == "kernel")
    ak._FA = fa
    ak._DEFAULT = ak._UNSET


def test_offset_switch():
    print("6. FRANKEN_ATTN_OFFSET=0（set_default_p）")
    sdpa = ops_stub.scaled_dot_product_attention
    fa = ak._FA
    try:
        ak.set_default_p("f16")
        check("欄位與全域設定的預設改成 f16", ak.DEFAULT_P == "f16" and ak.DEFAULTS["p_precision"] == "f16"
              and [f["default"] for f in ak.FIELDS if f["key"] == "p_precision"] == ["f16"])
        m = FakeBaseModel(lambda: sdpa(Q, K, "v"))
        r = m.apply_model("x", "t", transformer_options={})
        check("沒接節點：p_mode round", r == "kernel" and fa.p_mode == "round" and ak._DEFAULT == ((128,), 1024, "round"),
              "%s %s" % (fa.p_mode, ak._DEFAULT))
        run_in(True, lambda: sdpa(Q, K, "v"))
        check("節點沒選：p_mode round", fa.p_mode == "round", fa.p_mode)
        run_in(True, lambda: sdpa(Q, K, "v"), p_precision="f16_offset")
        check("節點選 f16_offset：照節點", fa.p_mode == "offset", fa.p_mode)
        p = wf()
        before = repr(p)
        r = ak.on_prompt(p, {"p_precision": "f16"})
        check("全域設定 f16（和新預設相同）：不插", repr(p) == before and r["inserted"] == [], r["result"])
        p = wf()
        r = ak.on_prompt(p, {"p_precision": "f16_offset"})
        check("全域設定 f16_offset：插節點", len(r["inserted"]) == 2
              and all(p[n]["inputs"]["p_precision"] == "f16_offset" for n in r["inserted"]))
        sys.modules.pop("frankenstein_registry", None)
        ak.register(True)
        sec = control.registry().SECTIONS.get("attention")
        check("區段的欄位預設 f16", [f["default"] for f in sec["fields"]][3] == "f16")
        check("狀態寫出原因", "FRANKEN_ATTN_OFFSET=0" in dict(ak.section_status()["rows"])["default"],
              dict(ak.section_status()["rows"])["default"])
        try:
            ak.set_default_p("bf16")
            check("不認得的值：ValueError", False)
        except ValueError:
            check("不認得的值：ValueError", ak.DEFAULT_P == "f16")
    finally:
        ak.set_default_p("f16_offset")
        sys.modules.pop("frankenstein_registry", None)
        ak.register(True)
    check("還原成 f16_offset", ak.DEFAULT_P == "f16_offset" and ak.DEFAULTS["p_precision"] == "f16_offset")


def main():
    test_hook()
    test_on_prompt()
    test_register()
    test_default()
    test_offset_switch()
    print("FAILED: %d" % fails if fails else "all OK")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
