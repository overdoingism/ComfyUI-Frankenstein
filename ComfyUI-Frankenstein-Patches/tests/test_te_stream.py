# test_te_stream.py - frankenstein_comfy.te_stream 的檢查（CPU，不需要 ComfyUI 與 GPU；用假的 model_management）：
#   - count_tokens／estimate_bytes：文字與視覺項目的計數、估計式。
#   - plan：沒有常駐的擴散模型、文字編碼器已全在卡上、能常駐的量不到下限時不做；做的時候保住擴散模型與文字編碼器自己。
#   - load_model：自帶估計的模型照用它的；E 只對 H3；S 期間 free_memory 收到 keep_loaded、MIN_WEIGHT_MEMORY_RATIO 是 0、
#     budget_scope 有包住；結束後都還原；兩個都關時和原本相同。
# 本檔由 Claude（AI）撰寫，2026-12-05。用法：python -B tests\test_te_stream.py
import contextlib
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GB = 1 << 30
fails = 0


def check(name, ok, detail=""):
    global fails
    print("%-70s %s %s" % (name, "OK" if ok else "FAIL", detail))
    if not ok:
        fails += 1


class Dev:
    def __init__(self, type_, index=0):
        self.type, self.index = type_, index

    def __eq__(self, o):
        return isinstance(o, Dev) and (self.type, self.index) == (o.type, o.index)


GPU = Dev("cuda")


class BaseModel:            # 假的 comfy.model_base.BaseModel
    pass


class Patcher:
    def __init__(self, model, size, loaded=0):
        self.model, self.size, self.loaded = model, size, loaded
        self.load_device = GPU

    def model_size(self):
        return self.size

    def loaded_size(self):
        return self.loaded


class LM:                   # 假的 LoadedModel
    def __init__(self, patcher):
        self.model, self.device = patcher, GPU

    def is_dead(self):
        return False

    def model_loaded_memory(self):
        return self.model.loaded

    def __eq__(self, o):
        return isinstance(o, LM) and o.model is self.model


class Shape:
    def __init__(self, *s):
        self.shape = s


def fake_mm(free):
    mm = types.SimpleNamespace(current_loaded_models=[], MIN_WEIGHT_MEMORY_RATIO=0.4, calls=[])
    mm.minimum_inference_memory = lambda: int(1.5 * GB)
    mm.extra_reserved_memory = lambda: int(0.7 * GB)
    mm.get_free_memory = lambda dev=None, torch_free_too=False: free["v"]

    def free_memory(memory_required, device, keep_loaded=[], for_dynamic=False, pins_required=0):
        mm.calls.append(("free_memory", [k.model for k in keep_loaded], mm.MIN_WEIGHT_MEMORY_RATIO))
        return []

    def load_models_gpu(models, memory_required=0):
        mm.calls.append(("load", memory_required, mm.MIN_WEIGHT_MEMORY_RATIO))
        mm.free_memory(memory_required + 1, GPU, for_dynamic=False)    # 和 ComfyUI 一樣不帶 keep_loaded
        return None

    mm.free_memory = free_memory
    mm.load_models_gpu = load_models_gpu
    return mm


def main():
    pkg = types.ModuleType("cfk")
    pkg.__path__ = [ROOT]
    sys.modules["cfk"] = pkg
    from cfk.frankenstein_comfy import te_stream as ts

    # ---- count_tokens / estimate
    vt = lambda data: 405 if data.shape[-3] == 480 else 1008
    toks = {"qwen3vl_32b": [[(1, 1.0), (2, 1.0), ({"type": "image", "data": Shape(1, 480, 864, 3)}, 1.0), (3, 1.0),
                             ({"type": "image", "data": Shape(1, 768, 1344, 3)}, 1.0)]]}
    n, p = ts.count_tokens(toks, vision_tokens=vt)
    check("count_tokens: text + vision tokens", (n, p) == (3 + 405 + 1008, 4 * (405 + 1008)), (n, p))
    check("count_tokens: empty", ts.count_tokens({}) == (0, 0))
    e = ts.estimate_bytes(2454, 0)
    check("estimate: 2454 text tokens ~ 1.8 x 1.25 GB", abs(e / GB - 1.8 * 1.2506) < 0.02, round(e / GB, 3))
    e2 = ts.estimate_bytes(6518, 16128)
    check("estimate: covers the measured reserved peak 5.02 GB (L 6518, P 16128)", e2 / GB > 5.02, round(e2 / GB, 3))

    # ---- plan
    free = {"v": 6 * GB}
    mm = fake_mm(free)
    te = Patcher(object(), int(14.6 * GB))
    dit = Patcher(BaseModel(), int(14.8 * GB), loaded=int(14.8 * GB))
    vae = Patcher(object(), int(5 * GB), loaded=int(5 * GB))
    p_, why = ts.plan(mm, BaseModel, te, int(2 * GB), mm.get_free_memory)
    check("plan: nothing loaded -> no plan", p_ is None and "no resident diffusion" in why, why)
    mm.current_loaded_models = [LM(vae), LM(dit)]
    p_, why = ts.plan(mm, BaseModel, te, int(2 * GB), mm.get_free_memory)
    check("plan: keeps the diffusion model", p_ is not None and [k.model for k in p_["keep"]] == [dit], why)
    check("plan: resident = free + others - extra_mem", p_ and abs(p_["resident"] - (6 + 5 - 2.7) * GB) < 1e6,
          p_ and round(p_["resident"] / GB, 2))
    free["v"] = int(0.5 * GB)
    mm.current_loaded_models = [LM(dit)]
    p_, why = ts.plan(mm, BaseModel, te, int(2 * GB), mm.get_free_memory)
    check("plan: below the floor -> fall back", p_ is None and why.startswith("only"), why)
    te.loaded = te.size
    mm.current_loaded_models = [LM(dit), LM(te)]
    free["v"] = 6 * GB
    p_, why = ts.plan(mm, BaseModel, te, int(2 * GB), mm.get_free_memory)
    check("plan: TE already fully loaded -> no plan", p_ is None and "fully" in why, why)
    te.loaded = int(8 * GB)
    p_, why = ts.plan(mm, BaseModel, te, int(2 * GB), mm.get_free_memory)
    check("plan: partly loaded TE is kept too", p_ is not None and [k.model for k in p_["keep"]] == [dit, te], why)

    # ---- load_model
    scope_depth = {"n": 0, "seen": []}

    @contextlib.contextmanager
    def scope():
        scope_depth["n"] += 1
        try:
            yield
        finally:
            scope_depth["n"] -= 1

    orig_free = mm.free_memory
    lm_mm = mm

    def load_models_gpu(models, memory_required=0):
        scope_depth["seen"].append(scope_depth["n"])
        mm.calls.append(("load", memory_required, mm.MIN_WEIGHT_MEMORY_RATIO))
        mm.free_memory(memory_required + 1, GPU, for_dynamic=False)

    mm.load_models_gpu = load_models_gpu
    load_model = ts.make_load_model(lm_mm, BaseModel, scope, mm.get_free_memory)

    class Clip:
        def __init__(self, cond, patcher):
            self.cond_stage_model, self.patcher = cond, patcher

    class WithEstimate:
        def memory_estimation_function(self, tokens, device=None):
            return 123

    te.loaded = 0
    mm.current_loaded_models = [LM(vae), LM(dit)]
    ts._CFG.update(estimate=True, stream=False)
    mm.calls.clear()
    load_model(Clip(WithEstimate(), te), toks)
    check("own memory_estimation_function is used", mm.calls[0][1] == 123, mm.calls[0])
    mm.calls.clear()
    load_model(Clip(object(), te), toks)
    check("non-H3 model without estimate: 0 (as ComfyUI)", mm.calls[0][1] == 0, mm.calls[0])

    # H3：is_h3_te 需要 comfy；在這裡換成判斷 tokens 的鍵
    ts.is_h3_te = lambda m, tokens: "qwen3vl_32b" in tokens
    ts._vision_tokens_orig = ts._vision_tokens
    ts.count_tokens.__defaults__ = (vt,)
    mm.calls.clear()
    load_model(Clip(object(), te), toks)
    want = ts.estimate_bytes(3 + 405 + 1008, 4 * (405 + 1008))
    check("H3: estimate passed as memory_required", mm.calls[0][1] == want, mm.calls[0][1])
    check("estimate only: free_memory without keep_loaded", mm.calls[1][1] == [], mm.calls[1])
    check("estimate only: ratio untouched", mm.calls[0][2] == 0.4)

    ts._CFG.update(estimate=True, stream=True)
    mm.calls.clear()
    scope_depth["seen"].clear()
    load_model(Clip(object(), te), toks)
    check("stream: memory_required = estimate + STREAM_MARGIN", mm.calls[0][1] == want + ts.STREAM_MARGIN,
          mm.calls[0][1])
    check("stream: free_memory keeps the diffusion model", mm.calls[1][1] == [dit], mm.calls[1])
    check("stream: MIN_WEIGHT_MEMORY_RATIO is 0 during the load", mm.calls[0][2] == 0.0 and mm.calls[1][2] == 0.0)
    check("stream: budget scope active during the load", scope_depth["seen"] == [1], scope_depth["seen"])
    check("stream: restored afterwards", mm.free_memory is orig_free and mm.MIN_WEIGHT_MEMORY_RATIO == 0.4)
    check("stream: status records the kept model", "kept" in (ts._STATE["last"] or {}).get("stream", ""),
          ts._STATE["last"])

    mm.current_loaded_models = [LM(vae)]
    mm.calls.clear()
    load_model(Clip(object(), te), toks)
    check("stream without a resident DiT: as ComfyUI", mm.calls[1][1] == [] and mm.calls[0][2] == 0.4, mm.calls)
    check("stream without a resident DiT: no margin (estimate only)", mm.calls[0][1] == want, mm.calls[0][1])

    def boom(*a, **k):
        raise RuntimeError("x")

    mm.current_loaded_models = [LM(dit)]
    orig_plan = ts.plan
    ts.plan = boom
    mm.calls.clear()
    load_model(Clip(object(), te), toks)
    check("plan error: falls back to ComfyUI's load", mm.calls and mm.calls[1][1] == [], mm.calls)
    ts.plan = orig_plan

    ts._CFG.update(estimate=False, stream=False)
    mm.calls.clear()
    load_model(Clip(object(), te), toks)
    check("both off: memory_required 0, no keep", mm.calls[0][1] == 0 and mm.calls[1][1] == [], mm.calls)

    print("FAILS:", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
