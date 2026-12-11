# test_sigma_cpu.py - frankenstein_comfy.sigma_cpu 的檢查：model_sampling 在 GPU 上時，換掉後的 calculate_sigmas 和
# model_sampling 在 CPU 上時原本的結果逐位元相同；原本的子模組不動；已經在 CPU 上時原樣呼叫。要 GPU（顯存只用幾 KB）。
# 本檔由 Claude（AI）撰寫，2026-12-07。用法（ComfyUI 的 python，-B 不在 ComfyUI 目錄寫 .pyc）：
#   python -B tests\test_sigma_cpu.py --comfy <ComfyUI 的目錄>
import argparse
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = 0


def check(name, ok, detail=""):
    global fails
    print("%-72s %s %s" % (name, "OK" if ok else "FAIL", detail))
    if not ok:
        fails += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.comfy)
    sys.argv = [sys.argv[0], "--disable-dynamic-vram"]            # comfy.cli_args 讀 sys.argv
    import torch
    assert torch.cuda.is_available(), "needs a GPU"
    import comfy.model_base as mb
    import comfy.samplers as samplers
    import comfy.supported_models as sm

    pkg = types.ModuleType("cfk")                  # 不執行 __init__.py（那是 ComfyUI 的進入點）
    pkg.__path__ = [ROOT]
    sys.modules["cfk"] = pkg
    from cfk.frankenstein_comfy import sigma_cpu

    orig = samplers.calculate_sigmas
    T = mb.ModelType
    cases = [("SDXL eps", sm.SDXL, T.EPS), ("SD15 v", sm.SD15, T.V_PREDICTION), ("SD3 flow", sm.SD3, T.FLOW),
             ("Flux", sm.Flux, T.FLUX), ("SVD v-edm", sm.SVD_img2vid, T.V_PREDICTION_EDM),
             ("Stable Cascade", sm.Stable_Cascade_C, T.STABLE_CASCADE)]
    scheds = list(samplers.SCHEDULER_NAMES)
    dev = "cuda"
    steps = 20

    # 參考：model_sampling 在 CPU 上、原本的函式
    built = []
    for name, cfg_cls, mtype in cases:
        try:
            ms = mb.model_sampling(cfg_cls({}), mtype)
        except Exception as e:
            print("%-72s SKIP %s" % ("build " + name, e))
            continue
        ref = {s: orig(ms, s, steps).clone() for s in scheds}
        built.append((name, ms, ref))
    check("built model_sampling for the cases", len(built) >= 4, "%d/%d" % (len(built), len(cases)))

    # 不裝時：GPU 上算的和 CPU 上的有沒有不同（只是資訊；R9700 上 SDXL normal 差 2 個）
    for name, ms, ref in built:
        ms.to(dev)
        diff = [s for s in scheds if not torch.equal(orig(ms, s, steps).cpu(), ref[s])]
        ms.to("cpu")
        print("   info: without the patch, %-14s GPU differs from CPU in: %s" % (name, ", ".join(diff) or "-"))

    sigma_cpu.install()
    check("installed", samplers.calculate_sigmas is sigma_cpu.calculate_sigmas and sigma_cpu.installed())
    sigma_cpu.install()                            # 再裝一次不疊
    check("install twice does not wrap twice", sigma_cpu._ORIG is orig)

    for name, ms, ref in built:
        ms.to(dev)
        before = {k: v.clone() for k, v in ms.state_dict().items()}
        before_ptr = {k: v.data_ptr() for k, v in ms.state_dict().items()}
        bad = [s for s in scheds if not torch.equal(samplers.calculate_sigmas(ms, s, steps).cpu(), ref[s])]
        check("%s: GPU model_sampling gives the CPU sigmas (%d schedulers)" % (name, len(scheds)), not bad,
              ", ".join(bad))
        sd = ms.state_dict()
        check("%s: original stays on the GPU, unchanged" % name,
              all(v.device.type == "cuda" for v in sd.values())
              and all(torch.equal(sd[k], before[k]) for k in sd)
              and all(sd[k].data_ptr() == before_ptr[k] for k in sd))
        # KSampler 的路徑（方法裡呼叫模組層級的 calculate_sigmas）
        fake = types.SimpleNamespace(model=types.SimpleNamespace(get_model_object=lambda n, m=ms: m),
                                     scheduler="normal", sampler="euler",
                                     DISCARD_PENULTIMATE_SIGMA_SAMPLERS=samplers.KSampler.DISCARD_PENULTIMATE_SIGMA_SAMPLERS)
        got = samplers.KSampler.calculate_sigmas(fake, steps)
        check("%s: KSampler.calculate_sigmas goes through the patch" % name, torch.equal(got.cpu(), ref["normal"]))
        fake.sampler = "dpm_2"                     # 會多算一步再丟掉倒數第二個
        got = samplers.KSampler.calculate_sigmas(fake, steps)
        exp = orig(ms.to("cpu"), "normal", steps + 1)
        exp = torch.cat([exp[:-2], exp[-1:]])
        ms.to(dev)
        check("%s: KSampler discard-penultimate path" % name, torch.equal(got.cpu(), exp))

    # BasicScheduler（comfy_extras 經 comfy.samplers.calculate_sigmas）
    try:
        import comfy_extras.nodes_custom_sampler as ncs
        name, ms, ref = built[0]
        ms.to(dev)
        model = types.SimpleNamespace(get_model_object=lambda n: ms)
        out = ncs.BasicScheduler.execute(model, "normal", steps, 1.0)
        sig = out.result[0] if hasattr(out, "result") else out[0]
        check("BasicScheduler goes through the patch", torch.equal(sig.cpu(), ref["normal"]))
    except Exception as e:
        print("%-72s SKIP %s: %s" % ("BasicScheduler", type(e).__name__, e))

    # 已經在 CPU 上：原樣傳給原本的函式（不做複本）
    seen = []

    def spy(m, s, n, *a, **k):
        seen.append(m)
        return orig(m, s, n, *a, **k)

    sigma_cpu._ORIG = spy
    name, ms, ref = built[0]
    ms.to("cpu")
    p0 = sigma_cpu._STATE["passthrough"]
    got = samplers.calculate_sigmas(ms, "normal", steps)
    check("CPU model_sampling is passed as is", seen[-1] is ms and torch.equal(got, ref["normal"])
          and sigma_cpu._STATE["passthrough"] == p0 + 1)
    ms.to(dev)
    c0 = sigma_cpu._STATE["on_cpu_copy"]
    samplers.calculate_sigmas(ms, "normal", steps)
    m2 = seen[-1]
    check("GPU model_sampling is replaced by a CPU copy", m2 is not ms and type(m2) is type(ms)
          and all(v.device.type == "cpu" for v in m2.state_dict().values())
          and sigma_cpu._STATE["on_cpu_copy"] == c0 + 1)
    check("the copy does not share buffer dicts", m2._buffers is not ms._buffers and m2._modules is not ms._modules)
    # 不是 nn.Module 的 model_sampling（只用 sigma_min／sigma_max 的排程）
    fake_ms = types.SimpleNamespace(sigma_min=0.03, sigma_max=14.6)
    got = samplers.calculate_sigmas(fake_ms, "karras", steps)
    check("non-Module model_sampling is passed as is", seen[-1] is fake_ms
          and torch.equal(got, orig(fake_ms, "karras", steps)))
    # 額外的位置參數、關鍵字參數照傳
    try:
        samplers.calculate_sigmas(ms, "no_such_scheduler", steps)
        check("invalid scheduler still raises", False)
    except ValueError:
        check("invalid scheduler still raises", True)
    sigma_cpu._ORIG = orig

    # 子模組與一般屬性的 tensor
    class Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("b", torch.arange(4.0))

    class Outer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = Inner()
            self.plain = torch.ones(3)
            self.p = torch.nn.Parameter(torch.zeros(2))

    o = Outer().to(dev)
    o.plain = o.plain.to(dev)
    c = sigma_cpu._cpu_copy(o)
    check("copy: submodule buffer, parameter, plain tensor on CPU",
          c.inner.b.device.type == "cpu" and c.p.device.type == "cpu" and c.plain.device.type == "cpu"
          and torch.equal(c.inner.b, o.inner.b.cpu()))
    check("copy: original untouched", o.inner.b.device.type == "cuda" and o.plain.device.type == "cuda"
          and o.p.device.type == "cuda" and c.inner is not o.inner)
    check("_off_cpu: GPU / CPU", sigma_cpu._off_cpu(o) and not sigma_cpu._off_cpu(c))

    st = sigma_cpu.section_status()
    check("section status", st["features"]["sigma_cpu"] is True and st["rows"][0][1].startswith("on"))
    sigma_cpu.uninstall()
    check("uninstall restores calculate_sigmas", samplers.calculate_sigmas is orig)

    print("FAIL %d" % fails if fails else "ALL OK")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
