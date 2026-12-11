# test_standalone.py - 可獨立的模式（12-07）：GPU 不能用 kernel 時，本插件和 ComfyUI-GGUF 原版相同、不需要控制面；不用 GPU
# 本檔由 Claude（AI）撰寫，2026-12-07。
# 用法（ComfyUI 的 python，-B 不寫 .pyc）：
#   python -B tests\test_standalone.py [--comfyui <ComfyUI 目錄>]
# 1. 判斷（frankenstein_comfy/hw.py 的 _decide，換掉 torch 的查詢）：gfx1201 可以；其他架構、NVIDIA（非 ROCm 的 torch）、
#    沒有 GPU、ComfyUI 跑在 CPU 上、FRANKEN_GGUF=0 不行。
# 2. 照 ComfyUI 載入自訂節點的方式匯入本 repo（HIP 看不到裝置、ComfyUI 設成 CPU，判斷是「不能用」）：
#    沒有裝任何勾子（反量化、LoRA、Linear 都是 ComfyUI-GGUF 原本的函式）、HIP runtime 沒有載入、
#    本插件的節點原樣傳回模型、控制面的區段照樣登記（沒裝 ComfyUI-Frankenstein）且狀態寫出原因。
import argparse
import importlib
import importlib.util
import os
import sys
import types

os.environ["HIP_VISIBLE_DEVICES"] = "-1"           # 不碰 GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORTABLE = os.environ.get("FRANKEN_PORTABLE") or os.path.normpath(os.path.join(ROOT, "..", "..", "..", "ComfyUI-Portable"))
DEFAULT_COMFY = os.path.join(PORTABLE, "app", "ComfyUI")
fails = 0


def check(name, ok, detail=""):
    global fails
    print("%-72s %s %s" % (name, "OK" if ok else "FAIL", detail))
    if not ok:
        fails += 1


def decide_cases(hw):
    """換掉 torch 的查詢，逐種情況跑 hw._decide。"""
    import torch
    saved = (hw.ENV, torch.version.hip, torch.cuda.is_available, torch.cuda.get_device_properties, hw._device)

    def props(arch, name="GPU"):
        return lambda dev: types.SimpleNamespace(gcnArchName=arch, name=name)

    cases = [
        # (名稱, ENV, torch.version.hip, is_available, 裝置, 架構, 預期)
        ("R9700 gfx1201", "", "10.1.0", True, "cuda", "gfx1201", True),
        ("gfx1201 with target features", "", "10.1.0", True, "cuda", "gfx1201:sramecc-:xnack-", True),
        ("FRANKEN_GGUF=1 on gfx1201", "1", "10.1.0", True, "cuda", "gfx1201", True),
        ("RX 9060 gfx1200", "", "10.1.0", True, "cuda", "gfx1200", False),
        ("RDNA3 gfx1100", "", "10.1.0", True, "cuda", "gfx1100", False),
        ("MI300 gfx942", "", "10.1.0", True, "cuda", "gfx942:sramecc+:xnack-", False),
        ("NVIDIA (torch is not a ROCm build)", "", None, True, "cuda", "", False),
        ("ROCm torch, no GPU", "", "10.1.0", False, "cuda", "gfx1201", False),
        ("ComfyUI on CPU (--cpu)", "", "10.1.0", True, "cpu", "gfx1201", False),
        ("FRANKEN_GGUF=0 on gfx1201", "0", "10.1.0", True, "cuda", "gfx1201", False),
    ]
    try:
        for name, env, hip, avail, devtype, arch, want in cases:
            hw.ENV = env
            torch.version.hip = hip
            torch.cuda.is_available = (lambda v: (lambda: v))(avail)
            torch.cuda.get_device_properties = props(arch)
            hw._device = (lambda t: (lambda: torch.device(t)))(devtype)
            got, why = hw._decide()
            check("decide: %s" % name, got is want, why)

        def broken(dev):
            raise RuntimeError("HIP error")
        hw.ENV = ""
        torch.version.hip = "10.1.0"
        torch.cuda.is_available = lambda: True
        hw._device = lambda: torch.device("cuda")
        torch.cuda.get_device_properties = broken
        got, why = hw._decide()
        check("decide: query fails -> not available", got is False and "HIP error" in why, why)
    finally:
        hw.ENV, torch.version.hip, torch.cuda.is_available, torch.cuda.get_device_properties, hw._device = saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfyui", default=DEFAULT_COMFY)
    a = ap.parse_args()
    sys.path.insert(0, a.comfyui)
    import comfy.cli_args
    comfy.cli_args.args.cpu = True
    import nodes as core_nodes  # noqa: F401  （ComfyUI 載入自訂節點前已匯入）

    name = ROOT.replace(".", "_x_")
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "__init__.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    hw = sys.modules[name + ".frankenstein_comfy.hw"]

    print("1. decision")
    decide_cases(hw)

    print("2. loaded on a machine without usable kernels (ComfyUI on CPU)")
    ok, why = hw.check()
    check("hw.check(): not available", ok is False, why)
    gguf_patch = importlib.import_module(name + ".frankenstein_comfy.gguf_patch")
    lora_patch = importlib.import_module(name + ".frankenstein_comfy.lora_patch")
    quant_linear = importlib.import_module(name + ".frankenstein_comfy.quant_linear")
    control = importlib.import_module(name + ".frankenstein_comfy.control")
    hip = importlib.import_module(name + ".frankenstein_core.hip")
    dq = sys.modules[name + ".dequant"]
    ops = sys.modules[name + ".ops"]
    check("installed(): none of gguf_patch, lora_patch, quant_linear",
          not (gguf_patch.installed() or lora_patch.installed() or quant_linear.installed()))
    check("dequant.dequantize_tensor is ComfyUI-GGUF's", dq.dequantize_tensor.__module__ == name + ".dequant")
    check("ops.dequantize_tensor is the same function", ops.dequantize_tensor is dq.dequantize_tensor)
    check("GGMLLayer.get_weight is ComfyUI-GGUF's", ops.GGMLLayer.get_weight.__module__ == name + ".ops")
    check("GGMLOps.Linear.forward_ggml_cast_weights is ComfyUI-GGUF's",
          ops.GGMLOps.Linear.forward_ggml_cast_weights.__module__ == name + ".ops")
    check("HIP runtime not loaded", hip._DLL is None)

    model = object()                                   # 節點不能用 kernel 時不碰模型，原樣傳回
    calls = [
        ("FrankenQuantLinear", ("fp8", "quantize")), ("FrankenQuantLinear", ("int8", "keep q,k")),
        ("FrankenInt8Rotation", ("128",)), ("FrankenLoraAct", ("on activations",)),
        ("FrankenLoraLowp", ("bf16/f16 inputs",)), ("FrankenLoraLowp", ("f32",)),
        ("FrankenGGUFTorchDequant", ()), ("FrankenLoraComfy", ()), ("FrankenQuantActUnfused", ()),
    ]
    for cls, args in calls:
        try:
            out = mod.NODE_CLASS_MAPPINGS[cls]().patch(model, *args)
            check("node %s%s passes the model through" % (cls, args), out == (model,))
        except Exception as e:
            check("node %s%s passes the model through" % (cls, args), False, "%s: %s" % (type(e).__name__, e))
    check("node passes warned once per kind (7 kinds)", len(hw._WARNED) == 7, str(sorted(hw._WARNED)))

    print("3. control-plane sections without ComfyUI-Frankenstein")
    reg = sys.modules.get("frankenstein_registry")
    secs = sorted(reg.SECTIONS) if reg is not None else []
    check("sections registered", secs == ["gguf_dequant", "lora_act", "lora_bf16", "quant_linear"], str(secs))
    cu = [m for m in sys.modules if "frankenstein_comfy" in m and not m.startswith(name)]
    check("no ComfyUI-Frankenstein module imported", not cu, str(cu[:3]))
    st = control.gguf_dequant_status()
    check("gguf_dequant status: gpu_kernels False", st["features"]["gpu_kernels"] is False)
    check("gguf_dequant status: says why", any("unavailable" in r[1] and why in r[1] for r in st["rows"]),
          str(st["rows"][:2]))
    for f in (control.quant_linear_status, control.lora_act_status, control.lora_bf16_status):
        rows = f()["rows"]
        check("%s: hook row says GPU kernels unavailable" % f.__name__, "unavailable" in rows[0][1], rows[0][1])
    check("HIP runtime still not loaded after the status calls", hip._DLL is None)

    print("FAILS:", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
