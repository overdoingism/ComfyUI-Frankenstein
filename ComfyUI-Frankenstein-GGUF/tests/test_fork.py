# test_fork.py - ComfyUI-GGUF 的 fork（12-06）是否還是 ComfyUI-GGUF 的相容替代品；不用 GPU（HIP 看不到裝置、ComfyUI 設成 CPU）
# 本檔由 Claude（AI）撰寫，2026-12-06。
# 用法（ComfyUI 的 python，-B 不寫 .pyc）：
#   python -B tests\test_fork.py [--comfyui <ComfyUI 目錄>]
# 照 ComfyUI 載入自訂節點的方式（模組名是資料夾的路徑）匯入本 repo 的 __init__.py，檢查：
# 1. 節點：ComfyUI-GGUF 的六個載入節點（類別名稱、顯示名稱與原版相同）＋本 repo 的節點。
# 2. 其他插件找 ComfyUI-GGUF 的方式（照 ComfyUI-H3-Multishot 2.7.2）：
#    NODE_CLASS_MAPPINGS["UnetLoaderGGUF"／"CLIPLoaderGGUF"] 的模組有 GGMLOps、GGUFModelPatcher、gguf_clip_loader；
#    gguf_clip_loader 所在的模組有 gguf_mmproj_loader、gguf_sd_loader、dequantize_tensor；
#    掃 sys.modules 找「IMG_ARCH_LIST 是 set、又有 TXT_ARCH_LIST」的模組，找到的是本 repo 的 loader。
# 3. 勾子裝在本 repo 的 ComfyUI-GGUF 上：dequant 與 ops 的 dequantize_tensor 都是換過的同一個函式；
#    GGMLLayer.get_weight、GGMLOps.Linear.forward_ggml_cast_weights 是換過的；三個 installed() 都是 True。
# 4. （2026-12-10）換過的 Linear 沒有作用中的格式時，把融合 Linear 的參數（ComfyUI-GGUF #496）原樣交給原本的函式：
#    input_act、residual 的結果和 ComfyUI 的 eager 做法逐位元相同（CPU 上的 tensor，勾子都照原本的函式）。
import argparse
import importlib.util
import os
import sys

os.environ["HIP_VISIBLE_DEVICES"] = "-1"           # 不碰 GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORTABLE = os.environ.get("FRANKEN_PORTABLE") or os.path.normpath(os.path.join(ROOT, "..", "..", "..", "ComfyUI-Portable"))
DEFAULT_COMFY = os.path.join(PORTABLE, "app", "ComfyUI")
GGUF_NODES = {
    "UnetLoaderGGUF": "Unet Loader (GGUF)", "CLIPLoaderGGUF": "CLIPLoader (GGUF)",
    "DualCLIPLoaderGGUF": "DualCLIPLoader (GGUF)", "TripleCLIPLoaderGGUF": "TripleCLIPLoader (GGUF)",
    "QuadrupleCLIPLoaderGGUF": "QuadrupleCLIPLoader (GGUF)", "UnetLoaderGGUFAdvanced": "Unet Loader (GGUF/Advanced)",
}
fails = 0


def check(name, ok, detail=""):
    global fails
    print("%-72s %s %s" % (name, "OK" if ok else "FAIL", detail))
    if not ok:
        fails += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfyui", default=DEFAULT_COMFY)
    a = ap.parse_args()
    sys.path.insert(0, a.comfyui)
    import comfy.cli_args
    comfy.cli_args.args.cpu = True
    import nodes as core_nodes

    # ComfyUI 的 load_custom_node：模組名＝資料夾路徑（"." 換成 "_x_"），從 __init__.py 匯入
    name = ROOT.replace(".", "_x_")
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "__init__.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    # 12-07 起 GPU 不能用 kernel 時不裝勾子（可獨立的模式，tests\test_standalone.py）；這裡不碰 GPU，
    # 所以先把判斷設成「可以用」，檢查勾子裝在哪一份上（裝勾子本身不載入 kernel）。
    hw = importlib.import_module(name + ".frankenstein_comfy.hw")
    hw._STATE = (True, "set by test_fork")
    spec.loader.exec_module(mod)
    for k, v in mod.NODE_CLASS_MAPPINGS.items():
        core_nodes.NODE_CLASS_MAPPINGS[k] = v

    print("1. nodes")
    for k, title in GGUF_NODES.items():
        check("node %s" % k, k in mod.NODE_CLASS_MAPPINGS and mod.NODE_DISPLAY_NAME_MAPPINGS.get(k) == title)
    franken = [k for k in mod.NODE_CLASS_MAPPINGS if k.startswith("Franken")]
    check("Frankenstein nodes (7)", len(franken) == 7, str(sorted(franken)))     # 12-06 加 int8 Hadamard rotation

    print("2. how other plugins find ComfyUI-GGUF (as ComfyUI-H3-Multishot 2.7.2 does)")
    gg = sys.modules[core_nodes.NODE_CLASS_MAPPINGS["CLIPLoaderGGUF"].__module__]
    check("CLIPLoaderGGUF module is this repo's nodes.py", gg.__name__ == name + ".nodes")
    check("nodes module: GGMLOps, GGUFModelPatcher, gguf_clip_loader",
          all(hasattr(gg, x) for x in ("GGMLOps", "GGUFModelPatcher", "gguf_clip_loader")))
    gl = sys.modules[gg.gguf_clip_loader.__module__]
    check("loader module: gguf_mmproj_loader, gguf_sd_loader, dequantize_tensor",
          all(callable(getattr(gl, x, None)) for x in ("gguf_mmproj_loader", "gguf_sd_loader", "dequantize_tensor")))
    unet = sys.modules[core_nodes.NODE_CLASS_MAPPINGS["UnetLoaderGGUF"].__module__]
    check("UnetLoaderGGUF module is the same nodes module", unet is gg)
    found = [m for m in list(sys.modules.values())
             if m is not None and isinstance(getattr(m, "IMG_ARCH_LIST", None), set) and hasattr(m, "TXT_ARCH_LIST")]
    check("modules with IMG_ARCH_LIST (set) + TXT_ARCH_LIST: only this repo's loader",
          found == [gl], str([m.__name__ for m in found]))

    print("3. hooks on this repo's ComfyUI-GGUF")
    from importlib import import_module
    gguf_patch = import_module(name + ".frankenstein_comfy.gguf_patch")
    lora_patch = import_module(name + ".frankenstein_comfy.lora_patch")
    quant_linear = import_module(name + ".frankenstein_comfy.quant_linear")
    dq = sys.modules[name + ".dequant"]
    ops = sys.modules[name + ".ops"]
    check("installed(): gguf_patch, lora_patch, quant_linear",
          gguf_patch.installed() and lora_patch.installed() and quant_linear.installed())
    check("dequant.dequantize_tensor replaced", dq.dequantize_tensor is not gguf_patch._ORIG
          and dq.dequantize_tensor.__module__ == gguf_patch.__name__)
    check("ops.dequantize_tensor is the same replacement", ops.dequantize_tensor is dq.dequantize_tensor)
    check("original kept for the A/B node", gguf_patch._ORIG.__module__ == name + ".dequant")
    check("GGMLLayer.get_weight replaced", ops.GGMLLayer.get_weight.__module__ == lora_patch.__name__)
    check("GGMLOps.Linear.forward_ggml_cast_weights replaced",
          ops.GGMLOps.Linear.forward_ggml_cast_weights.__module__ == quant_linear.__name__)
    check("quant_linear finds this repo's ops", quant_linear._find_gguf_ops() is ops)

    print("4. hooked Linear passes fused-linear kwargs through (ComfyUI-GGUF #496)")
    import numpy as np
    import torch
    import torch.nn.functional as F
    import gguf
    import comfy.ops
    rng = np.random.default_rng(496)
    K, N, M = 64, 96, 5
    qd = gguf.quants.quantize((rng.standard_normal((N, K)) * 0.05).astype(np.float32), gguf.GGMLQuantizationType.Q8_0)
    lin = ops.GGMLOps.Linear(K, N, bias=False)
    lin.weight = torch.nn.Parameter(ops.GGMLTensor(torch.from_numpy(qd.copy()), tensor_type=gguf.GGMLQuantizationType.Q8_0,
                                                    tensor_shape=torch.Size([N, K])), requires_grad=False)
    lin.bias = None
    x = torch.from_numpy(rng.standard_normal((M, 2 * K)).astype(np.float32)).to(torch.bfloat16)
    x1 = x[:, :K].contiguous()
    r = torch.from_numpy(rng.standard_normal((M, N)).astype(np.float32)).to(torch.bfloat16)
    scale = torch.tensor(0.5, dtype=torch.bfloat16)
    w_deq, _ = lin.cast_bias_weight(x1)
    check("hooked, no kwargs", torch.equal(lin(x1), F.linear(x1, w_deq)))
    check("hooked, input_act=swiglu", torch.equal(lin.forward_ggml_cast_weights(x, input_act="swiglu"),
                                                  F.linear(comfy.ops._eager_input_act(x, "swiglu"), w_deq)))
    check("hooked, residual", torch.equal(lin.forward_ggml_cast_weights(x1, residual=r, residual_scale=scale),
                                          comfy.ops._linear_residual(F.linear(x1, w_deq), r, scale)))

    print("FAILS:", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
