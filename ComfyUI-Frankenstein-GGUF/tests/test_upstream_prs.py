# test_upstream_prs.py - 2026-12-10 併進的 ComfyUI-GGUF PR（#472、#493、#495、#496）；不用 GPU（HIP 看不到裝置、ComfyUI 設成 CPU）
# 本檔由 Claude（AI）撰寫，2026-12-10。
# 用法（ComfyUI 的 python，-B 不寫 .pyc）：
#   python -B tests\test_upstream_prs.py [--comfyui <ComfyUI 目錄>]
# 照 ComfyUI 載入自訂節點的方式匯入本 repo（GPU 不能用 kernel 的模式，勾子不裝：測的是 ComfyUI-GGUF 原本的函式），檢查：
# 1. #472：13 種格式的反量化和併進之前（6ea2651e 的 dequant.py）逐位元相同（隨機的區塊資料，含 f16 的特殊值）。
# 2. #493：minimax_h3 在 IMG_ARCH_LIST 裡。
# 3. #495：_mmap_detach_cpu 之後參數不再指向 mmap 的記憶體、內容相同、GGMLTensor 的 tensor_type／tensor_shape／patches 保留。
# 4. #496：GGMLOps.Linear 收 input_act、residual：和 ComfyUI 的 eager 做法（_eager_input_act → F.linear → _linear_residual）逐位元相同；
#    不帶參數時和原本相同。
import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile

os.environ["HIP_VISIBLE_DEVICES"] = "-1"           # 不碰 GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORTABLE = os.environ.get("FRANKEN_PORTABLE") or os.path.normpath(os.path.join(ROOT, "..", "..", "..", "ComfyUI-Portable"))
DEFAULT_COMFY = os.path.join(PORTABLE, "app", "ComfyUI")
BASE = "6ea2651e"                                  # 併進之前的 ComfyUI-GGUF main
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
    import numpy as np
    import torch
    import torch.nn.functional as F
    import gguf
    import comfy.ops

    name = ROOT.replace(".", "_x_")
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "__init__.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    hw = importlib.import_module(name + ".frankenstein_comfy.hw")
    hw._STATE = (False, "set by test_upstream_prs")          # 不裝勾子：測 ComfyUI-GGUF 原本的函式
    spec.loader.exec_module(mod)
    dq = sys.modules[name + ".dequant"]
    ops = sys.modules[name + ".ops"]
    loader = sys.modules[name + ".loader"]
    nodes = sys.modules[name + ".nodes"]

    print("1. #472 dequant constants cached: bit-identical to %s" % BASE)
    src = subprocess.run(["git", "-C", ROOT, "show", BASE + ":dequant.py"], capture_output=True, check=True).stdout
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "dequant_base.py")
        open(p, "wb").write(src)
        bspec = importlib.util.spec_from_file_location("dequant_base_" + BASE, p)
        base = importlib.util.module_from_spec(bspec)
        bspec.loader.exec_module(base)
    rng = np.random.default_rng(472)
    for qtype in dq.dequantize_functions:
        block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
        n_blocks = 64
        raw = rng.integers(0, 256, size=n_blocks * type_size, dtype=np.uint8)
        data = torch.from_numpy(raw.copy())
        oshape = (n_blocks * block_size,)
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            a_out = dq.dequantize(data, qtype, oshape, dtype=dtype)
            b_out = base.dequantize(data, qtype, oshape, dtype=dtype)
            same = a_out.dtype == b_out.dtype and a_out.shape == b_out.shape and \
                a_out.contiguous().view(torch.uint8).numpy().tobytes() == b_out.contiguous().view(torch.uint8).numpy().tobytes()
            if not same:
                check("%s %s" % (qtype.name, dtype), False)
        check("%s: f16 / bf16 / f32" % qtype.name, True) if fails == 0 else None
    check("constants cached once per (values, device, dtype)", 0 < len(dq._const_cache) <= 12, str(len(dq._const_cache)))

    print("2. #493 minimax_h3 in IMG_ARCH_LIST")
    check("minimax_h3 in loader.IMG_ARCH_LIST", "minimax_h3" in loader.IMG_ARCH_LIST)

    print("3. #495 mmap detach on the CPU")
    with tempfile.TemporaryDirectory() as td:
        fn = os.path.join(td, "w.bin")
        q = rng.integers(0, 256, size=(32, 34), dtype=np.uint8)
        q.tofile(fn)
        mm = np.memmap(fn, dtype=np.uint8, mode="r", shape=(32, 34))
        t = torch.from_numpy(mm)                                       # 只讀的 mmap（和 ComfyUI-GGUF 載入時相同，會警告）
        g = ops.GGMLTensor(t, tensor_type=gguf.GGMLQuantizationType.Q8_0, tensor_shape=torch.Size([32, 32]), patches=["p"])
        lin = ops.GGMLOps.Linear(32, 32, bias=False)
        lin.weight = torch.nn.Parameter(g, requires_grad=False)
        before = lin.weight.data_ptr()
        nodes.GGUFModelPatcher._mmap_detach_cpu(None, lin)
        w = lin.weight
        check("weight no longer points at the mmap", w.data_ptr() != before)
        check("same bytes", w.detach().contiguous().view(torch.uint8).numpy().tobytes() == q.tobytes())
        check("GGMLTensor: tensor_type, tensor_shape, patches kept",
              getattr(w, "tensor_type", None) == gguf.GGMLQuantizationType.Q8_0 and
              tuple(getattr(w, "tensor_shape", ())) == (32, 32) and getattr(w, "patches", None) == ["p"],
              "%s %s %s" % (type(w).__name__, getattr(w, "tensor_type", None), getattr(w, "tensor_shape", None)))
        del lin, w, g, t, mm

    print("4. #496 fused-linear kwargs in GGMLOps.Linear")
    K, N, M = 64, 96, 5
    wf = (rng.standard_normal((N, K)) * 0.05).astype(np.float32)
    qd = gguf.quants.quantize(wf, gguf.GGMLQuantizationType.Q8_0)
    lin = ops.GGMLOps.Linear(K, N, bias=False)
    lin.weight = torch.nn.Parameter(ops.GGMLTensor(torch.from_numpy(qd.copy()), tensor_type=gguf.GGMLQuantizationType.Q8_0,
                                                    tensor_shape=torch.Size([N, K])), requires_grad=False)
    lin.bias = None
    x = torch.from_numpy(rng.standard_normal((M, 2 * K)).astype(np.float32)).to(torch.bfloat16)
    x1 = x[:, :K].contiguous()
    r = torch.from_numpy(rng.standard_normal((M, N)).astype(np.float32)).to(torch.bfloat16)
    scale = torch.tensor(0.5, dtype=torch.bfloat16)
    plain = lin(x1)
    w_deq, _ = lin.cast_bias_weight(x1)
    check("no kwargs: same as F.linear on the dequantized weight", torch.equal(plain, F.linear(x1, w_deq)))
    got = lin.forward_ggml_cast_weights(x, input_act="swiglu")
    ref = F.linear(comfy.ops._eager_input_act(x, "swiglu"), lin.cast_bias_weight(x1)[0])
    check("input_act=swiglu: same as ComfyUI's eager path", torch.equal(got, ref))
    got = lin.forward_ggml_cast_weights(x1, residual=r, residual_scale=scale)
    ref = comfy.ops._linear_residual(F.linear(x1, w_deq), r, scale)
    check("residual: same as ComfyUI's eager path", torch.equal(got, ref))

    print("FAILS:", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
