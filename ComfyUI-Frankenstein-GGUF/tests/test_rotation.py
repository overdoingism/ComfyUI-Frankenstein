# test_rotation.py - 量化 Linear 的 int8 加區塊 Hadamard 旋轉（rotation＋quant_linear 的勾子）
# 本檔由 Claude（AI）撰寫，2026-12-06（12-06 先是 torch 原型的 test_rot_proto.py，kernel 版改寫成這個）。
# 要 GPU（gfx1201）與 ComfyUI（不啟動伺服器，只匯入 comfy 與本 repo 的 ComfyUI-GGUF 的 ops）。
# 用法（ComfyUI 的 python，-B 不寫 .pyc）：python -B tests\test_rotation.py [--comfyui <ComfyUI 目錄>]
# kernel 本身（旋轉＋量化、GGUF 的權重準備）和 torch 參考的逐位元比對在 frankenstein-kernels 的 tests\test_linear.py、
# tests\test_weight.py；這裡驗證接法：
# 1. wrapper：apply_model 期間 block() 是設定的寬度，巢狀與例外都會還原；不支援的寬度拒絕。
# 2. 勾子（GGMLOps.Linear.forward_ggml_cast_weights）在 int8＋旋轉時，合成的權重準備（GGUF →（LoRA）→ 旋轉 → 片段）
#    和分開的（ComfyUI 的反量化＋LoRA → QuantLinear.prepare_weight(w, "int8", rot)）逐位元相同，輸出也和
#    QuantLinear.linear(..., rot) 相同；多種 GGUF 格式 × bf16／f16 × 有／無 LoRA × 寬 128／256。
# 3. 不旋轉的情況：K 不是寬度的倍數 → 和一般的 int8 逐位元相同；fp8 → 和沒有旋轉時逐位元相同；
#    沒有 wrapper → 和一般的 int8 相同。
# 4. 有離群通道的權重與 activation：經勾子的誤差（對 f64）旋轉後明顯比 int8 小。
import argparse
import collections
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# ComfyUI-Portable：環境變數 FRANKEN_PORTABLE，沒設就用 ../../../ComfyUI-Portable（本 repo 放在工作區的 repos\ 底下、工作區和 ComfyUI-Portable 並排時）
PORTABLE = os.environ.get("FRANKEN_PORTABLE") or os.path.normpath(os.path.join(ROOT, "..", "..", "..", "ComfyUI-Portable"))
DEFAULT_COMFY = os.path.join(PORTABLE, "app", "ComfyUI")
fails = 0
count = 0


def check(name, ok, info=""):
    global fails, count
    count += 1
    if not ok:
        fails += 1
    print("  %s %-78s %s" % ("ok  " if ok else "FAIL", name, info))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfyui", default=DEFAULT_COMFY)
    a = ap.parse_args()
    sys.path.insert(0, a.comfyui)
    import torch
    import gguf
    import comfy.model_management  # noqa: F401
    from comfy.weight_adapter.lora import LoRAAdapter

    pkg = types.ModuleType("cfgg")                         # 本插件（不執行 __init__.py）
    pkg.__path__ = [ROOT]
    sys.modules["cfgg"] = pkg
    sys.modules.setdefault("server", types.ModuleType("server"))
    from cfgg import ops
    from cfgg.frankenstein_comfy import gguf_patch, lora_patch, quant_linear, rotation
    from cfgg.frankenstein_core import linear as ql

    assert gguf_patch.install() and lora_patch.install(native_dequant=True) and quant_linear.install()
    L = quant_linear._engine()
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(11)
    Q = gguf.GGMLQuantizationType
    F16 = {Q.Q4_0: [0], Q.Q5_1: [0, 2], Q.Q8_0: [0], Q.Q4_K: [0, 2], Q.Q6_K: [208]}
    SIZE = {Q.Q4_0: (32, 18), Q.Q5_1: (32, 24), Q.Q8_0: (32, 34), Q.Q4_K: (256, 144), Q.Q6_K: (256, 210)}

    def bits(t):
        return t.reshape(-1).contiguous().view(torch.int16 if t.element_size() == 2 else torch.uint8)

    def same(tag, x, y):
        ok = x is not None and y is not None and x.shape == y.shape and torch.equal(bits(x), bits(y))
        info = ""
        if not ok and x is not None and y is not None and x.shape == y.shape:
            info = "%d differ" % (bits(x) != bits(y)).sum().item()
        check(tag, ok, info)

    def blocks(qt, m, k):
        bs, ts = SIZE[qt]
        n = m * k // bs
        b = torch.randint(0, 256, (n, ts), dtype=torch.uint8, generator=g)
        for off in F16[qt]:
            b[:, off:off + 2] = (torch.rand(n, generator=g) * 2e-3 + 1e-4).to(torch.float16).view(torch.uint8).reshape(n, 2)
        return b.reshape(-1).to(dev)

    def lora(m, k, r, alpha):
        up = (torch.randn(m, r, generator=g) * 0.02).to(torch.bfloat16)
        down = (torch.randn(r, k, generator=g) * 0.02).to(torch.bfloat16)
        return (1.0, LoRAAdapter(set(), (up, down, alpha, None, None, None)), 1.0, None, None)

    def layer(qt, m, k, patches):
        lin = ops.GGMLOps.Linear(k, m, bias=True)
        lin.dequant_dtype = None
        lin.weight = torch.nn.Parameter(ops.GGMLTensor(blocks(qt, m, k), tensor_type=qt, tensor_shape=torch.Size([m, k]),
                                                       patches=[(patches, "w")]), requires_grad=False)
        lin.bias = torch.nn.Parameter(ops.GGMLTensor((torch.randn(m, generator=g) * 0.1).to(dev), tensor_type=Q.F32,
                                                     tensor_shape=torch.Size([m]), patches=[]), requires_grad=False)
        return lin

    def run(lin, x, fmt, rot, fused=True, node_rot=0):
        """經勾子跑一次（作用中的格式＝fmt；rot＝「int8 Hadamard rotation」節點的寬度，0＝沒有那個 wrapper；
        node_rot＝量化 Linear 節點的 rotation（12-07），0＝off）。"""
        quant_linear.PREP_FUSED = fused
        quant_linear._ACTIVE.append((fmt, frozenset(), collections.Counter(), node_rot))
        if rot:
            rotation._ROT.append(rot)
        try:
            return lin.forward_ggml_cast_weights(x)
        finally:
            if rot:
                rotation._ROT.pop()
            quant_linear._ACTIVE.pop()
            quant_linear.PREP_FUSED = True

    print("1. wrapper")
    seen = []
    ex = lambda *a, **k: seen.append(rotation.block()) or "r"
    outer = rotation.wrapper(256)
    inner = rotation.wrapper(128)
    r = outer(lambda: inner(ex) and seen.append(rotation.block()))
    check("block() inside / nested / after", seen == [128, 256] and rotation.block() == 0, str(seen))
    try:
        rotation.wrapper(128)(lambda: 1 / 0)
    except ZeroDivisionError:
        pass
    check("exception restores", rotation.block() == 0)
    try:
        rotation.wrapper(512)
        bad = False
    except ValueError:
        bad = True
    check("width 512 refused", bad)

    print("2. int8 + rotation through the hook: fused == unfused == QuantLinear.linear(rot)")
    m, k, n = 384, 1280, 77
    for qt in SIZE:
        for dt in (torch.bfloat16, torch.float16):
            for use_lora in (False, True):
                lin = layer(qt, m, k, [lora(m, k, 32, 16.0)] if use_lora else [])
                x = torch.randn(1, n, k, generator=g).to(dt).to(dev)
                w, bias = lin.cast_bias_weight(x)                      # ComfyUI-GGUF 的反量化（＋LoRA）
                for rot in rotation.BLOCKS:
                    tag = "%s %s%s rot %d" % (qt.name, str(dt)[6:], " lora" if use_lora else "", rot)
                    got = quant_linear._prepare_fused(lin, x, "int8", False, rot)
                    rf, ra = L.prepare_weight(w, "int8", rot)
                    same("prep frag  " + tag, got[0][0] if got else None, rf)
                    same("prep alpha " + tag, got[0][1] if got else None, ra)
                    ref = L.linear(x, None, bias, fmt="int8", prepared=(rf, ra), rot=rot)
                    same("hook fused   " + tag, run(lin, x, "int8", rot, True), ref)
                    same("hook unfused " + tag, run(lin, x, "int8", rot, False), ref)
                del lin, w, bias

    print("3. cases without rotation")
    for dt in (torch.bfloat16, torch.float16):
        lin = layer(Q.Q8_0, m, 1216, [])                           # 1216＝19×64：不是 128 的倍數
        x = torch.randn(1, n, 1216, generator=g).to(dt).to(dev)
        same("K=1216 %s rot 128 == plain int8" % str(dt)[6:], run(lin, x, "int8", 128), run(lin, x, "int8", 0))
        lin = layer(Q.Q5_1, m, k, [])
        x = torch.randn(1, n, k, generator=g).to(dt).to(dev)
        same("fp8 %s rot 128 == fp8" % str(dt)[6:], run(lin, x, "fp8", 128), run(lin, x, "fp8", 0))
        w, bias = lin.cast_bias_weight(x)
        same("int8 %s without wrapper == QuantLinear int8" % str(dt)[6:], run(lin, x, "int8", 0),
             L.linear(x, None, bias, fmt="int8", prepared=L.prepare_weight(w, "int8")))

    print("3b. rotation from the quantized Linear node (12-07) == the rotation node")
    lin = layer(Q.Q5_1, m, k, [lora(m, k, 32, 16.0)])
    for dt in (torch.bfloat16, torch.float16):
        x = torch.randn(1, n, k, generator=g).to(dt).to(dev)
        for b in rotation.BLOCKS:
            same("node rotation %d %s == rotation node" % (b, str(dt)[6:]), run(lin, x, "int8", 0, node_rot=b),
                 run(lin, x, "int8", b))
        same("rotation node 256 wins over node rotation 128 %s" % str(dt)[6:], run(lin, x, "int8", 256, node_rot=128),
             run(lin, x, "int8", 256))
        same("node rotation off %s == plain int8" % str(dt)[6:], run(lin, x, "int8", 0, node_rot=0), run(lin, x, "int8", 0))
        same("fp8 %s ignores node rotation" % str(dt)[6:], run(lin, x, "fp8", 0, node_rot=128), run(lin, x, "fp8", 0))
    del lin

    print("4. outliers through the hook (error vs f64)")
    lin = layer(Q.Q8_0, 512, 2048, [])
    for dt in (torch.bfloat16, torch.float16):
        x = torch.randn(1, 1024, 2048, generator=g)
        x[..., torch.randperm(2048, generator=g)[:8]] *= 50        # 8 個離群通道
        x = x.to(dt).to(dev)
        w, bias = lin.cast_bias_weight(x)
        exact = x.double() @ w.double().t() + bias.double()
        nrm = torch.linalg.norm(exact)
        err = lambda y: (torch.linalg.norm(y.double() - exact) / nrm).item()
        e8 = err(run(lin, x, "int8", 0))
        er = {rot: err(run(lin, x, "int8", rot)) for rot in rotation.BLOCKS}
        check("%s rotated < 0.5 x int8" % str(dt)[6:], all(e < 0.5 * e8 for e in er.values()),
              "int8 %.3f%%  " % (100 * e8) + "  ".join("rot%d %.3f%%" % (b, 100 * e) for b, e in er.items()))

    print("%d checks, %d failed" % (count, fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
