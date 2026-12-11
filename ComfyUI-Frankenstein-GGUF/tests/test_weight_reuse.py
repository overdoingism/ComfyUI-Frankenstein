# test_weight_reuse.py - weight_reuse（範圍內同一個 GGUF Linear 的權重只準備一次）的檢查。要 GPU 與 ComfyUI（只匯入模組）。
# 本檔由 Claude（AI）撰寫，2026-12-11。用法（ComfyUI 的 python，-B 不寫 .pyc）：
#   python -B tests\test_weight_reuse.py [--comfyui <ComfyUI 目錄>]
# 一對像 MLP 的 GGUF Linear（Q5_1、Q4_K，帶 LoRA 與 bias），輸入分兩半各算一次（同 ComfyUI v0.48.0 的 MiniMax H3 MLP）：
# 1. 一般路徑（反量化＋LoRA＋F.linear）：範圍內與範圍外的輸出逐位元相同；範圍內每層只準備一次（第二半用同一個 tensor）。
# 2. 量化 Linear（int8＋旋轉 128、fp8；合成的權重準備，以及 FRANKEN_QUANT_PREP 關時分開的準備）：同上。
# 3. 範圍外不記；巢狀的範圍各自一份；GGMLOps.Linear.franken_weight_reuse 就是 scope；uninstall 還原。
import argparse
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORTABLE = os.environ.get("FRANKEN_PORTABLE") or os.path.normpath(os.path.join(ROOT, "..", "..", "..", "ComfyUI-Portable"))
DEFAULT_COMFY = os.path.join(PORTABLE, "app", "ComfyUI")
fails = 0


def check(name, ok, detail=""):
    global fails
    print("%-74s %s %s" % (name, "OK" if ok else "FAIL", detail))
    if not ok:
        fails += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfyui", default=DEFAULT_COMFY)
    a = ap.parse_args()
    sys.path.insert(0, a.comfyui)
    import torch
    import gguf
    import comfy.model_management  # noqa: F401
    from comfy.weight_adapter.lora import LoRAAdapter

    pkg = types.ModuleType("cfgg")
    pkg.__path__ = [ROOT]
    sys.modules["cfgg"] = pkg
    sys.modules.setdefault("server", types.ModuleType("server"))
    from cfgg import ops
    from cfgg.frankenstein_comfy import gguf_patch, lora_patch, quant_linear, weight_reuse
    assert gguf_patch.install() and lora_patch.install(native_dequant=True) and quant_linear.install()
    check("install", weight_reuse.install())
    check("GGMLOps.Linear.franken_weight_reuse is scope", ops.GGMLOps.Linear.franken_weight_reuse is weight_reuse.scope)

    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(11)
    Q = gguf.GGMLQuantizationType
    F16 = {Q.Q5_1: [0, 2], Q.Q4_K: [0, 2]}
    SIZE = {Q.Q5_1: (32, 24), Q.Q4_K: (256, 144)}

    def bits(x, y):
        it = torch.int32 if x.element_size() == 4 else torch.int16
        return x.shape == y.shape and torch.equal(x.contiguous().view(it), y.contiguous().view(it))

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

    def layer(qt, m, k):
        lin = ops.GGMLOps.Linear(k, m, bias=True)
        lin.dequant_dtype = None
        lin.weight = torch.nn.Parameter(ops.GGMLTensor(blocks(qt, m, k), tensor_type=qt, tensor_shape=torch.Size([m, k]),
                                                       patches=[([lora(m, k, 32, 32.0)], "w")]), requires_grad=False)
        lin.bias = torch.nn.Parameter(ops.GGMLTensor((torch.randn(m, generator=g) * 0.1).to(dev), tensor_type=Q.F32,
                                                     tensor_shape=torch.Size([m]), patches=[]), requires_grad=False)
        lin.comfy_cast_weights = True
        return lin

    H, F = 512, 1024
    fc1, fc2 = layer(Q.Q5_1, 2 * F, H), layer(Q.Q4_K, H, F)

    def mlp(x):
        gte, up = fc1(x).chunk(2, dim=-1)
        return fc2(torch.nn.functional.silu(gte) * up)

    def halves(h, reuse):
        h = h.clone()
        with (weight_reuse.scope() if reuse else torch.no_grad()):
            for hs in h.tensor_split(2):
                hs.copy_(mlp(hs))
        return h

    x = (torch.randn(1000, H, generator=g) * 2).to(torch.bfloat16).to(dev)
    with torch.no_grad():
        # 1. 一般路徑
        ref = halves(x, False)
        s0 = dict(weight_reuse.STATS)
        got = halves(x, True)
        d = {k: weight_reuse.STATS[k] - s0[k] for k in s0}
        check("plain: halves in scope == halves without scope (bit-identical)", bits(got, ref))
        check("plain: each layer prepared once (2 misses, 2 hits)", d == {"scopes": 1, "hits": 2, "misses": 2}, str(d))
        full = mlp(x)                                       # 參考用：分兩半和一次算是否相同看 GEMM 選的解，不算 FAIL
        print("%-74s %s" % ("(info) halves vs one call", "bit-identical" if bits(ref, full) else
                            "differ (GEMM solutions depend on M; not this module's concern)"))
        with weight_reuse.scope():
            w1 = fc1.cast_bias_weight(x)
            w2 = fc1.cast_bias_weight(x)
            with weight_reuse.scope():                      # 巢狀：內層自己一份
                w3 = fc1.cast_bias_weight(x)
            w4 = fc1.cast_bias_weight(x)
        check("same tensor inside a scope", w1[0] is w2[0] and w1[1] is w2[1] and w4[0] is w1[0])
        check("nested scope has its own copy", w3[0] is not w1[0] and bits(w3[0], w1[0]))
        s1 = dict(weight_reuse.STATS)
        o1 = fc1.cast_bias_weight(x)
        o2 = fc1.cast_bias_weight(x)
        check("outside a scope: prepared every call, not cached", o1[0] is not o2[0] and weight_reuse.STATS == s1)

        # 2. 量化 Linear
        for fmt, rot in (("int8", 128), ("fp8", 0)):
            for fused in (True, False):
                saved = quant_linear.PREP_FUSED
                quant_linear.PREP_FUSED = fused
                try:
                    wrap = quant_linear.wrapper(fmt, rot=rot)
                    ref = wrap(lambda: halves(x, False))
                    s0 = dict(weight_reuse.STATS)
                    got = wrap(lambda: halves(x, True))
                    d = {k: weight_reuse.STATS[k] - s0[k] for k in s0}
                finally:
                    quant_linear.PREP_FUSED = saved
                tag = "%s%s %s prep" % (fmt, " rot %d" % rot if rot else "", "fused" if fused else "unfused")
                check("quantized %s: in scope == without scope (bit-identical)" % tag, bits(got, ref))
                # 合成：每層 1 次準備（quant_fused）；分開：cast_bias_weight＋prepare_weight 各 1 次
                want = 2 if fused else 4
                check("quantized %s: each layer prepared once" % tag, d["misses"] == want and d["hits"] == want, str(d))

        # 3. uninstall
        weight_reuse.uninstall()
        check("uninstall restores cast_bias_weight and removes the attribute",
              not weight_reuse.installed() and not hasattr(ops.GGMLOps.Linear, "franken_weight_reuse"))
    print("FAILS:", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
