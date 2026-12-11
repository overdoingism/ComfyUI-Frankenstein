# test_lora.py - lora_patch（GGUF 權重上的 LoRA 合成一個 kernel）與 quant_linear 的權重準備合成，和 ComfyUI 原本的路徑逐位元比對
# 本檔由 Claude（AI）撰寫，2026-12-03。要 GPU 與 ComfyUI（不啟動伺服器，只匯入 comfy 與 ComfyUI-GGUF 的模組；
# 12-06 起是本 repo fork 進來的那份）。
# 用法（ComfyUI 的 python，-B 不寫 .pyc）：
#   python -B tests\test_lora.py [--comfyui <ComfyUI 目錄>]
# 1. GGMLLayer.get_weight：換掉之後 vs ComfyUI-GGUF 原本的（裡面是 comfy.lora.calculate_weight＋LoRAAdapter），
#    多種格式 × bf16／f16 × LoRA 組合（一個、兩個、alpha 沒有、強度不是 1、dequant_dtype＝target）；
#    不符合條件的（DoRA、strength_model≠1、offset）交回原本的函式（結果當然相同，這裡確認沒有出錯）。
# 2. quant_linear._prepare_fused（GGUF →（LoRA）→ fp8／int8 片段）vs linear.QuantLinear.prepare_weight(原本 get_weight 的結果)。
# 3. LoRA 作用在 activation 上（有損，只報告誤差）：和 f64 的精確值比，對照 ComfyUI 的合進權重（bf16）。
# 4. up@down 用 LoRA 的型別（有損，12-04）：bf16／f16 的 LoRA，diff 與最後的權重對 f64 的誤差和 f32 路徑同級；
#    get_weight 與量化 Linear 的權重準備都走它；f32 的 LoRA、up 與 down 型別不同時和 f32 路徑逐位元相同。
#    12-04 改成預設開：沒有節點時照預設（和節點開著逐位元相同），節點設 f32 時和原本的 f32 路徑逐位元相同。
#    1～3 和 ComfyUI 逐位元比，up@down 的預設先設成 f32（等於 FRANKEN_LORA_BF16=0）。
import argparse
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# ComfyUI-Portable：環境變數 FRANKEN_PORTABLE，沒設就用 ../../../ComfyUI-Portable（本 repo 放在工作區的 repos\ 底下、工作區和 ComfyUI-Portable 並排時）
PORTABLE = os.environ.get("FRANKEN_PORTABLE") or os.path.normpath(os.path.join(ROOT, "..", "..", "..", "ComfyUI-Portable"))
DEFAULT_COMFY = os.path.join(PORTABLE, "app", "ComfyUI")
fails = 0
count = 0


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
    sys.modules.setdefault("server", types.ModuleType("server"))   # 計數器取 prompt_id 時不去匯入 ComfyUI 的 server.py
    # 本 repo 的 ComfyUI-GGUF（12-06 起 fork 進來）：只匯入 ops.py／dequant.py，勾子接的就是這份
    from cfgg import ops
    from cfgg.frankenstein_comfy import control, gguf_patch, lora_patch, quant_linear
    default_on = control.LOWP_DEFAULT_ON
    control.LOWP_DEFAULT_ON = False                        # 1～3：up@down 照原本的 f32（和 ComfyUI 逐位元比）
    from cfgg.frankenstein_core import linear as ql

    assert gguf_patch.install() and lora_patch.install(native_dequant=True) and quant_linear.install()
    orig_get = lora_patch._ORIG
    L = quant_linear._engine()
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(3)
    Q = gguf.GGMLQuantizationType
    # 每種格式區塊裡 f16 欄位（d、dmin、m）的位置（同 frankenstein-kernels 的 tests\test_gguf.py）
    F16 = {Q.Q4_0: [0], Q.Q5_1: [0, 2], Q.Q8_0: [0], Q.Q3_K: [108], Q.Q4_K: [0, 2], Q.Q6_K: [208], Q.IQ4_XS: [0]}
    SIZE = {Q.Q4_0: (32, 18), Q.Q5_1: (32, 24), Q.Q8_0: (32, 34), Q.Q3_K: (256, 110), Q.Q4_K: (256, 144),
            Q.Q6_K: (256, 210), Q.IQ4_XS: (256, 136)}
    INT = {torch.float16: torch.int16, torch.bfloat16: torch.int16, torch.uint8: torch.uint8, torch.float32: torch.int32}

    def same(tag, x, y):
        global fails, count
        count += 1
        if x is None or y is None:
            fails += 1
            print("  FAIL %-74s %s" % (tag, "ours refused" if x is None else "no reference"))
            return
        u, v = x.reshape(-1).contiguous().view(INT[x.dtype]), y.reshape(-1).contiguous().view(INT[y.dtype])
        if u.shape != v.shape or not torch.equal(u, v):
            fails += 1
            print("  FAIL %-74s %s differ" % (tag, (u != v).sum().item() if u.shape == v.shape else "shape"))
        else:
            print("  ok   %-74s %d values" % (tag, u.numel()))

    def blocks(qt, m, k):
        bs, ts = SIZE[qt]
        n = m * k // bs
        b = torch.randint(0, 256, (n, ts), dtype=torch.uint8, generator=g)
        for off in F16[qt]:
            b[:, off:off + 2] = (torch.rand(n, generator=g) * 2e-3 + 1e-4).to(torch.float16).view(torch.uint8).reshape(n, 2)
        return b.reshape(-1).to(dev)

    def lora(m, k, r, alpha, strength=1.0, dora=False):
        up = (torch.randn(m, r, generator=g) * 0.02).to(torch.bfloat16)
        down = (torch.randn(r, k, generator=g) * 0.02).to(torch.bfloat16)
        ds = torch.ones(m, 1, dtype=torch.bfloat16) if dora else None
        return (strength, LoRAAdapter(set(), (up, down, alpha, None, ds, None)), 1.0, None, None)

    def layer(qt, m, k, patches, dequant_dtype=None, bias=True):
        lin = ops.GGMLOps.Linear(k, m, bias=bias)
        lin.dequant_dtype = dequant_dtype
        lin.weight = torch.nn.Parameter(ops.GGMLTensor(blocks(qt, m, k), tensor_type=qt, tensor_shape=torch.Size([m, k]),
                                                       patches=[(patches, "w")]), requires_grad=False)
        if bias:
            lin.bias = torch.nn.Parameter(ops.GGMLTensor((torch.randn(m, generator=g) * 0.1).to(dev), tensor_type=Q.F32,
                                                         tensor_shape=torch.Size([m]), patches=[]), requires_grad=False)
        return lin

    print("1. get_weight (fused) vs ComfyUI-GGUF + comfy.lora.calculate_weight")
    print("2. quantized-Linear weight prep (fused) vs QuantLinear.prepare_weight(ComfyUI weight)")
    m, k = 384, 1280
    combos = [("1 lora a=64 r=128", lambda: [lora(m, k, 128, 64.0)]),
              ("1 lora a=None s=0.75", lambda: [lora(m, k, 32, None, 0.75)]),
              ("2 loras", lambda: [lora(m, k, 64, 32.0), lora(m, k, 16, 16.0, 0.5)])]
    for qt in SIZE:
        for dt in (torch.bfloat16, torch.float16):
            for dqd in (None, "target"):
                if dqd == "target" and dt == torch.float16:
                    continue
                for name, mk in combos:
                    lin = layer(qt, m, k, mk(), dqd)
                    w = lin.weight.to(dev)
                    tag = "%s %s dequant=%s %s" % (qt.name, str(dt)[6:], dqd, name)
                    ref = orig_get(lin, w, dt)
                    same("get_weight " + tag, lin.get_weight(w, dt), ref)
                    x = torch.randn(1, 37, k, generator=g).to(dt).to(dev)
                    for fmt in ("fp8", "int8"):
                        got = quant_linear._prepare_fused(lin, x, fmt, False)
                        if name == "2 loras":                        # 多個 LoRA 交回原本的路徑
                            global fails, count
                            count += 1
                            fails += 0 if got is None else 1
                            print("  %s %-74s" % ("ok  " if got is None else "FAIL", "prep %s %s falls back" % (fmt, tag)))
                            continue
                        rf, ra = L.prepare_weight(ref, fmt)
                        same("prep %s frag %s" % (fmt, tag), got[0][0] if got else None, rf)
                        same("prep %s alpha %s" % (fmt, tag), got[0][1] if got else None, ra)
                    del lin, w, ref
    # 不符合條件 → 原本的函式
    for name, p in (("dora", [lora(m, k, 16, 16.0, dora=True)]),
                    ("strength_model 0.9", [(1.0, lora(m, k, 16, 16.0)[1], 0.9, None, None)]),
                    ("offset", [(1.0, lora(m // 2, k, 16, 16.0)[1], 1.0, (0, 0, m // 2), None)])):
        lin = layer(Q.Q5_1, m, k, p, None)
        w = lin.weight.to(dev)
        if lora_patch.standard_loras(w, (m, k)) is not None:
            fails += 1
            print("  FAIL %s is not treated as standard LoRA" % name)
        same("get_weight falls back: " + name, lin.get_weight(w, torch.bfloat16), orig_get(lin, w, torch.bfloat16))

    print("3. LoRA on activations (lossy; error vs exact f64)")
    for qt, (m3, k3) in ((Q.Q5_1, (2048, 5376)), (Q.Q6_K, (1536, 5120))):
        lin = layer(qt, m3, k3, [lora(m3, k3, 128, 128.0)], None, bias=False)
        w = lin.weight.to(dev)
        x = torch.randn(1, 512, k3, generator=g).to(torch.bfloat16).to(dev)
        w0 = ops.dequantize_tensor(w, torch.bfloat16, None)
        w0 = torch.Tensor(w0) if isinstance(w0, ops.GGMLTensor) else w0
        s, up, down = lora_patch.standard_loras(w, (m3, k3))[0]
        exact = x.double()[0] @ (w0.double() + s * (up.double() @ down.double()).to(dev)).t()
        merged = torch.nn.functional.linear(x, orig_get(lin, w, torch.bfloat16))[0]
        act = lora_patch.add_act(torch.nn.functional.linear(x, w0), x, [(s, up, down)])[0]
        lora_only = (s * (x.double()[0] @ down.double().to(dev).t()) @ up.double().to(dev).t())
        for nm, y in (("ComfyUI (merged into bf16 weight)", merged), ("on activations", act)):
            e = (y.double() - exact).norm() / exact.norm()
            el = (y.double() - exact).norm() / lora_only.norm()
            print("  %-6s %-36s rel err %.3e (vs output), %.3e (vs the LoRA term)" % (qt.name, nm, e.item(), el.item()))
        for fmt in ("fp8",):
            yq = L.linear(x, None, None, fmt=fmt, prepared=quant_linear._prepare_fused(lin, x, fmt, False)[0])[0]
            ya = L.linear(x, None, None, fmt=fmt, prepared=quant_linear._prepare_fused(lin, x, fmt, True)[0])
            ya = lora_patch.add_act(ya, x, [(s, up, down)])[0]
            for nm, y in (("fp8, LoRA in weight", yq), ("fp8, LoRA on activations", ya)):
                e = (y.double() - exact).norm() / exact.norm()
                el = (y.double() - exact).norm() / lora_only.norm()
                print("  %-6s %-36s rel err %.3e (vs output), %.3e (vs the LoRA term)" % (qt.name, nm, e.item(), el.item()))

    print("4. LoRA up@down with bf16/f16 inputs (lossy; error vs exact f64, against the f32 path)")

    def lora_t(m, k, r, alpha, dt_up, dt_down):
        up = (torch.randn(m, r, generator=g) * 0.02).to(dt_up)
        down = (torch.randn(r, k, generator=g) * 0.02).to(dt_down)
        return (1.0, LoRAAdapter(set(), (up, down, alpha, None, None, None)), 1.0, None, None)

    def check(tag, ok, detail=""):
        global fails, count
        count += 1
        fails += 0 if ok else 1
        print("  %s %-74s %s" % ("ok  " if ok else "FAIL", tag, detail))

    import contextlib

    @contextlib.contextmanager
    def lowp(on, c):                                       # 節點的 wrapper 推入的東西：(開或關, 計數器)
        lora_patch._LOWP.append((on, c))
        try:
            yield
        finally:
            lora_patch._LOWP.pop()

    check("FRANKEN_LORA_BF16 not set -> default on", default_on)
    control.LOWP_DEFAULT_ON = True
    ctr = {"lowp": 0, "f32": 0, "off": 0}
    for dt, (m4, k4, r4) in ((torch.bfloat16, (2048, 5376, 128)), (torch.bfloat16, (1536, 5120, 384)),
                             (torch.float16, (2048, 5376, 128))):
        lin = layer(Q.Q5_1, m4, k4, [lora_t(m4, k4, r4, float(r4), dt, dt)], None, bias=False)
        w = lin.weight.to(dev)
        s, up, down = lora_patch.standard_loras(w, (m4, k4))[0]
        exact_d = up.double() @ down.double()
        with lowp(False, ctr):                             # 節點 f32＝原本的做法
            off0 = ctr["off"]
            d32 = lora_patch.lora_diff(up, down, dev)
            ref = lin.get_weight(w, torch.bfloat16)
            noff = ctr["off"] - off0
        control.LOWP_DEFAULT_ON = False
        ref0 = lin.get_weight(w, torch.bfloat16)           # FRANKEN_LORA_BF16=0、沒有節點
        control.LOWP_DEFAULT_ON = True
        got_def = lin.get_weight(w, torch.bfloat16)        # 預設（開）、沒有節點
        with lowp(True, ctr):
            before = ctr["lowp"]
            dlp = lora_patch.lora_diff(up, down, dev)
            got = lin.get_weight(w, torch.bfloat16)
            x = torch.randn(1, 37, k4, generator=g).to(torch.bfloat16).to(dev)
            prep = quant_linear._prepare_fused(lin, x, "fp8", False)
            used = ctr["lowp"] - before
        e32 = ((d32.double().cpu().reshape(m4, k4) - exact_d).norm() / exact_d.norm()).item()
        elp = ((dlp.double().cpu().reshape(m4, k4) - exact_d).norm() / exact_d.norm()).item()
        w0 = ops.dequantize_tensor(w, torch.float32, None)
        w0 = torch.Tensor(w0) if isinstance(w0, ops.GGMLTensor) else w0
        exact_w = w0.double() + s * exact_d.to(dev)
        we32 = ((ref.double() - exact_w).norm() / exact_w.norm()).item()
        welp = ((got.double() - exact_w).norm() / exact_w.norm()).item()
        ndiff = (got.view(torch.int16) != ref.view(torch.int16)).sum().item()
        tag = "%s r=%d %dx%d" % (str(dt)[6:], r4, m4, k4)
        check("lowp diff %s: error same range as f32" % tag, elp <= 2.0 * e32 and dlp.dtype == torch.float32,
              "f32 %.2e, lowp %.2e" % (e32, elp))
        check("lowp weight %s: error same range as f32" % tag, welp <= 1.05 * we32,
              "f32 %.3e, lowp %.3e, %d of %d bf16 values differ" % (we32, welp, ndiff, ref.numel()))
        check("lowp %s: get_weight and quant prep both used it" % tag, used == 3 and prep is not None, "count %d" % used)
        same("lowp %s: node f32 == default f32 (bit)" % tag, ref, ref0)
        check("lowp %s: node f32 counted as off" % tag, noff == 2, "count %d" % noff)
        same("lowp %s: default (no node) == node on (bit)" % tag, got_def, got)
        del lin, w, ref, ref0, got, got_def
    # 型別不合（f32 的 LoRA、up 與 down 不同型別）→ 照原本的 f32，逐位元相同
    for nm, (du, dd) in (("f32 LoRA", (torch.float32, torch.float32)), ("bf16 up, f16 down", (torch.bfloat16, torch.float16))):
        lin = layer(Q.Q8_0, m, k, [lora_t(m, k, 32, 32.0, du, dd)], None, bias=False)
        w = lin.weight.to(dev)
        with lowp(False, ctr):
            ref = lin.get_weight(w, torch.bfloat16)
        with lowp(True, ctr):
            before = ctr["f32"]
            got = lin.get_weight(w, torch.bfloat16)
            n32 = ctr["f32"] - before
        same("lowp on, %s -> same as f32 path" % nm, got, ref)
        check("lowp on, %s: counted as f32" % nm, n32 == 1, "count %d" % n32)
    check("lowp counter stack empty afterwards", not lora_patch._LOWP)
    print("ALL OK (%d checks)" % count if fails == 0 else "%d FAILED of %d" % (fails, count))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
