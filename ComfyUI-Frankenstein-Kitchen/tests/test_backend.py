# test_backend.py - kitchen 後端「frankenstein」的檢查（GPU，ComfyUI 的 python；不需要啟動 ComfyUI）：
#   - 登記後排在 kitchen 優先順序的最前面；GPU 上的 dequantize_nvfp4 選到它，CPU 上的照舊（eager）。
#   - 經 kitchen 的公開 API（comfy_kitchen.dequantize_nvfp4 → torch.ops）呼叫，結果和 eager 版逐位元相同：
#     隨機資料（f32／f16／bf16、hi_first 兩種）與模型檔的實際權重（--model，一層的 7 個 Linear）。
#   - kernel 不支援的輸入（不連續的 qx）交回 kitchen 原本的後端，結果相同、計數正確。
#   - rms_rope 系列（2026-12-06）：經 kitchen 的公開 API 呼叫，和 kitchen 的 HIP 版本身逐位元相同（H3 VAE 的形狀、
#     不原地、交錯、原地）；head dim 128（2026-12-09）：H3 DiT 的形狀逐位元相同，split half 的 rot_dim 不是 4 的倍數時交回 kitchen；
#     f32 的 x 不選本後端；原地時 q、k 重疊和 kitchen 一樣報錯。
# 本檔由 Claude（AI）撰寫，2026-12-04。用法：
#   set HIP_VISIBLE_DEVICES=0
#   python -B tests\test_backend.py [--model <NVFP4 的 .safetensors>] [--layer 0]
import argparse
import os
import sys
import types

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# ComfyUI-Portable：環境變數 FRANKEN_PORTABLE，沒設就用 ../../../ComfyUI-Portable（本 repo 放在工作區的 repos\ 底下、工作區和 ComfyUI-Portable 並排時）
PORTABLE = os.environ.get("FRANKEN_PORTABLE") or os.path.normpath(os.path.join(ROOT, "..", "..", "..", "ComfyUI-Portable"))
DEFAULT_MODEL = os.path.join(PORTABLE, "model", "text_encoders", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
NAMES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
INT = {torch.float16: torch.int16, torch.bfloat16: torch.int16, torch.float32: torch.int32}
fails = 0


def check(name, ok, detail=""):
    global fails
    print("%-66s %s %s" % (name, "OK" if ok else "FAIL", detail), flush=True)
    if not ok:
        fails += 1


def same_bits(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    na, nb = torch.isnan(a), torch.isnan(b)
    if not torch.equal(na, nb):
        return False
    ia, ib = a.view(INT[a.dtype]).clone(), b.view(INT[b.dtype]).clone()
    ia[na] = 0
    ib[nb] = 0
    return torch.equal(ia, ib)


def _freqs(lead, npairs, dt, dev, gen):
    ang = torch.rand(*lead, npairs, generator=gen, device=dev) * 50.0
    c, s = torch.cos(ang), torch.sin(ang)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(dt)


def rope_checks(ck, kb, dev):
    """rms_rope 系列：經 kitchen 的公開 API（→ torch.ops → registry）和 kitchen 的 HIP 版本身逐位元比對。"""
    from comfy_kitchen.backends import hip as kh
    gen = torch.Generator(device=dev).manual_seed(11)
    B, L, NH = 4, 1797, 32                                   # H3 影片 VAE 的形狀：qkv 切片、原地、rot_dim 48
    for dt in (torch.float16, torch.bfloat16):
        qkv = torch.randn(B, L, NH, 192, generator=gen, device=dev).to(dt) * 3
        fr = _freqs([B, L, 1], 24, dt, dev, gen)
        sc = (torch.rand(64, generator=gen, device=dev) + 0.5).to(dt)
        a, b = qkv.clone(), qkv.clone()
        qa, ka, _ = torch.chunk(a, 3, dim=-1)
        qb, kb_, _ = torch.chunk(b, 3, dim=-1)
        kw = {"q": qa, "k": ka, "freqs_cis": fr, "q_scale": sc, "k_scale": None, "epsilon": 1e-6, "rot_dim": 48}
        sel = ck.registry.get_capable_backend("rms_rope_split_half_", kw)
        n0 = kb.STATS["rms_rope_split_half_"]["kernel"]
        ck.rms_rope_split_half_(qa, ka, fr, sc, epsilon=1e-6, rot_dim=48)
        kh.rms_rope_split_half_(qb, kb_, fr, sc, None, 1e-6, 48)
        check("rms_rope_split_half_ VAE shape %s (selects %s)" % (str(dt)[6:], sel),
              sel == "frankenstein" and same_bits(a, b) and kb.STATS["rms_rope_split_half_"]["kernel"] == n0 + 1)
        # 不原地、split half、全部轉
        q = torch.randn(2, 77, 6, 64, generator=gen, device=dev).to(dt)
        k = torch.randn(2, 77, 6, 64, generator=gen, device=dev).to(dt)
        f64 = _freqs([1, 77, 1], 32, dt, dev, gen)
        ks = (torch.rand(64, generator=gen, device=dev) + 0.5).to(torch.float32)
        qs = (torch.rand(64, generator=gen, device=dev) + 0.5).to(torch.float32)
        n0 = kb.STATS["rms_rope_split_half"]["kernel"]
        got = ck.rms_rope_split_half(q, k, f64, qs, ks, 1e-5)
        ref = kh.rms_rope_split_half(q, k, f64, qs, ks, 1e-5)
        check("rms_rope_split_half %s" % str(dt)[6:],
              same_bits(got[0], ref[0]) and same_bits(got[1], ref[1])
              and kb.STATS["rms_rope_split_half"]["kernel"] == n0 + 1)
        # 交錯（rms_rope、rms_rope_）
        n0 = kb.STATS["rms_rope"]["kernel"]
        got = ck.rms_rope(q, k, f64, qs, ks, 1e-5)
        ref = kh.rms_rope(q, k, f64, qs, ks, 1e-5)
        check("rms_rope (interleaved) %s" % str(dt)[6:],
              same_bits(got[0], ref[0]) and same_bits(got[1], ref[1]) and kb.STATS["rms_rope"]["kernel"] == n0 + 1)
        q1, k1, q2, k2 = q.clone(), k.clone(), q.clone(), k.clone()
        n0 = kb.STATS["rms_rope_"]["kernel"]
        ck.rms_rope_(q1, k1, f64, qs, ks, 1e-5)
        kh.rms_rope_(q2, k2, f64, qs, ks, 1e-5)
        check("rms_rope_ (interleaved, in place) %s" % str(dt)[6:],
              same_bits(q1, q2) and same_bits(k1, k2) and kb.STATS["rms_rope_"]["kernel"] == n0 + 1)
        # head dim 128（2026-12-09）：H3 DiT 的形狀（qkv 切片、原地、rot_dim 96），和 kitchen 的 wave32 版逐位元相同
        L, NH = 3001, 56
        qkv = (torch.randn(L, 3 * NH * 128, generator=gen, device=dev) * 3).to(dt)
        f128 = _freqs([1, L, 1], 48, dt, dev, gen)
        s128 = (torch.rand(128, generator=gen, device=dev) + 0.5).to(dt)
        a, b = qkv.clone(), qkv.clone()
        qa, ka, _ = a.split(NH * 128, dim=-1)
        qb, kb_, _ = b.split(NH * 128, dim=-1)
        qa, ka, qb, kb_ = (t.view(1, L, NH, 128) for t in (qa, ka, qb, kb_))
        n0 = kb.STATS["rms_rope_split_half_"]["kernel"]
        ck.rms_rope_split_half_(qa, ka, f128, s128, s128, epsilon=1e-6, rot_dim=96)
        kh.rms_rope_split_half_(qb, kb_, f128, s128, s128, 1e-6, 96)
        check("head dim 128 rms_rope_split_half_ H3 DiT shape %s" % str(dt)[6:],
              same_bits(a, b) and kb.STATS["rms_rope_split_half_"]["kernel"] == n0 + 1)
        # head dim 128、split half 的 rot_dim 不是 4 的倍數：交回 kitchen，結果相同
        q = torch.randn(1, 64, 4, 128, generator=gen, device=dev).to(dt)
        k = torch.randn(1, 64, 4, 128, generator=gen, device=dev).to(dt)
        f6 = _freqs([1, 64, 1], 3, dt, dev, gen)
        n0 = kb.STATS["rms_rope_split_half"]["fallback"]
        got = ck.rms_rope_split_half(q, k, f6, s128, None, 1e-6, 6)
        ref = kh.rms_rope_split_half(q, k, f6, s128, None, 1e-6, 6)
        check("head dim 128 rot_dim 6 %s: handed back, same result" % str(dt)[6:],
              same_bits(got[0], ref[0]) and same_bits(got[1], ref[1])
              and kb.STATS["rms_rope_split_half"]["fallback"] == n0 + 1)
    # f32 的 x：限制不符，kitchen 直接選別的後端（不經本後端）
    q = torch.randn(1, 8, 2, 64, device=dev)
    kw = {"q": q, "k": q.clone(), "freqs_cis": _freqs([1, 8, 1], 32, torch.float32, dev, gen),
          "q_scale": torch.ones(64, device=dev), "k_scale": None, "epsilon": 1e-6, "rot_dim": 0}
    sel = ck.registry.get_capable_backend("rms_rope_split_half", kw)
    check("f32 x does not select frankenstein", sel != "frankenstein", sel)
    # 原地、q 與 k 重疊：和 kitchen 一樣報錯
    q = torch.randn(1, 8, 2, 64, device=dev, dtype=torch.float16)
    f = _freqs([1, 8, 1], 32, torch.float16, dev, gen)
    s1 = torch.ones(64, device=dev, dtype=torch.float16)
    try:
        ck.rms_rope_split_half_(q, q, f, s1)
        raised = False
    except Exception:
        raised = True
    check("in place with q aliasing k raises (as kitchen)", raised)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--layer", type=int, default=0)
    a = ap.parse_args()
    import comfy_kitchen as ck
    from comfy_kitchen.backends.eager.quantization import dequantize_nvfp4 as eager
    for b in ("cuda", "triton"):                  # 同 ComfyUI 的 comfy/quant_ops.py（這台）
        try:
            ck.registry.disable(b)
        except Exception:
            pass
    before = ck.registry.get_capable_backend("dequantize_nvfp4")
    print("kitchen before: dequantize_nvfp4 ->", before, "priority", ck.registry._priority)

    pkg = types.ModuleType("cfkk")                # 不執行 __init__.py（那是 ComfyUI 的進入點）
    pkg.__path__ = [ROOT]
    sys.modules["cfkk"] = pkg
    from cfkk.frankenstein_comfy import kitchen_backend as kb
    ok, why = kb.install()
    check("install", ok, why)
    if not ok:
        return 1
    check("first in the priority", ck.registry._priority[0] == "frankenstein", ck.registry._priority)
    dev = torch.device("cuda")
    gen = torch.Generator().manual_seed(7)
    q = torch.randint(0, 256, (300, 40), dtype=torch.uint8, generator=gen).to(dev)
    bs = torch.randint(0, 256, (384, 8), dtype=torch.uint8, generator=gen).to(dev).view(torch.float8_e4m3fn)
    gs = torch.tensor(0.0123, device=dev)
    kw = {"qx": q, "per_tensor_scale": gs, "block_scales": bs, "output_type": torch.float32, "hi_first": True}
    check("GPU call selects frankenstein", ck.registry.get_capable_backend("dequantize_nvfp4", kw) == "frankenstein")
    kwc = dict(kw, qx=q.cpu(), per_tensor_scale=gs.cpu(), block_scales=bs.cpu())
    sel = ck.registry.get_capable_backend("dequantize_nvfp4", kwc)
    check("CPU call does not select frankenstein", sel != "frankenstein", sel)

    for dt in (torch.float32, torch.float16, torch.bfloat16):
        for hi in (True, False):
            n0 = kb.STATS["dequantize_nvfp4"]["kernel"]
            out = ck.dequantize_nvfp4(q, gs, bs, dt, hi)
            ref = eager(q, gs, bs, dt, hi)
            check("random via kitchen %s hi_first=%s" % (str(dt)[6:], hi),
                  same_bits(out, ref) and kb.STATS["dequantize_nvfp4"]["kernel"] == n0 + 1)

    qq = torch.randint(0, 256, (300, 80), dtype=torch.uint8, generator=gen).to(dev)[:, :40]   # 不連續
    n0 = kb.STATS["dequantize_nvfp4"]["fallback"]
    out = ck.dequantize_nvfp4(qq, gs, bs, torch.float16)
    ref = eager(qq, gs, bs, torch.float16)
    check("non-contiguous qx: handed back, same result",
          same_bits(out, ref) and kb.STATS["dequantize_nvfp4"]["fallback"] == n0 + 1)

    rope_checks(ck, kb, dev)

    if a.model and os.path.exists(a.model):
        from safetensors import safe_open
        with safe_open(a.model, framework="pt", device="cpu") as f:
            for nm in NAMES:
                p = "model.layers.%d.%s" % (a.layer, nm)
                q = f.get_tensor(p + ".weight").to(dev)
                bs = f.get_tensor(p + ".weight_scale").to(dev)
                gs = f.get_tensor(p + ".weight_scale_2").to(dev)
                for dt in (torch.float32, torch.bfloat16):
                    check("model L%d %-18s %s" % (a.layer, nm, str(dt)[6:]),
                          same_bits(ck.dequantize_nvfp4(q, gs, bs, dt), eager(q, gs, bs, dt)))
                del q, bs, gs
                torch.cuda.empty_cache()
    else:
        print("model not found, skipped:", a.model)
    print("stats", kb.STATS)
    print("FAILED %d" % fails if fails else "ALL OK")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
