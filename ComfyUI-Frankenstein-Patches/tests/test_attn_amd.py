# test_attn_amd.py - frankenstein_comfy.attn_kernel 的 kernel＝amd_ck_int8（AMD 的 INT8 注意力，comfy_kitchen.int8_attention）：
# 範圍內的呼叫和 ComfyUI 的 attention_comfy_kitchen_int8（--use-ck-attention 用的函式）逐位元相同；範圍外照原本的
# 函式；和本插件的 kernel 不同（確實換了路徑）。
# 要 GPU（gfx1201；顯存用不到 1 GB）與有 INT8 注意力的 comfy-kitchen。
# 本檔由 Claude（AI）撰寫，2026-12-11。用法（ComfyUI 的 python，-B 不在 ComfyUI 目錄寫 .pyc）：
#   python -B tests\test_attn_amd.py --comfy <ComfyUI 的目錄>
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


def same_bits(a, b):
    import torch
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    it = torch.int32 if a.element_size() == 4 else torch.int16
    return torch.equal(a.contiguous().view(it), b.contiguous().view(it))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.comfy)
    sys.argv = [sys.argv[0], "--disable-dynamic-vram"]            # comfy.cli_args 讀 sys.argv
    import torch
    assert torch.cuda.is_available(), "needs a GPU"
    import comfy.ldm.modules.attention as A
    import comfy_kitchen

    pkg = types.ModuleType("cfk")                  # 不執行 __init__.py（那是 ComfyUI 的進入點）
    pkg.__path__ = [ROOT]
    sys.modules["cfk"] = pkg
    from cfk.frankenstein_comfy import attn_kernel as ak

    check("comfy-kitchen 有 INT8 注意力、ComfyUI 有 attention_comfy_kitchen_int8",
          comfy_kitchen.int8_attention_is_available() and hasattr(A, "attention_comfy_kitchen_int8"))
    check("install", ak.install())
    ak.ensure_amd()
    check("ensure_amd：取到 comfy_kitchen.int8_attention", ak._CK is comfy_kitchen.int8_attention)

    dev = "cuda"
    torch.manual_seed(0)

    def rnd(*shape, dtype):
        return (torch.randn(shape, device=dev) * 2).to(dtype)

    def ours(q, k, v, heads, opt, **kw):
        ak._RUN = None
        out = ak.wrapper(True, amd=True, **opt)(lambda: A.attention_pytorch(q, k, v, heads, **kw))
        run = ak._RUN or {}
        return out, dict(run.get("kinds", {})), run.get("fallback", 0)

    def ref(q, k, v, heads, **kw):
        return A.attention_comfy_kitchen_int8(q, k, v, heads, **kw)

    # (名稱, q 的形狀, kv 的形狀, heads, dtype, 範圍的選項, 其他引數, 預期走 AMD 的種類)
    B = 1
    cases = [
        ("Wan 的自注意力（(B, S, H*D)、bf16）", (B, 2048, 12 * 128), (B, 2048, 12 * 128), 12, torch.bfloat16, {}, {},
         "D128 self, AMD int8"),
        ("同上、f16、scale", (B, 1536, 8 * 128), (B, 1536, 8 * 128), 8, torch.float16, {}, {"scale": 0.07},
         "D128 self, AMD int8"),
        ("H3 的自注意力（skip_reshape、(B, H, S, D)）", (B, 16, 1280, 128), (B, 16, 1280, 128), 16, torch.bfloat16, {},
         {"skip_reshape": True}, "D128 self, AMD int8"),
        ("交叉注意力（cross_attention＝on、kv 512）", (B, 1024, 8 * 128), (B, 512, 8 * 128), 8, torch.bfloat16,
         {"cross_attention": True}, {}, "D128 cross, AMD int8"),
        ("head dim 64（head_dim_64＝on）", (B, 4096, 10 * 64), (B, 4096, 10 * 64), 10, torch.float16,
         {"head_dim_64": True}, {}, "D64 self, AMD int8"),
    ]
    for name, qs, ks, heads, dt, opt, kw, kind in cases:
        q, k, v = rnd(*qs, dtype=dt), rnd(*ks, dtype=dt), rnd(*ks, dtype=dt)
        a, kinds, fb = ours(q, k, v, heads, opt, **kw)
        b = ref(q, k, v, heads, **kw)
        b2 = ref(q, k, v, heads, **kw)
        torch.cuda.synchronize()
        check(name + "：走 AMD", kinds == {kind: 1} and fb == 0, str(kinds))
        check(name + "：和 attention_comfy_kitchen_int8 逐位元相同", same_bits(a, b),
              "max |d| %.3g" % (a.float() - b.float()).abs().max().item())
        check(name + "：AMD 的兩次相同（確定性）", same_bits(b, b2))

    # 確實換了路徑：同樣的輸入，本插件的 kernel（on）和 AMD 的輸出不同
    q, k, v = rnd(B, 2048, 12 * 128, dtype=torch.bfloat16), rnd(B, 2048, 12 * 128, dtype=torch.bfloat16), \
        rnd(B, 2048, 12 * 128, dtype=torch.bfloat16)
    a, _, _ = ours(q, k, v, 12, {})
    kern = ak.wrapper(True)(lambda: A.attention_pytorch(q, k, v, 12))
    exact = torch.nn.functional.scaled_dot_product_attention(
        *[t.view(B, -1, 12, 128).transpose(1, 2).float() for t in (q, k, v)]).transpose(1, 2).reshape(B, -1, 12 * 128)
    torch.cuda.synchronize()

    def snr(x):
        e = (x.float() - exact).pow(2).mean().item()
        return 10 * __import__("math").log10(exact.pow(2).mean().item() / e) if e > 0 else float("inf")
    check("AMD 和本插件的 kernel 輸出不同", not same_bits(a, kern), "對 f32 的 SDPA：AMD %.1f dB、kernel %.1f dB"
          % (snr(a), snr(kern)))

    # 範圍外（q 只有 512 個 token）：照原本的函式（AOTriton）
    q, k, v = rnd(B, 512, 8 * 128, dtype=torch.bfloat16), rnd(B, 512, 8 * 128, dtype=torch.bfloat16), \
        rnd(B, 512, 8 * 128, dtype=torch.bfloat16)
    a, kinds, fb = ours(q, k, v, 8, {})
    plain = A.attention_pytorch(q, k, v, 8)
    torch.cuda.synchronize()
    check("範圍外：照原本的函式（逐位元相同）", kinds == {} and fb == 1 and same_bits(a, plain), str(kinds))

    print("FAILS:", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
