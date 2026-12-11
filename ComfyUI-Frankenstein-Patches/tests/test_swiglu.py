# test_swiglu.py - frankenstein_comfy.swiglu 的檢查：裝上後 comfy.ops 的 SwiGLU 和原本逐位元相同、接不下的輸入照原本的
# 路徑、uninstall 還原。要 GPU（gfx1201；顯存用約 1 GB）。
# 本檔由 Claude（AI）撰寫，2026-12-09。用法（ComfyUI 的 python，-B 不在 ComfyUI 目錄寫 .pyc）：
#   python -B tests\test_swiglu.py --comfy <ComfyUI 的目錄>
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
    na, nb = torch.isnan(a), torch.isnan(b)
    if not torch.equal(na, nb):
        return False
    it = torch.int32 if a.element_size() == 4 else torch.int16
    ia, ib = a.view(it).clone(), b.view(it).clone()
    ia[na] = 0
    ib[nb] = 0
    return torch.equal(ia, ib)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.comfy)
    sys.argv = [sys.argv[0], "--disable-dynamic-vram"]            # comfy.cli_args 讀 sys.argv
    import torch
    assert torch.cuda.is_available(), "needs a GPU"
    import comfy.ops as ops

    pkg = types.ModuleType("cfk")                  # 不執行 __init__.py（那是 ComfyUI 的進入點）
    pkg.__path__ = [ROOT]
    sys.modules["cfk"] = pkg
    from cfk.frankenstein_comfy import swiglu

    orig = ops.INPUT_ACT_EAGER["swiglu"]
    gen = torch.Generator(device="cuda").manual_seed(0)
    cases = [("H3 DiT-like bf16", (2048, 2 * 14336), torch.bfloat16),
             ("H3 VAE-like f16", (4, 257, 2 * 8192), torch.float16),
             ("small bf16", (3, 7, 32), torch.bfloat16)]
    xs = [(n, (torch.randn(sh, generator=gen, device="cuda") * 4).to(dt)) for n, sh, dt in cases]
    refs = [ops._eager_input_act(x, "swiglu") for _, x in xs]
    check("original is ComfyUI's _swiglu_eager", orig is ops._swiglu_eager)

    check("install()", swiglu.install())
    check("INPUT_ACT_EAGER['swiglu'] replaced", ops.INPUT_ACT_EAGER["swiglu"] is swiglu.swiglu)
    check("install() twice keeps one wrapper", swiglu.install() and swiglu._ORIG is orig)
    for (name, x), ref in zip(xs, refs):
        before = swiglu._STATE["fused"]
        out = ops._eager_input_act(x, "swiglu")
        check("fused, bit-identical: " + name, same_bits(out, ref) and swiglu._STATE["fused"] == before + 1,
              str(tuple(out.shape)))

    # 接不下的輸入：原本的函式
    fb = [("cpu bf16", torch.randn(4, 32).to(torch.bfloat16)),
          ("cuda f32", torch.randn(4, 32, device="cuda")),
          ("not contiguous", torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)[:, :32]),
          ("last dim 24", torch.randn(4, 24, device="cuda", dtype=torch.bfloat16))]
    for name, x in fb:
        before = swiglu._STATE["fallback"]
        out = ops._eager_input_act(x, "swiglu")
        check("fallback: " + name, same_bits(out, orig(x)) and swiglu._STATE["fallback"] == before + 1)
    x = torch.randn(4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    before = swiglu._STATE["fallback"]
    out = ops._eager_input_act(x, "swiglu")
    check("fallback: requires grad (autograd works)", out.requires_grad and swiglu._STATE["fallback"] == before + 1)
    out.float().sum().backward()
    check("  backward ran", x.grad is not None)

    st = swiglu.section_status()
    check("status row", st["rows"][0][1].startswith("on"), st["rows"][0][1])

    swiglu.uninstall()
    check("uninstall() restores ComfyUI's function", ops.INPUT_ACT_EAGER["swiglu"] is orig)
    print("FAILED %d" % fails if fails else "ALL OK")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
