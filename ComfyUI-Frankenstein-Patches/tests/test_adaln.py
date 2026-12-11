# test_adaln.py - frankenstein_comfy.adaln 的檢查：裝上後 MiniMax H3 的 DiTBlock.forward 和原本逐位元相同、
# 接不下的情況（segment 的 row 是 tensor、f16 的 x）走原本的路徑、ComfyUI 的原始碼不同時不裝、uninstall 還原。
# 2026-12-11：ComfyUI v0.48.0 起 MLP 在 token 多時分兩半算；認得的是這版時，把門檻暫時調低、比對分兩半的路徑。
# 要 GPU（gfx1201；顯存用約 1 GB）。
# 本檔由 Claude（AI）撰寫，2026-12-09。用法（ComfyUI 的 python，-B 不在 ComfyUI 目錄寫 .pyc）：
#   python -B tests\test_adaln.py --comfy <ComfyUI 的目錄>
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
    return torch.equal(a.view(it), b.view(it))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.comfy)
    sys.argv = [sys.argv[0], "--disable-dynamic-vram"]            # comfy.cli_args 讀 sys.argv
    import torch
    assert torch.cuda.is_available(), "needs a GPU"
    import comfy.ops as ops
    import comfy.ldm.minimax.model as mm

    pkg = types.ModuleType("cfk")                  # 不執行 __init__.py（那是 ComfyUI 的進入點）
    pkg.__path__ = [ROOT]
    sys.modules["cfk"] = pkg
    from cfk.frankenstein_comfy import adaln

    dev = "cuda"
    BF = torch.bfloat16
    hidden, heads, head_dim, ffn, t_dim = 512, 4, 128, 1024, 256
    torch.manual_seed(0)

    def make_block(adaln_dtype, dtype=BF, ops_cls=ops.manual_cast):
        blk = mm.DiTBlock(hidden, heads, head_dim, ffn, t_dim, 1e-6, 1e-6, apply_silu=True, adaln_dtype=adaln_dtype,
                          dtype=dtype, device=dev, operations=ops_cls)
        with torch.no_grad():
            for p in blk.parameters():
                p.copy_((torch.randn(p.shape, device=dev) * 0.05 + (1.0 if p.dim() == 1 and "norm" in "" else 0)).to(p.dtype))
            blk.norm1.weight.copy_((torch.rand(hidden, device=dev) + 0.5).to(dtype))
            blk.norm2.weight.copy_((torch.rand(hidden, device=dev) + 0.5).to(dtype))
        return blk

    def stub_attn(h, rope_freqs=None, transformer_options={}):
        return (h.float() * 0.75 + 0.1).to(h.dtype)                # 注意力換成固定的逐元素函式（不經 kitchen）

    S, M = 1500, 2
    segs_int = [(0, 200, 1), (200, 1300, 0), (1300, 1500, 2 + 3)]  # text（tag 1）、video（tag 0）、audio（第 2 個時間步）
    rows_t = torch.tensor([0] * 600 + [3] * 700, device=dev)        # 每個 token 不同的 row（tensor）
    segs_tensor = [(0, 200, 1), (200, 1500, rows_t)]

    def run(blk, x, t_emb, segs):
        with torch.no_grad():
            return blk(x.clone(), t_emb, segs, None, attention=stub_attn)

    blocks = {"adaln f32": make_block(torch.float32), "adaln bf16": make_block(None)}
    x = (torch.randn(S, hidden, device=dev) * 3).to(BF)
    t_emb = torch.randn(M, t_dim, device=dev)
    refs = {}
    for name, blk in blocks.items():
        te = t_emb.to(blk.adaln_proj.linear.weight.dtype)
        refs[name] = (run(blk, x, te, segs_int), run(blk, x, te, segs_tensor))
    x16 = x.half()
    blk16 = make_block(torch.float32, dtype=torch.float16)
    ref16 = run(blk16, x16, t_emb, segs_int)

    orig = mm.DiTBlock.forward
    # 原始碼不同時不裝
    import copy
    saved = copy.deepcopy(adaln.KNOWN_VERSIONS)
    for k in adaln.KNOWN_VERSIONS.values():
        k["src"]["_mod_gate"] = "0000000000000000"
    check("install() refuses when ComfyUI's code differs", not adaln.install() and mm.DiTBlock.forward is orig,
          adaln._STATE["reason"][:60])
    adaln.KNOWN_VERSIONS.clear()
    adaln.KNOWN_VERSIONS.update(saved)

    check("install()", adaln.install(), adaln._STATE["reason"])
    check("DiTBlock.forward replaced", mm.DiTBlock.forward is adaln.forward)
    check("ComfyUI's source is a known version", adaln._STATE.get("source") in adaln.KNOWN_VERSIONS,
          "%s, MLP in halves: %s" % (adaln._STATE.get("source"), adaln._CHUNK))
    for name, blk in blocks.items():
        te = t_emb.to(blk.adaln_proj.linear.weight.dtype)
        f0 = adaln._STATE["fused"]
        got = run(blk, x, te, segs_int)
        check("%s: int rows, fused, bit-identical" % name,
              same_bits(got, refs[name][0]) and adaln._STATE["fused"] == f0 + 1)
        b0 = adaln._STATE["fallback"]
        got = run(blk, x, te, segs_tensor)
        check("%s: tensor rows -> ComfyUI's path, bit-identical" % name,
              same_bits(got, refs[name][1]) and adaln._STATE["fallback"] == b0 + 1)
    b0 = adaln._STATE["fallback"]
    got = run(blk16, x16, t_emb, segs_int)
    check("f16 x -> ComfyUI's path, bit-identical", same_bits(got, ref16) and adaln._STATE["fallback"] == b0 + 1)
    # H3 的實際寬度（5376）、3 段、長一點
    hb = 5376
    big = mm.DiTBlock(hb, 42, 128, 2048, t_dim, 1e-6, 1e-6, adaln_dtype=torch.float32, dtype=BF, device=dev,
                      operations=ops.manual_cast)
    with torch.no_grad():
        for p in big.parameters():
            p.copy_((torch.randn(p.shape, device=dev) * 0.02).to(p.dtype))
        big.norm1.weight.copy_((torch.rand(hb, device=dev) + 0.5).to(BF))
        big.norm2.weight.copy_((torch.rand(hb, device=dev) + 0.5).to(BF))
    xb = (torch.randn(4001, hb, device=dev) * 2).to(BF)
    segb = [(0, 300, 1), (300, 3700, 0), (3700, 4001, 2)]
    got = run(big, xb, t_emb, segb)
    chunk = adaln._CHUNK                           # v0.48.0 起：token 超過 MLP_CHUNK_TOKENS 時 MLP 分兩半
    if chunk:
        saved_t = mm.MLP_CHUNK_TOKENS
        mm.MLP_CHUNK_TOKENS = 2000                 # 讓 4001 個 token 走分兩半的路徑
        got_c = run(big, xb, t_emb, segb)
        # MLP 的 Linear 的類別有 franken_weight_reuse（GGUF 插件的權重只準備一次）時，分兩半的期間開它的範圍
        import contextlib
        entered = []

        @contextlib.contextmanager
        def fake_scope():
            entered.append(1)
            yield
        lin_cls = type(big.mlp.fc1)
        lin_cls.franken_weight_reuse = staticmethod(fake_scope)
        try:
            r0 = adaln._STATE["mlp_halves_reuse"]
            got_r = run(big, xb, t_emb, segb)
        finally:
            del lin_cls.franken_weight_reuse
        check("MLP halves open the Linear's franken_weight_reuse scope once per block",
              entered == [1] and adaln._STATE["mlp_halves_reuse"] == r0 + 1 and same_bits(got_r, got_c), str(entered))
    adaln.uninstall()
    check("uninstall() restores DiTBlock.forward", mm.DiTBlock.forward is orig)
    if chunk:
        ref_c = run(big, xb, t_emb, segb)
        mm.MLP_CHUNK_TOKENS = saved_t
    ref = run(big, xb, t_emb, segb)
    check("hidden 5376, 4001 tokens, 3 segments: bit-identical", same_bits(got, ref))
    if chunk:
        check("MLP in two halves (MLP_CHUNK_TOKENS 2000, 4001 tokens): bit-identical", same_bits(got_c, ref_c))
    print("FAILS", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
