# test_sparse_reuse.py - frankenstein_comfy.sparse_reuse 的檢查：認得的 ComfyUI 版本才裝、換掉模組的 h3_sparse_attention 後
# 節點的區塊替換會用到它、qkv_proj 的類別有 franken_weight_reuse 時開一次範圍（沒有時照原本）、原始碼不同時不裝、
# uninstall 還原。不跑 kernel（不用 GPU 運算），但要能 import ComfyUI 與 comfy-kitchen。
# 逐位元相同的實機檢查：GGUF＋LoRA 的 MiniMax H3 開稀疏注意力跑一次工作流，輸出和不裝時相同（README）。
# 本檔由 Claude（AI）撰寫，2026-12-12。用法（ComfyUI 的 python，-B 不在 ComfyUI 目錄寫 .pyc）：
#   python -B tests\test_sparse_reuse.py --comfy <ComfyUI 的目錄>
import argparse
import contextlib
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.comfy)
    sys.argv = [sys.argv[0], "--disable-dynamic-vram"]            # comfy.cli_args 讀 sys.argv
    import comfy_extras.nodes_sparse_attention as nsa

    pkg = types.ModuleType("cfk")                  # 不執行 __init__.py（那是 ComfyUI 的進入點）
    pkg.__path__ = [ROOT]
    sys.modules["cfk"] = pkg
    from cfk.frankenstein_comfy import sparse_reuse as sr

    orig = nsa.h3_sparse_attention
    check("install() on a known ComfyUI version", sr.install() and sr.installed(), str(sr._STATE.get("reason")))
    check("module attribute replaced, original kept as __wrapped__",
          getattr(nsa.h3_sparse_attention, "_franken_sparse_reuse", False) and nsa.h3_sparse_attention.__wrapped__ is orig)
    check("install() twice is a no-op", sr.install() and len(sr._ORIG) == sr._STATE["modules"] >= 1)

    # 包住的函式：qkv_proj 的類別有 franken_weight_reuse 時開一次範圍、範圍內呼叫原本的；沒有時直接呼叫
    entered = []
    inside = []

    @contextlib.contextmanager
    def fake_scope():
        entered.append(1)
        inside.append(True)
        try:
            yield
        finally:
            inside.pop()

    class GgufLinear:
        franken_weight_reuse = staticmethod(fake_scope)

    class PlainLinear:
        pass

    seen = []

    def stub(attn, x, rope_freqs, transformer_options, patch, block_index):
        seen.append((bool(inside), x, block_index))
        return "out-%s" % block_index

    w = sr._wrap(stub)
    r0 = dict(sr._STATE)
    a = types.SimpleNamespace(qkv_proj=GgufLinear())
    got = w(a, "x", None, {}, None, 3)
    check("GGUF qkv_proj: one reuse scope around the call", got == "out-3" and entered == [1] and seen[-1] == (True, "x", 3)
          and sr._STATE["reuse"] == r0["reuse"] + 1, str(seen))
    entered.clear()
    got = w(types.SimpleNamespace(qkv_proj=PlainLinear()), "y", None, {}, None, 4)
    check("other qkv_proj: called without a scope", got == "out-4" and entered == [] and seen[-1] == (False, "y", 4)
          and sr._STATE["plain"] == r0["plain"] + 1)

    def boom(*a, **k):
        assert inside, "not inside the scope"
        raise RuntimeError("boom")

    try:
        sr._wrap(boom)(types.SimpleNamespace(qkv_proj=GgufLinear()), "z", None, {}, None, 5)
        raised = False
    except RuntimeError:
        raised = True
    check("an exception propagates and the scope is closed", raised and not inside)

    # 節點的區塊替換在執行時從模組取 h3_sparse_attention：換掉模組屬性就會用到包住的版本
    real = nsa.h3_sparse_attention
    nsa.h3_sparse_attention = sr._wrap(stub)
    real_eligible = nsa.h3_eligible
    nsa.h3_eligible = lambda *a, **k: True
    try:
        block = types.SimpleNamespace(attn=types.SimpleNamespace(qkv_proj=GgufLinear()))
        bp = nsa.make_h3_block_patch(block, 7, None)
        entered.clear()
        out = bp({"img": "h", "rope_freqs": None, "transformer_options": {}},
                 {"original_block": lambda args: {"img": args["attention"]("h", rope_freqs=None, transformer_options={})}})
        check("make_h3_block_patch's attention goes through the module attribute", out == {"img": "out-7"} and entered == [1])
    finally:
        nsa.h3_sparse_attention = real
        nsa.h3_eligible = real_eligible

    # 原始碼不同（另一份定義了同名函式的模組）時一律不裝
    sr.uninstall()
    check("uninstall() restores the original", nsa.h3_sparse_attention is orig and not sr.installed())
    fake = types.ModuleType("fake_nodes_sparse_attention")

    def h3_sparse_attention(attn, x, rope_freqs, transformer_options, patch, block_index):
        return None

    fake.h3_sparse_attention = h3_sparse_attention
    fake.make_h3_block_patch = lambda *a: None
    fake.SparseAttnPatch = object
    sys.modules[fake.__name__] = fake
    try:
        ok = sr.install()
        check("unknown h3_sparse_attention source: not installed", not ok and not sr.installed()
              and "not a known version" in sr._STATE["reason"] and nsa.h3_sparse_attention is orig, sr._STATE["reason"])
    finally:
        del sys.modules[fake.__name__]
    check("install() again after the unknown module is gone", sr.install() and nsa.h3_sparse_attention is not orig)
    st = sr.section_status()
    check("section status", st["features"]["sparse_reuse"] and st["rows"][0][1].startswith("on"), st["rows"][0][1])
    sr.uninstall()

    print("FAILED: %d" % fails if fails else "ALL OK")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
