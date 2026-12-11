# test_vace.py - frankenstein_comfy.vace_skip 的檢查：用 ComfyUI 的 VaceWanModel 建一個小模型（CPU、隨機權重），
# 比較「strength 0 時跳過 VACE 區塊」和「照算」的輸出是否逐位元相同。不用 GPU（載入前隱藏所有 GPU）。
# 本檔由 Claude（AI）撰寫，2026-12-02。用法（ComfyUI 的 python，-B 不在 ComfyUI 目錄寫 .pyc）：
#   python -B tests\test_vace.py --comfy <ComfyUI 的目錄>
import argparse
import os
import sys
import types

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = "-1"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = 0


def check(name, ok, detail=""):
    global fails
    print("%-64s %s %s" % (name, "OK" if ok else "FAIL", detail))
    if not ok:
        fails += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.comfy)
    import torch
    assert not torch.cuda.is_available(), "GPU should be hidden"
    import comfy.cli_args
    comfy.cli_args.args.cpu = True                 # model_management 載入時決定裝置
    import comfy.ops
    import comfy.ldm.wan.model as wm

    pkg = types.ModuleType("cfk")                  # 不執行 __init__.py（那是 ComfyUI 的進入點）
    pkg.__path__ = [ROOT]
    sys.modules["cfk"] = pkg
    from cfk.frankenstein_comfy import vace_skip

    check("_all_zero", vace_skip._all_zero([0.0]) and vace_skip._all_zero([0.0, -0.0]) and vace_skip._all_zero([torch.tensor(0.0)])
          and not vace_skip._all_zero([0.0, 0.5]) and not vace_skip._all_zero([]) and not vace_skip._all_zero(["x"]))

    torch.manual_seed(0)
    dim, heads, layers, vace_layers, vace_in = 64, 2, 4, 2, 96
    model = wm.VaceWanModel(model_type="vace", patch_size=(1, 2, 2), text_len=16, in_dim=16, dim=dim, ffn_dim=128,
                            freq_dim=32, text_dim=48, out_dim=16, num_heads=heads, num_layers=layers,
                            vace_layers=vace_layers, vace_in_dim=vace_in, operations=comfy.ops.disable_weight_init,
                            dtype=torch.float32, device="cpu")
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.05)
    model.eval()
    x = torch.randn(1, 16, 3, 8, 8)
    t = torch.tensor([500.0])
    ctx = torch.randn(1, 16, 48)
    vctx = torch.randn(1, 1, vace_in, 3, 8, 8)

    def run(strength):
        with torch.no_grad():
            return model(x, t, ctx, vace_context=vctx, vace_strength=[strength])

    ref0 = run(0.0)                                  # 安裝前：ComfyUI 原本的路徑
    ref5 = run(0.5)
    check("install", vace_skip.install() and vace_skip.installed())
    before = dict(vace_skip.STATS)
    out0 = run(0.0)
    check("strength 0: VACE skipped", vace_skip.STATS["skipped"] == before["skipped"] + 1)
    check("strength 0: bit-identical to computing VACE", torch.equal(out0, ref0),
          "max abs diff %.3g" % (out0 - ref0).abs().max().item())
    check("VACE mapping restored", model.vace_layers_mapping == {i: n for n, i in enumerate(range(0, layers, layers // vace_layers))})
    out5 = run(0.5)
    check("strength 0.5: computed, unchanged", vace_skip.STATS["computed"] == before["computed"] + 1 and torch.equal(out5, ref5))
    check("strength 0.5 really differs from 0 (VACE does something)", not torch.equal(ref5, ref0))
    vace_skip._FORCE += 1
    out0f = run(0.0)
    vace_skip._FORCE -= 1
    check("A/B force: computed, same result", vace_skip.STATS["computed"] == before["computed"] + 2 and torch.equal(out0f, ref0))
    print("FAILS:", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
