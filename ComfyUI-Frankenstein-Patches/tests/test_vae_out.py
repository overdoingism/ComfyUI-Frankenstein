# test_vae_out.py - frankenstein_comfy.vae_out 的檢查（GPU）：認得的 ComfyUI 版本才裝、換掉的 decode_temporal 和原本的
#   輸出逐位元相同（時間切段的各種長度、有沒有 token_drop、batch 1／2）、輸出 buffer 在 GPU 時照原本、解碼中途出錯時
#   照樣丟出例外、原始碼不同時不裝、uninstall 還原。
# 用 ComfyUI 的 MiniMaxH3VideoVAE（encoder＝False、decoder＝False，不載入權重）加一個假的 _adaptive_decode：
#   每段在 GPU 上算一陣子（故意慢，非同步的搬移沒等到 GPU 時就會讀到舊值），輸出是 latent 的確定性函數。
# 實機的檢查：H3 的工作流跑一次，影片和不裝時逐位元相同（README）。
# 本檔由 Claude（AI）撰寫，2026-12-14。用法（ComfyUI 的 python，-B 不在 ComfyUI 目錄寫 .pyc）：
#   set HIP_VISIBLE_DEVICES=0
#   python -B tests\test_vae_out.py --comfy <ComfyUI 的目錄>
import argparse
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = 0


def check(name, ok, detail=""):
    global fails
    print("%-78s %s %s" % (name, "OK" if ok else "FAIL", detail))
    if not ok:
        fails += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.comfy)
    sys.argv = [sys.argv[0], "--disable-dynamic-vram"]            # comfy.cli_args 讀 sys.argv
    import torch
    import comfy.ldm.minimax.vae as mv

    pkg = types.ModuleType("cfk")                  # 不執行 __init__.py（那是 ComfyUI 的進入點）
    pkg.__path__ = [ROOT]
    sys.modules["cfk"] = pkg
    from cfk.frankenstein_comfy import vae_out as vo

    cls = mv.MiniMaxH3VideoVAE
    orig = cls.__dict__["decode_temporal"]
    check("install() on a known ComfyUI version", vo.install() and vo.installed(), str(vo._STATE.get("reason")))
    check("class method replaced", cls.__dict__["decode_temporal"] is vo.decode_temporal)
    check("install() again is a no-op", vo.install() and cls.__dict__["decode_temporal"] is vo.decode_temporal)

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(1)
    W = torch.randn(24, 3, generator=gen, device=dev)

    def make_vae(token_drop):
        v = cls(encoder=False, decoder=False, token_drop=token_drop)
        v.decoder = types.SimpleNamespace(out_channels=3)          # decode_output_shape 只用到 out_channels
        calls = {"n": 0, "fail_at": None}

        def fake_decode(clip_z):                                   # [B,24,T,h,w] → [B,3,T×4,h×16,w×16]
            calls["n"] += 1
            if calls["fail_at"] is not None and calls["n"] == calls["fail_at"]:
                raise RuntimeError("fake decode failure")
            y = torch.einsum("bcthw,cd->bdthw", clip_z, W)
            y = y.repeat_interleave(v.vae_ratio_t, 2).repeat_interleave(v.vae_ratio, 3).repeat_interleave(v.vae_ratio, 4)
            a = torch.randn(512, 512, device=dev, generator=torch.Generator(device=dev).manual_seed(calls["n"]))
            for _ in range(40):                                    # 讓 GPU 忙一陣子
                a = torch.tanh(a @ a * 0.01)
            return (y * 0.3 + a.mean() * 1e-3).to(torch.float16)
        v._adaptive_decode = fake_decode
        return v, calls

    def run(fn, v, z, out_dev):
        shape = v.decode_output_shape(z.shape)
        buf = torch.full(shape, float("nan"), dtype=torch.float32, device=out_dev)
        out = fn(v, z, output_buffer=buf)
        torch.cuda.synchronize()
        return out, buf

    cases = [(1, 61, 3), (1, 61, 0), (2, 13, 3), (1, 5, 3), (1, 2, 3), (1, 9, 0), (1, 17, 3)]
    for B, T, td in cases:
        v, _ = make_vae(td)
        z = torch.randn(B, 24, T, 3, 5, generator=gen, device=dev)
        ref, rbuf = run(orig, v, z, "cpu")
        a0 = vo._STATE["async_parts"]
        got, gbuf = run(vo.decode_temporal, v, z, "cpu")
        same = ref.shape == got.shape and torch.equal(ref, got) and got is gbuf
        check("bit-identical B=%d T_lat=%d token_drop=%d (%s)" % (B, T, td, tuple(ref.shape)), same,
              "async parts %d" % (vo._STATE["async_parts"] - a0))
        check("  no NaN left in the output buffer", not torch.isnan(got).any().item())

    v, _ = make_vae(3)
    z = torch.randn(1, 24, 13, 3, 5, generator=gen, device=dev)
    ref, _ = run(orig, v, z, "cuda")
    s0 = vo._STATE["sync_parts"]
    got, _ = run(vo.decode_temporal, v, z, "cuda")
    check("output buffer on the GPU: plain copy, bit-identical", torch.equal(ref, got) and vo._STATE["sync_parts"] > s0)

    v, calls = make_vae(3)
    z = torch.randn(1, 24, 61, 3, 5, generator=gen, device=dev)
    calls["fail_at"] = 4
    try:
        run(vo.decode_temporal, v, z, "cpu")
        raised = False
    except RuntimeError as e:
        raised = "fake decode failure" in str(e)
    check("a failure in the middle of decoding is raised", raised)
    calls["fail_at"] = None
    calls["n"] = 0
    ref, _ = run(orig, v, z, "cpu")
    calls["n"] = 0
    got, _ = run(vo.decode_temporal, v, z, "cpu")
    check("decoding after a failure is still bit-identical", torch.equal(ref, got))

    st = vo.section_status()
    check("status text", st["features"]["vae_async_out"] and "asynchronously" in st["rows"][0][1], st["rows"][0][1])

    vo.uninstall()
    check("uninstall() restores the original", cls.__dict__["decode_temporal"] is orig and not vo.installed())
    saved = dict(vo.KNOWN_VERSIONS)
    vo.KNOWN_VERSIONS.clear()
    vo.KNOWN_VERSIONS["v0.0.0"] = "0000000000000000"
    check("unknown source: not installed", not vo.install() and cls.__dict__["decode_temporal"] is orig,
          vo._STATE["reason"][:60])
    vo.KNOWN_VERSIONS.clear()
    vo.KNOWN_VERSIONS.update(saved)

    print("FAILS: %d" % fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
