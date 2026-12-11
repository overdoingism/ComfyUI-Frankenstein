# test_swiglu.py - frankenstein_core.swiglu 和 PyTorch 的 silu(gate).mul_(up) 逐位元比對
# 本檔由 Claude（AI）撰寫，2026-12-09。
# 用法（ComfyUI 的 python；GPU）：
#   set HIP_VISIBLE_DEVICES=0
#   python tests\test_swiglu.py [--big] [--bench]
# 1. 全部的值：bf16、f16 的 65536 個位元樣式都當 gate（含次正規、±0、±inf、NaN），up 用 1、隨機、和全部位元樣式打亂。
# 2. 隨機的形狀與大小（含 3 維、幅度從 1e-3 到 1e4）。
# 3. 交回原本路徑的輸入（f32、CPU、不連續、最後一維不是 16 的倍數、沒對齊、需要梯度）回傳 None；0 列回傳空的。
# --big：實際的形狀（MiniMax H3 的 DiT [37823, 28672] bf16、影片 VAE [4, 1797, 16384] f16）也比；--bench 順便量時間。
# 比對用位元（view 成 int16 後 torch.equal）；兩邊都是 NaN 就算相同。
import argparse
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from frankenstein_core import swiglu as sw  # noqa: E402

DTYPES = [torch.bfloat16, torch.float16]
fails = 0


def eager(x):
    gate, up = x.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate).mul_(up)


def same_bits(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False, "shape/dtype %s %s vs %s %s" % (tuple(a.shape), a.dtype, tuple(b.shape), b.dtype)
    na, nb = torch.isnan(a), torch.isnan(b)
    if not torch.equal(na, nb):
        return False, "NaN positions differ (%d vs %d)" % (int(na.sum()), int(nb.sum()))
    ia, ib = a.view(torch.int16).clone(), b.view(torch.int16).clone()
    ia[na] = 0
    ib[nb] = 0
    d = ia != ib
    if bool(d.any()):
        k = int(d.nonzero()[0].flatten()[0]) if a.dim() == 1 else None
        return False, "%d elements differ%s" % (int(d.sum()), "" if k is None else " (first at %d)" % k)
    return True, ""


def check(name, x):
    global fails
    ref = eager(x)
    out = sw.swiglu(x)
    if out is None:
        fails += 1
        print("FAIL %-48s kernel returned None" % name)
        return
    ok, why = same_bits(out, ref)
    if not ok:
        fails += 1
        print("FAIL %-48s %s" % (name, why))
        # 列出幾個不同的 gate 值，方便查
        g = x.chunk(2, dim=-1)[0].reshape(-1)
        o, r = out.reshape(-1), ref.reshape(-1)
        idx = ((o.view(torch.int16) != r.view(torch.int16)) & ~(torch.isnan(o) & torch.isnan(r))).nonzero().flatten()[:5]
        for i in idx.tolist():
            print("     gate %r (0x%04x) -> kernel %r ref %r" % (float(g[i]), int(g[i].view(torch.int16)) & 0xFFFF,
                                                                   float(o[i]), float(r[i])))
    else:
        print("ok   %-48s %s" % (name, tuple(x.shape)))


def all_patterns(dt, dev):
    return torch.arange(-32768, 32768, dtype=torch.int32, device=dev).to(torch.int16).view(dt)


def exhaustive(dev):
    for dt in DTYPES:
        g = all_patterns(dt, dev).reshape(1024, 64)
        gen = torch.Generator(device=dev).manual_seed(1)
        ups = {
            "up=1": torch.ones_like(g),
            "up=randn": torch.randn(g.shape, generator=gen, device=dev, dtype=torch.float32).to(dt),
            "up=all patterns shuffled": all_patterns(dt, dev)[torch.randperm(65536, generator=gen, device=dev)].reshape(1024, 64),
        }
        for un, u in ups.items():
            check("all %s gate values, %s" % (str(dt).split(".")[-1], un), torch.cat([g, u], dim=-1).contiguous())


def random_shapes(dev):
    gen = torch.Generator(device=dev).manual_seed(2)
    shapes = [(1, 16), (5, 16), (3, 48), (2, 3, 32), (7, 11, 160), (1, 1, 2048), (300, 4096), (1797, 16384),
              (4, 129, 2 * 1032)]
    for dt in DTYPES:
        for sh in shapes:
            for scale in (1e-3, 1.0, 30.0, 1e4 if dt == torch.bfloat16 else 3e3):
                x = (torch.randn(sh, generator=gen, device=dev, dtype=torch.float32) * scale).to(dt)
                check("random %s x%g" % (str(dt).split(".")[-1], scale), x)


def unsupported(dev):
    global fails
    cases = {
        "f32": torch.randn(4, 32, device=dev),
        "cpu": torch.randn(4, 32, dtype=torch.bfloat16),
        "not contiguous": torch.randn(4, 64, device=dev, dtype=torch.bfloat16)[:, :32],
        "last dim 24": torch.randn(4, 24, device=dev, dtype=torch.bfloat16),
        "last dim 17": torch.randn(4, 17, device=dev, dtype=torch.bfloat16),
        "not 16-byte aligned": torch.randn(4 * 32 + 4, device=dev, dtype=torch.bfloat16)[4:].view(4, 32),
        "requires grad": torch.randn(4, 32, device=dev, dtype=torch.bfloat16).requires_grad_(),
    }
    for name, x in cases.items():
        r = sw.swiglu(x)
        if r is not None:
            fails += 1
            print("FAIL unsupported %-34s returned a tensor" % name)
        else:
            print("ok   unsupported %-34s -> None" % name)
    with torch.no_grad():
        x = torch.randn(4, 32, device=dev, dtype=torch.bfloat16).requires_grad_()
        check("requires grad under no_grad", x)
    e = sw.swiglu(torch.empty(0, 32, device=dev, dtype=torch.bfloat16))
    if e is None or tuple(e.shape) != (0, 16):
        fails += 1
        print("FAIL empty input -> %r" % (None if e is None else tuple(e.shape)))
    else:
        print("ok   empty input -> (0, 16)")


def bench(name, x, iters=20):
    for _ in range(3):
        eager(x)
        sw.swiglu(x)
    torch.cuda.synchronize()
    res = {}
    for tag, f in (("eager", eager), ("kernel", sw.swiglu), ("eager2", eager), ("kernel2", sw.swiglu)):
        t = time.perf_counter()
        for _ in range(iters):
            f(x)
        torch.cuda.synchronize()
        res[tag] = (time.perf_counter() - t) / iters * 1000
    e, k = (res["eager"] + res["eager2"]) / 2, (res["kernel"] + res["kernel2"]) / 2
    gb = x.numel() * x.element_size() * 1.5 / 1e9         # kernel 讀 x、寫一半
    print("     %-40s eager %.3f ms, kernel %.3f ms (%.0f GB/s), saves %.3f ms (%.1f%%)"
          % (name, e, k, gb / k * 1000, e - k, 100 * (e - k) / e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", action="store_true")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda")
    print(torch.__version__, torch.cuda.get_device_name(0))
    sw.load()
    exhaustive(dev)
    random_shapes(dev)
    unsupported(dev)
    if a.big or a.bench:
        gen = torch.Generator(device=dev).manual_seed(3)
        for name, sh, dt in (("H3 DiT FFN", (37823, 28672), torch.bfloat16),
                             ("H3 video VAE FFN", (4, 1797, 16384), torch.float16)):
            x = torch.randn(sh, generator=gen, device=dev, dtype=torch.float32).to(dt)
            check("real shape %s" % name, x)
            if a.bench:
                bench(name, x)
            del x
            torch.cuda.empty_cache()
    print("FAILED %d" % fails if fails else "ALL OK")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
