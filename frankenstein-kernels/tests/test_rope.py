# test_rope.py - frankenstein_core.rope（head dim 64／128 的 RMSNorm＋RoPE）和 comfy-kitchen 的 HIP 版逐位元比對
# 本檔由 Claude（AI）撰寫，2026-12-06；2026-12-09 加 head dim 128。
# 用法（ComfyUI 的 python，需要 comfy_kitchen 的 HIP 後端；GPU）：
#   set HIP_VISIBLE_DEVICES=0
#   python tests\test_rope.py [--bench] [--seeds N]
# 直接呼叫 comfy_kitchen.backends.hip 的 rms_rope 系列（不經 registry，所以裝了 CK 的後端也是和 kitchen 本身比）。
# 1. 隨機：x f16／bf16 × freqs f16／bf16 × scale f32／f16／bf16、split half／交錯、rot_dim 0／48／32／2、
#    原地／不原地、q、k 是 qkv 的切片（stride 192）或連續、只有 q（k 省略）、freqs 的前三維廣播與否；
#    數值大小 1e-3～1e3（含很小的列：平方和接近 eps）。
# 2. H3 影片 VAE 的形狀 [4,1797,32,64]（f16、freqs f16、scale f16、rot_dim 48、原地）多個 seed。
# 3. head dim 128（2026-12-09）：同 1 的組合（rot_dim 0／96／64／4），H3 DiT 的形狀 [1,L,56,128]（qkv 切片、bf16、
#    freqs bf16、scale bf16、rot_dim 96、原地；--big 時 L＝37823）。
# 4. 不支援的輸入回 False（head dim 96、f32 的 x／freqs、奇數 rot_dim、scale 長度不符、q、k stride 不同；
#    head dim 128 的 split half rot_dim 不是 4 的倍數、最後一維不連續、列的起點沒有 4 bytes 對齊）。
# --bench：VAE 的形狀與 H3 DiT 的形狀量時間（wall clock＋synchronize），對照 kitchen。
# 2026-12-14：head dim 64 預設走向量版（frankenstein_core.rope.D64_VEC）；環境變數 FRANKEN_ROPE_D64V=0 跑一次，測原本的 d64 版。
#   --bench 另外量 VAE 的 B＝1 段，並對照原本的 d64 版；--rpw 量向量版一個 wave 處理幾列。
import argparse
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from frankenstein_core import rope as fr  # noqa: E402

fails = 0
checks = 0
DETAIL = os.environ.get("ROPE_DETAIL") == "1"


def same_bits(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.view(torch.int16), b.view(torch.int16))


def make_freqs(shape_lead, npairs, dt, dev, gen):
    ang = torch.rand(*shape_lead, npairs, generator=gen, device=dev) * 50.0
    c, s = torch.cos(ang), torch.sin(ang)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(dt)


def run_case(D, xdt, fdt, sdt, split, rot, inplace, sliced, with_k, fshape, mag, seed, B=2, L=37, NH=5):
    global fails, checks
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(seed)
    if sliced:
        qkv = (torch.randn(B, L, NH, 3 * D, generator=gen, device=dev) * mag).to(xdt)
        q, k, _ = torch.chunk(qkv, 3, dim=-1)
    else:
        q = (torch.randn(B, L, NH, D, generator=gen, device=dev) * mag).to(xdt)
        k = (torch.randn(B, L, NH, D, generator=gen, device=dev) * mag).to(xdt)
    # 每一列的大小不同（含很小的列）
    rowmag = torch.exp(torch.randn(B, L, NH, 1, generator=gen, device=dev) * 2.0)
    q.mul_(rowmag.to(xdt))
    k.mul_(rowmag.flip(1).to(xdt))
    if not with_k:
        k = None
    r = rot if rot > 0 else D
    lead = [B if fshape[0] else 1, L if fshape[1] else 1, NH if fshape[2] else 1]
    freqs = make_freqs(lead, r // 2, fdt, dev, gen)
    qs = (torch.rand(D, generator=gen, device=dev) + 0.5).to(sdt)
    ks = (torch.rand(D, generator=gen, device=dev) + 0.5).to(sdt) if with_k else None
    eps = 1e-5
    # kitchen 的 HIP 版
    qa, ka = q.clone(), None if k is None else k.clone()
    if sliced:                                                       # clone 會變連續：用同樣 stride 的複本
        qkv2 = qkv.clone()
        qa, ka2, _ = torch.chunk(qkv2, 3, dim=-1)
        ka = ka2 if with_k else None
    if not fr.supported(qa, ka, freqs, qs, ks, rot, split):
        print("FAIL supported() is False", xdt, fdt, sdt, split, rot)
        fails += 1
        return
    if with_k:
        if split:
            ref = (KH.rms_rope_split_half_ if inplace else KH.rms_rope_split_half)(qa, ka, freqs, qs, ks, eps, rot)
        else:
            assert rot in (0, D)
            ref = (KH.rms_rope_ if inplace else KH.rms_rope)(qa, ka, freqs, qs, ks, eps)
        if inplace:
            ref = (qa, ka)
    else:
        if split:
            fn = KH.rms_rope_split_half1_ if inplace else KH.rms_rope_split_half1
            out = fn(qa, freqs, qs, eps) if rot in (0, D) else KH._rms_rope(
                qa, None, freqs, qs, None, eps, True, inplace=inplace, rot_dim=rot)[0]
        else:
            out = (KH.rms_rope1_ if inplace else KH.rms_rope1)(qa, freqs, qs, eps)
        ref = (qa if inplace else out, None)
    # 本 kernel
    if sliced:
        qkv3 = qkv.clone()
        qb, kb2, _ = torch.chunk(qkv3, 3, dim=-1)
        kb = kb2 if with_k else None
    else:
        qb, kb = q.clone(), None if k is None else k.clone()
    got = fr.rms_rope(qb, kb, freqs, qs, ks, eps, rot, split, inplace)
    torch.cuda.synchronize()
    ok = same_bits(got[0], ref[0]) and (not with_k or same_bits(got[1], ref[1]))
    if sliced and inplace:                                           # v 的部分也不能動到
        ok = ok and torch.equal(qkv3.view(torch.int16), qkv2.view(torch.int16))
    checks += 1
    if not ok:
        fails += 1
        dm = got[0].view(torch.int16) != ref[0].view(torch.int16)
        nd = int(dm.sum())
        if DETAIL:
            for idx in dm.nonzero()[:3].tolist():
                print("   at", idx, "got", got[0][tuple(idx)].item(), "ref", ref[0][tuple(idx)].item())
        nk = 0 if not with_k else int((got[1].view(torch.int16) != ref[1].view(torch.int16)).sum())
        print("FAIL D=%d x=%s f=%s s=%s split=%d rot=%d inplace=%d sliced=%d k=%d fshape=%s mag=%g seed=%d: q diff %d k diff %d"
              % (D, xdt, fdt, sdt, split, rot, inplace, sliced, with_k, fshape, mag, seed, nd, nk))


def main():
    global KH, fails
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--big", action="store_true", help="H3 DiT 的完整形狀（L＝37823）")
    ap.add_argument("--only128", action="store_true")
    ap.add_argument("--rpw", action="store_true", help="--bench 時另外量 head dim 64 向量版的 rpw")
    a = ap.parse_args()
    print("head dim 64 vector kernel:", fr.D64_VEC)
    from comfy_kitchen.backends import hip as KH_  # noqa: N811
    KH = KH_
    print("torch", torch.__version__, torch.cuda.get_device_name(0))
    F16, BF16, F32 = torch.float16, torch.bfloat16, torch.float32
    # 1. 隨機（head dim 64）；3. 同樣的組合（head dim 128）
    for D in ((128,) if a.only128 else (64, 128)):
      rots = (0, 48, 32, 2) if D == 64 else (0, 96, 64, 4)
      for xdt in (F16, BF16):
        for fdt in (F16, BF16):
            for sdt in (F32, F16, BF16):
                for split in (True, False):
                    for rot in (rots if split else (0,)):
                        for inplace in (True, False):
                            for sliced in (True, False):
                                for with_k in (True, False):
                                    for fshape in ((1, 1, 0), (0, 1, 0), (1, 1, 1)):
                                        for mag in (1e-3, 1.0, 1e3):
                                            for seed in range(a.seeds):
                                                run_case(D, xdt, fdt, sdt, split, rot, inplace, sliced, with_k,
                                                         fshape, mag, seed)
    print("random: %d checks, %d fail" % (checks, fails))
    # 2. VAE 的形狀
    c0 = checks
    for seed in range(8):
        run_case(64, F16, F16, F16, True, 48, True, True, True, (1, 1, 0), 3.0, 100 + seed, B=4, L=1797, NH=32)
    print("VAE shape: %d checks, %d fail total" % (checks - c0, fails))
    c0 = checks                                                      # 向量版的邊界：列數奇數、一個頭、列數不是 rpw 的倍數
    for (B, L, NH) in ((1, 7, 3), (1, 5, 1), (3, 11, 1), (4, 1795, 31), (1, 1797, 32)):
        for split, rot in ((True, 48), (True, 64), (False, 0)):
            run_case(64, F16, F16, F16, split, rot, True, True, True, (1, 1, 0), 3.0, 300 + L, B=B, L=L, NH=NH)
            run_case(64, BF16, BF16, F32, split, rot, False, False, True, (0, 1, 0), 1.0, 400 + L, B=B, L=L, NH=NH)
    print("vector edge shapes: %d checks, %d fail total" % (checks - c0, fails))
    c0 = checks
    for seed in range(4):                                            # H3 DiT（qkv 切片、原地、rot_dim 96）
        run_case(128, BF16, BF16, BF16, True, 96, True, True, True, (1, 1, 0), 3.0, 200 + seed, B=1,
                 L=37823 if (a.big and seed == 0) else 3001, NH=56)
    print("H3 DiT shape: %d checks, %d fail total" % (checks - c0, fails))
    # 3. 不支援
    dev = "cuda"
    q = torch.randn(1, 8, 2, 128, device=dev, dtype=F16)
    f = make_freqs([1, 8, 1], 64, F16, dev, None)
    s = torch.ones(128, device=dev, dtype=F16)
    q64 = torch.randn(1, 8, 2, 64, device=dev, dtype=F16)
    f64 = make_freqs([1, 8, 1], 32, F16, dev, None)
    s64 = torch.ones(64, device=dev, dtype=F16)
    f96 = make_freqs([1, 8, 1], 48, F16, dev, None)
    s96 = torch.ones(96, device=dev, dtype=F16)
    q96 = torch.randn(1, 8, 2, 96, device=dev, dtype=F16)
    qwide = torch.randn(1, 8, 2, 129, device=dev, dtype=F16)
    neg = [("head dim 96", fr.supported(q96, None, f96, s96)),
           ("d128 split rot 6", fr.supported(q, None, make_freqs([1, 8, 1], 3, F16, dev, None), s, None, 6)),
           ("d128 last dim strided", fr.supported(torch.randn(1, 8, 2, 256, device=dev, dtype=F16)[..., ::2], None, f, s)),
           ("d128 row start not 4-byte aligned", fr.supported(qwide[..., 1:], None, f, s)),
           ("f32 x", fr.supported(q64.float(), None, f64, s64)),
           ("f32 freqs", fr.supported(q64, None, f64.float(), s64)),
           ("odd rot", fr.supported(q64, None, make_freqs([1, 8, 1], 3, F16, dev, None), s64, None, 6 - 1)),
           ("scale len", fr.supported(q64, None, f64, torch.ones(32, device=dev, dtype=F16))),
           ("k strides", fr.supported(q64, q64.transpose(1, 2).contiguous().transpose(1, 2), f64, s64, s64)),
           ("k scale dtype", fr.supported(q64, q64.clone(), f64, s64, s64.float()))]
    for name, v in neg:
        if v:
            print("FAIL supported() should be False:", name)
            fails += 1
    print("unsupported inputs: %d checks" % len(neg))
    pos = [("head dim 128", fr.supported(q, q.clone(), f, s, s)),
           ("d128 split rot 4", fr.supported(q, None, make_freqs([1, 8, 1], 2, F16, dev, None), s, None, 4)),
           ("d128 interleaved", fr.supported(q, None, f, s, None, 0, False))]
    for name, v in pos:
        if not v:
            print("FAIL supported() should be True:", name)
            fails += 1
    if a.bench:
        B, L, NH = 1, 37823, 56                                      # H3 DiT
        qkv = torch.randn(L, 3 * NH * 128, device=dev, dtype=BF16)
        q2, k2, _ = qkv.split(NH * 128, dim=-1)
        q2, k2 = q2.view(B, L, NH, 128), k2.view(B, L, NH, 128)
        fq2 = make_freqs([B, L, 1], 48, BF16, dev, None)
        sc2 = torch.ones(128, device=dev, dtype=BF16)

        def t2(fn, n=30):
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) / n * 1e3
        nb2 = 2 * 2 * B * L * NH * 128 * 2 + fq2.numel() * 2
        for name, fn in [("kitchen d128", lambda: KH.rms_rope_split_half_(q2, k2, fq2, sc2, None, 1e-6, 96)),
                         ("frankenstein d128", lambda: fr.rms_rope(q2, k2, fq2, sc2, None, 1e-6, 96, True, True)),
                         ("kitchen d128", lambda: KH.rms_rope_split_half_(q2, k2, fq2, sc2, None, 1e-6, 96)),
                         ("frankenstein d128", lambda: fr.rms_rope(q2, k2, fq2, sc2, None, 1e-6, 96, True, True))]:
            ms = t2(fn)
            print("bench %-18s %.3f ms (%.0f GB/s)" % (name, ms, nb2 / ms / 1e6))
        del qkv, q2, k2
    if a.bench:
        def t(fn, n=200):
            for _ in range(10):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) / n * 1e3

        def frv(vec, q, k, fq, sc):
            def run():
                fr.D64_VEC = vec
                fr.rms_rope(q, k, fq, sc, None, 1e-5, 48, True, True)
            return run
        vec0 = fr.D64_VEC
        for B in (4, 1):                                             # H3 影片 VAE 的兩種段（B＝4、B＝1）
            L, NH = 1797, 32
            qkv = torch.randn(B, L, NH, 192, device=dev, dtype=F16)
            q, k, _ = torch.chunk(qkv, 3, dim=-1)
            fq = make_freqs([B, L, 1], 24, F16, dev, None)
            sc = torch.ones(64, device=dev, dtype=F16)
            nbytes = 2 * 2 * B * L * NH * 64 * 2 + fq.numel() * 2
            for name, fn in [("kitchen", lambda: KH.rms_rope_split_half_(q, k, fq, sc, None, 1e-5, 48)),
                             ("frankenstein d64", frv(False, q, k, fq, sc)),
                             ("frankenstein d64v", frv(True, q, k, fq, sc)),
                             ("kitchen", lambda: KH.rms_rope_split_half_(q, k, fq, sc, None, 1e-5, 48)),
                             ("frankenstein d64", frv(False, q, k, fq, sc)),
                             ("frankenstein d64v", frv(True, q, k, fq, sc))]:
                ms = t(fn)
                print("bench B=%d %-18s %.3f ms (%.0f GB/s)" % (B, name, ms, nbytes / ms / 1e6))
            if a.rpw:                                                # 向量版一個 wave 處理幾列
                for r in (2, 4, 8, 16, 32):
                    fr.RPW64 = r
                    ms = t(frv(True, q, k, fq, sc))
                    print("bench B=%d d64v rpw=%-2d %.3f ms (%.0f GB/s)" % (B, r, ms, nbytes / ms / 1e6))
                fr.RPW64 = 8
            del qkv, q, k
        fr.D64_VEC = vec0
    print("TOTAL: %d checks, %d fail" % (checks + len(neg) + len(pos), fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
