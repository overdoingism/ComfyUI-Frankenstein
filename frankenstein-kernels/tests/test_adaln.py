# test_adaln.py - frankenstein_core.adaln（adaLN 的 RMSNorm＋調變與閘門殘差）和 PyTorch 的運算逐位元比對
# 本檔由 Claude（AI）撰寫，2026-12-09。
# 用法（ComfyUI 的 python；GPU）：
#   set HIP_VISIBLE_DEVICES=0
#   python tests\test_adaln.py [--big] [--bench]
# 參考（同 ComfyUI 的 comfy\ldm\minimax\model.py）：
#   norm_mod：h＝F.rms_norm(x, (N,), w, eps)；每段 h[a:b].mul_(1.0 ＋ scale.to(bf16)).add_(shift.to(bf16))
#   gate：每段 x[a:b].addcmul_(o[a:b], gate.to(bf16))
#   gate_norm_mod：gate 之後 norm_mod
# 1. 隨機：N（5376、3072、1024、128、8192、4）、列數、段數 1～11（超過 8 段分次）、調變向量 f32／f16／bf16、
#    數值大小（每列不同，1e-3～1e3）、eps 1e-6／1e-5；調變向量是 AdalnProj 那樣的 view（[M*3, 6*N] 的 chunk 的列）。
# 2. H3 DiT 的形狀（--big：37823 列；否則 4001 列）、3 段、f32 的調變向量。
# 3. 不支援的輸入（f16 的 x、不連續、N 不是 4 的倍數、N 太大、段不相接、norm 時段沒涵蓋全部、向量長度不符、
#    需要梯度）回 False。
# --bench：H3 DiT 的形狀量時間（wall clock），對照 PyTorch 原本的運算。
import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from frankenstein_core import adaln as fa  # noqa: E402

dev = "cuda"
BF = torch.bfloat16
fails = 0
checks = 0


def same_bits(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.view(torch.int16), b.view(torch.int16))


def check(name, ok, detail=""):
    global fails, checks
    checks += 1
    if not ok:
        fails += 1
        print("FAIL", name, detail, flush=True)


def ref_norm_mod(x, w, eps, segs):
    h = F.rms_norm(x, (x.shape[1],), w, eps)
    for a, b, sh, sc in segs:
        h[a:b].mul_(1.0 + sc.to(x.dtype)).add_(sh.to(x.dtype))
    return h


def ref_gate(x, o, segs):
    for a, b, g in segs:
        x[a:b].addcmul_(o[a:b], g.to(x.dtype))
    return x


def make(rows, N, nseg, vdt, gen, mag=1.0):
    x = (torch.randn(rows, N, generator=gen, device=dev)
         * torch.exp(torch.randn(rows, 1, generator=gen, device=dev) * 2) * mag).to(BF)
    o = (torch.randn(rows, N, generator=gen, device=dev) * 2).to(BF)
    w = (torch.rand(N, generator=gen, device=dev) * 2 + 0.1).to(BF)
    # 調變向量：AdalnProj 的輸出 [M*3, 6*N] 切成 6 塊、取列（和 ComfyUI 的 _mod_row 一樣是 view）
    M3 = max(3, nseg)
    proj = (torch.randn(M3, 6 * N, generator=gen, device=dev) * 0.7).to(vdt)
    ch = proj.chunk(6, dim=-1)
    cuts = sorted(torch.randperm(rows - 1, generator=torch.Generator().manual_seed(rows + nseg))[:nseg - 1].add(1).tolist())
    bounds = [0] + cuts + [rows]
    segs = []
    for i in range(nseg):
        r = i % M3
        segs.append((bounds[i], bounds[i + 1], [c[r] for c in ch]))
    return x, o, w, segs


def run(rows, N, nseg, vdt, eps, seed, mag=1.0):
    gen = torch.Generator(device=dev).manual_seed(seed)
    x, o, w, segs = make(rows, N, nseg, vdt, gen, mag)
    s_nm = [(a, b, v[0], v[1]) for a, b, v in segs]                 # shift, scale
    s_g = [(a, b, v[2]) for a, b, v in segs]
    s_gnm = [(a, b, v[2], v[3], v[4]) for a, b, v in segs]
    tag = "rows=%d N=%d seg=%d v=%s eps=%g seed=%d mag=%g" % (rows, N, nseg, str(vdt)[6:], eps, seed, mag)
    ok = fa.supported(x, s_nm, w=w, eps=eps, nvec=2)
    check("supported nm " + tag, ok)
    if ok:
        check("norm_mod " + tag, same_bits(fa.norm_mod(x, w, eps, s_nm), ref_norm_mod(x, w, eps, s_nm)))
    x1, x2 = x.clone(), x.clone()
    if fa.supported(x1, s_g, o=o, nvec=1):
        fa.gate(x1, o, s_g)
        check("gate " + tag, same_bits(x1, ref_gate(x2, o, s_g)))
    else:
        check("supported g " + tag, False)
    x1, x2 = x.clone(), x.clone()
    s_gnm2 = [(a, b, g, sh, sc) for a, b, g, sh, sc in s_gnm]
    if fa.supported(x1, s_gnm2, o=o, w=w, eps=eps, nvec=3):
        h1 = fa.gate_norm_mod(x1, o, w, eps, s_gnm2)
        ref_gate(x2, o, [(a, b, g) for a, b, g, _, _ in s_gnm2])
        h2 = ref_norm_mod(x2, w, eps, [(a, b, sh, sc) for a, b, _, sh, sc in s_gnm2])
        check("gate_norm_mod x " + tag, same_bits(x1, x2))
        check("gate_norm_mod h " + tag, same_bits(h1, h2))
    else:
        check("supported gnm " + tag, False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", action="store_true")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    print("torch", torch.__version__, torch.cuda.get_device_name(0))
    seed = 0
    for N in (5376, 3072, 1024, 128, 8192, 4):
        for vdt in (torch.float32, torch.float16, BF):
            for nseg in (1, 3, 8, 11):
                for eps in (1e-6, 1e-5):
                    for mag in (1e-3, 1.0, 1e3):
                        rows = 300 if N <= 1024 else 97
                        seed += 1
                        run(max(rows, nseg + 1), N, nseg, vdt, eps, seed, mag)
    print("random: %d checks, %d fail" % (checks, fails), flush=True)
    c0 = checks
    for sd in range(3):
        run(37823 if (a.big and sd == 0) else 4001, 5376, 3, torch.float32, 1e-6, 1000 + sd)
    print("H3 DiT shape: %d checks, %d fail total" % (checks - c0, fails), flush=True)
    # 不支援
    gen = torch.Generator(device=dev).manual_seed(7)
    x, o, w, segs = make(64, 256, 2, torch.float32, gen)
    s_nm = [(a, b, v[0], v[1]) for a, b, v in segs]
    neg = [
        ("f16 x", fa.supported(x.half(), s_nm, w=w, eps=1e-6)),
        ("non-contiguous x", fa.supported(torch.randn(256, 64, device=dev, dtype=BF).t(), s_nm, w=w, eps=1e-6)),
        ("N % 4", fa.supported(torch.randn(64, 258, device=dev, dtype=BF), s_nm, w=w, eps=1e-6)),
        ("N too large", fa.supported(torch.randn(4, 8196, device=dev, dtype=BF),
                                     [(0, 4, torch.zeros(8196, device=dev), torch.zeros(8196, device=dev))],
                                     w=torch.ones(8196, device=dev, dtype=BF), eps=1e-6)),
        ("gap between segments", fa.supported(x, [s_nm[0], (s_nm[1][0] + 1,) + s_nm[1][1:]], w=w, eps=1e-6)),
        ("norm without full coverage", fa.supported(x, s_nm[:1], w=w, eps=1e-6)),
        ("vector length", fa.supported(x, [(0, 64, torch.zeros(255, device=dev), torch.zeros(255, device=dev))],
                                       w=w, eps=1e-6)),
        ("mixed vector dtypes", fa.supported(x, [(0, 64, torch.zeros(256, device=dev), torch.zeros(256, device=dev, dtype=BF))],
                                             w=w, eps=1e-6)),
        ("eps None", fa.supported(x, s_nm, w=w, eps=None)),
        ("tensor rows", fa.supported(x, [(torch.tensor(0), 64, s_nm[0][2], s_nm[0][3])], w=w, eps=1e-6)),
    ]
    xg = x.clone().requires_grad_(True)
    with torch.enable_grad():
        neg.append(("requires grad", fa.supported(xg, s_nm, w=w, eps=1e-6)))
    for name, v in neg:
        check("unsupported: " + name, not v)
    print("unsupported inputs: %d checks" % len(neg))
    if a.bench:
        S, N = 37823, 5376
        gen = torch.Generator(device=dev).manual_seed(3)
        x, o, w, segs = make(S, N, 3, torch.float32, gen)
        s_nm = [(a, b, v[0], v[1]) for a, b, v in segs]
        s_g = [(a, b, v[2]) for a, b, v in segs]
        s_gnm = [(a, b, v[2], v[3], v[4]) for a, b, v in segs]

        def t(fn, n=30):
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) / n * 1e3
        for _ in range(2):
            print("bench norm+mod      torch %.3f ms  fused %.3f ms" % (
                t(lambda: ref_norm_mod(x, w, 1e-6, s_nm)), t(lambda: fa.norm_mod(x, w, 1e-6, s_nm))))
            print("bench gate          torch %.3f ms  fused %.3f ms" % (
                t(lambda: ref_gate(x, o, s_g)), t(lambda: fa.gate(x, o, s_g))))
            print("bench gate+norm+mod torch %.3f ms  fused %.3f ms" % (
                t(lambda: (ref_gate(x, o, s_g), ref_norm_mod(x, w, 1e-6, s_nm))),
                t(lambda: fa.gate_norm_mod(x, o, w, 1e-6, s_gnm))))
            x.copy_(torch.randn(S, N, device=dev).to(BF))           # gate 讓 x 一直變大：重設
    print("TOTAL: %d checks, %d fail" % (checks, fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
