# test_linear.py - frankenstein_core.linear（量化 Linear）的逐位元檢查
# 本檔由 Claude（AI）撰寫，2026-12-02。用法（ComfyUI 的 python）：python tests\test_linear.py [--quick]
# 1. lq_row_scale、lq_{fp8,i8}_frag 和 torch 參考實作（linear.ref_*）逐位元相同（bf16／f16；全 0 的列、離群值、很小的值）。
# 1b.（12-03）合成的 lq_fused_*（x 只讀一次）和參考實作逐位元相同：NC＝4／8／16 的邊界、列數不是 4／64 的倍數、
#     K > 16384 退回分開的兩個 kernel；fused 開關切換前後結果相同。
# 2. fp8：frank_fp8_gemm_T 和「frank_v2（scale_b＝1）的 f32 輸出 → 參考 epilogue」逐位元相同。
# 3. int8：frank_i8_gemm_T 和「精確整數累加（f64）→ alpha· → 參考 epilogue」逐位元相同。
# 4. 對 f32 參考的相對誤差（只報告）。
# 1c／3b.（12-06）int8 加區塊 Hadamard（lq_fused_i8r*、linear(rot=…)）和「ref_fwht → 參考的量化／整數乘積／epilogue」逐位元相同；
#     K 不支援時交回；有離群通道時誤差比 int8 小得多。
import argparse
import ctypes
import math
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from frankenstein_core import hip  # noqa: E402
from frankenstein_core import linear as ql  # noqa: E402

fails = 0
INT = {torch.float16: torch.int16, torch.bfloat16: torch.int16, torch.float32: torch.int32}


class _V2Args(ctypes.Structure):         # 舊的 frank_v2（f32 輸出）參數，參考用
    _fields_ = [("d", ctypes.c_void_p), ("c", ctypes.c_void_p), ("a", ctypes.c_void_p), ("b", ctypes.c_void_p),
                ("alpha_vec", ctypes.c_void_p), ("scale_b", ctypes.c_void_p),
                ("m", ctypes.c_uint32), ("n", ctypes.c_uint32), ("k", ctypes.c_uint32), ("beta", ctypes.c_float)]


def check(tag, ok, extra=""):
    global fails
    if not ok:
        fails += 1
    print("  %s %-60s %s" % ("ok  " if ok else "FAIL", tag, extra), flush=True)


def same_bits(a, b):
    a = a.reshape(-1)
    b = b.reshape(-1).to(a.dtype)
    if a.dtype in INT:
        a, b = a.view(INT[a.dtype]), b.view(INT[a.dtype])
    eq = torch.equal(a, b)
    return eq, (0 if eq else (a != b).sum().item())


def make(r, k, dt, kind, g):
    x = torch.randn(r, k, generator=g)
    if kind == "outliers":
        x[:, ::97] *= 50
        x[::13] *= 1e-3
    elif kind == "zero-row":
        x[min(5, r - 1)] = 0
    elif kind == "tiny":
        x *= 1e-6
    return x.to(dt).cuda()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="跳過全尺寸的形狀")
    a = ap.parse_args()
    L = ql.QuantLinear()
    v2 = hip.Module("frank_v2.co").fn("frank_fp8_gemm")
    g = torch.Generator().manual_seed(0)
    one = torch.ones(1, device="cuda")

    print("1. row scale / quantize / fragment layout")
    for dt in (torch.bfloat16, torch.float16):
        for (r, k, kind) in ((64, 64, "normal"), (1, 128, "normal"), (777, 1024, "outliers"), (3000, 5376, "zero-row"),
                             (200, 640, "tiny")):
            x = make(r, k, dt, kind, g)
            for fmt in ("fp8", "int8"):
                inv, s = L.row_scale(x, ql.QMAX[fmt])
                rinv, rs = ql.ref_scales(x, ql.QMAX[fmt])
                ok1 = torch.equal(inv, rinv) and torch.equal(s, rs)
                fr = L.quant_frag(x, inv, fmt)
                ok2, nd = same_bits(fr, ql.ref_frag(ql.ref_quant(x, rinv, fmt)))
                check("%s %s R=%d K=%d %s" % (fmt, str(dt)[6:], r, k, kind), ok1 and ok2,
                      "" if ok1 and ok2 else "scales %s, frag diff bytes %d" % (ok1, nd))

    print("1b. fused quantize (one read of x)")
    for dt in (torch.bfloat16, torch.float16):
        for (r, k, kind) in ((1, 64, "normal"), (3, 4096, "outliers"), (64, 4160, "zero-row"), (65, 8192, "normal"),
                             (130, 8256, "tiny"), (777, 1024, "outliers"), (3001, 5376, "zero-row"), (257, 16384, "outliers"),
                             (10, 14336, "normal"), (5, 16448, "normal")):
            x = make(r, k, dt, kind, g)
            for fmt in ("fp8", "int8"):
                rinv, rs = ql.ref_scales(x, ql.QMAX[fmt])
                rf = ql.ref_frag(ql.ref_quant(x, rinv, fmt))
                got = L.quantize_fused(x, fmt)
                if k > 16384:
                    check("%s %s R=%d K=%d: fused declines (K > 16384)" % (fmt, str(dt)[6:], r, k), got is None)
                    L.fused = True
                    fr, inv, s = L.quantize(x, fmt)
                    ok, nd = same_bits(fr, rf)
                    check("%s %s R=%d K=%d: quantize falls back" % (fmt, str(dt)[6:], r, k),
                          ok and torch.equal(inv, rinv) and torch.equal(s, rs))
                    continue
                fr, inv, s = got
                ok1 = torch.equal(inv, rinv) and torch.equal(s, rs)
                ok2, nd = same_bits(fr, rf)
                L.fused = False
                fr0, inv0, s0 = L.quantize(x, fmt)
                L.fused = True
                ok3 = torch.equal(fr0, fr) and torch.equal(inv0, inv) and torch.equal(s0, s)
                check("%s %s R=%d K=%d %s" % (fmt, str(dt)[6:], r, k, kind), ok1 and ok2 and ok3,
                      "" if ok1 and ok2 and ok3 else "scales %s, frag diff bytes %d, same as unfused %s" % (ok1, nd, ok3))
            del x
    nan = make(70, 1024, torch.bfloat16, "normal", g)
    nan[3, 5] = float("nan")
    nan[9, 7] = float("inf")
    for fmt in ("fp8", "int8"):
        L.fused = False
        a0 = L.quantize(nan, fmt)
        L.fused = True
        a1 = L.quantize(nan, fmt)
        check("%s NaN / inf rows: fused same bits as unfused" % fmt,
              all(same_bits(u, v)[0] for u, v in zip(a0, a1)))

    print("1c. int8 + block Hadamard: fused quantize (12-06)")
    for dt in (torch.bfloat16, torch.float16):
        for (r, k, kind) in ((1, 128, "normal"), (3, 4096, "outliers"), (64, 4352, "zero-row"), (65, 8192, "normal"),
                             (130, 8448, "tiny"), (777, 1024, "outliers"), (3001, 5376, "zero-row"), (257, 16384, "outliers"),
                             (10, 14336, "normal"), (33, 13824, "outliers")):
            x = make(r, k, dt, kind, g)
            for rot in ql.ROT_BLOCKS:
                if k % rot:
                    check("rot %d %s K=%d: declined (K not a multiple)" % (rot, str(dt)[6:], k), L.quantize_rot(x, rot) is None)
                    continue
                y = ql.ref_fwht(x, rot)
                rinv, rs = ql.ref_scales(y, ql.QMAX["int8"])
                rf = ql.ref_frag(ql.ref_quant(y, rinv, "int8"))
                for sfac in (1.0, 1.0 / rot):
                    fr, inv, s = L.quantize_rot(x, rot, sfac)
                    ok1 = torch.equal(inv, rinv) and torch.equal(s, rs * sfac)
                    ok2, nd = same_bits(fr, rf)
                    check("rot %d %s R=%d K=%d %s sfac=%g" % (rot, str(dt)[6:], r, k, kind, sfac), ok1 and ok2,
                          "" if ok1 and ok2 else "scales %s, frag diff bytes %d" % (ok1, nd))
            del x
    x = make(4, 16640, torch.bfloat16, "normal", g)
    check("rot: K > 16384 declined", L.quantize_rot(x, 128) is None and not ql.rot_supported(16640, 128))
    check("rot: only 128 / 256", not ql.rot_supported(1024, 64) and not ql.rot_supported(1024, 512))

    print("2./3. linear vs reference")
    shapes = [((2, 777), 1024, 1304, True), ((5,), 64, 64, True), ((1,), 128, 4, False), ((33,), 5376, 100, True),
              ((1000,), 640, 1000, False)]
    if not a.quick:
        shapes += [((1, 3000), 5376, 28672, True), ((10792,), 14336, 5376, False), ((12000,), 5120, 13824, True)]
    for dt in (torch.bfloat16, torch.float16):
        for (shape, k, m, with_bias) in shapes:
            x = (torch.randn(*shape, k, generator=g)).to(dt).cuda()
            w = (torch.randn(m, k, generator=g) * 0.02).to(dt).cuda()
            b = (torch.randn(m, generator=g) * 0.1).to(dt).cuda() if with_bias else None
            x2 = x.reshape(-1, k)
            n = x2.shape[0]
            full = torch.nn.functional.linear(x.float(), w.float(), b.float() if b is not None else None)
            for fmt in ("fp8", "int8"):
                y = L.linear(x, w, b, fmt=fmt)
                wi, ws = ql.ref_scales(w, ql.QMAX[fmt])
                xi, xs = ql.ref_scales(x2, ql.QMAX[fmt])
                wq, xq = ql.ref_quant(w, wi, fmt), ql.ref_quant(x2, xi, fmt)
                if fmt == "fp8":
                    d = torch.empty((n, m), dtype=torch.float32, device="cuda")
                    af, bf = ql.ref_frag(wq), ql.ref_frag(xq)          # 保持存活到 kernel 跑完
                    args = _V2Args(d.data_ptr(), d.data_ptr(), af.data_ptr(), bf.data_ptr(), ws.data_ptr(), one.data_ptr(),
                                   m, n, k, 0.0)
                    hip.launch_packed(v2, (math.ceil(m / 128) * math.ceil(n / 128), 1, 1), 128, args)
                    torch.cuda.synchronize()
                else:
                    d = ql.ref_i8_d(wq, xq, ws)
                ref = ql.ref_epilogue(d, xs, b, dt).reshape(y.shape)
                ok, nd = same_bits(y, ref)
                rel = ((y.float() - full).norm() / full.norm()).item()
                check("%s %s x%s K=%d M=%d bias=%s" % (fmt, str(dt)[6:], tuple(shape), k, m, with_bias), ok,
                      "rel err %.2e%s" % (rel, "" if ok else ", %d of %d differ" % (nd, y.numel())))
                del d, ref, y
            del x, w, b, full
            torch.cuda.empty_cache()

    print("3b. int8 + block Hadamard: linear vs reference (12-06)")
    shapes = [((2, 777), 1024, 1304, True), ((5,), 256, 64, True), ((1,), 128, 4, False), ((33,), 5376, 100, True),
              ((1000,), 640, 1000, False)]
    if not a.quick:
        shapes += [((1, 3000), 5376, 28672, True), ((10792,), 14336, 5376, False), ((12000,), 5120, 13824, True)]
    for dt in (torch.bfloat16, torch.float16):
        for (shape, k, m, with_bias) in shapes:
            x = (torch.randn(*shape, k, generator=g)).to(dt).cuda()
            w = (torch.randn(m, k, generator=g) * 0.02).to(dt).cuda()
            b = (torch.randn(m, generator=g) * 0.1).to(dt).cuda() if with_bias else None
            x2 = x.reshape(-1, k)
            full = torch.nn.functional.linear(x.float(), w.float(), b.float() if b is not None else None)
            for rot in ql.ROT_BLOCKS:
                if k % rot:
                    continue
                y = L.linear(x, w, b, fmt="int8", rot=rot)
                wy, xy = ql.ref_fwht(w, rot), ql.ref_fwht(x2, rot)
                wi, ws = ql.ref_scales(wy, ql.QMAX["int8"])
                xi, xs = ql.ref_scales(xy, ql.QMAX["int8"])
                d = ql.ref_i8_d(ql.ref_quant(wy, wi, "int8"), ql.ref_quant(xy, xi, "int8"), ws)
                ref = ql.ref_epilogue(d, xs * (1.0 / rot), b, dt).reshape(y.shape)
                ok, nd = same_bits(y, ref)
                rel = ((y.float() - full).norm() / full.norm()).item()
                check("rot %d %s x%s K=%d M=%d bias=%s" % (rot, str(dt)[6:], tuple(shape), k, m, with_bias), ok,
                      "rel err %.2e%s" % (rel, "" if ok else ", %d of %d differ" % (nd, y.numel())))
                del d, ref, y
            del x, w, b, full
            torch.cuda.empty_cache()
    # 離群通道：旋轉後的誤差要比 int8 小得多（只看誤差，不比位元）
    for dt in (torch.bfloat16, torch.float16):
        x = torch.randn(2048, 2048, generator=g)
        x[:, torch.randperm(2048, generator=g)[:8]] *= 50
        x = x.to(dt).cuda()
        w = (torch.randn(512, 2048, generator=g) * 0.05).to(dt).cuda()
        ex = x.double() @ w.double().t()
        err = lambda yy: ((yy.double() - ex).norm() / ex.norm()).item()
        e8 = err(L.linear(x, w, None, fmt="int8"))
        for rot in ql.ROT_BLOCKS:
            er = err(L.linear(x, w, None, fmt="int8", rot=rot))
            check("rot %d %s outlier channels: error well below int8" % (rot, str(dt)[6:]), er < 0.5 * e8,
                  "int8 %.3f%%, rotated %.3f%%" % (100 * e8, 100 * er))
    print("ALL OK" if fails == 0 else "%d FAILED" % fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
