# bench_attention.py - 注意力前向：torch 的 scaled_dot_product_attention（ROCm 上是 AOTriton）對 frankenstein_core.attention
# 本檔由 Claude（AI）撰寫，2026-12-03。用法（ComfyUI 的 python）：
#   python bench\bench_attention.py [--only 名稱,名稱] [--pair A,B]
#   --pair（2026-12-08）：比較的兩種做法，預設 sdpa,round。sdpa＝torch 的 SDPA；round／offset／trunc＝kernel 的 P 模式
#   （bf16 的 round、offset 用 p_f16；trunc 只有 bf16、head dim 128，其他形狀跳過）。
# 形狀（ComfyUI 傳進來的排列：(B,S,H,D) 記憶體的 (B,H,S,D) view）：
#   wan 的自注意力（對照，D 128）與交叉注意力（kv 512）；sdxl 1024² 的自注意力（D 64，4096 與 1024 個 token，
#   CFG 的 cond／uncond 一起算，B＝2）與交叉注意力（kv 77）。
# 計時：先暖機 5 秒；兩種做法 A B B A 交錯兩輪；每次量一段約 200 ms 的連續呼叫（最後同步一次）的 wall clock，取中位數。
#   不用 HIP event：Windows（PAL）上連續送幾百個小 kernel 時，event 量到的時間比 wall clock 短很多（12-03 實測：
#   sdxl 的 1024 個 token，wall 每次 0.150 ms、event 0.066 ms；kv 77 甚至量到超過峰值的 400 TFLOPS），不可信。
#   wall clock 是「CPU 送出」與「GPU 執行」較慢的那個；另外列出 CPU 送出的時間（launch），兩者接近時是送出的上限。
# TFLOPS＝4·B·H·Sq·Skv·D／時間（兩次矩陣乘）。
import argparse
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from frankenstein_core import attention as fa  # noqa: E402

SHAPES = [  # (名稱, dtype, B, H, Sq, Skv, D)
    ("wan_self", torch.float16, 1, 40, 12000, 12000, 128),
    ("wan_cross", torch.float16, 1, 40, 12000, 512, 128),
    ("sdxl_self_4096", torch.float16, 2, 10, 4096, 4096, 64),
    ("sdxl_self_1024", torch.float16, 2, 20, 1024, 1024, 64),
    ("sdxl_cross_4096", torch.float16, 2, 10, 4096, 77, 64),
    ("sdxl_cross_1024", torch.float16, 2, 20, 1024, 77, 64),
    ("sdxl_self_4096_bf16", torch.bfloat16, 2, 10, 4096, 4096, 64),
    ("h3_self", torch.bfloat16, 1, 56, 10807, 10807, 128),
]
KERNEL_MODES = ("round", "offset", "trunc")


def method(m, q, k, v):
    if m == "sdpa":
        return lambda: F.scaled_dot_product_attention(q, k, v)
    if m not in KERNEL_MODES:
        raise SystemExit("--pair：不認得 %r" % m)
    return lambda: fa.forward(q, k, v, None, p_f16=m != "trunc", p_mode=m)


def applicable(m, dt, d):
    return m != "trunc" or (dt == torch.bfloat16 and d == 128)


def timed(fn, target_ms=200.0):
    """回傳 (wall ms／次, 送出 ms／次)。"""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    reps = max(10, int(target_ms / max((time.perf_counter() - t0) * 1e3 / 10, 1e-3)))
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    return (t2 - t0) * 1e3 / reps, (t1 - t0) * 1e3 / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--pair", default="sdpa,round")
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else None
    ma, mb = a.pair.split(",")
    torch.manual_seed(0)
    w = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    t0 = time.time()
    while time.time() - t0 < 5:
        for _ in range(10):
            w @ w
        torch.cuda.synchronize()
    del w
    print("%-20s %9s %9s %7s %8s %8s %11s %9s" % ("shape", ma + " ms", mb + " ms", "B/A", ma + " TF", mb + " TF",
                                                 ma + " launch", mb + " launch"), flush=True)
    for name, dt, b, h, sq, skv, d in SHAPES:
        if only and name not in only:
            continue
        if not (applicable(ma, dt, d) and applicable(mb, dt, d)):
            continue
        q = torch.randn(b, sq, h, d, device="cuda", dtype=dt).permute(0, 2, 1, 3)
        k = torch.randn(b, skv, h, d, device="cuda", dtype=dt).permute(0, 2, 1, 3)
        v = torch.randn(b, skv, h, d, device="cuda", dtype=dt).permute(0, 2, 1, 3)
        assert fa.supported(q, k, v, min_seq=1, min_kv=1)
        meth = {"A": method(ma, q, k, v), "B": method(mb, q, k, v)}
        for f in meth.values():
            f()
        res = {m: [] for m in meth}
        for order in (("A", "B", "B", "A"), ("B", "A", "A", "B")):
            for m in order:
                res[m].append(timed(meth[m]))
        ts, tf = (statistics.median(r[0] for r in res[m]) for m in ("A", "B"))
        ls, lf = (statistics.median(r[1] for r in res[m]) for m in ("A", "B"))
        fl = 4.0 * b * h * sq * skv * d
        print("%-20s %9.3f %9.3f %7.3f %8.1f %8.1f %11.3f %9.3f" % (name, ts, tf, tf / ts, fl / ts / 1e9, fl / tf / 1e9,
                                                                 ls, lf), flush=True)
        del q, k, v
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
