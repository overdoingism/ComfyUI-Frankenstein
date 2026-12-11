# bench_quant.py - activation 量化（每列縮放＋量化＋片段排列）：分開的兩個 kernel 對合成的一個 kernel（x 只讀一次）
# 本檔由 Claude（AI）撰寫，2026-12-03。用法（ComfyUI 的 python）：
#   python bench\bench_quant.py
# 形狀：Linear 的輸入 x（N×K），h3（N＝10792，bf16）、wan（N＝12000，f16）。
# 計時：先暖機 5 秒；兩種做法 A B B A 交錯兩輪；每次以 HIP event 量一段約 150 ms 的連續呼叫，取中位數。
# 同時算有效頻寬：分開＝讀 x 兩次＋寫片段；合成＝讀 x 一次＋寫片段。
import os
import statistics
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from frankenstein_core import linear as ql  # noqa: E402

SHAPES = [  # (name, N, K, dtype)
    ("h3 x K=5376", 10792, 5376, torch.bfloat16),
    ("h3 x K=7168", 10792, 7168, torch.bfloat16),
    ("h3 x K=14336", 10792, 14336, torch.bfloat16),
    ("wan x K=5120", 12000, 5120, torch.float16),
    ("wan x K=13824", 12000, 13824, torch.float16),
]


def timed(fn, target_ms=150.0):
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record(); fn(); e1.record(); torch.cuda.synchronize()
    reps = max(3, int(target_ms / max(e0.elapsed_time(e1), 0.01)))
    e0.record()
    for _ in range(reps):
        fn()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


def main():
    torch.manual_seed(0)
    L = ql.QuantLinear()
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    t0 = time.time()
    while time.time() - t0 < 5:
        for _ in range(10):
            a @ a
        torch.cuda.synchronize()
    del a

    def unfused(x, fmt):
        inv, s = L.row_scale(x, ql.QMAX[fmt])
        return L.quant_frag(x, inv, fmt)

    def fused(x, fmt):
        return L.quantize_fused(x, fmt)[0]

    print("%-16s %5s %10s %10s %8s %12s %12s" % ("shape", "fmt", "unfused", "fused", "ratio", "GB/s unfused", "GB/s fused"))
    for name, n, k, dt in SHAPES:
        x = torch.randn(n, k, device="cuda", dtype=dt)
        xb = x.numel() * x.element_size()
        fb = ql.pad64(n) * k
        for fmt in ("fp8", "int8"):
            meth = {"unfused": lambda: unfused(x, fmt), "fused": lambda: fused(x, fmt)}
            for f in meth.values():
                f()
            res = {m: [] for m in meth}
            for order in (("unfused", "fused", "fused", "unfused"), ("fused", "unfused", "unfused", "fused")):
                for m in order:
                    res[m].append(timed(meth[m]))
            tu, tf = statistics.median(res["unfused"]), statistics.median(res["fused"])
            print("%-16s %5s %8.3f ms %8.3f ms %8.3f %12.0f %12.0f" % (
                name, fmt, tu, tf, tf / tu, (2 * xb + fb) / tu / 1e6, (xb + fb) / tf / 1e6), flush=True)
        del x
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
