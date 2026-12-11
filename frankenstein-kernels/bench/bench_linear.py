# bench_linear.py - 量化 Linear（frankenstein_core.linear）在實際形狀上的速度：對 bf16／f16 的 F.linear（hipBLASLt）
# 本檔由 Claude（AI）撰寫，2026-12-02。用法（ComfyUI 的 python）：python bench\bench_linear.py
# 形狀：h3 取樣（N=10792，bf16）、wan（N=12000，f16），都帶 bias。
# 計時：先暖機 5 秒；每種方法先各呼叫一次，再 A B … B A 交錯兩輪；每次以 HIP event 量一段約 150 ms 的連續呼叫，取中位數
# （Windows 的 HIP 會批次送出，所以是純 GPU 時間；權重小於約 64 MB 時連續呼叫會留在 Infinity Cache）。
#   *_full：每次都量化權重（ComfyUI-GGUF 的權重每次都重新反量化，實際就是這種）；*_gemm：權重與 activation 都事先準備好。
import os
import statistics
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from frankenstein_core import linear as ql  # noqa: E402

SHAPES = [  # (name, N, K, M, dtype)
    ("h3 5376->28672", 10792, 5376, 28672, torch.bfloat16),
    ("h3 5376->21504", 10792, 5376, 21504, torch.bfloat16),
    ("h3 14336->5376", 10792, 14336, 5376, torch.bfloat16),
    ("h3 7168->5376", 10792, 7168, 5376, torch.bfloat16),
    ("wan 5120->5120", 12000, 5120, 5120, torch.float16),
    ("wan 5120->13824", 12000, 5120, 13824, torch.float16),
    ("wan 13824->5120", 12000, 13824, 5120, torch.float16),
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
    print("%-16s %9s %18s %18s %10s %10s" % ("shape", "native", "fp8 full (x)", "int8 full (x)", "fp8 gemm", "int8 gemm"))
    for name, n, k, m, dt in SHAPES:
        x = torch.randn(n, k, device="cuda", dtype=dt)
        w = (torch.randn(m, k, device="cuda") * 0.02).to(dt)
        b = (torch.randn(m, device="cuda") * 0.1).to(dt)
        out = torch.empty((n, m), dtype=dt, device="cuda")
        prep = {f: L.prepare_weight(w, f) for f in ("fp8", "int8")}
        xq = {f: L.quantize(x, f) for f in ("fp8", "int8")}
        meth = {
            "native": lambda: torch.nn.functional.linear(x, w, b),
            "fp8_full": lambda: L.linear(x, w, b, fmt="fp8"),
            "int8_full": lambda: L.linear(x, w, b, fmt="int8"),
            "fp8_gemm": lambda: L.gemm_epi(out, prep["fp8"][0], xq["fp8"][0], prep["fp8"][1], xq["fp8"][2], b, m, n, k, "fp8"),
            "int8_gemm": lambda: L.gemm_epi(out, prep["int8"][0], xq["int8"][0], prep["int8"][1], xq["int8"][2], b, m, n, k, "int8"),
        }
        for f in meth.values():
            f()
        t = {kk: [] for kk in meth}
        order = list(meth)
        for _ in range(2):
            for kk in order + order[::-1]:
                t[kk].append(timed(meth[kk]))
        ms = {kk: statistics.median(v) for kk, v in t.items()}
        print("%-16s %7.2f ms %7.2f ms (%.2fx) %7.2f ms (%.2fx) %7.2f ms %7.2f ms" % (
            name, ms["native"], ms["fp8_full"], ms["native"] / ms["fp8_full"], ms["int8_full"], ms["native"] / ms["int8_full"],
            ms["fp8_gemm"], ms["int8_gemm"]), flush=True)
        del x, w, b, out, prep, xq
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
