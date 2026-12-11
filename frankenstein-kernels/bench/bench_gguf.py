# bench_gguf.py - 反量化的速度：frankenstein_core.gguf 對 ComfyUI-GGUF 的 torch 版本（dequant.py），實際模型的權重形狀
# 本檔由 Claude（AI）撰寫，2026-12-02。
# 用法（ComfyUI 的 python）：python bench\bench_gguf.py [--comfyui-gguf <dir>]
# 量兩種時間：
#   gpu：連續呼叫，前後 HIP event（Windows 會批次送出，所以是純 GPU 時間；torch 版本內的同步點會讓它偏高）
#   wall：每次呼叫後同步，牆鐘時間（含 CPU 發出與同步的成本，接近 ComfyUI 裡每層的實際花費）
# 先暖機 5 秒；每種形狀 A B B A。輸入是隨機區塊（速度和內容無關）。
import argparse
import os
import statistics
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from frankenstein_core import gguf as cg  # noqa: E402
from test_gguf import DEFAULT_GGUF, load_reference, random_blocks  # noqa: E402

SHAPES = [  # (name, qtype, rows, cols, out dtype)
    ("wan ffn.0 13824x5120", 14, 13824, 5120, torch.float16),
    ("wan attn 5120x5120", 14, 5120, 5120, torch.float16),
    ("h3 fc1 28672x5376", 7, 28672, 5376, torch.bfloat16),
    ("h3 qkv 21504x5376", 7, 21504, 5376, torch.bfloat16),
    ("h3 fc2 5376x14336", 7, 5376, 14336, torch.bfloat16),
]


def gpu_ms(fn, reps):
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


def wall_ms(fn, reps):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfyui-gguf", default=os.environ.get("FRANKEN_COMFYUI_GGUF", DEFAULT_GGUF))
    a = ap.parse_args()
    ref = load_reference(a.comfyui_gguf)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    t0 = time.time()
    while time.time() - t0 < 5:
        for _ in range(10):
            x @ x
        torch.cuda.synchronize()
    del x
    print("%-22s %10s %10s %10s %10s %8s %8s %9s" % ("shape", "torch gpu", "native gpu", "torch wall", "native wall", "x gpu", "x wall", "native GB/s"))
    for name, qtype, rows, cols, od in SHAPES:
        _, bs, ts, _ = cg.FORMATS[qtype]
        n = rows * cols
        raw = random_blocks(qtype, n // bs, g).to("cuda")
        f = {"torch": lambda: ref.dequantize(raw, qtype, (rows, cols), dtype=None).to(od),
             "native": lambda: cg.dequantize(raw, qtype, n, torch.float16, od)}
        for fn in f.values():
            fn()
        res = {k: {"gpu": [], "wall": []} for k in f}
        for k in ["torch", "native", "native", "torch"]:
            res[k]["gpu"].append(gpu_ms(f[k], 10))
            res[k]["wall"].append(wall_ms(f[k], 10))
        m = {k: {t: statistics.median(v) for t, v in d.items()} for k, d in res.items()}
        gbs = (raw.numel() + n * 2) / (m["native"]["gpu"] / 1e3) / 1e9
        print("%-22s %8.2f ms %8.3f ms %8.2f ms %8.3f ms %7.1fx %7.1fx %9.0f" % (
            name, m["torch"]["gpu"], m["native"]["gpu"], m["torch"]["wall"], m["native"]["wall"],
            m["torch"]["gpu"] / m["native"]["gpu"], m["torch"]["wall"] / m["native"]["wall"], gbs), flush=True)
        del raw
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
