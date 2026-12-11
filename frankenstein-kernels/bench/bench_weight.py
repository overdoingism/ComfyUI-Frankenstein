# bench_weight.py - frankenstein_core.weight 的微基準：合成一趟 vs 分開的步驟（GPU）
# 本檔由 Claude（AI）撰寫，2026-12-03。用法（ComfyUI 的 python）：python bench\bench_weight.py
# 形狀：h3（Q5_1，LoRA rank 128／384）與 wan（Q6_K，沒有 LoRA）的 Linear。資料是隨機區塊（速度和內容無關）。
#   bf16 路徑：反量化 → LoRA（ComfyUI 的三個 elementwise）  vs  dequantize_lora（一個 kernel）
#   fp8 路徑：反量化 →（LoRA）→ prepare_weight（逐列縮放、量化＋排列）  vs  prepare_gguf（一個 kernel）
# LoRA 的 up@down（f32 mm）兩邊都要算，不計入。
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from frankenstein_core import gguf as cg  # noqa: E402
from frankenstein_core import linear as ql  # noqa: E402
from frankenstein_core import weight as wp  # noqa: E402
import test_gguf as tg  # noqa: E402


def timeit(fn, it=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(it):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / it


def main():
    g = torch.Generator().manual_seed(0)
    L = ql.QuantLinear()
    s = 1.0 * 128 / 128
    cases = [("h3 qkv 21504x5376 Q5_1 lora", 7, 21504, 5376, torch.bfloat16, True),
             ("h3 up 28672x5376 Q5_1 lora", 7, 28672, 5376, torch.bfloat16, True),
             ("h3 down 5376x14336 Q5_1 lora", 7, 5376, 14336, torch.bfloat16, True),
             ("wan ffn 13824x5120 Q6_K", 14, 13824, 5120, torch.float16, False),
             ("wan ffn 5120x13824 Q6_K", 14, 5120, 13824, torch.float16, False),
             ("wan attn 5120x5120 Q6_K", 14, 5120, 5120, torch.float16, False)]
    print("%-32s %10s %10s %7s   %10s %10s %7s" % ("", "bf16 old", "fused", "", "fp8 old", "fused", ""))
    for name, qt, m, k, od, lora in cases:
        _, bs, ts, _ = cg.FORMATS[qt]
        raw = tg.random_blocks(qt, m * k // bs, g).cuda()
        diff = (torch.randn(m, k, device="cuda") * 1e-2) if lora else None
        ct = torch.float16

        def old_bf16():
            w = cg.dequantize(raw, qt, m * k, ct, od)
            if lora:
                w += (s * diff.view(-1)).type(od)
            return w

        def new_bf16():
            if lora:
                return wp.dequantize_lora(raw, qt, m * k, ct, od, diff.view(-1), s)
            return cg.dequantize(raw, qt, m * k, ct, od)

        def old_fp8():
            return L.prepare_weight(old_bf16().view(m, k), "fp8")

        def new_fp8():
            return wp.prepare_gguf(raw, qt, m, k, ct, od, "fp8", diff.view(-1) if lora else None, s)

        t = [timeit(f) for f in (old_bf16, new_bf16, old_fp8, new_fp8)]
        print("%-32s %8.3f ms %8.3f ms %6.2fx   %8.3f ms %8.3f ms %6.2fx" % (name, t[0], t[1], t[0] / t[1], t[2], t[3], t[2] / t[3]))
        del raw, diff
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
