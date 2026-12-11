# test_flush.py - hip.flush() 之後緊接著走 SDMA 的複製，不會跳過前面還沒跑完的 kernel（ROCm/rocm-systems#12571 型的競爭）
# 本檔由 Claude（AI）撰寫，2026-12-04。
# 用法（GPU）：
#   set HIP_VISIBLE_DEVICES=0
#   python tests\test_flush.py [--n 50]
# 做法：先排 10 個 4096² 的 bf16 GEMM 讓 GPU 忙著，再發一個 PyTorch 的 elementwise，然後
#   - 讀回：x.add_(1) → flush → x.cpu()（pageable），要讀到加過的值；
#   - 上傳：z = y * 2 → flush → y.copy_(pageable 的主記憶體)，z 要是覆寫之前的 y 算的。
# 對照組（只列出來、不判定）：什麼都不做、只記錄 torch 的 event（作廢之後沒有接運算 kernel）。
# 判定：hip.flush() 兩種都要 0 次出錯。最後印 flush 每次的 CPU 時間與決定的結果（12-05 起 flush 依後端決定：
# PAL 記錄 event＋空 kernel；ROCr（GPU_ENABLE_PAL=0；程序結束前沒同步會卡死）什麼都不做，也要 0 次出錯）。
import argparse
import os
import statistics
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from frankenstein_core import hip  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=50)
a = ap.parse_args()

dev = torch.device("cuda")
hip.require_gfx1201()
g = torch.Generator().manual_seed(0)
big = torch.randn(4096, 4096, generator=g).to(torch.bfloat16).to(dev)
ev = torch.cuda.Event()


def busy():
    torch.cuda.synchronize()
    for _ in range(10):
        big @ big


def read_race(after, n):
    bad = 0
    for _ in range(n):
        x = torch.zeros(20480, device=dev)
        busy()
        x.add_(1.0)
        after()
        if not bool((x.cpu() == 1).all()):
            bad += 1
    return bad


def upload_race(after, n):
    bad = 0
    host = torch.full((20480,), 5.0)
    for _ in range(n):
        y = torch.ones(20480, device=dev)
        busy()
        z = y * 2.0
        after()
        y.copy_(host)
        if not bool((z == 2.0).all()):
            bad += 1
    return bad


CASES = [("nothing", lambda: None, False), ("torch event only", ev.record, False), ("hip.flush()", hip.flush, True)]
fails = 0
for name, fn, check in CASES:
    r, u = read_race(fn, a.n), upload_race(fn, a.n)
    verdict = ("OK" if r == 0 and u == 0 else "FAIL") if check else "(reference)"
    print("%-18s read %d/%d, upload %d/%d  %s" % (name, r, a.n, u, a.n, verdict), flush=True)
    if check and (r or u):
        fails += 1

ts = []
for _ in range(5):
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(2000):
        hip.flush()
    ts.append((time.perf_counter() - t) / 2000 * 1e6)
torch.cuda.synchronize()
print("hip.flush(): %.1f us/call on the CPU (median of 5 x 2000)" % statistics.median(ts))
print("flush mode:", hip.flush_mode_text())
print("FAILS:", fails)
sys.exit(1 if fails else 0)
