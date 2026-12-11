# test_gguf.py - frankenstein_core.gguf 的反量化和 ComfyUI-GGUF 的 dequant.py（torch 版）逐位元比對
# 本檔由 Claude（AI）撰寫，2026-12-02。
# 用法（ComfyUI 的 python，需要 gguf 套件）：
#   python tests\test_gguf.py [--comfyui-gguf <ComfyUI-GGUF 目錄>] [--model <.gguf> ...] [--per-file N] [--only Q4_K,...]
# 1. 隨機區塊：每種格式、每種計算型別（None／f16／bf16／f32）× 輸出型別（f16／bf16／f32）；f16 欄位（d、dmin、m）填一般、
#    很大、次正規、0、負數；區塊數不是整組的倍數（尾端）；起點沒對齊的輸入要交回原本的路徑。
# 2. 模型檔裡的實際權重（--model）：每個檔案挑 N 個支援格式的 tensor（含最大的），預設計算型別，輸出 f16 與 bf16。
# 比對用位元（view 成整數後 torch.equal），NaN 也算。
import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from frankenstein_core import gguf as cg  # noqa: E402

# ComfyUI-Portable：環境變數 FRANKEN_PORTABLE，沒設就用 ../../../ComfyUI-Portable（本 repo 放在工作區的 libs\ 底下、工作區和 ComfyUI-Portable 並排時）
PORTABLE = os.environ.get("FRANKEN_PORTABLE") or os.path.normpath(os.path.join(ROOT, "..", "..", "..", "ComfyUI-Portable"))
DEFAULT_GGUF = os.path.join(PORTABLE, "app", "ComfyUI", "custom_nodes", "ComfyUI-GGUF")
if not os.path.isdir(DEFAULT_GGUF):          # 12-06 起原版移到 custom_nodes\.disabled\（Portable 改裝 fork 的 CG）
    DEFAULT_GGUF = os.path.join(PORTABLE, "app", "ComfyUI", "custom_nodes", ".disabled", "ComfyUI-GGUF")
INT = {torch.float16: torch.int16, torch.bfloat16: torch.int16, torch.float32: torch.int32}
# 每種格式區塊裡 f16 欄位（d、dmin、m）的位元組位置
F16_FIELDS = {2: [0], 3: [0, 2], 6: [0], 7: [0, 2], 8: [0], 10: [80, 82], 11: [108], 12: [0, 2], 13: [0, 2],
              14: [208], 20: [0], 23: [0]}
fails = 0


def load_reference(path):
    spec = importlib.util.spec_from_file_location("cg_ref_dequant", os.path.join(path, "dequant.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def check(tag, ours, ref, od):
    global fails
    if ours is None:
        fails += 1
        print("  FAIL %-62s native path refused" % tag)
        return
    a = ours.reshape(-1).view(INT[od])
    b = ref.reshape(-1).to(od).view(INT[od])
    if not torch.equal(a, b):
        fails += 1
        nd = (a != b).sum().item()
        i = (a != b).nonzero()[0].item()
        print("  FAIL %-62s %d of %d differ (first at %d: %r vs %r)" % (tag, nd, a.numel(), i,
                                                                        ours.reshape(-1)[i].item(), ref.reshape(-1)[i].item()))
    else:
        print("  ok   %-62s %d values" % (tag, a.numel()))


def rand_f16(n, g):
    """有代表性的 f16 值：一般大小、很大、次正規、0、負數（都有限）。"""
    kind = torch.randint(0, 10, (n,), generator=g)
    v = torch.randn(n, generator=g) * 1e-3
    v = torch.where(kind == 0, torch.randn(n, generator=g) * 3e4, v)
    v = torch.where(kind == 1, torch.randn(n, generator=g) * 3e-6, v)       # f16 次正規
    v = torch.where(kind == 2, torch.zeros(n), v)
    v = torch.where(kind == 3, torch.randn(n, generator=g) * 60.0, v)
    return v.clamp(-65000, 65000).to(torch.float16).view(torch.uint8).reshape(n, 2)


def random_blocks(qtype, nblk, g):
    _, bs, ts, _ = cg.FORMATS[qtype]
    if qtype == cg.BF16:                                                       # 有限的 bf16 值（含很大、很小）
        v = torch.randn(nblk, generator=g) * torch.exp2(torch.randint(-40, 40, (nblk,), generator=g).float())
        return v.to(torch.bfloat16).view(torch.uint8).reshape(nblk, 2)
    b = torch.randint(0, 256, (nblk, ts), dtype=torch.uint8, generator=g)
    for off in F16_FIELDS[qtype]:
        b[:, off:off + 2] = rand_f16(nblk, g)
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfyui-gguf", default=os.environ.get("FRANKEN_COMFYUI_GGUF", DEFAULT_GGUF))
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--per-file", type=int, default=6)
    ap.add_argument("--only", default="", help="只測這些格式（名稱，逗號分隔）")
    a = ap.parse_args()
    only = {s.strip().upper() for s in a.only.split(",") if s.strip()}
    ref = load_reference(a.comfyui_gguf)
    dev = "cuda"
    g = torch.Generator().manual_seed(0)
    print("1. random blocks")
    for qtype, (_, bs, ts, nm) in cg.FORMATS.items():
        if only and nm.upper() not in only:
            continue
        nblk = {1: 2048 * 50 + 13, 32: 64 * 100 + 37, 256: 8 * 1000 + 5}[bs]
        raw = random_blocks(qtype, nblk, g).to(dev)
        for ct_arg in (None, torch.float16, torch.bfloat16, torch.float32):
            r = ref.dequantize(raw, qtype, (nblk * bs,), dtype=ct_arg)
            for od in (torch.float16, torch.bfloat16, torch.float32):
                ours = cg.dequantize(raw, qtype, nblk * bs, ct_arg or torch.float16, od)
                check("%s nblk=%d compute=%s out=%s" % (nm, nblk, str(ct_arg).replace("torch.", ""),
                                                       str(od).replace("torch.", "")), ours, r, od)
        mis = torch.empty(raw.numel() + 2, dtype=torch.uint8, device=dev)[2:]          # 起點不是 4 的倍數
        mis.copy_(raw.reshape(-1))
        refused = cg.dequantize(mis, qtype, nblk * bs, torch.float16, torch.float16) is None
        if not refused:
            global fails
            fails += 1
        print("  %s %-62s" % ("ok  " if refused else "FAIL", "%s misaligned input falls back" % nm))
        del raw, mis
    if a.model:
        import gguf
        print("2. real weights")
        for path in a.model:
            rd = gguf.GGUFReader(path)
            ts_ = [t for t in rd.tensors if cg.supports(int(t.tensor_type))
                   and (not only or cg.name(int(t.tensor_type)).upper() in only)]
            ts_.sort(key=lambda t: -int(t.n_elements))
            pick = ts_[:2] + ts_[2::max(1, (len(ts_) - 2) // max(1, a.per_file - 2))][: a.per_file - 2]
            print(" %s: %d supported tensors, checking %d" % (os.path.basename(path), len(ts_), len(pick)))
            for t in pick:
                qtype = int(t.tensor_type)
                raw = torch.from_numpy(np.array(t.data)).to(dev)
                n = int(t.n_elements)
                r = ref.dequantize(raw, qtype, (n,), dtype=None)
                for od in (torch.float16, torch.bfloat16):
                    ours = cg.dequantize(raw, qtype, n, torch.float16, od)
                    check("%s %s %s out=%s" % (cg.name(qtype), t.name[:28], [int(x) for x in t.shape],
                                               str(od).replace("torch.", "")), ours, r, od)
                del raw, r
                torch.cuda.empty_cache()
    print("ALL OK" if fails == 0 else "%d FAILED" % fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    t0 = time.time()
    main()
