# test_weight.py - frankenstein_core.weight（weight_prep.hip）和「分開的步驟」逐位元比對
# 本檔由 Claude（AI）撰寫，2026-12-03。
# 用法（ComfyUI 的 python）：python tests\test_weight.py [--comfyui-gguf <ComfyUI-GGUF 目錄>] [--only Q5_1,...]
# 參考（都是已驗證過的路徑）：
#   反量化＝ComfyUI-GGUF 的 dequant.py（torch 版）→ .to(輸出型別)；
#   LoRA＝w += (s·diff).type(w.dtype)（ComfyUI weight_adapter\lora.py 的運算順序，weight.ref_lora）；
#   fp8／int8 片段＝linear.QuantLinear.prepare_weight（test_linear.py 驗證過）。
# 1. lora_apply：bf16／f16，含很大的值（溢位成 inf）、0、負 0；長度不是 8 的倍數（尾端）。
# 2. dequantize_lora：每種格式 ×（計算型別, 輸出型別）∈ {(f16,f16), (f16,bf16), (bf16,bf16)}；BF16 格式輸出 f16／bf16。
# 3. prepare_gguf：每種格式 × fp8／int8 × 有／無 LoRA × 輸出型別 f16／bf16；列數不是 64 的倍數（補的列）、
#    每列的位元組數不是 4 的倍數（列的起點沒對齊）、全 0 的列、k＝16384（上限）。
# 4.（12-06）prepare_gguf 的 int8 加區塊 Hadamard（寬 128／256）和「反量化（＋LoRA）→ linear.ref_fwht → 參考的量化」逐位元相同，
#    也和 bf16／f16 權重的路徑（QuantLinear.prepare_weight(w, "int8", rot)）相同；fp8、K 不是寬度的倍數、寬 512 交回。
# 比對用位元（view 成整數後 torch.equal）。
import argparse
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from frankenstein_core import gguf as cg  # noqa: E402
from frankenstein_core import linear as ql  # noqa: E402
from frankenstein_core import weight as wp  # noqa: E402
import test_gguf as tg  # noqa: E402

INT = {torch.float16: torch.int16, torch.bfloat16: torch.int16, torch.float32: torch.int32, torch.uint8: torch.uint8}
fails = 0
count = 0


def same(tag, a, b):
    global fails, count
    count += 1
    if a is None or b is None:
        fails += 1
        print("  FAIL %-70s %s" % (tag, "ours refused" if a is None else "reference missing"))
        return
    x, y = a.reshape(-1).view(INT[a.dtype]), b.reshape(-1).view(INT[b.dtype])
    if x.shape != y.shape or not torch.equal(x, y):
        fails += 1
        nd = (x != y).sum().item() if x.shape == y.shape else -1
        i = (x != y).nonzero()[0].item() if nd > 0 else -1
        print("  FAIL %-70s %d of %d differ (first at %d)" % (tag, nd, x.numel(), i))
    else:
        print("  ok   %-70s %d values" % (tag, x.numel()))


def rand_diff(n, g, dev):
    """LoRA 的 up@down（f32）：大多是小值，夾雜很大（乘上強度後轉型會溢位）、0、負 0。"""
    d = torch.randn(n, generator=g) * 1e-2
    kind = torch.randint(0, 50, (n,), generator=g)
    d = torch.where(kind == 0, torch.randn(n, generator=g) * 1e5, d)
    d = torch.where(kind == 1, torch.zeros(n), d)
    d = torch.where(kind == 2, -torch.zeros(n), d)
    return d.to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfyui-gguf", default=os.environ.get("FRANKEN_COMFYUI_GGUF", tg.DEFAULT_GGUF))
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    only = {s.strip().upper() for s in a.only.split(",") if s.strip()}
    ref = tg.load_reference(a.comfyui_gguf)
    dev = "cuda"
    g = torch.Generator().manual_seed(1)
    L = ql.QuantLinear()
    S = (1.0, 0.7, 4.0 / 384)                              # 強度×alpha（f32 純量）

    print("1. lora_apply")
    for od in (torch.float16, torch.bfloat16):
        for n in (1 << 20, 2048 * 7 + 5):
            w = (torch.randn(n, generator=g) * torch.exp2(torch.randint(-20, 14, (n,), generator=g).float())).to(od)
            w[:7] = torch.tensor([0.0, -0.0, 65504.0, -65504.0, 1e-7, 3.0, -2.5]).to(od)
            w = w.to(dev)
            diff = rand_diff(n, g, dev)
            for s in S:
                r = wp.ref_lora(w, diff, s)
                ours = w.clone()
                ok = wp.lora_apply(ours, diff, s)
                same("lora_apply %s n=%d s=%g" % (str(od)[6:], n, s), ours if ok else None, r)

    print("2. dequantize_lora")
    pairs = ((None, torch.float16), (None, torch.bfloat16), (torch.bfloat16, torch.bfloat16))
    for qtype, (_, bs, ts, nm) in cg.FORMATS.items():
        if only and nm.upper() not in only:
            continue
        nblk = {1: 2048 * 20 + 13, 32: 64 * 40 + 37, 256: 8 * 300 + 5}[bs]
        raw = tg.random_blocks(qtype, nblk, g).to(dev)
        n = nblk * bs
        diff = rand_diff(n, g, dev)
        for ct_arg, od in pairs:
            if qtype == cg.BF16 and ct_arg is not None:
                continue
            base = ref.dequantize(raw, qtype, (n,), dtype=ct_arg).to(od)
            for s in S[:2]:
                r = wp.ref_lora(base, diff, s)
                ours = wp.dequantize_lora(raw, qtype, n, ct_arg or torch.float16, od, diff, s)
                same("%s compute=%s out=%s s=%g" % (nm, str(ct_arg)[6:] if ct_arg else "None", str(od)[6:], s), ours, r)
        del raw, diff

    print("3. prepare_gguf")
    for qtype, (_, bs, ts, nm) in cg.FORMATS.items():
        if qtype == cg.BF16 or (only and nm.upper() not in only):
            continue
        k0 = 256 * 5 if bs == 256 else 64 * 5 * 3          # 每列的位元組數不是 4 的倍數（Q6_K：5×210）
        for rows, k in ((68, k0), (8, wp.WQ_MAXK)):
            nblk = rows * k // bs
            raw = tg.random_blocks(qtype, nblk, g)
            raw.view(rows, -1)[3].zero_()                     # 全 0 的列
            raw = raw.to(dev)
            diff = rand_diff(rows * k, g, dev)
            for ct_arg, od in pairs:
                base = ref.dequantize(raw, qtype, (rows * k,), dtype=ct_arg).to(od).reshape(rows, k)
                for use_lora in (False, True):
                    w = wp.ref_lora(base.reshape(-1), diff, S[1]).reshape(rows, k) if use_lora else base
                    for fmt in ("fp8", "int8"):
                        rf, ra = L.prepare_weight(w, fmt)
                        o = wp.prepare_gguf(raw, qtype, rows, k, ct_arg or torch.float16, od, fmt,
                                            diff if use_lora else None, S[1])
                        tag = "%s %dx%d compute=%s out=%s %s%s" % (nm, rows, k, str(ct_arg)[6:] if ct_arg else "None",
                                                                 str(od)[6:], fmt, " lora" if use_lora else "")
                        same(tag + " frag", o[0] if o else None, rf)
                        same(tag + " alpha", o[1] if o else None, ra)
            del raw, diff
            torch.cuda.empty_cache()
    print("4. prepare_gguf with block Hadamard (int8, 12-06)")
    for qtype, (_, bs, ts, nm) in cg.FORMATS.items():
        if qtype == cg.BF16 or (only and nm.upper() not in only):
            continue
        for rows, k in ((68, 1280), (8, wp.WQ_MAXK)):            # 1280＝5×256（Q6_K 每列 1050 bytes，起點沒對齊）
            nblk = rows * k // bs
            raw = tg.random_blocks(qtype, nblk, g)
            # 縮放（f16 欄位）設成適中的值：隨機的縮放在 f16 計算下會溢位成 inf，旋轉後 inf−inf＝NaN，
            # kernel（fmaxf 略過 NaN）和 torch（amax 傳遞 NaN）的處理不同；實際的權重沒有 inf，這裡只比有限的值。
            blk = raw.view(nblk, ts)
            for pos in tg.F16_FIELDS[int(qtype)]:
                d = (torch.rand(nblk, generator=g) * 0.05 + 1e-3).half()
                blk[:, pos:pos + 2] = d.view(torch.uint8).view(nblk, 2)
            raw.view(rows, -1)[3].zero_()                     # 全 0 的列
            raw = raw.to(dev)
            diff = rand_diff(rows * k, g, dev).clamp(-1e3, 1e3)
            for ct_arg, od in pairs:
                base = ref.dequantize(raw, qtype, (rows * k,), dtype=ct_arg).to(od).reshape(rows, k)
                for use_lora in (False, True):
                    w = wp.ref_lora(base.reshape(-1), diff, S[1]).reshape(rows, k) if use_lora else base
                    for rot in ql.ROT_BLOCKS:
                        wy = ql.ref_fwht(w, rot)
                        wi, ws = ql.ref_scales(wy, ql.QMAX["int8"])
                        rf = ql.ref_frag(ql.ref_quant(wy, wi, "int8"))
                        o = wp.prepare_gguf(raw, qtype, rows, k, ct_arg or torch.float16, od, "int8",
                                            diff if use_lora else None, S[1], rot=rot)
                        tag = "%s %dx%d compute=%s out=%s rot %d%s" % (nm, rows, k, str(ct_arg)[6:] if ct_arg else "None",
                                                                      str(od)[6:], rot, " lora" if use_lora else "")
                        same(tag + " frag", o[0] if o else None, rf)
                        same(tag + " alpha", o[1] if o else None, ws)
                        pf, pa = L.prepare_weight(w, "int8", rot)     # bf16／f16 權重的路徑（linear_quant 的 kernel）
                        same(tag + " via prepare_weight", torch.cat([pf, pa.view(torch.uint8)]),
                             torch.cat([rf, ws.view(torch.uint8)]))
            del raw, diff
            torch.cuda.empty_cache()
    # 不支援的情況要交回
    refused = wp.prepare_gguf(torch.zeros(10, dtype=torch.uint8, device=dev), 14, 4, 100, torch.float16, torch.bfloat16, "fp8") is None
    print("  %s k not a multiple of 64 is refused" % ("ok  " if refused else "FAIL"))
    global fails
    fails += 0 if refused else 1
    q8 = next(q for q, f in cg.FORMATS.items() if f[3].upper() == "Q8_0")
    refused_rot = (not wp.prepare_supported(q8, 64, 1280, torch.float16, torch.bfloat16, "fp8", rot=128)
                   and not wp.prepare_supported(q8, 64, 1216, torch.float16, torch.bfloat16, "int8", rot=128)
                   and not wp.prepare_supported(q8, 64, 1280, torch.float16, torch.bfloat16, "int8", rot=512)
                   and wp.prepare_supported(q8, 64, 1280, torch.float16, torch.bfloat16, "int8", rot=256))
    print("  %s rotation: fp8 / K not a multiple / width 512 refused" % ("ok  " if refused_rot else "FAIL"))
    fails += 0 if refused_rot else 1
    print("ALL OK (%d checks)" % count if fails == 0 else "%d FAILED of %d" % (fails, count))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print("%.1f s" % (time.time() - t0))
