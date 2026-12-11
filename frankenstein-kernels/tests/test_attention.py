# test_attention.py - frankenstein_core.attention（attn_fwd.hip）的正確性與決定性（GPU）
# 本檔由 Claude（AI）撰寫，2026-12-03。
# 用法（ComfyUI 的 python）：python tests\test_attention.py [--quick]
# 參考值：f64 直接算 softmax(scale·q·kᵀ)·v（一個頭一個頭）。同時算 torch 的 scaled_dot_product_attention
# （ROCm 上是 AOTriton）對同一個參考值的誤差，當作同型別的應有水準。
# 誤差的寫法：rel＝‖o−ref‖／‖ref‖；top＝|ref| 最大的 1% 位置上，
#   |o−ref|／|ref| 的最大值（注意力輸出的最大值保持得好不好）。
# 1. 形狀：Sq、Skv 不是 16／64／128 的倍數、很短（1、5）、B＞1、H＞1。排列：(B,S,H,D) 的 view（ComfyUI）、
#    (B,H,S,D) 連續、q／k／v 是同一個 qkv 張量的切片（序列的 stride＝3·H·D）。
# 2. 數值：常態分布、分數很大（softmax 很集中）、最大值越後面越大（每塊都要重新縮放）、q＝0（均勻注意力）、非預設的 scale。
# 3. 誤差：rel ≤ 1.25 × AOTriton＋1e-4、top ≤ 1.25 × AOTriton＋1e-3（隨機資料；真實資料的驗收在 attn_bench.py）。
# 4. 決定性：同一輸入算兩次逐位元相同；q 只取後面一段（workgroup 的切法錯開）時，對應的輸出逐位元相同。
# 5. 不寫出界：out 給大緩衝裡的 view，其他位置維持原值。
# 6. bf16 的 p_f16（12-03，實驗）：1～5 另外跑一份，誤差還要不大於 bf16 版；V 很大（f16 範圍內）、超過 f16（飽和）、
#    很小（次正規數）。
# 7. supported() 的拒絕條件。
# 8. P 的模式（12-08）：
#    - p_mode="offset"（P 先乘 2^15 再轉 f16）：一般的資料（P 相對每塊的最大值都 ≥ 2^-14）和 "round" 逐位元相同；
#      尾端很小的資料（大部分 key 的權重約是最大的 e^-18，"round" 的 f16 P 會變成 0）尾端的權重和要對；
#    - p_mode="trunc"（只供測試，照 AOTriton 截斷 bf16 的 P）：輸出對參考值的比例和 torch 的 SDPA 相近（約 0.997）；
#    - kernel_name() 拒絕不合的組合。
# 12-03：1～5 對 head dim 128 與 64 各跑一份；另加交叉注意力的形狀
#    （kv 77、98、512：sdxl、h3、wan 的文字）。
import argparse
import math
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from frankenstein_core import attention as fa  # noqa: E402

DIMS = (128, 64)
fails = 0
count = 0


def check(tag, ok, msg):
    global fails, count
    count += 1
    if not ok:
        fails += 1
    print("  %s %-60s %s" % ("ok  " if ok else "FAIL", tag, msg), flush=True)


def make(b, h, sq, skv, layout, data, dtype, g, d=128):
    def rnd(s):
        return torch.randn(b, s, h, d, generator=g, device="cuda", dtype=torch.float32)

    q, k, v = rnd(sq), rnd(skv), rnd(skv)
    if data == "peaky":
        q, k = q * 3, k * 3
    elif data == "late_max":
        k = k * torch.linspace(0.2, 3.0, skv, device="cuda").view(1, skv, 1, 1)
    elif data == "uniform":
        q = torch.zeros_like(q)
    if layout == "bshd":                                   # ComfyUI：(B,S,H,D) 的記憶體，傳 (B,H,S,D) 的 view
        return tuple(t.to(dtype).permute(0, 2, 1, 3) for t in (q, k, v))
    if layout == "bhsd":
        return tuple(t.to(dtype).permute(0, 2, 1, 3).contiguous() for t in (q, k, v))
    assert layout == "qkv" and sq == skv                   # 同一個 (B,S,3,H,D) 張量的切片
    qkv = torch.stack((q, k, v), dim=2).to(dtype)
    return tuple(qkv[:, :, i].permute(0, 2, 1, 3) for i in range(3))


def reference(q, k, v, scale):
    b, h, sq, d = q.shape
    out = torch.empty(b, h, sq, d, device="cuda", dtype=torch.float64)
    for i in range(b):
        for j in range(h):
            s = torch.mm(q[i, j].double(), k[i, j].double().t()) * scale
            out[i, j] = torch.mm(torch.softmax(s, dim=-1), v[i, j].double())
    return out


def errors(o, ref):
    d = (o.double() - ref)
    rel = (d.norm() / ref.norm()).item()
    n = max(1, ref.numel() // 100)
    idx = torch.topk(ref.abs().flatten(), n).indices
    top = (d.flatten()[idx].abs() / ref.flatten()[idx].abs()).max().item()
    return rel, top


def bits(t):
    return t.contiguous().view(torch.int16)


CASES = [  # (b, h, sq, skv, 排列, 資料, scale)
    (1, 2, 1024, 1024, "bshd", "normal", None),
    (2, 3, 1000, 1037, "bshd", "normal", None),
    (1, 2, 17, 5, "bhsd", "normal", None),
    (1, 1, 1, 1, "bhsd", "normal", None),
    (1, 2, 130, 64, "bhsd", "normal", None),
    (1, 2, 1111, 1111, "qkv", "normal", None),
    (1, 4, 2055, 2081, "bshd", "peaky", None),
    (1, 2, 1024, 3000, "bshd", "late_max", None),
    (1, 2, 512, 700, "bshd", "uniform", None),
    (1, 2, 1024, 1500, "bshd", "normal", 0.05),
    (1, 2, 4096, 4096, "qkv", "normal", None),
    (2, 3, 1200, 77, "bshd", "normal", None),            # 交叉注意力：kv 短（文字）
    (1, 2, 1100, 98, "bshd", "late_max", None),
    (1, 3, 2000, 512, "bshd", "peaky", None),
]


VARIANTS = [(torch.float16, False), (torch.bfloat16, False), (torch.bfloat16, True)]


def vname(dtype, pf):
    return str(dtype)[6:] + ("+pf16" if pf else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="只跑前 6 個形狀")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    g = torch.Generator(device="cuda")
    cases = CASES[:6] if a.quick else CASES

    print("1-4. 正確性與決定性（bf16 另外跑 p_f16：P、V 用 f16 做 PV，誤差應不大於 bf16 版）")
    for d in DIMS:
      for dtype, pf in VARIANTS:
        for b, h, sq, skv, layout, data, scale in cases:
            g.manual_seed(1234 + sq * 7 + skv)
            q, k, v = make(b, h, sq, skv, layout, data, dtype, g, d)
            tag = "D%d %s B%d H%d %dx%d %s %s%s" % (d, vname(dtype, pf), b, h, sq, skv, layout, data,
                                                   "" if scale is None else " scale=%g" % scale)
            sc = 1.0 / math.sqrt(d) if scale is None else scale
            if not fa.supported(q, k, v, min_seq=1):
                check(tag, False, "supported() 拒絕")
                continue
            o8 = fa.forward(q, k, v, scale, p_f16=pf)
            o8b = fa.forward(q, k, v, scale, p_f16=pf)
            q0 = min(37, sq - 1)                            # 從第 37 個 query 開始：workgroup 的邊界錯開
            o4 = fa.forward(q[:, :, q0:], k, v, scale, p_f16=pf)
            ref = reference(q, k, v, sc)
            ot = F.scaled_dot_product_attention(q, k, v, scale=scale)
            torch.cuda.synchronize()
            rel, top = errors(o8, ref)
            trel, ttop = errors(ot, ref)
            finite = bool(torch.isfinite(o8).all())
            ok = finite and rel <= 1.25 * trel + 1e-4 and top <= 1.25 * ttop + 1e-3
            check(tag, ok, "rel %.3e (torch %.3e)  top %.3e (torch %.3e)%s"
                  % (rel, trel, top, ttop, "" if finite else "  非有限值"))
            if pf:
                ob = fa.forward(q, k, v, scale)
                brel, btop = errors(ob, ref)
                check(tag + " 不大於 bf16 版", rel <= brel * (1 + 1e-6) + 1e-9,
                      "rel %.3e (bf16 版 %.3e)  top %.3e (bf16 版 %.3e)" % (rel, brel, top, btop))
                del ob
            check(tag + " 兩次相同", torch.equal(bits(o8), bits(o8b)), "")
            check(tag + " 錯開切法相同", torch.equal(bits(o8[:, :, q0:]), bits(o4)), "")
            del q, k, v, o8, o8b, o4, ref, ot
            torch.cuda.empty_cache()

    print("5. 不寫出界")
    for d, (dtype, pf) in [(d, v) for d in DIMS for v in VARIANTS]:
        b, h, sq, skv = 2, 3, 1000, 1037
        g.manual_seed(99)
        q, k, v = make(b, h, sq, skv, "bshd", "normal", dtype, g, d)
        buf = torch.full((b, sq + 3, h + 1, d + 8), float("nan"), device="cuda", dtype=dtype)
        out = buf[:, :sq, :h, :d].permute(0, 2, 1, 3)
        before = bits(buf).clone()
        fa.forward(q, k, v, None, out=out, p_f16=pf)
        o = fa.forward(q, k, v, None, p_f16=pf)
        torch.cuda.synchronize()
        inside = torch.zeros_like(buf, dtype=torch.bool)
        inside[:, :sq, :h, :d] = True
        after = bits(buf)
        check("D%d %s 出界的位置不變" % (d, vname(dtype, pf)), torch.equal(after[~inside], before[~inside]), "")
        check("D%d %s out 參數和新配的結果相同" % (d, vname(dtype, pf)), torch.equal(bits(out), bits(o)), "")

    print("6. bf16 的 p_f16：V 的轉換")
    g.manual_seed(7)
    q, k, v = make(1, 2, 1024, 1024, "bshd", "normal", torch.bfloat16, g)
    for mag in (1000.0, 60000.0):                          # |V| 最大到 mag（f16 的正規範圍內）：誤差照樣在 AOTriton 的水準
        vm = (v.float() * (mag / v.float().abs().max())).to(torch.bfloat16)
        o = fa.forward(q, k, vm, None, p_f16=True)
        ref = reference(q, k, vm, 1.0 / math.sqrt(128))
        ot = F.scaled_dot_product_attention(q, k, vm)
        torch.cuda.synchronize()
        rel, top = errors(o, ref)
        trel, ttop = errors(ot, ref)
        check("|V| 最大 %g" % mag, bool(torch.isfinite(o).all()) and rel <= 1.25 * trel + 1e-4,
              "rel %.3e (torch %.3e)  top %.3e (torch %.3e)" % (rel, trel, top, ttop))
    vb = torch.full_like(v, 1e6)                           # 超出 f16：飽和在 65504（v 全相同，輸出就是 65504）
    o = fa.forward(q, k, vb, None, p_f16=True).float()
    torch.cuda.synchronize()
    check("V＝1e6 飽和在 65504", bool(torch.isfinite(o).all()) and abs(o.max().item() - 65504) <= 65504 * 2 ** -8,
          "max %.6g" % o.max().item())
    vs = torch.full_like(v, 1e-6)                          # f16 的次正規數：1e-6 → 最接近的次正規數（朝零捨入）
    o = fa.forward(q, k, vs, None, p_f16=True).float()
    torch.cuda.synchronize()
    check("V＝1e-6（次正規數）", abs(o.mean().item() - 1e-6) <= 2 ** -24, "mean %.6g" % o.mean().item())

    print("7. supported() 的拒絕條件")
    g.manual_seed(5)
    q, k, v = make(1, 2, 1024, 1024, "bshd", "normal", torch.float16, g)
    check("基本情況接受", fa.supported(q, k, v), "")
    check("mask", not fa.supported(q, k, v, attn_mask=torch.zeros(1, device="cuda")), "")
    check("dropout", not fa.supported(q, k, v, dropout_p=0.1), "")
    check("causal", not fa.supported(q, k, v, is_causal=True), "")
    check("f32", not fa.supported(q.float(), k.float(), v.float()), "")
    check("型別不同", not fa.supported(q, k.bfloat16(), v), "")
    check("D＝64 接受", fa.supported(q[..., :64], k[..., :64], v[..., :64]), "")
    check("D＝64，dims 只給 128", not fa.supported(q[..., :64], k[..., :64], v[..., :64], dims=(128,)), "")
    check("D＝96", not fa.supported(q[..., :96], k[..., :96], v[..., :96]), "")
    check("kv 77（預設 min_kv＝min_seq）", not fa.supported(q, k[:, :, :77], v[:, :, :77]), "")
    check("kv 77，min_kv＝1 接受", fa.supported(q, k[:, :, :77], v[:, :, :77], min_kv=1), "")
    check("頭數不同（GQA）", not fa.supported(q, k[:, :1], v[:, :1]), "")
    check("序列太短（預設 1024）", not fa.supported(q[:, :, :1000], k, v), "")
    check("k、v 長度不同", not fa.supported(q, k, v[:, :, :1000]), "")
    raw = torch.empty(1024 * 2 * 128 + 1, device="cuda", dtype=torch.float16)
    mis = raw[1:].view(1, 1024, 2, 128).permute(0, 2, 1, 3)
    check("起點沒對齊 16 bytes", not fa.supported(mis, k, v), "")
    odd = torch.empty(1, 1024, 2, 128 + 4, device="cuda", dtype=torch.float16)[..., :128].permute(0, 2, 1, 3)
    check("stride 不是 8 的倍數", not fa.supported(odd, k, v), "")
    check("最後一維不連續", not fa.supported(q.transpose(-1, -2).contiguous().transpose(-1, -2), k, v), "")
    check("CPU", not fa.supported(q.cpu(), k.cpu(), v.cpu()), "")

    print("8. P 的模式（offset：P 先乘 2^15；trunc：照 AOTriton 截斷 bf16 的 P，只供測試）")
    pv = [(torch.float16, False), (torch.bfloat16, True)]          # P 是 f16 的組合
    for d in DIMS:
        for dtype, pf in pv:
            for ci, (b, h, sq, skv, layout, data, scale) in enumerate(cases[:6]):
                g.manual_seed(2000 + ci)
                q, k, v = make(b, h, sq, skv, layout, data, dtype, g, d)
                o0 = fa.forward(q, k, v, scale, p_f16=pf)
                o1 = fa.forward(q, k, v, scale, p_f16=pf, p_mode="offset")
                torch.cuda.synchronize()
                check("D%d %s offset 和 round 逐位元相同（%d×%d %s）" % (d, vname(dtype, pf), sq, skv, layout),
                      torch.equal(bits(o0), bits(o1)), "")
            # 尾端很小：scale＝1，key 0 的 logit 0，其餘在 −18.5～−17.5（權重約 e^-18≈2^-26；
            # "round" 的 f16 P 在 2^-25 以下變成 0，"offset" 乘 2^15 後約 2^-11，是正規數）
            g.manual_seed(77)
            n = 4096
            q = torch.zeros(1, 2, 1024, d, device="cuda")
            q[..., 0] = 1.0
            k = torch.zeros(1, 2, n, d, device="cuda")
            k[:, :, 1:, 0] = -18.0 + torch.rand(1, 2, n - 1, generator=g, device="cuda") - 0.5
            v = torch.zeros(1, 2, n, d, device="cuda")
            v[:, :, 1:, 0] = 1.0                                   # 通道 0：尾端的權重和
            v[:, :, :, 1] = 1.0                                    # 通道 1：權重總和
            q, k, v = (t.to(dtype) for t in (q, k, v))
            ref = reference(q, k, v, 1.0)
            o0 = fa.forward(q, k, v, 1.0, p_f16=pf).double()
            o1 = fa.forward(q, k, v, 1.0, p_f16=pf, p_mode="offset").double()
            torch.cuda.synchronize()
            tail = ref[..., 0].mean().item()
            e0 = ((o0[..., 0] - ref[..., 0]).abs().max() / ref[..., 0].abs().max()).item()
            e1 = ((o1[..., 0] - ref[..., 0]).abs().max() / ref[..., 0].abs().max()).item()
            check("D%d %s offset：尾端的權重和（%.2e）誤差 ≤ 1%%" % (d, vname(dtype, pf), tail), e1 <= 0.01,
                  "offset %.2e，round %.2e" % (e1, e0))
            check("D%d %s offset：權重總和" % (d, vname(dtype, pf)),
                  (o1[..., 1] - 1.0).abs().max().item() <= 2 ** -8, "max |sum−1| %.2e" % (o1[..., 1] - 1.0).abs().max().item())
    g.manual_seed(9)
    for ci, (b, h, sq, skv, layout, data, scale) in enumerate(cases[:6]):
        if sq < 64:
            continue
        q, k, v = make(b, h, sq, skv, layout, data, torch.bfloat16, g)
        ref = reference(q, k, v, scale if scale is not None else 1.0 / math.sqrt(128))
        kw = {} if scale is None else {"scale": scale}
        ot = F.scaled_dot_product_attention(q, k, v, **kw).double()
        o2 = fa.forward(q, k, v, scale, p_mode="trunc").double()
        o0 = fa.forward(q, k, v, scale).double()
        torch.cuda.synchronize()
        sc = lambda o: ((o * ref).sum() / (ref * ref).sum()).item()
        check("bf16 trunc：輸出的比例和 SDPA 相近（%d×%d %s）" % (sq, skv, layout),
              abs(sc(o2) - sc(ot)) <= 5e-4 and sc(o2) < 0.9995,
              "trunc %.5f，SDPA %.5f，round %.5f" % (sc(o2), sc(ot), sc(o0)))
    for tag, args in (("bf16、p_f16=False、offset", (torch.bfloat16, 128, False, "offset")),
                      ("bf16＋pf16、trunc", (torch.bfloat16, 128, True, "trunc")),
                      ("bf16、D64、trunc", (torch.bfloat16, 64, False, "trunc")),
                      ("不認識的 p_mode", (torch.float16, 128, False, "x"))):
        try:
            fa.kernel_name(*args)
            check("kernel_name 拒絕：" + tag, False, "沒有丟 ValueError")
        except ValueError:
            check("kernel_name 拒絕：" + tag, True, "")
    check("kernel_name：f16 的 trunc 照 round", fa.kernel_name(torch.float16, 128, False, "trunc") == "attn_fwd_f16", "")
    check("kernel_name：bf16＋pf16、offset、D64",
          fa.kernel_name(torch.bfloat16, 64, True, "offset") == "attn_fwd_bf16_pf16_px_d64", "")

    print("%d checks, %d failed" % (count, fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
