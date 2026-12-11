# test_nvfp4.py - frankenstein_core.nvfp4 的反量化和 comfy-kitchen 的 eager 版（dequantize_nvfp4）逐位元比對
# 本檔由 Claude（AI）撰寫，2026-12-04。
# 用法（ComfyUI 的 python，需要 comfy_kitchen；GPU）：
#   set HIP_VISIBLE_DEVICES=0
#   python tests\test_nvfp4.py [--model <NVFP4 的 .safetensors>] [--layers 0,25,49] [--bench]
# 1. 隨機：各種列數（含不是 128 的倍數）、欄數（cols/16 不是 4 的倍數 → scale 的欄要補）、所有 256 個 E4M3 的 scale 位元組
#    （含次正規、0、NaN）、各種 per-tensor scale（含捨成 f16／bf16 會變 0、次正規、inf 的）、輸出 f32／f16／bf16、
#    hi_first True／False。另外檢查要交回原本路徑的輸入（不連續、欄數不是 8 的倍數、scale 大小不符）回傳 None。
# 2. 模型檔的實際權重（--model，預設 h3 的文字編碼器）：指定層的 7 個 Linear，輸出 f32／f16／bf16。
# 比對用位元（view 成整數後 torch.equal）；NaN 以位元比對前先統一（兩邊都是 NaN 就算相同）。
# --bench：實際權重順便量時間（wall clock＋synchronize），對照 eager。
import argparse
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from frankenstein_core import nvfp4 as nv  # noqa: E402

# ComfyUI-Portable：環境變數 FRANKEN_PORTABLE，沒設就用 ../../../ComfyUI-Portable（本 repo 放在工作區的 libs\ 底下、工作區和 ComfyUI-Portable 並排時）
PORTABLE = os.environ.get("FRANKEN_PORTABLE") or os.path.normpath(os.path.join(ROOT, "..", "..", "..", "ComfyUI-Portable"))
DEFAULT_MODEL = os.path.join(PORTABLE, "model", "text_encoders", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
NAMES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
INT = {torch.float16: torch.int16, torch.bfloat16: torch.int16, torch.float32: torch.int32}
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
fails = 0


def same_bits(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False, "shape/dtype %s %s vs %s %s" % (tuple(a.shape), a.dtype, tuple(b.shape), b.dtype)
    na, nb = torch.isnan(a), torch.isnan(b)
    if not torch.equal(na, nb):
        return False, "NaN positions differ (%d vs %d)" % (int(na.sum()), int(nb.sum()))
    ia, ib = a.view(INT[a.dtype]).clone(), b.view(INT[b.dtype]).clone()
    ia[na] = 0
    ib[nb] = 0
    d = (ia != ib)
    if d.any():
        i = int(d.flatten().nonzero()[0])
        return False, "%d differ; first at %d: %r vs %r" % (int(d.sum()), i, a.flatten()[i].item(), b.flatten()[i].item())
    return True, "nan %d" % int(na.sum())


def check(tag, ok, detail=""):
    global fails
    print("%-70s %s %s" % (tag, "OK" if ok else "FAIL", detail), flush=True)
    if not ok:
        fails += 1


def blocked_size(rows, cols16):
    return ((rows + 127) // 128) * 128, ((cols16 + 3) // 4) * 4


def random_case(eager, rows, packed, pts_val, dt, hi, gen):
    dev = torch.device("cuda")
    qx = torch.randint(0, 256, (rows, packed), dtype=torch.uint8, generator=gen).to(dev)
    pr, pc = blocked_size(rows, packed // 8)
    bsb = torch.randint(0, 256, (pr, pc), dtype=torch.uint8, generator=gen)
    bsb.view(-1)[:256] = torch.arange(256, dtype=torch.uint8)            # 每個 E4M3 位元組至少出現一次
    bs = bsb.to(dev).view(torch.float8_e4m3fn)
    pts = torch.tensor(pts_val, dtype=torch.float32, device=dev)
    ref = eager(qx, pts, bs, dt, hi)
    out = nv.dequantize(qx, pts, bs, dt, hi)
    if out is None:
        return False, "returned None"
    return same_bits(out, ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--layers", default="0,25,49")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    from comfy_kitchen.backends.eager.quantization import dequantize_nvfp4 as eager
    print("torch", torch.__version__, "device", torch.cuda.get_device_name(0))
    gen = torch.Generator().manual_seed(1234)

    # 1. 隨機
    shapes = [(1, 8), (100, 8), (128, 16), (129, 24), (300, 40), (257, 2560)]
    scales = [1.0, 0.0017, 3.3e-5, 7.1e-8, 1.0e5, 6.0e4, -0.37]
    for rows, packed in shapes:
        for dt in DTYPES:
            for hi in (True, False):
                for s in (scales if (rows, packed) == (129, 24) else scales[:2]):
                    ok, det = random_case(eager, rows, packed, s, dt, hi, gen)
                    check("random %4dx%-5d %-14s hi_first=%-5s pts=%-8g" % (rows, packed * 2, str(dt)[6:], hi, s), ok, det)
    # 交回原本路徑的輸入
    dev = torch.device("cuda")
    q = torch.randint(0, 256, (128, 32), dtype=torch.uint8, device=dev)
    bs = torch.zeros(128, 4, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    pts = torch.tensor(1.0, device=dev)
    check("fallback: non-contiguous qx", nv.dequantize(q[:, :16], pts, bs, torch.float32) is None)
    check("fallback: packed cols not a multiple of 8",
          nv.dequantize(torch.zeros(128, 12, dtype=torch.uint8, device=dev), pts, bs, torch.float32) is None)
    check("fallback: block scale size mismatch", nv.dequantize(q, pts, bs[:64], torch.float32) is None)
    check("fallback: cpu tensors", nv.dequantize(q.cpu(), pts.cpu(), bs.cpu(), torch.float32) is None)
    check("fallback: unsupported dtype", nv.dequantize(q, pts, bs, torch.float64) is None)
    check("accepts 1-element pts of shape [1]", nv.dequantize(q, pts.view(1), torch.zeros(128, 4, dtype=torch.uint8,
                                                                                         device=dev).view(torch.float8_e4m3fn),
                                                              torch.float32) is not None)

    # 2. 實際權重
    if a.model and os.path.exists(a.model):
        from safetensors import safe_open
        layers = [int(x) for x in a.layers.split(",") if x.strip()]
        t_ref = t_ours = 0.0
        with safe_open(a.model, framework="pt", device="cpu") as f:
            for L in layers:
                for nm in NAMES:
                    p = "model.layers.%d.%s" % (L, nm)
                    q = f.get_tensor(p + ".weight").to(dev)
                    bs = f.get_tensor(p + ".weight_scale").to(dev)
                    gs = f.get_tensor(p + ".weight_scale_2").to(dev)
                    for dt in DTYPES:
                        ref = eager(q, gs, bs, dt, True)
                        out = nv.dequantize(q, gs, bs, dt, True)
                        ok, det = (False, "returned None") if out is None else same_bits(out, ref)
                        check("model L%-2d %-18s [%5d,%5d] %s" % (L, nm, q.shape[0], q.shape[1] * 2, str(dt)[6:]), ok, det)
                        if a.bench and dt == torch.float32:
                            def timed(fn, n=5):
                                fn()
                                torch.cuda.synchronize()
                                t0 = time.perf_counter()
                                for _ in range(n):
                                    fn()
                                torch.cuda.synchronize()
                                return (time.perf_counter() - t0) / n
                            t_ref += timed(lambda: eager(q, gs, bs, dt, True))
                            t_ours += timed(lambda: nv.dequantize(q, gs, bs, dt, True))
                        del ref, out
                    del q, bs, gs
                    torch.cuda.empty_cache()
        if a.bench:
            n = len(layers)
            print("f32 dequant per layer (7 Linear): eager %.1f ms, ours %.1f ms; x 50 layers: eager %.2f s, ours %.2f s"
                  % (t_ref / n * 1e3, t_ours / n * 1e3, t_ref / n * 50, t_ours / n * 50))
    else:
        print("model not found, skipped:", a.model)
    print("FAILED %d" % fails if fails else "ALL OK")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
