# test_model_move.py - frankenstein_comfy.model_move 的檢查（GPU；不需要 ComfyUI）：
#   - 卸載範圍外 torch.Tensor.to 就是原本的（torch.Tensor 本身沒有 to）；範圍內換掉、離開（含例外）後還原；巢狀時到最外層才還原。
#   - 範圍內 GPU→CPU 的結果和原本的 t.to("cpu") 逐位元相同，型別、形狀、strides、裝置、requires_grad、pinned 也相同：
#     各種 dtype、大小（不是 4 KB 倍數、小於 1 MB）、Parameter、Module.to、各種參數寫法；
#     不走快速路徑的（非連續、換型別、non_blocking、requires_grad 且記錄梯度、to(tensor)、子類別）也相同。
#   - 別的執行緒在範圍內呼叫：走原本的路徑。
#   - QueryWorkingSetEx：新配置的記憶體不在 working set、寫過的在（在的就不觸碰）。
#   - comfy-kitchen 有裝時：QuantizedTensor 搬到 CPU 後 qdata 與參數逐位元相同（qdata 走快速路徑）。
#   - pinned 主記憶體（2026-12-10）：卸載後 CPU 那份逐位元相同、是 pinned、各自的 storage（safetensors 存得了）；
#     從 pinned 載入後逐位元相同；沒改過的卸載不複製、改過的（原地改、換 .data）複製回去或照原本的路徑；
#     kitchen 的內部 tensor 那種「非 Parameter」也一樣；模型丟掉之後那塊 pinned 釋放；總量不到 PIN_MIN 不用 pinned；
#     inference mode 裡的搬移（ComfyUI 的情形，tensor 沒有版本計數）：ModelPatcher 沒有 backup 時不複製、有的時候複製。
#   - 主記憶體不夠時（2026-12-12；可用量換成假的值）：新的模型不 pin、不預先觸碰，和原本的 .to("cpu") 相同；已有 slot 的照舊；
#     單一 tensor 的搬移、pinned 關的時候也不預先觸碰；餘量照 ComfyUI 的 RAM_CACHE_HEADROOM（沒設時照它的預設），夾在 6～9.6 GB。
#   - --bench：300 個 13 MB 的權重組成的模組，卸載（Module.to("cpu")）原本的路徑 對 範圍內，各量幾輪；
#     另外 pinned：第一次卸載、載入、沒改過的再卸載。
# 本檔由 Claude（AI）撰寫，2026-12-04。用法：python -B tests\test_model_move.py [--bench]
import os
import sys
import threading
import time
import types

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = 0


def check(name, ok, detail=""):
    global fails
    print("%-72s %s %s" % (name, "OK" if ok else "FAIL", detail))
    if not ok:
        fails += 1


def same(a, b):
    """a、b 的位元組與外觀完全相同。"""
    if type(a) is not type(b) or a.dtype != b.dtype or a.shape != b.shape or a.stride() != b.stride():
        return False
    if a.device != b.device or a.requires_grad != b.requires_grad or a.is_pinned() != b.is_pinned():
        return False
    if a.numel() == 0:
        return True
    return torch.equal(a.contiguous().view(-1).view(torch.uint8), b.contiguous().view(-1).view(torch.uint8))


class Unloader:
    def run(self, fn):
        return fn()


def kitchen_and_ggml(mv, dev, rnd, FakePatcher, fp):
    """2026-12-10 晚：kitchen 的 QuantizedTensor（detach 時的 clone 換成別名、載入後記下內部 tensor）與 GGMLTensor 那種
    只在 Python 層的子類別（快速路徑、pinned、部分卸載時每個模組一小塊）。都在 inference mode 裡（ComfyUI 的情形）。"""
    import dataclasses
    import gc
    st = mv._STATE

    def delta(keys, fn):
        s0 = {k: st[k] for k in keys}
        with torch.inference_mode():
            fn()
        return {k: st[k] - s0[k] for k in keys}
    keys = ("pin_reuse_n", "pin_copy_n", "pin_load_n", "pin_alias_n", "pin_clone_n", "pin_record_n", "pin_blocks_total")
    fp = FakePatcher()                                 # 新的：backup 是空的
    try:
        from comfy_kitchen.tensor import QuantizedTensor, TensorCoreNVFP4Layout
    except ImportError as e:
        print("comfy_kitchen NVFP4 not available (%s): kitchen pin checks skipped" % e)
        QuantizedTensor = None
    if QuantizedTensor is not None:
        check("kitchen: detach / Params.clone recognised", mv._G["kc_detach"] is not None and mv._G["kc_clone"] is not None)

        def nvfp4(seed, M=4096, N=4096):              # qdata 8 MB、block_scale 1 MB（都到 MIN_BYTES）
            gg = torch.Generator(device=dev).manual_seed(seed)
            qd = torch.randint(0, 256, (M, N // 2), dtype=torch.uint8, device=dev, generator=gg)
            bs = torch.randint(0, 120, (M, N // 16), dtype=torch.uint8, device=dev, generator=gg).view(torch.float8_e4m3fn)
            prm = TensorCoreNVFP4Layout.Params(scale=torch.tensor(0.01, device=dev), orig_dtype=torch.bfloat16,
                                               orig_shape=(M, N), block_scale=bs)
            lin = torch.nn.Linear(N, M, bias=False, device="meta")
            lin.weight = torch.nn.Parameter(QuantizedTensor(qd, "TensorCoreNVFP4Layout", prm), requires_grad=False)
            return lin

        def bytes_of(w):
            return [w._qdata.cpu().clone(), w._params.block_scale.view(torch.uint8).cpu().clone(), w._params.scale.cpu().clone()]

        def same_bytes(m, ref):
            return all(all(torch.equal(a, b) for a, b in zip(bytes_of(l.weight), r)) for l, r in zip(m, ref))
        with torch.inference_mode():
            km = torch.nn.Sequential(*[nvfp4(100 + i) for i in range(6)])     # 6 層
            ref = [bytes_of(l.weight) for l in km]
        d1 = delta(keys, lambda: fp.run(lambda: km.to("cpu")))
        w = km[0].weight
        check("kitchen: first unload -> qdata and block_scale both in pinned slots",
              mv._in_block(w._qdata) and mv._in_block(w._params.block_scale) and mv._in_block(w._params.scale)
              and d1["pin_alias_n"] == 12 and d1["pin_copy_n"] == 18 and d1["pin_blocks_total"] == 1
              and same_bytes(km, ref), str(d1))
        d2 = delta(keys, lambda: fp.run(lambda: km.to(dev)))
        check("kitchen: load from pinned (qdata + block_scale), inner tensors recorded",
              d2["pin_load_n"] == 18 and d2["pin_record_n"] == 18 and d2["pin_alias_n"] == 12 and same_bytes(km, ref), str(d2))
        d3 = delta(keys, lambda: fp.run(lambda: km.to("cpu")))
        w = km[0].weight
        check("kitchen: unchanged unload not copied, stays pinned",
              d3["pin_reuse_n"] == 18 and d3["pin_copy_n"] == 0 and d3["pin_blocks_total"] == 0
              and mv._in_block(w._params.block_scale) and same_bytes(km, ref), str(d3))
        check("kitchen: torch.Tensor.clone restored outside the window", "clone" not in torch.Tensor.__dict__)
        # 套了 patch 的模型（backup 不是空的）：一律複製
        fp.run(lambda: None)
        with torch.inference_mode():
            fp.run(lambda: km.to(dev))
        fp.backup["k"] = 1
        d4 = delta(keys, lambda: fp.run(lambda: km.to("cpu")))
        fp.backup.clear()
        check("kitchen: with backup -> copied back into the same slots", d4["pin_reuse_n"] == 0 and d4["pin_copy_n"] == 18
              and d4["pin_blocks_total"] == 0 and same_bytes(km, ref), str(d4))
        # 範圍裡不是經過 detach 的 clone（QuantizedTensor.clone）：真的複製
        with torch.inference_mode():
            fp.run(lambda: km.to(dev))
        holder = {}

        def explicit_clone():
            cpu_q = km[1].weight.to("cpu")             # 欄位是剛交回的 slot（fresh）
            holder["c"] = cpu_q.clone()
            holder["q"] = cpu_q
        d5 = delta(keys, lambda: fp.run(explicit_clone))
        c, q = holder["c"], holder["q"]
        check("kitchen: QuantizedTensor.clone inside the window really copies",
              c._params.block_scale.data_ptr() != q._params.block_scale.data_ptr()
              and c._qdata.data_ptr() != q._qdata.data_ptr() and d5["pin_clone_n"] >= 1
              and torch.equal(c._params.block_scale.view(torch.uint8), q._params.block_scale.view(torch.uint8)), str(d5))
        del holder, c, q, w
        with torch.inference_mode():
            fp.run(lambda: km.to("cpu"))
        check("kitchen: bytes identical at the end", same_bytes(km, ref))
        del km, ref
        gc.collect()

    # GGMLTensor 那種子類別（照 ComfyUI-GGUF 的寫法：to 之後補屬性、detach／clone 回傳自己、shape 是邏輯形狀）
    class G(torch.Tensor):
        def __init__(self, *a, tensor_type, tensor_shape, patches=[], **k):
            super().__init__()
            self.tensor_type, self.tensor_shape, self.patches = tensor_type, tensor_shape, patches

        def __new__(cls, *a, tensor_type, tensor_shape, patches=[], **k):
            return super().__new__(cls, *a, **k)

        def to(self, *a, **k):
            new = super().to(*a, **k)
            new.tensor_type = getattr(self, "tensor_type", None)
            new.tensor_shape = getattr(self, "tensor_shape", new.data.shape)
            new.patches = getattr(self, "patches", []).copy()
            return new

        def clone(self, *a, **k):
            return self

        def detach(self, *a, **k):
            return self

        @property
        def shape(self):
            if not hasattr(self, "tensor_shape"):
                self.tensor_shape = self.size()
            return self.tensor_shape

    class GPatcher(FakePatcher):
        def partially_unload(self, fn):
            return fn()
    mv.patch(torch, [(GPatcher, "run"), (GPatcher, "partially_unload")])
    gp = GPatcher()

    def glin(seed, rows):
        raw = rnd((rows, 2304), torch.bfloat16).view(torch.uint8)            # 「量化後」的原始位元組
        lin = torch.nn.Linear(4096, rows, bias=False, device="meta")
        lin.weight = torch.nn.Parameter(G(raw, tensor_type=12, tensor_shape=torch.Size([rows, 4096])), requires_grad=False)
        return lin
    with torch.inference_mode():
        gm = torch.nn.Sequential(*[glin(i, 1024 + 64 * i) for i in range(5)])    # 每層 4.5～5.6 MB
        gref = [l.weight.as_subclass(torch.Tensor).cpu().clone() for l in gm]

    def gsame():
        return all(torch.equal(l.weight.as_subclass(torch.Tensor).cpu(), r) for l, r in zip(gm, gref))

    def gmeta():
        return all(type(l.weight) is G and l.weight.tensor_type == 12 and l.weight.shape[1] == 4096 for l in gm)
    pin_min = mv.PIN_MIN
    mv.PIN_MIN = 64 << 20                              # 整個模型 26 MB：一般的卸載不到門檻
    d1 = delta(keys, lambda: gp.run(lambda: gm.to("cpu")))
    check("GGML-like: unload via the fast path keeps class, attributes and bytes (below PIN_MIN: not pinned)",
          gsame() and gmeta() and d1["pin_blocks_total"] == 0 and not gm[0].weight.is_pinned(), str(d1))
    with torch.inference_mode():
        gp.run(lambda: gm.to(dev))

    def part():                                        # ComfyUI 的部分卸載：一個模組一次
        for l in gm:
            l.to("cpu")
    d2 = delta(keys, lambda: gp.partially_unload(part))
    check("GGML-like: partial unload -> a small pinned block per module",
          d2["pin_blocks_total"] == 5 and all(l.weight.is_pinned() for l in gm) and gsame() and gmeta(), str(d2))
    d3 = delta(keys, lambda: gp.run(lambda: gm.to(dev)))
    check("GGML-like: load from pinned", d3["pin_load_n"] == 5 and gmeta(), str(d3))
    d4 = delta(keys, lambda: gp.partially_unload(part))
    check("GGML-like: unchanged partial unload not copied", d4["pin_reuse_n"] == 5 and d4["pin_copy_n"] == 0
          and d4["pin_blocks_total"] == 0 and gsame() and gmeta(), str(d4))
    # GGUF 套 LoRA 的路徑：patch_weight_to_device 把 weight.to(device) 的結果直接設成新的參數
    def load_patched():
        for l in gm:
            out = l.weight.to(dev)
            out.patches = [("lora", "k")]
            l.weight = torch.nn.Parameter(out, requires_grad=False)
    d5 = delta(keys, lambda: gp.run(load_patched))
    check("GGML-like: patched load (new parameter object) from pinned", d5["pin_load_n"] == 5
          and all(l.weight.patches == [("lora", "k")] for l in gm), str(d5))
    d6 = delta(keys, lambda: gp.partially_unload(part))
    check("GGML-like: unload after the patched load not copied", d6["pin_reuse_n"] == 5 and d6["pin_copy_n"] == 0
          and gsame() and gmeta(), str(d6))
    mv.PIN_MIN = pin_min
    del gm, gref
    gc.collect()


def low_memory(mv, dev, Mod, u, loader, orig_to):
    """主記憶體不夠時（2026-12-12）：不新配 pinned、不預先觸碰，照原本的 .to；已有的 slot 照舊。可用量換成假的值。"""
    print("low system memory")
    GiB = 1 << 30
    real = mv._avail
    a = real()
    try:
        import psutil
        pa = psutil.virtual_memory().available
        check("avail: close to psutil's available", a is not None and abs(a - pa) < GiB, "%.2f / %.2f GB" % (a / GiB, pa / GiB))
    except ImportError:
        check("avail: a number", isinstance(a, int) and a > 0)
    tot = mv._STATE["ram_total"]
    h0 = mv._headroom()
    lo, hi = 6 * GiB, int(9.6 * GiB)

    def clamp(h):
        return min(hi, max(lo, h))
    check("headroom: ComfyUI's default without ComfyUI (10% of RAM, 2..10 GB), clamped to 6..9.6 GB",
          mv.HEADROOM_MIN == lo and mv.HEADROOM_MAX == hi and h0 == clamp(int(min(10 * GiB, max(2 * GiB, tot * 0.10)))),
          "%.2f GB of %.1f GB" % (h0 / GiB, tot / GiB))
    comfy = types.ModuleType("comfy")
    cmm = types.ModuleType("comfy.memory_management")
    comfy.memory_management = cmm
    had = {k: sys.modules.get(k) for k in ("comfy", "comfy.memory_management")}
    sys.modules["comfy"], sys.modules["comfy.memory_management"] = comfy, cmm
    try:
        got = []
        for v in (3 * GiB, 8 * GiB, 20 * GiB):
            cmm.RAM_CACHE_HEADROOM = v
            got.append(mv._headroom())
        check("headroom: follows RAM_CACHE_HEADROOM within 6..9.6 GB (3 -> 6, 8 -> 8, 20 -> 9.6)",
              got == [lo, 8 * GiB, hi], str([round(g / GiB, 2) for g in got]))
        cmm.RAM_CACHE_HEADROOM = 0
        check("headroom: 0 (not set yet) -> default", mv._headroom() == h0)
    finally:
        for k, v in had.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    try:
        mv._avail = lambda: h0 + 5 * GiB
        check("ram_ok: exactly the headroom left -> ok; one byte less -> short",
              mv._ram_ok(5 * GiB) and not mv._ram_ok(5 * GiB + 1))
        mv._avail = lambda: None
        check("ram_ok: unknown -> ok", mv._ram_ok(1 << 40))

        def snap():
            return {k: mv._STATE[k] for k in ("pin_blocks_total", "fast_n", "short_n", "fallback_d2h_n", "pin_reuse_n",
                                              "pin_copy_n")}

        def delta(s0):
            return {k: mv._STATE[k] - v for k, v in s0.items()}

        # 已有 slot 的模型：不夠時照樣交回 slot、複製回 slot，不配新的
        mv._avail = real
        m4 = Mod()
        u.run(lambda: m4.to("cpu"))
        loader.run(lambda: m4.to(dev))
        torch.cuda.synchronize()
        with torch.no_grad():
            m4.ws[0].mul_(2)
        ref4 = {k: orig_to(v, "cpu") for k, v in m4.state_dict().items()}
        mv._avail = lambda: 0
        s0 = snap()
        u.run(lambda: m4.to("cpu"))
        d = delta(s0)
        sd = m4.state_dict()
        check("short: existing slots still used (unchanged returned, changed copied back), no new block",
              d["pin_reuse_n"] == 7 and d["pin_copy_n"] == 1 and d["pin_blocks_total"] == 0 and d["short_n"] == 0
              and all(sd[k].is_pinned() and torch.equal(sd[k], ref4[k]) for k in ref4), str(d))
        # 新的模型：不 pin、不預先觸碰，和原本的 .to("cpu") 相同
        m3 = Mod()
        ref3 = {k: orig_to(v, "cpu") for k, v in m3.state_dict().items()}
        s0 = snap()
        u.run(lambda: m3.to("cpu"))
        d = delta(s0)
        sd = m3.state_dict()
        check("short: new model -> no pinned block, no pre-touch, ComfyUI's own .to",
              d["pin_blocks_total"] == 0 and d["fast_n"] == 0 and d["short_n"] == 1 and d["fallback_d2h_n"] == 8, str(d))
        check("short: new model bytes and look identical to .to('cpu')", all(same(sd[k], ref3[k]) for k in ref3))
        # 直接搬一個 tensor（不經 Module.to）
        w = torch.randn(1 << 20, device=dev)
        s0 = snap()
        out = u.run(lambda: w.to("cpu"))
        d = delta(s0)
        check("short: single Tensor.to -> no pre-touch", d["fast_n"] == 0 and d["short_n"] == 1 and same(out, orig_to(w, "cpu")),
              str(d))
        # pinned 關的時候：預先觸碰也不做
        mv._STATE["pin"] = False
        m5 = Mod()
        ref5 = {k: orig_to(v, "cpu") for k, v in m5.state_dict().items()}
        s0 = snap()
        u.run(lambda: m5.to("cpu"))
        d = delta(s0)
        sd = m5.state_dict()
        check("short, pin off: no pre-touch, bytes identical", d["fast_n"] == 0 and d["short_n"] == 1
              and all(same(sd[k], ref5[k]) for k in ref5), str(d))
        mv._avail = real
        m6 = Mod()
        s0 = snap()
        u.run(lambda: m6.to("cpu"))
        d = delta(s0)
        check("enough memory, pin off: pre-touched as before (7 tensors >= 1 MB)", d["fast_n"] == 7 and d["short_n"] == 0, str(d))
        mv._STATE["pin"] = True
        inst = mv._STATE["installed"]
        mv._STATE["installed"] = True                  # 狀態文字只在裝好時顯示
        st = mv.section_status()
        mv._STATE["installed"] = inst
        check("status: shows the short count", "system memory was short" in st["rows"][0][1]
              and st["model_move"]["short_n"] == mv._STATE["short_n"], st["rows"][0][1][-90:])
        del m3, m4, m5, m6, sd, ref3, ref4, ref5, w, out
    finally:
        mv._avail = real
        mv._STATE["pin"] = True


def main():
    pkg = types.ModuleType("cfk")                  # 不執行 __init__.py（那是 ComfyUI 的進入點）
    pkg.__path__ = [ROOT]
    sys.modules["cfk"] = pkg
    from cfk.frankenstein_comfy import model_move as mv

    dev = torch.device("cuda")
    orig_to = torch._C.TensorBase.to
    orig_mod_to = torch.nn.Module.to
    mv.patch(torch, [(Unloader, "run")])
    u = Unloader()
    check("outside: torch.Tensor.to is the original", "to" not in torch.Tensor.__dict__ and torch.Tensor.to is orig_to)
    inside = u.run(lambda: torch.Tensor.to is mv._fast_to)
    check("inside: torch.Tensor.to replaced", inside)
    check("inside: torch.nn.Module.to replaced", u.run(lambda: torch.nn.Module.to is mv._module_to))
    check("after: restored", "to" not in torch.Tensor.__dict__ and torch.nn.Module.to is orig_mod_to)
    try:
        u.run(lambda: 1 / 0)
    except ZeroDivisionError:
        pass
    check("exception inside: restored", "to" not in torch.Tensor.__dict__ and getattr(mv._tl, "depth", 0) == 0)
    nested = u.run(lambda: (u.run(lambda: 0), torch.Tensor.to is mv._fast_to)[1])
    check("nested: still replaced after the inner window", nested)
    check("nested: restored after the outer window", "to" not in torch.Tensor.__dict__)

    big = torch.empty(64 << 20, dtype=torch.uint8)
    r0 = mv._resident(big.data_ptr(), big.numel())
    big.fill_(1)
    r1 = mv._resident(big.data_ptr(), big.numel())
    check("QueryWorkingSetEx: new memory not resident, written memory resident", (not r0) and r1, "%s -> %s" % (r0, r1))
    del big

    g = torch.Generator(device=dev).manual_seed(7)

    def rnd(shape, dtype):
        if dtype.is_floating_point:
            x = torch.randn(shape, device=dev, generator=g, dtype=torch.float32)
            if dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                x = x.clamp(-200, 200)
            return x.to(dtype)
        if dtype == torch.bool:
            return torch.randint(0, 2, shape, device=dev, generator=g).bool()
        return torch.randint(-100 if dtype != torch.uint8 else 0, 100, shape, device=dev, generator=g, dtype=dtype)

    cases = []
    for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.uint8, torch.int8, torch.int64, torch.bool,
                  torch.float8_e4m3fn):
        for shape in ((3072, 3072), (1000003,), (4097, 33), (5, 7), ()):
            cases.append((dtype, shape))
    for dtype, shape in cases:
        x = rnd(shape, dtype)
        ref = orig_to(x, "cpu")
        n0 = mv._STATE["fast_n"]
        out = u.run(lambda: x.to("cpu"))
        nb = x.numel() * x.element_size()
        fast = mv._STATE["fast_n"] - n0
        check("to('cpu') %s %s" % (str(dtype)[6:], shape), same(out, ref) and fast == (1 if nb >= mv.MIN_BYTES else 0),
              "fast" if fast else "orig")

    w = rnd((2048, 2048), torch.bfloat16)
    forms = {
        "to(torch.device('cpu'))": lambda t: t.to(torch.device("cpu")),
        "to(device='cpu')": lambda t: t.to(device="cpu"),
        "to('cpu', None, False)": lambda t: t.to("cpu", None, False),
        "to('cpu', same dtype)": lambda t: t.to("cpu", torch.bfloat16),
        "to('cpu', dtype=float32) [orig]": lambda t: t.to("cpu", dtype=torch.float32),
        "to('cpu', non_blocking=True) [orig]": lambda t: t.to("cpu", non_blocking=True),
        "to('cpu', copy=True) [orig]": lambda t: t.to("cpu", copy=True),
        "to(cpu tensor) [orig]": lambda t: t.to(torch.zeros(1)),
        "to(float32) on GPU [orig]": lambda t: t.to(torch.float32),
        "to('cuda') [orig]": lambda t: t.to("cuda"),
        "transposed .to('cpu') [orig]": lambda t: t.t().to("cpu"),
        "slice .to('cpu') [orig]": lambda t: t[:, :1024].to("cpu"),
        "contiguous slice .to('cpu')": lambda t: t[1024:].to("cpu"),
        "to('cpu', memory_format=contiguous) [orig]": lambda t: t.to("cpu", memory_format=torch.contiguous_format),
    }
    for name, f in forms.items():
        ref = f(w)                                         # 範圍外：原本的路徑
        n0 = mv._STATE["fast_n"]
        out = u.run(lambda: f(w))
        fast = mv._STATE["fast_n"] - n0
        ok = same(out, ref) if isinstance(ref, torch.Tensor) and ref.device.type == "cpu" else torch.equal(out.cpu(), ref.cpu())
        expect_fast = "[orig]" not in name
        check(name, ok and fast == (1 if expect_fast else 0), "fast" if fast else "orig")

    p = torch.nn.Parameter(rnd((1024, 1024), torch.float32), requires_grad=True)
    ref = orig_to(p, "cpu")
    out = u.run(lambda: p.to("cpu"))
    check("Parameter requires_grad, grad enabled [orig]", same(out, ref) and out.grad_fn is not None)
    with torch.no_grad():
        ref = orig_to(p, "cpu")
        n0 = mv._STATE["fast_n"]
        out = u.run(lambda: p.to("cpu"))
    check("Parameter requires_grad, no_grad", same(out, ref) and mv._STATE["fast_n"] - n0 == 1)
    with torch.inference_mode():
        y = rnd((1024, 1024), torch.float16)
        ref = orig_to(y, "cpu")
        out = u.run(lambda: y.to("cpu"))
        check("inference_mode", same(out, ref) and out.is_inference() == ref.is_inference())

    class Sub(torch.Tensor):                       # 只在 Python 層的子類別（像 GGMLTensor）：快速路徑、類別不變
        pass
    s = rnd((1024, 1024), torch.float32).as_subclass(Sub)
    ref = s.to("cpu")
    n0 = mv._STATE["fast_n"]
    out = u.run(lambda: s.to("cpu"))
    check("tensor subclass (Python only) [fast]", type(out) is Sub
          and same(out.as_subclass(torch.Tensor), ref.as_subclass(torch.Tensor)) and mv._STATE["fast_n"] == n0 + 1)

    class DispSub(torch.Tensor):                   # 有自己的 __torch_dispatch__：不走快速路徑（只看判斷，不實際跑）
        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            raise NotImplementedError
    try:
        from comfy_kitchen.tensor import QuantizedTensor as _QT
    except ImportError:
        _QT = DispSub
    check("subclass with its own __torch_dispatch__ / kitchen QuantizedTensor: not the fast path",
          mv._plain_sub(Sub) and not mv._plain_sub(DispSub) and not mv._plain_sub(_QT))

    res = {}

    def other():
        n0 = mv._STATE["fast_n"]
        res["out"] = w.to("cpu")
        res["fast"] = mv._STATE["fast_n"] - n0

    def run_other():
        th = threading.Thread(target=other)
        th.start()
        th.join()
    u.run(run_other)
    check("other thread inside the window [orig]", same(res["out"], orig_to(w, "cpu")) and res["fast"] == 0)

    # Module.to：參數、buffer、共用的參數
    torch.manual_seed(1)
    m = torch.nn.Sequential(torch.nn.Linear(1024, 2048), torch.nn.LayerNorm(2048), torch.nn.Linear(2048, 512))
    m.register_buffer("table", torch.randn(700, 1000))
    m.to(dev, torch.bfloat16)
    m2 = torch.nn.Sequential(torch.nn.Linear(1024, 2048), torch.nn.LayerNorm(2048), torch.nn.Linear(2048, 512))
    m2.register_buffer("table", torch.randn(700, 1000))
    m2.to(dev, torch.bfloat16)
    m2.load_state_dict(m.state_dict())
    m.to("cpu")                                          # 原本的路徑
    n0, p0, q0 = mv._STATE["fast_n"], mv._STATE["pre_n"], mv._STATE["pre_unused"]
    u.run(lambda: m2.to("cpu"))
    sd1, sd2 = m.state_dict(), m2.state_dict()
    ok = sd1.keys() == sd2.keys() and all(same(sd1[k], sd2[k]) for k in sd1)
    ok = ok and all(type(a) is type(b) for a, b in zip(m.parameters(), m2.parameters()))
    fast, pre, unused = mv._STATE["fast_n"] - n0, mv._STATE["pre_n"] - p0, mv._STATE["pre_unused"] - q0
    # 1 MB 以上的：兩個 Linear 的 weight（4 MB、2 MB）、buffer（1.4 MB）；bias 與 LayerNorm 照原本的路徑
    check("Module.to('cpu') (params + buffer), prepared destinations", ok and fast == 3 and pre == 3 and unused == 0,
          "fast %d, prepared %d, unused %d" % (fast, pre, unused))
    # 共用的參數：第二次經過時已在 CPU 上（原本的 no-op）
    torch.manual_seed(2)
    a = torch.nn.Sequential(torch.nn.Linear(1024, 1024), torch.nn.Linear(1024, 1024)).to(dev)
    a[1].weight = a[0].weight
    b = torch.nn.Sequential(torch.nn.Linear(1024, 1024), torch.nn.Linear(1024, 1024)).to(dev)
    b[1].weight = b[0].weight
    b.load_state_dict(a.state_dict())
    a.to("cpu")
    u.run(lambda: b.to("cpu"))
    ok = all(same(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values())) and b[1].weight is b[0].weight
    check("Module.to('cpu') with a shared parameter", ok)
    # Module.to 的其他形式：照原本的
    c = torch.nn.Linear(1024, 1024).to(dev)
    with torch.no_grad():
        ref = orig_to(c.weight, "cpu", torch.float16)
    u.run(lambda: c.to("cpu", torch.float16))
    check("Module.to('cpu', float16) [orig]", same(c.weight.data, ref))

    try:
        from comfy_kitchen.tensor import QuantizedTensor
    except Exception as e:
        print("comfy_kitchen not available (%s): QuantizedTensor check skipped" % e)
        QuantizedTensor = None
    if QuantizedTensor is not None:
        x = rnd((3072, 4096), torch.bfloat16)
        done = False
        for layout in ("TensorCoreNVFP4Layout", "TensorCoreFP8Layout"):
            try:
                q = QuantizedTensor.from_float(x, layout)
            except Exception as e:
                print("  %s: cannot quantize (%s)" % (layout, e))
                continue
            ref = q.to("cpu")
            n0 = mv._STATE["fast_n"]
            out = u.run(lambda: q.to("cpu"))
            ok = type(out) is type(ref) and same(out._qdata, ref._qdata)
            import dataclasses
            for f in dataclasses.fields(ref._params):
                a, b = getattr(ref._params, f.name), getattr(out._params, f.name)
                ok = ok and (same(a, b) if isinstance(a, torch.Tensor) else a == b)
            check("QuantizedTensor %s .to('cpu')" % layout, ok, "fast tensors %d" % (mv._STATE["fast_n"] - n0))
            # Module 裡的 QuantizedTensor 參數（ComfyUI 的做法）：Module.to 事先配好 _qdata 的目的地
            lin_a = torch.nn.Linear(4096, 3072, bias=False)
            lin_a.weight = torch.nn.Parameter(QuantizedTensor.from_float(x, layout), requires_grad=False)
            lin_b = torch.nn.Linear(4096, 3072, bias=False)
            lin_b.weight = torch.nn.Parameter(QuantizedTensor.from_float(x, layout), requires_grad=False)
            lin_a.to("cpu")
            p0 = mv._STATE["pre_n"]
            u.run(lambda: lin_b.to("cpu"))
            wa, wb = lin_a.weight, lin_b.weight
            ok = type(wa) is type(wb) and type(wa.data) is type(wb.data) and same(wa.data._qdata, wb.data._qdata)
            for f in dataclasses.fields(wa.data._params):
                a1, b1 = getattr(wa.data._params, f.name), getattr(wb.data._params, f.name)
                ok = ok and (same(a1, b1) if isinstance(a1, torch.Tensor) else a1 == b1)
            check("Module.to('cpu') with a QuantizedTensor %s weight" % layout, ok,
                  "prepared %d" % (mv._STATE["pre_n"] - p0))
            done = True
        if not done:
            check("QuantizedTensor: some layout quantizes", False)
        # NVFP4（h3 的文字編碼器）：這張卡不能量化，直接用隨機的 qdata、block_scale 組；Module.to 要事先配好
        # _qdata 與 block_scale（都至少 1 MB）
        try:
            from comfy_kitchen.tensor import TensorCoreNVFP4Layout
            import dataclasses

            def nvfp4(seed):
                gg = torch.Generator(device=dev).manual_seed(seed)
                M, N = 4096, 4096
                qd = torch.randint(0, 256, (M, N // 2), dtype=torch.uint8, device=dev, generator=gg)
                bs = torch.randint(0, 120, (M, N // 16), dtype=torch.uint8, device=dev, generator=gg).view(torch.float8_e4m3fn)
                prm = TensorCoreNVFP4Layout.Params(scale=torch.tensor(0.01, device=dev), orig_dtype=torch.bfloat16,
                                                   orig_shape=(M, N), block_scale=bs)
                lin = torch.nn.Linear(N, M, bias=False, device="meta")
                lin.weight = torch.nn.Parameter(QuantizedTensor(qd, "TensorCoreNVFP4Layout", prm), requires_grad=False)
                return lin
            la, lb = nvfp4(5), nvfp4(5)
            la.to("cpu")
            p0, n0 = mv._STATE["pre_n"], mv._STATE["fast_n"]
            u.run(lambda: lb.to("cpu"))
            wa, wb = la.weight.data, lb.weight.data
            ok = type(wa) is type(wb) and same(wa._qdata, wb._qdata)
            for f in dataclasses.fields(wa._params):
                a1, b1 = getattr(wa._params, f.name), getattr(wb._params, f.name)
                ok = ok and (same(a1, b1) if isinstance(a1, torch.Tensor) else a1 == b1)
            pre, fast = mv._STATE["pre_n"] - p0, mv._STATE["fast_n"] - n0
            check("Module.to('cpu') with an NVFP4 QuantizedTensor (qdata + block_scale prepared)", ok and pre == 2 and fast == 2,
                  "prepared %d, fast %d" % (pre, fast))
        except ImportError as e:
            print("NVFP4 layout not available (%s): skipped" % e)

    check("outside at the end: original", "to" not in torch.Tensor.__dict__ and torch.nn.Module.to is orig_mod_to)
    # 別的插件（例如 ptmem）在 patch 之後換過 Module.to、Tensor.to：範圍內經過它們，離開後還原成它們
    seen = {"m": 0, "t": 0}

    def other_mod_to(self, *a, **k):
        seen["m"] += 1
        return orig_mod_to(self, *a, **k)

    def other_t_to(self, *a, **k):
        seen["t"] += 1
        return orig_to(self, *a, **k)
    torch.nn.Module.to = other_mod_to
    torch.Tensor.to = other_t_to
    lin = torch.nn.Linear(1024, 1024).to(dev)
    seen["m"] = seen["t"] = 0
    u.run(lambda: (lin.to("cpu"), torch.zeros(4, device=dev).to("cpu")))
    check("other plugin's Module.to / Tensor.to: called inside, restored after",
          seen["m"] == 1 and seen["t"] >= 1 and torch.nn.Module.to is other_mod_to and torch.Tensor.to is other_t_to,
          str(seen))
    torch.nn.Module.to = orig_mod_to
    del torch.Tensor.to
    print("state:", {k: mv._STATE[k] for k in ("fast_n", "fast_bytes", "fallback_d2h_n", "fallback_d2h_bytes", "pre_n",
                                                "pre_unused", "resident_n")})

    print("pinned system memory")
    import gc
    mv.enable_pin(True, cap=8 << 30)
    pin_min = mv.PIN_MIN
    mv.PIN_MIN = 4 << 20
    loader = Unloader()                                 # 載入也用同一種範圍（window）

    class Mod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ws = torch.nn.ParameterList([torch.nn.Parameter(rnd((512, 1024 + 8 * i), torch.bfloat16), requires_grad=False)
                                              for i in range(6)])
            self.register_buffer("buf", rnd((1024, 1024), torch.float32))
            self.small = torch.nn.Parameter(rnd((64, 64), torch.float32), requires_grad=False)   # < 1 MB：照原本

    m = Mod()
    ref = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    b0 = mv._STATE["pin_bytes"]
    u.run(lambda: m.to("cpu"))
    sd = m.state_dict()
    check("pin: unload bytes identical", all(torch.equal(sd[k], ref[k]) for k in ref))
    check("pin: all tensors pinned (small ones too)", all(m.ws[i].is_pinned() for i in range(6)) and m.buf.is_pinned()
          and m.small.is_pinned())
    check("pin: one block allocated", mv._STATE["pin_blocks"] == 1 and mv._STATE["pin_bytes"] > b0,
          "%.1f MB" % (mv._STATE["pin_bytes"] / 2 ** 20))
    check("pin: separate storages", len({m.ws[i].untyped_storage().data_ptr() for i in range(6)}) == 6)
    try:
        import tempfile
        from safetensors.torch import save_file
        save_file({"a": m.ws[0].detach(), "b": m.ws[1].detach()}, os.path.join(tempfile.mkdtemp(), "x.safetensors"))
        check("pin: safetensors can save two slots", True)
    except ImportError:
        print("  (safetensors not installed: skipped)")
    loader.run(lambda: m.to(dev))
    torch.cuda.synchronize()
    sd = m.state_dict()
    check("pin: load bytes identical", all(torch.equal(sd[k].cpu(), ref[k]) for k in ref))
    check("pin: loads recorded", mv._STATE["pin_load_n"] >= 8, str(mv._STATE["pin_load_n"]))
    r0, c0 = mv._STATE["pin_reuse_n"], mv._STATE["pin_copy_n"]
    with torch.no_grad():
        m.ws[0].mul_(2)                                   # 原地改
    ref["ws.0"] = ref["ws.0"] * 2
    m.ws[1].data = m.ws[1].data.clone()                   # 換 .data（同樣的值、不同的位址）
    u.run(lambda: m.to("cpu"))
    sd = m.state_dict()
    check("pin: second unload bytes identical (one changed in place)", all(torch.equal(sd[k], ref[k]) for k in ref))
    check("pin: unchanged ones not copied, changed ones copied",
          mv._STATE["pin_reuse_n"] - r0 == 6 and mv._STATE["pin_copy_n"] - c0 == 2,
          "reuse %d copy %d" % (mv._STATE["pin_reuse_n"] - r0, mv._STATE["pin_copy_n"] - c0))
    check("pin: still one block", mv._STATE["pin_blocks"] == 1)
    # 每次載入都換成新的參數物件（像 kitchen 的 QuantizedTensor 在 detach 時 clone）：照模組的位置複製回同一個 slot
    loader.run(lambda: m.to(dev))
    with torch.no_grad():
        for i in range(6):
            m.ws[i] = torch.nn.Parameter(m.ws[i].detach().clone(), requires_grad=False)
    nb, c0 = mv._STATE["pin_blocks_total"], mv._STATE["pin_copy_n"]
    u.run(lambda: m.to("cpu"))
    sd = m.state_dict()
    check("pin: new parameter objects -> copied into the same slots, no new block",
          mv._STATE["pin_blocks_total"] == nb and mv._STATE["pin_copy_n"] - c0 == 6 and all(torch.equal(sd[k], ref[k]) for k in ref),
          "blocks %d -> %d, copies %d" % (nb, mv._STATE["pin_blocks_total"], mv._STATE["pin_copy_n"] - c0))
    # kitchen 的內部 tensor 那種：plain tensor 掛在物件上，自己呼叫 .to
    holder = types.SimpleNamespace(q=None)
    q_cpu = m.ws[2].detach()
    loader.run(lambda: setattr(holder, "q", q_cpu.to(dev)))
    r0 = mv._STATE["pin_reuse_n"]
    back = u.run(lambda: holder.q.to("cpu"))
    check("pin: plain tensor round trip not copied", mv._STATE["pin_reuse_n"] - r0 == 1 and torch.equal(back, q_cpu)
          and back.data_ptr() == q_cpu.data_ptr())
    del holder, back, q_cpu
    # 小的總量：不用 pinned
    tiny = torch.nn.Linear(512, 512).to(dev)
    nb = mv._STATE["pin_blocks"]
    u.run(lambda: tiny.to("cpu"))
    check("pin: below PIN_MIN no new block", mv._STATE["pin_blocks"] == nb and not tiny.weight.is_pinned())
    # inference mode（ComfyUI 在裡面載入）：沒有版本計數，看 ModelPatcher 的 backup
    class FakePatcher:
        def __init__(self):
            self.backup = {}

        def run(self, fn):
            return fn()

    mv.patch(torch, [(FakePatcher, "run")])
    fp = FakePatcher()
    m2 = Mod()
    ref2 = {k: v.detach().cpu().clone() for k, v in m2.state_dict().items()}
    with torch.inference_mode():
        fp.run(lambda: m2.to("cpu"))
        fp.run(lambda: m2.to(dev))
        r0, c0 = mv._STATE["pin_reuse_n"], mv._STATE["pin_copy_n"]
        fp.run(lambda: m2.to("cpu"))
        ok_clean = mv._STATE["pin_reuse_n"] - r0 == 8 and mv._STATE["pin_copy_n"] - c0 == 0
        fp.run(lambda: m2.to(dev))
        fp.backup["w"] = 1                                # 套了 patch 的模型：一律複製
        r1, c1 = mv._STATE["pin_reuse_n"], mv._STATE["pin_copy_n"]
        fp.run(lambda: m2.to("cpu"))
        ok_patched = mv._STATE["pin_reuse_n"] - r1 == 0 and mv._STATE["pin_copy_n"] - c1 == 8
    sd2 = m2.state_dict()
    check("pin (inference mode): no backup -> not copied", ok_clean)
    check("pin (inference mode): with backup -> copied", ok_patched)
    check("pin (inference mode): bytes identical", all(torch.equal(sd2[k], ref2[k]) for k in ref2))
    del m2, sd2
    kitchen_and_ggml(mv, dev, rnd, FakePatcher, fp)
    low_memory(mv, dev, Mod, u, loader, orig_to)
    # 丟掉模型：那塊 pinned 釋放
    del m, sd, tiny
    gc.collect()
    check("pin: block released after the model is dropped", mv._STATE["pin_blocks"] == 0 and mv._STATE["pin_bytes"] == b0,
          "%d blocks %.1f MB" % (mv._STATE["pin_blocks"], mv._STATE["pin_bytes"] / 2 ** 20))
    mv.PIN_MIN = pin_min
    print("pin state:", {k: mv._STATE[k] for k in ("pin_blocks_total", "pin_register_s", "pin_reuse_n", "pin_copy_n",
                                                    "pin_load_n", "pin_failed")})

    if "--bench" in sys.argv:
        GB = float(1 << 30)
        n, cnt = 13 << 20, 300

        class Big(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.ws = torch.nn.ParameterList([torch.nn.Parameter(torch.empty(n, dtype=torch.uint8, device=dev),
                                                                     requires_grad=False) for _ in range(cnt)])
        for k in range(3):
            for name, fn in (("Module.to('cpu') original", lambda b: b.to("cpu")),
                             ("Module.to('cpu') in window", lambda b: u.run(lambda: b.to("cpu"))),
                             ("per-tensor .to('cpu') in window", lambda b: u.run(lambda: [w.to("cpu") for w in b.ws]))):
                b = Big()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn(b)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                print("bench round %d %-28s %.2f s  %.2f GB/s" % (k, name, dt, n * cnt / GB / dt), flush=True)
                del b
                torch.cuda.empty_cache()
        for k in range(2):
            b = Big()
            for name, fn in (("pinned: first unload", lambda: u.run(lambda: b.to("cpu"))),
                             ("pinned: load", lambda: loader.run(lambda: b.to(dev))),
                             ("pinned: unload, unchanged", lambda: u.run(lambda: b.to("cpu"))),
                             ("pinned: load again", lambda: loader.run(lambda: b.to(dev)))):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                print("bench round %d %-28s %.2f s  %.2f GB/s" % (k, name, dt, n * cnt / GB / dt), flush=True)
            del b
            gc.collect()
            torch.cuda.empty_cache()

    print("FAILS:", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
