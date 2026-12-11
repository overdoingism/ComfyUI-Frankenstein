# test_vram_budget.py - frankenstein_comfy.vram_budget 的檢查（CPU，不需要 ComfyUI 與 GPU）：
#   - patch() 之後，只有在 free_memory 執行期間 get_free_memory 才改用「min(HIP 的 free, DXGI 的 free)＋torch 快取」；
#     其他時候、其他裝置、DXGI 讀不到時都和原本相同；torch_free_too 的回傳形式不變。
#   - 有 DXGI（Windows）時，find_adapter／dxgi_free 讀得到數字（只印出來，不判斷）。
# 本檔由 Claude（AI）撰寫，2026-12-04。用法：python -B tests\test_vram_budget.py
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GB = 1 << 30
fails = 0


def check(name, ok, detail=""):
    global fails
    print("%-64s %s %s" % (name, "OK" if ok else "FAIL", detail))
    if not ok:
        fails += 1


class Dev:
    def __init__(self, type_, index=None):
        self.type, self.index = type_, index


def fake_mm(hip_free, torch_free):
    mm = types.SimpleNamespace()
    mm.get_torch_device = lambda: Dev("cuda", 0)
    mm.seen = []

    def get_free_memory(dev=None, torch_free_too=False):
        total = hip_free + torch_free
        return (total, torch_free) if torch_free_too else total

    def free_memory(memory_required, device, keep_loaded=[]):
        # 和 ComfyUI 一樣在模組內以全域名稱呼叫（這裡經 mm 取，等同模組全域在呼叫時查找）
        mm.seen.append(mm.get_free_memory(device))
        mm.seen.append(mm.get_free_memory(device, torch_free_too=True))
        mm.seen.append(mm.get_free_memory(Dev("cpu")))
        mm.seen.append(mm.get_free_memory(Dev("cuda", 1)))
        mm.seen.append(mm.get_free_memory(None))
        return ["unloaded"]

    mm.get_free_memory = get_free_memory
    mm.free_memory = free_memory
    return mm


def main():
    pkg = types.ModuleType("cfk")                  # 不執行 __init__.py（那是 ComfyUI 的進入點）
    pkg.__path__ = [ROOT]
    sys.modules["cfk"] = pkg
    from cfk.frankenstein_comfy import vram_budget as vb

    real = {"v": 7 * GB}
    mm = fake_mm(hip_free=11 * GB, torch_free=1 * GB)
    vb.patch(mm, 0, lambda: real["v"])
    check("outside free_memory: unchanged", mm.get_free_memory(Dev("cuda", 0)) == 12 * GB)
    check("outside free_memory: tuple unchanged", mm.get_free_memory(Dev("cuda", 0), True) == (12 * GB, 1 * GB))
    r = mm.free_memory(5 * GB, Dev("cuda", 0))
    check("free_memory returns the original result", r == ["unloaded"])
    check("inside: min(hip, dxgi) + torch cache", mm.seen[0] == 8 * GB, mm.seen[0] / GB)
    check("inside: tuple form", mm.seen[1] == (8 * GB, 1 * GB), mm.seen[1])
    check("inside: cpu device unchanged", mm.seen[2] == 12 * GB)
    check("inside: other GPU unchanged", mm.seen[3] == 12 * GB)
    check("inside: dev=None uses the torch device", mm.seen[4] == 8 * GB, mm.seen[4] / GB)
    check("outside again: unchanged", mm.get_free_memory(Dev("cuda", 0)) == 12 * GB)
    mm.seen.clear()
    real["v"] = 20 * GB                            # DXGI 比 HIP 多：不調高
    mm.free_memory(5 * GB, Dev("cuda", 0))
    check("dxgi larger than hip: unchanged", mm.seen[0] == 12 * GB, mm.seen[0] / GB)
    mm.seen.clear()
    real["v"] = None                               # 讀不到：不修正
    mm.free_memory(5 * GB, Dev("cuda", 0))
    check("dxgi unavailable: unchanged", mm.seen[0] == 12 * GB)
    mm.seen.clear()
    real["v"] = 2 * GB

    def raising(*a, **k):
        raise RuntimeError("boom")
    mm2 = fake_mm(hip_free=11 * GB, torch_free=1 * GB)
    mm2.free_memory = raising
    vb.patch(mm2, 0, lambda: real["v"])
    try:
        mm2.free_memory(1, Dev("cuda", 0))
    except RuntimeError:
        pass
    check("exception inside free_memory: flag reset", mm2.get_free_memory(Dev("cuda", 0)) == 12 * GB)
    check("lowered counter", vb._STATE["lowered"] >= 3, vb._STATE["lowered"])

    if sys.platform == "win32":
        try:
            import torch
            total = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 32 * GB
        except Exception:
            total = 32 * GB
        a3, desc = vb.find_adapter(total)
        if a3 is not None:
            vb._A3 = a3
            print("DXGI adapter: %s, free now %.2f GB" % (desc, (vb.dxgi_free() or 0) / GB))
        else:
            print("DXGI adapter not found:", desc)
    print("FAILED %d" % fails if fails else "ALL OK")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
