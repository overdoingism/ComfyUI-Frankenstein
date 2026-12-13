# test_vram_budget.py - frankenstein_comfy.vram_budget 的檢查（CPU，不需要 ComfyUI 與 GPU）：
#   - patch() 之後，只有在 free_memory 執行期間 get_free_memory 才改用「min(HIP 的 free, DXGI 的 free)＋torch 快取」；
#     其他時候、其他裝置、DXGI 讀不到時都和原本相同；torch_free_too 的回傳形式不變。
#   - 配接器的選法（pick_adapter：先比 PCI 位址，對不到才用顯存大小，而且只能有一個；2026-12-12）。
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

    # 配接器的選法（2026-12-12）：先比 PCI 位址，對不到才用顯存大小，而且只能有一個
    r9700 = {"name": "R9700", "mem": 32 * GB, "pci": (0x12, 0)}
    r9700b = {"name": "R9700 #2", "mem": 32 * GB, "pci": (0x2a, 0)}
    rx9070 = {"name": "RX 9070", "mem": 16 * GB, "pci": (0x03, 0)}
    igpu = {"name": "iGPU", "mem": 512 << 20, "pci": (0x30, 0)}
    nopci = {"name": "R9700 (no PCI)", "mem": 32 * GB, "pci": None}
    check("pick: PCI match among two identical cards", vb.pick_adapter([r9700, r9700b], 32 * GB, (0x2a, 0)) == (1, "PCI 2a:00"))
    check("pick: two identical cards, no PCI from torch -> refuse", vb.pick_adapter([r9700, r9700b], 32 * GB)[0] is None)
    check("pick: two identical cards, PCI matches none -> refuse", vb.pick_adapter([r9700, r9700b], 32 * GB, (0x40, 0))[0] is None)
    check("pick: one card of that size, no PCI -> memory size", vb.pick_adapter([igpu, r9700, rx9070], 32 * GB) == (1, "memory size"))
    check("pick: PCI unreadable on Windows side -> memory size", vb.pick_adapter([igpu, nopci], 32 * GB, (0x12, 0)) == (1, "memory size"))
    check("pick: PCI picks the smaller card", vb.pick_adapter([r9700, rx9070], 16 * GB, (0x03, 0)) == (1, "PCI 03:00"))
    check("pick: no card of that size -> refuse", vb.pick_adapter([igpu], 32 * GB)[0] is None)
    check("torch_pci", vb.torch_pci(types.SimpleNamespace(pci_bus_id=18, pci_device_id=0)) == (18, 0)
          and vb.torch_pci(types.SimpleNamespace()) is None)

    if sys.platform == "win32":
        pci = None
        try:
            import torch
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                total, pci = props.total_memory, vb.torch_pci(props)
            else:
                total = 32 * GB
        except Exception:
            total = 32 * GB
        a3, desc = vb.find_adapter(total, pci)
        if a3 is not None:
            vb._A3 = a3
            print("DXGI adapter: %s, free now %.2f GB" % (desc, (vb.dxgi_free() or 0) / GB))
        else:
            print("DXGI adapter not found:", desc)
    print("FAILED %d" % fails if fails else "ALL OK")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
