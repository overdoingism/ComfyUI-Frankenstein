# SPDX-License-Identifier: GPL-3.0-only
# （2026-12-07 從 ComfyUI-Frankenstein 搬來：本檔 patch ComfyUI 的程式，和 ComfyUI 用同一個授權；LICENSE）
#
# vram_budget.py - Windows／ROCm：ComfyUI 決定要卸載多少模型時，空閒顯存改用 WDDM 實際給這個程序的量（DXGI）
# 本檔由 Claude（AI）撰寫，2026-12-04（MiniMax H3 換提示詞時，載入文字編碼器前多卸，
# 不要讓文字編碼時顯存換頁）。
#
# 問題：ComfyUI 的 get_free_memory＝torch.cuda.mem_get_info 的 free＋torch 快取裡沒在用的量。Windows 的 HIP（PAL 後端）
#   - 會把釋放的記憶體留在自己的資源快取（預設最多顯存的 1/8，R9700 約 4 GB；HIP 的旗標 GPU_RESOURCE_CACHE_SIZE），
#     hipMemGetInfo 把這些算成空閒，WDDM 卻仍算這個程序的用量；快取只在配置失敗時才清，而 WDDM 下配置不會失敗
#     （超過就換頁到系統記憶體），所以一直留著；
#   - 也不扣其他程序（例如同一張卡上的 llama-server）用掉的量。
#   結果 ComfyUI 以為比實際多了好幾 GB，卸得不夠，算到一半顯存被換頁（h3 換提示詞時文字編碼 4.5 s → 13～44 s）。
# 做法：只在 comfy.model_management.free_memory（決定卸載多少）執行期間，get_free_memory 的「裝置空閒」改成
#   min(hipMemGetInfo 的 free, DXGI 的 Budget − CurrentUsage)，torch 快取的部分照舊。其他呼叫（取樣的分批、VAE 的分塊、
#   載入時能放多少在 GPU 上）完全不變，所以運算的形狀與數值不變，只差卸載的多寡。
# DXGI：IDXGIAdapter3::QueryVideoMemoryInfo（本程序、local 區段），以 ctypes 直接呼叫 COM 的 vtable。
# 配接器（2026-12-12 起；一台可能不只一張卡）：從 ComfyUI 用的裝置取 torch 的 PCI 位址（pci_bus_id、pci_device_id），
#   和每個 AMD 配接器的 PCI 位址（由它的 LUID 經 D3DKMTOpenAdapterFromLuid＋D3DKMTQueryAdapterInfo 的
#   KMTQAITYPE_ADAPTERADDRESS 取得）對。對不到時才退回「dedicated 顯存和 torch 回報的總量差 10% 以內」，
#   而且這樣的配接器只能有一個（例如兩張同型號的卡就分不出來）；都不行就不裝。
# 開關：環境變數 FRANKEN_VRAM_BUDGET=0（載入時讀一次）。
import contextlib
import ctypes
import logging
import sys
import threading
import uuid

GB = 1 << 30
_tl = threading.local()
_STATE = {"installed": False, "reason": "not installed", "adapter": None, "match": None, "dev_index": None,
          "calls": 0, "lowered": 0, "max_gap_gb": 0.0, "last": None}
_A3 = None


class _LUID(ctypes.Structure):
    _fields_ = [("Low", ctypes.c_uint32), ("High", ctypes.c_int32)]


class _DESC1(ctypes.Structure):
    _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", ctypes.c_uint), ("DeviceId", ctypes.c_uint),
                ("SubSysId", ctypes.c_uint), ("Revision", ctypes.c_uint), ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t), ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", _LUID), ("Flags", ctypes.c_uint)]


class _VMI(ctypes.Structure):
    _fields_ = [("Budget", ctypes.c_uint64), ("CurrentUsage", ctypes.c_uint64),
                ("AvailableForReservation", ctypes.c_uint64), ("CurrentReservation", ctypes.c_uint64)]


class _GUID(ctypes.Structure):
    _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16), ("d", ctypes.c_ubyte * 8)]


def _guid(s):
    u = uuid.UUID(s)
    g = _GUID()
    g.a, g.b, g.c = u.fields[0], u.fields[1], u.fields[2]
    for i, x in enumerate(u.bytes[8:]):
        g.d[i] = x
    return g


_IID_FACTORY1 = "770aae78-f26f-4dba-a829-253c83d1b387"
_IID_ADAPTER3 = "645967a4-1392-4310-a798-8053ce3e93fd"


def _vcall(obj, index, *args):
    """COM 的 vtable 呼叫（回傳 HRESULT）：obj 是介面指標（c_void_p），指標參數用 c_void_p 傳。"""
    vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.c_void_p))
    fp = ctypes.cast(vtbl[0], ctypes.POINTER(ctypes.c_void_p))[index]
    fn = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *[type(a) for a in args])(fp)
    return fn(obj, *args)


def _ref(x):
    return ctypes.c_void_p(ctypes.addressof(x))


class _OPENFROMLUID(ctypes.Structure):          # D3DKMT_OPENADAPTERFROMLUID
    _fields_ = [("AdapterLuid", _LUID), ("hAdapter", ctypes.c_uint)]


class _QUERYINFO(ctypes.Structure):             # D3DKMT_QUERYADAPTERINFO
    _fields_ = [("hAdapter", ctypes.c_uint), ("Type", ctypes.c_int), ("pPrivateDriverData", ctypes.c_void_p),
                ("PrivateDriverDataSize", ctypes.c_uint)]


class _ADDRESS(ctypes.Structure):               # D3DKMT_ADAPTERADDRESS
    _fields_ = [("BusNumber", ctypes.c_uint), ("DeviceNumber", ctypes.c_uint), ("FunctionNumber", ctypes.c_uint)]


_KMTQAITYPE_ADAPTERADDRESS = 6


def _pci_of(luid):
    """配接器（LUID）的 PCI 位址 (bus, device)；讀不到回傳 None。"""
    try:
        gdi = ctypes.windll.gdi32
        o = _OPENFROMLUID()
        o.AdapterLuid.Low, o.AdapterLuid.High = luid.Low, luid.High
        if gdi.D3DKMTOpenAdapterFromLuid(ctypes.byref(o)) != 0:
            return None
        try:
            addr = _ADDRESS()
            q = _QUERYINFO(o.hAdapter, _KMTQAITYPE_ADAPTERADDRESS, ctypes.addressof(addr), ctypes.sizeof(addr))
            if gdi.D3DKMTQueryAdapterInfo(ctypes.byref(q)) != 0:
                return None
            return (int(addr.BusNumber), int(addr.DeviceNumber))
        finally:
            c = ctypes.c_uint(o.hAdapter)                       # D3DKMT_CLOSEADAPTER 只有 hAdapter 一欄
            gdi.D3DKMTCloseAdapter(ctypes.byref(c))
    except (AttributeError, OSError):
        return None


def pick_adapter(cands, total_bytes, pci=None):
    """cands：[{"name", "mem", "pci"}…]（AMD 的配接器）→ (cands 的索引, 怎麼對到的) 或 (None, 原因)。
    先比 PCI 位址；對不到時，dedicated 顯存和 total_bytes 差 10% 以內的只有一個才用它。"""
    if pci is not None:
        hit = [i for i, c in enumerate(cands) if c.get("pci") == pci]
        if len(hit) == 1:
            return hit[0], "PCI %02x:%02x" % pci
    near = [i for i, c in enumerate(cands) if abs(c["mem"] - total_bytes) <= total_bytes * 0.1]
    if len(near) == 1:
        return near[0], "memory size"
    if not near:
        return None, "no AMD DXGI adapter with ~%.1f GB dedicated memory" % (total_bytes / GB)
    return None, "%d AMD DXGI adapters with ~%.1f GB and no PCI match; cannot tell which one ComfyUI uses" % (
        len(near), total_bytes / GB)


def find_adapter(total_bytes, pci=None):
    """ComfyUI 用的卡的 DXGI 配接器 → (IDXGIAdapter3, 描述) 或 (None, 原因)。pci＝torch 給的 (bus, device)。"""
    f = ctypes.c_void_p()
    iid = _guid(_IID_FACTORY1)
    if ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(f)) != 0:
        return None, "CreateDXGIFactory1 failed"
    cands, ptrs, seen = [], [], set()
    i = 0
    while True:
        a = ctypes.c_void_p()
        if _vcall(f, 12, ctypes.c_uint(i), _ref(a)) != 0:          # IDXGIFactory1::EnumAdapters1
            break
        d = _DESC1()
        if _vcall(a, 10, _ref(d)) == 0 and d.VendorId == 0x1002:    # IDXGIAdapter1::GetDesc1
            key = (d.AdapterLuid.Low, d.AdapterLuid.High)
            if key not in seen:
                seen.add(key)
                cands.append({"name": d.Description, "mem": int(d.DedicatedVideoMemory), "pci": _pci_of(d.AdapterLuid)})
                ptrs.append(a)
        i += 1
    k, how = pick_adapter(cands, total_bytes, pci)
    if k is None:
        return None, how
    a3 = ctypes.c_void_p()
    g3 = _guid(_IID_ADAPTER3)
    if _vcall(ptrs[k], 0, _ref(g3), _ref(a3)) != 0:                 # QueryInterface → IDXGIAdapter3
        return None, "IDXGIAdapter3 not available"
    _STATE["match"] = how
    return a3, "%s (%s)" % (cands[k]["name"], how)


def torch_pci(props):
    """torch 的裝置資料 → (bus, device)；沒有這兩欄時回傳 None。"""
    bus, dev = getattr(props, "pci_bus_id", None), getattr(props, "pci_device_id", None)
    if bus is None or dev is None:
        return None
    return (int(bus), int(dev))


def dxgi_free():
    """本程序在該配接器 local 區段的 Budget − CurrentUsage（bytes，不小於 0）；失敗回傳 None。"""
    v = _VMI()
    if _A3 is None or _vcall(_A3, 14, ctypes.c_uint(0), ctypes.c_int(0), _ref(v)) != 0:   # QueryVideoMemoryInfo
        return None
    return max(0, int(v.Budget) - int(v.CurrentUsage))


def install():
    """裝上補丁；成功回傳 True。"""
    global _A3
    if sys.platform != "win32":
        _STATE["reason"] = "not Windows"
        return False
    import torch
    import comfy.model_management as mm
    if not getattr(torch.version, "hip", None):
        _STATE["reason"] = "not a ROCm build of PyTorch"
        return False
    dev = mm.get_torch_device()
    if getattr(dev, "type", None) != "cuda":
        _STATE["reason"] = "torch device is %s" % dev
        return False
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    a3, desc = find_adapter(props.total_memory, torch_pci(props))
    if a3 is None:
        _STATE["reason"] = desc
        return False
    _A3 = a3
    if dxgi_free() is None:
        _STATE["reason"] = "QueryVideoMemoryInfo failed"
        return False
    patch(mm, idx, dxgi_free)
    _STATE.update(installed=True, reason="", adapter=desc, dev_index=idx)
    logging.info("[Frankenstein] VRAM budget: model unloading uses the DXGI budget of %s (FRANKEN_VRAM_BUDGET=0 turns it off)",
                 desc)
    return True


def patch(mm, idx, real_free):
    """把 mm（comfy.model_management）的 free_memory／get_free_memory 換掉：free_memory 執行期間，裝置 idx 的空閒
    顯存＝min(原本扣掉 torch 快取的部分, real_free())＋torch 快取的部分。real_free() 回傳 bytes 或 None（不修正）。"""
    orig_gfm = mm.get_free_memory
    orig_free = mm.free_memory

    def get_free_memory(dev=None, torch_free_too=False):
        if not getattr(_tl, "active", 0):
            return orig_gfm(dev, torch_free_too)
        d = mm.get_torch_device() if dev is None else dev
        if getattr(d, "type", None) != "cuda" or (d.index if d.index is not None else idx) != idx:
            return orig_gfm(dev, torch_free_too)
        total, tfree = orig_gfm(d, True)
        real = real_free()
        _STATE["calls"] += 1
        if real is not None and total - tfree > real:
            gap = total - tfree - real
            _STATE["lowered"] += 1
            _STATE["max_gap_gb"] = max(_STATE["max_gap_gb"], gap / GB)
            _STATE["last"] = {"hip_free_gb": round((total - tfree) / GB, 2), "dxgi_free_gb": round(real / GB, 2),
                              "torch_cache_free_gb": round(tfree / GB, 2)}
            total = real + tfree
        return (total, tfree) if torch_free_too else total

    def free_memory(*args, **kwargs):
        _tl.active = getattr(_tl, "active", 0) + 1
        try:
            return orig_free(*args, **kwargs)
        finally:
            _tl.active -= 1

    get_free_memory.__wrapped__ = orig_gfm
    free_memory.__wrapped__ = orig_free
    mm.get_free_memory = get_free_memory
    mm.free_memory = free_memory


def installed():
    return _STATE["installed"]


@contextlib.contextmanager
def scope():
    """這段期間（同一個執行緒）get_free_memory 也用 DXGI 修正過的空閒量，和 free_memory 執行期間相同
    （2026-12-05：te_stream 在載入文字編碼器的 load_models_gpu 期間用，讓「能放多少在卡上」也用實際的預算）。"""
    _tl.active = getattr(_tl, "active", 0) + 1
    try:
        yield
    finally:
        _tl.active -= 1


# ---------------------------------------------------------------- 控制面的區段（只有狀態）

_ENABLED = True


def section_status():
    if _STATE["installed"]:
        text = "on (%s) — free_memory checks: %d, lowered: %d, largest gap %.2f GB" % (
            _STATE["adapter"], _STATE["calls"], _STATE["lowered"], _STATE["max_gap_gb"])
    elif not _ENABLED:
        text = "off (FRANKEN_VRAM_BUDGET=0)"
    else:
        text = "not installed (%s)" % _STATE["reason"]
    st = {k: _STATE[k] for k in ("installed", "adapter", "match", "calls", "lowered", "max_gap_gb", "last")}
    real = dxgi_free() if _STATE["installed"] else None
    if real is not None:
        st["dxgi_free_gb_now"] = round(real / GB, 2)
    # HIP 的資源快取（已釋放的記憶體）：環境變數 GPU_RESOURCE_CACHE_SIZE（MiB）在啟動前設才有效；預設＝顯存的 1/8
    import os
    rc = os.environ.get("GPU_RESOURCE_CACHE_SIZE")
    st["GPU_RESOURCE_CACHE_SIZE"] = rc
    rows = [["VRAM budget", text],
            ["HIP resource cache", "GPU_RESOURCE_CACHE_SIZE=%s MiB" % rc if rc is not None else
             "default (1/8 of VRAM); GPU_RESOURCE_CACHE_SIZE=0 before start returns freed memory to Windows"]]
    return {"features": {"vram_budget": _STATE["installed"]}, "vram_budget": st, "rows": rows}


def register(enabled=True):
    global _ENABLED
    _ENABLED = bool(enabled)
    from .control import registry
    registry().SECTIONS["vram_budget"] = {
        "title": "VRAM budget for model unloading (Windows)", "order": 40, "plugin": "ComfyUI-Frankenstein-Patches",
        "fields": [],
        "note": ("Model unloading uses the free VRAM that Windows actually grants this process (DXGI), not HIP's "
                 "figure, which counts HIP's cache of freed memory and other processes as free. Computation is "
                 "unchanged. Environment variable FRANKEN_VRAM_BUDGET=0 turns it off (read at startup)."),
        "status": section_status,
    }
    return True
