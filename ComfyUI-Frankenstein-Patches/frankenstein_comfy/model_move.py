# SPDX-License-Identifier: GPL-3.0-only
# （2026-12-07 從 ComfyUI-Frankenstein 搬來：本檔 patch ComfyUI 的程式，和 ComfyUI 用同一個授權；LICENSE）
#
# model_move.py - Windows：卸載模型（GPU→CPU）時，目的地的一般記憶體先由幾個執行緒預先觸碰，再複製
# 本檔由 Claude（AI）撰寫，2026-12-04。
#
# 問題：ComfyUI 卸載模型是 Module.to("cpu")：每個權重 g.to("cpu") 都新配置一般記憶體，再由 HIP 把資料寫進去。
#   這塊記憶體第一次被寫時，Windows 要逐頁處理 page fault（配實體頁、清零），而 HIP 的複製在呼叫的執行緒上單執行緒地
#   寫，於是 page fault 全部串在複製裡：13 MB 的權重複製到新記憶體只有約 2.8 GB/s，複製到寫過的記憶體約 7.2 GB/s。
#   ComfyUI 裡 h3 的文字編碼器（13.2 GB）每次卸載 6.0 s（2.2 GB/s），VAE（4.9 GB）1.9 s。
#   改 HIP 的旗標（GPU_PINNED_MIN_XFER_SIZE，讓 13 MB 也走臨時 pin 的路徑）沒有幫助。
# 做法：只在 ComfyUI 卸載模型的期間（LoadedModel.model_unload、ModelPatcher.partially_unload／unpatch_model／detach
#   執行中、而且是同一個執行緒），torch.Tensor.to 對「一般的 GPU tensor 搬到 CPU、不換型別」改成：
#   torch.empty（同形狀、同型別、連續）→ 幾個執行緒每 4 KB 寫一個位元組（page fault 分散到多個執行緒）→ copy_。
#   結果和 t.to("cpu") 的位元組、形狀、型別、strides、裝置都相同（只是複製的目的地事先觸碰過），所以預設開。
#   其他情況（有自己的 __torch_dispatch__ 的 tensor 子類別、非連續、要換型別、non_blocking、requires_grad 且在記錄梯度、
#   小於 1 MB、有 torch function mode）照原本的 Tensor.to。只在 Python 層覆寫方法的子類別（GGUF 的 GGMLTensor）在一般的
#   別名上做、結果換回原本的類別（2026-12-10 晚）。kitchen 的 QuantizedTensor 搬裝置時對內部的 qdata 呼叫 .to，所以 qdata 也走這條路。
#   卸載期間的 Module.to("cpu") 先照 nn.Module._apply 的順序把要搬的 tensor 的目的地全部配好、依序交給執行緒池觸碰，
#   再照原本的 Module.to 搬：Tensor.to 拿到事先配好的目的地，觸碰和複製重疊（配的總量和搬完的結果相同，不多佔記憶體）。
#   torch.Tensor.to 與 torch.nn.Module.to 只在卸載期間換掉（第一個進入時換、最後一個離開時還原），平常的呼叫完全不經過這裡。
# 開關：環境變數 FRANKEN_MODEL_MOVE=0（載入時讀一次）。
#
# pinned 主記憶體（2026-12-10）：卸下的大模型放在一大塊 pinned（cudaHostRegister）的主記憶體。
#   一般主記憶體的 GPU→CPU 約 3～8 GB/s、CPU→GPU 約 5.5 GB/s；pinned 的 14 與 8.5 GB/s。
#   - 卸載（Module.to("cpu")）：這次要搬的 GPU tensor（每個至少 1 MB）合計至少 PIN_MIN 時，配一塊剛好放得下的一般記憶體、
#     註冊成 pinned，每個 tensor 一個 slot（torch.frombuffer：各自的 storage，所以存檔、共用檢查都和一般的 tensor 相同），
#     GPU 的資料複製進去。之後模型在 GPU 上時 slot 也留著。
#   - 載入（Module.to("cuda") 等，ComfyUI 載入模型的範圍內）：來源是 slot 的 tensor 改成 non_blocking 的複製，
#     並記下「GPU 上的這個 tensor 來自哪個 slot」與它的版本計數。
#   - 下次卸載：同一個 tensor、位址與版本計數都沒變（GPU 上沒有被改過）→ 直接交回 slot，不複製；改過的複製回同一個 slot。
#     ComfyUI 在 inference mode 裡載入，那時產生的 tensor 沒有版本計數：這種 tensor 只在「這次搬移的 ModelPatcher 沒有套任何
#     權重 patch（backup 是空的，例如文字編碼器、VAE）」時才不複製；套了 LoRA 等 patch 的模型一律複製回去。
#   - slot 也依「模組、參數名稱、內部欄位」記著：comfy-kitchen 的 QuantizedTensor 每次搬移都換成新的內部 tensor（detach 時
#     clone），認不出「同一個 tensor」，但模組還是同一個，下次卸載複製回同一個 slot，不再配新的。
#   - comfy-kitchen 的 QuantizedTensor（2026-12-10 晚）：PyTorch 搬 tensor 子類別的參數時一律 swap，過程中
#     nn.Parameter(...) 會呼叫 detach，kitchen 的 detach 除了 qdata 的別名，還把 scale、block_scale 等欄位 clone 一份。
#     所以 CPU 那份的欄位每次卸載都是新配的一般記憶體（不在 pinned 裡），GPU 那份也都是新的 tensor，認不出沒改過。
#     卸載、載入的範圍內，這個 clone 的對象是這次剛搬好的 tensor（卸載：剛交回的 slot；載入：剛從 slot 搬上去的）、
#     而且呼叫鏈是 kitchen 的 detach → _copy_with → Params.clone 時，改成回傳別名（和 PyTorch 本身 detach 的語意相同：
#     不複製資料；被 clone 的那份馬上就被丟掉）。對不上的 clone 照原本。載入範圍結束時，掃這次搬上 GPU 的模組裡的
#     QuantizedTensor：內部 tensor 和這次從 slot 搬上去的是同一塊記憶體、模組的同一個位置對到同一個 slot 的，記下來
#     （和一般的 tensor 一樣，下次卸載沒改過就交回 slot）。
#   - 模組被丟掉（weakref 失效）、slot 都釋放時才取消註冊、釋放這塊記憶體（weakref.finalize）。
#   - 部分卸載（ModelPatcher.partially_unload，一個模組一次地搬）：每個模組至少 PIN_MIN_PART 就各配一小塊（2026-12-10 晚；
#     之前不到 PIN_MIN 都不用 pinned，GGUF 的 GGMLTensor 也不經這裡）。
#   - 小於 MIN_BYTES 的 tensor（norm、bias、縮放）也放進同一塊（2026-12-10 晚）：原本每個都是一次同步的複製（MiniMax H3 換三次
#     提示詞的 session 共 7260 個、0.23 GB 就花了約 2 s）；放進 slot 之後和大的一樣，沒改過就不複製（同一個 session 剩 540 個、0.2 s）。
#   - 上限：pinned 的總量不超過主記憶體的 PIN_CAP_FRAC；超過、註冊失敗照上面原本的做法。
#   - 結果的位元組、形狀、型別都和原本相同；不同的是 CPU 那份是 pinned（is_pinned() 為 True）。
#   開關：FRANKEN_MODEL_PIN=0 關（載入時讀一次）。
#
# 主記憶體不夠時（2026-12-12）：要新配主記憶體之前（新的 pinned 塊、預先觸碰的目的地），看可用的主記憶體；配完之後低於
#   餘量就這次不 pin、也不預先觸碰，照 ComfyUI 原本的 .to("cpu")。餘量是 ComfyUI 的 RAM 餘量（--cache-ram 的第一個值，預設
#   主記憶體的 10%、夾在 2～10 GB；低於它時 ComfyUI 開始丟快取裡的模型），再夾在 6～9.6 GB（主記憶體小的機器至少留 6 GB）。已經有 slot 的（沒改過的交回、改過的複製回去）照舊：不用新的記憶體。
#   可用的主記憶體在吃緊時，預先觸碰要等 Windows 換頁騰出實體頁（4.85 GB 57 s），pinned 又讓那塊不能再被換出去。
import bisect
import ctypes
import logging
import os
import sys
import threading
import time
import weakref

PAGE = 4096
MIN_BYTES = 1 << 20          # 小於這個大小的照原本的路徑（page fault 少，分給執行緒不划算）
CHUNK = 2 << 20              # 每個執行緒至少分到這麼多位元組
BIG_CHUNK = 64 << 20         # Module.to 事先送出時，每件工作至少這麼多位元組
GB = float(1 << 30)
PIN_MIN = 256 << 20          # 一次卸載的總量不到這個大小就不用 pinned（小模型）
PIN_MIN_PART = 4 << 20       # 部分卸載（ModelPatcher.partially_unload，一個模組一次）時的門檻
PIN_ALIGN = 4096
SMALL_ALIGN = 256            # 小於 MIN_BYTES 的 slot 的對齊
PIN_CAP_FRAC = 0.35          # pinned 的總量不超過主記憶體的這個比例
HEADROOM_MIN = 6 << 30       # 新配主記憶體之後至少要留下的可用量（ComfyUI 的餘量比這小時用這個：32 GB 的機器它只有 3.2 GB）
HEADROOM_MAX = int(9.6 * (1 << 30))   # 至多留這麼多（ComfyUI 的餘量比這大時用這個）

_tl = threading.local()
_lock = threading.Lock()
_STATE = {"installed": False, "reason": "not installed", "workers": 0,
          "windows": 0, "fast_n": 0, "fast_bytes": 0, "fast_s": 0.0, "fallback_d2h_n": 0, "fallback_d2h_bytes": 0,
          "pre_n": 0, "pre_unused": 0, "resident_n": 0, "prep_s": 0.0, "alloc_s": 0.0, "wait_s": 0.0, "copy_s": 0.0,
          "fallback_s": 0.0, "last": None,
          "pin": False, "pin_cap": 0, "pin_bytes": 0, "pin_blocks": 0, "pin_blocks_total": 0, "pin_register_s": 0.0,
          "pin_failed": 0, "pin_reuse_n": 0, "pin_reuse_bytes": 0, "pin_copy_n": 0, "pin_copy_bytes": 0, "pin_copy_s": 0.0,
          "pin_load_n": 0, "pin_load_bytes": 0, "pin_alias_n": 0, "pin_alias_bytes": 0, "pin_clone_n": 0,
          "pin_record_n": 0, "ram_total": 0, "short_n": 0, "short_bytes": 0, "short_last": None}
_PMAP = {}                   # id(下次卸載時會看到的 tensor) → (weakref, 該 slot 的 CPU tensor, GPU 位址, 版本計數)
_BLOCKS = []                 # (位址, 大小)：註冊成 pinned 的大塊
_SLOTS = {}                  # (id(模組), 參數名稱, 內部欄位) → (模組的 weakref, slot 的 uint8 tensor)
_G = {"active": 0, "orig": None, "orig_mod_to": None, "tensor_own": None, "pool": None, "pool_ahead": None,
      "torch": None, "orig_clone": None, "clone_own": None, "kc_clone": None, "kc_detach": None}


def _workers():
    # 4 個：程序第一次用到的記憶體，4 個執行緒觸碰約 0.09 s/GB，比複製（約 0.15 s/GB）快；2 個勉強跟上，8 個以上反而
    # 拖慢複製（同一個程序的 page fault 互相競爭）。R9700 的機器 16 執行緒。
    return max(2, min(4, (os.cpu_count() or 4) // 2))


def _pool(ahead):
    """ahead＝True：Module.to 事先送出的工作；False：馬上要複製的。分成兩個執行緒池，馬上要的不必排在事先送出的
    （可能上百件）後面（12-04 實測：kitchen 的 block_scale 沒有事先配好時，每次卸載文字編碼器多等約 1 s）。"""
    key = "pool_ahead" if ahead else "pool"
    p = _G[key]
    if p is None:
        from concurrent.futures import ThreadPoolExecutor
        p = _G[key] = ThreadPoolExecutor(_workers(), thread_name_prefix="franken_prefault" + ("_ahead" if ahead else ""))
    return p


def _touch(u8, a, b, inference):
    # inference mode 是每個執行緒各自的：ComfyUI 在 inference mode 裡執行，目的地是 inference tensor，這裡要跟著
    with _G["torch"].inference_mode(inference):
        u8[a:b:PAGE].fill_(0)


class _WSEX(ctypes.Structure):                         # PSAPI_WORKING_SET_EX_INFORMATION
    _fields_ = [("VirtualAddress", ctypes.c_void_p), ("VirtualAttributes", ctypes.c_size_t)]


_QWS = {"fn": None, "proc": None}
SAMPLES = 8


def _resident(addr, n):
    """[addr, addr+n) 抽查 SAMPLES 頁，全都已在本程序的 working set（QueryWorkingSetEx 的 Valid）→ True。
    重複利用的記憶體（剛釋放又配到的）通常已經在 working set 裡，觸碰是多餘的；新的記憶體則不在。"""
    if _QWS["fn"] is None:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        fn = k32.K32QueryWorkingSetEx
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        fn.restype = ctypes.c_int
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        _QWS["proc"] = k32.GetCurrentProcess()
        _QWS["fn"] = fn
    arr = (_WSEX * SAMPLES)()
    for i in range(SAMPLES):
        arr[i].VirtualAddress = addr + (n - 1) * i // (SAMPLES - 1)
    if not _QWS["fn"](_QWS["proc"], ctypes.addressof(arr), ctypes.sizeof(arr)):
        return False
    return all(arr[i].VirtualAttributes & 1 for i in range(SAMPLES))


def _submit(u8, ahead=False):
    """u8：連續的 uint8 1-D CPU tensor。把「每 4 KB 寫一個 0」（之後會被複製蓋掉）切成幾段交給執行緒池，回傳 futures。
    ahead＝True（Module.to 事先送出、和前面的複製重疊）：每段至少 BIG_CHUNK，送出的次數少（送出的成本在主執行緒上）；
    否則（馬上要複製）：切給所有執行緒，每段至少 CHUNK。"""
    n = u8.numel()
    if _resident(u8.data_ptr(), n):
        _STATE["resident_n"] += 1
        return None
    if ahead:
        k = max(1, n // BIG_CHUNK)
    else:
        k = max(1, min(_STATE["workers"] or _workers(), n // CHUNK))
    step = -(-n // k)
    step = -(-step // PAGE) * PAGE                     # 每段的起點和 0 差 4 KB 的整數倍：每頁剛好碰一次
    inf = u8.is_inference()
    pool = _pool(ahead)
    return [pool.submit(_touch, u8, a, min(n, a + step), inf) for a in range(0, n, step)]


def _finish(u8, futs):
    if futs is None:                                   # 已經在 working set 裡：不用觸碰
        return
    for f in futs:
        f.result()
    u8[u8.numel() - 1] = 0                             # 起點不在頁首時，最後一頁可能沒碰到


def prefault(u8):
    _finish(u8, _submit(u8))


class _MSEX(ctypes.Structure):                         # MEMORYSTATUSEX
    _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32), ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64), ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64), ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64), ("ullAvailExtendedVirtual", ctypes.c_uint64)]


_GMS = {"fn": None}


def _avail():
    """可用的主記憶體（位元組）；量不到時 None。
    Windows：GlobalMemoryStatusEx 的 ullAvailPhys（和 psutil 的 available 相同；psutil 7.2 在 Windows 一次約 10 ms，這個約 1 µs）。
    其他：ComfyUI 的 virtual_memory_available（psutil，另外看 cgroup 的上限）。"""
    if sys.platform == "win32":
        try:
            if _GMS["fn"] is None:
                fn = ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
                fn.argtypes = [ctypes.c_void_p]
                fn.restype = ctypes.c_int
                _GMS["fn"] = fn
            m = _MSEX()
            m.dwLength = ctypes.sizeof(_MSEX)
            return int(m.ullAvailPhys) if _GMS["fn"](ctypes.byref(m)) else None
        except Exception:
            return None
    try:
        import comfy.system_memory as sm
        return int(sm.virtual_memory_available())
    except Exception:
        try:
            import psutil
            return int(psutil.virtual_memory().available)
        except Exception:
            return None


def _headroom():
    """配完之後要留下的可用主記憶體：ComfyUI 的 RAM 餘量，夾在 HEADROOM_MIN～HEADROOM_MAX。
    ComfyUI 的餘量是 comfy.memory_management.RAM_CACHE_HEADROOM（每個 prompt 開始時由 --cache-ram 的第一個值設定）；還沒設
    （第一個 prompt 之前、沒用 RAM pressure 快取）時照 ComfyUI 的預設：主記憶體的 10%，夾在 2～10 GB。"""
    try:
        import comfy.memory_management as cmm
        h = int(getattr(cmm, "RAM_CACHE_HEADROOM", 0) or 0)
    except Exception:
        h = 0
    if h <= 0:
        h = int(min(10 * GB, max(2 * GB, _STATE["ram_total"] * 0.10)))
    return min(HEADROOM_MAX, max(HEADROOM_MIN, h))


def _ram_ok(need, log=False):
    """要新配 need 位元組的主記憶體：配完之後可用的還至少有餘量（_headroom）→ True；量不到時 True（照現在的做法）。
    log：不夠時記一行（大的 info、部分卸載那種小的 debug）。"""
    a = _avail()
    if a is None:
        return True
    h = _headroom()
    if a - need >= h:
        return True
    _STATE["short_n"] += 1
    _STATE["short_bytes"] += need
    _STATE["short_last"] = {"avail_gb": round(a / GB, 2), "need_gb": round(need / GB, 3), "headroom_gb": round(h / GB, 2)}
    if log:
        (logging.info if need >= PIN_MIN else logging.debug)(
            "[Frankenstein] model moves: system memory is short (%.2f GB available, %.2f GB to move, headroom %.2f GB): "
            "this move does not use pinned memory or pre-touching", a / GB, need / GB, h / GB)
    return False


def _pin_release(ptr, total):
    """大塊的最後一個 slot 釋放時（weakref.finalize）：取消註冊。"""
    try:
        _G["torch"].cuda.cudart().cudaHostUnregister(ptr)
    except Exception:
        pass
    with _lock:
        try:
            _BLOCKS.remove((ptr, total))
        except ValueError:
            pass
        _STATE["pin_bytes"] -= total
        _STATE["pin_blocks"] -= 1


def _pin_slots(sizes):
    """配一塊放得下 sizes（位元組）的一般記憶體、註冊成 pinned，回傳每個大小的 uint8 slot（各自的 storage）；不行時 None。"""
    torch = _G["torch"]
    offs, total = [], 0
    for n in sizes:
        al = PIN_ALIGN if n >= MIN_BYTES else SMALL_ALIGN   # 小的（norm、bias、縮放）緊排
        total = -(-total // al) * al
        offs.append(total)
        total += n
    total = -(-total // PIN_ALIGN) * PIN_ALIGN
    if _STATE["pin_bytes"] + total > _STATE["pin_cap"]:
        _STATE["pin_failed"] += 1
        return None
    t0 = time.perf_counter()
    base = torch.empty(total, dtype=torch.uint8)
    ptr = base.data_ptr()
    prefault(base)                                     # 新的記憶體先由幾個執行緒觸碰：註冊時的 page fault 是單執行緒的
    t1 = time.perf_counter()
    if int(torch.cuda.cudart().cudaHostRegister(ptr, total, 0)) != 0:
        _STATE["pin_failed"] += 1
        return None
    arr = base.numpy()                                 # slot 是 arr 的切片：arr 活著，這塊記憶體就在
    weakref.finalize(arr, _pin_release, ptr, total)
    with _lock:
        bisect.insort(_BLOCKS, (ptr, total))
        _STATE["pin_bytes"] += total
        _STATE["pin_blocks"] += 1
        _STATE["pin_blocks_total"] += 1
    dt = time.perf_counter() - t0
    _STATE["pin_register_s"] += dt
    # 部分卸載時每個模組一小塊：只在 debug 記
    (logging.info if total >= PIN_MIN else logging.debug)(
        "[Frankenstein] model moves: pinned %.2f GB of system memory for %d tensors (%.2f s, of which touching %.2f s); "
        "pinned in total %.2f GB", total / GB, len(sizes), dt, t1 - t0, _STATE["pin_bytes"] / GB)
    return [torch.frombuffer(arr[o:o + n], dtype=torch.uint8) for o, n in zip(offs, sizes)]


def _in_block(x):
    """x（CPU tensor）整個落在一塊 pinned 裡（_BLOCKS 依位址排序）。"""
    a = x.data_ptr()
    b = a + x.numel() * x.element_size()
    i = bisect.bisect_right(_BLOCKS, (a, float("inf"))) - 1
    return i >= 0 and _BLOCKS[i][0] <= a and b <= _BLOCKS[i][0] + _BLOCKS[i][1]


_SUBS = {}


def _plain_sub(t):
    """t 是只在 Python 層覆寫方法的 tensor 子類別（例如 GGUF 的 GGMLTensor）：資料就是一般的 tensor、沒有自己的
    __torch_dispatch__、不是 kitchen 那種包裝內部 tensor 的子類別。這種的搬移在一般的別名上做，結果再換回 t。"""
    r = _SUBS.get(t)
    if r is None:
        torch = _G["torch"]
        r = (issubclass(t, torch.Tensor) and not issubclass(t, torch.nn.Parameter)
             and getattr(t, "__torch_dispatch__", None) is torch.Tensor.__torch_dispatch__
             and not hasattr(t, "__tensor_flatten__") and not hasattr(t, "_qdata"))
        _SUBS[t] = r
    return r


def _plain(x):
    """x 的一般 tensor 別名（子類別才換）。"""
    t = type(x)
    torch = _G["torch"]
    return x if t is torch.Tensor or t is torch.nn.Parameter else x.as_subclass(torch.Tensor)


def _ver(t):
    """版本計數；inference tensor 沒有（None）。"""
    return None if t.is_inference() else t._version


def _pin_unchanged(torch, x):
    """x 是從 slot 載入、之後沒有被改過的 GPU tensor → 那個 slot 的 CPU tensor；否則 None。
    版本計數有的話要相同；沒有的（inference tensor）要這次搬移的 ModelPatcher 沒有套權重 patch。"""
    rec = _PMAP.get(id(x))
    if rec is None:
        return None
    ref, cpu, gptr, ver = rec
    if ref() is not x or x.data_ptr() != gptr or x.dtype != cpu.dtype or x.size() != cpu.size():
        return None                                    # size()：GGMLTensor 的 shape 是反量化後的形狀
    if ver is None or _ver(x) is None:
        st = getattr(_tl, "clean", None)
        if not st or not st[-1]:
            return None
    elif _ver(x) != ver:
        return None
    return cpu


def _pmap_ref(obj):
    """obj 的 weakref：obj 不在了就馬上拿掉它在 _PMAP 的紀錄（放掉 slot），不等下一次搬移。"""
    k = id(obj)

    def gone(r, k=k):
        rec = _PMAP.get(k)
        if rec is not None and rec[0] is r:
            _PMAP.pop(k, None)
    return weakref.ref(obj, gone)


_MODREF = {}                 # id(模組) → 模組的 weakref（模組不在了就拿掉它在 _SLOTS 的 slot）


def _mod_ref(mod):
    k = id(mod)
    r = _MODREF.get(k)
    if r is not None and r() is mod:
        return r

    def gone(r, k=k):
        if _MODREF.get(k) is r:
            _MODREF.pop(k, None)
            for key in [key for key in list(_SLOTS) if key[0] == k]:
                _SLOTS.pop(key, None)
    r = _MODREF[k] = weakref.ref(mod, gone)
    return r


def _pmap_gc():
    """GPU 上的 tensor 已經不在（模型沒經過卸載就被丟掉）、或模組已經不在的紀錄拿掉：不然紀錄抓著 slot，那塊 pinned 永遠放不掉。"""
    for d in (_PMAP, _SLOTS):
        try:
            dead = [k for k, rec in list(d.items()) if rec[0]() is None]
        except RuntimeError:                           # weakref 的 callback 同時改了它：下次再清
            continue
        for k in dead:
            d.pop(k, None)


def _target_cuda(torch, args, kwargs):
    """Tensor.to 的參數若是「搬到 GPU、可帶同一個型別」→ (device, dtype 或 None, 其餘的 kwargs)；否則 None。"""
    if len(args) > 3:
        return None
    names = ("device", "dtype", "non_blocking")
    vals = dict(zip(names, args))
    for k, v in kwargs.items():
        if k not in names or k in vals:
            return None
        vals[k] = v
    dev = vals.get("device")
    if dev is None or isinstance(dev, (torch.Tensor, torch.dtype, bool)):
        return None
    try:
        dev = torch.device(dev) if not isinstance(dev, int) else torch.device("cuda", dev)
    except Exception:
        return None
    if dev.type != "cuda":
        return None
    dt = vals.get("dtype")
    if dt is not None and not isinstance(dt, torch.dtype):
        return None
    return dev, dt


def _pin_load(orig, self, torch, args, kwargs):
    """載入的範圍內，來源是 pinned slot 的 CPU tensor 搬到 GPU：non_blocking 的複製，記下來源。不適用時 None。"""
    t = _target_cuda(torch, args, kwargs)
    if t is None or self.device.type != "cpu" or not _BLOCKS:
        return None
    dev, dt = t
    if (dt is not None and dt != self.dtype) or not self.is_contiguous() or not _in_block(self):
        return None
    if self.requires_grad and torch.is_grad_enabled():
        return None
    t = type(self)
    x = _call_orig(orig, self, None if t is torch.Tensor or t is torch.nn.Parameter else t, (dev,), {"non_blocking": True})
    param = isinstance(self, torch.nn.Parameter)       # GGMLTensor 的參數也算（_is_param），但它的 detach 回傳自己
    obj = self if param else x                         # Module._apply：param.data = x，下次卸載看到的是同一個 Parameter
    cpu = (self.detach() if type(self) is torch.nn.Parameter else _plain(self)) if param else _plain(self)
    _PMAP[id(obj)] = (_pmap_ref(obj), cpu, x.data_ptr(), _ver(self) if param else _ver(x))
    if param and type(self) is not torch.nn.Parameter:
        # 子類別的參數（GGUF）：套 LoRA 的權重由 GGUF 的 patch_weight_to_device 換成以 x 本身為參數，x 也記
        _PMAP[id(x)] = (_pmap_ref(x), cpu, x.data_ptr(), _ver(x))
    if not param:                                      # kitchen 的內部 tensor：detach 時的 clone 換成別名、範圍結束時再記一次
        _fresh(x)
        ld = getattr(_tl, "loaded", None)
        if ld is not None:
            ld[x.data_ptr()] = (x, cpu)                # 抓著 x 到範圍結束：這個位址在範圍內不會被別的配置拿去
    _STATE["pin_load_n"] += 1
    _STATE["pin_load_bytes"] += self.numel() * self.element_size()
    return x


def _call_orig(orig, self, sub, args, kwargs):
    """原本的 Tensor.to；子類別（sub）時標記重入，讓 __torch_function__ 再呼叫進來的那一次直接照原本。"""
    if sub is None:
        return orig(self, *args, **kwargs)
    prev = getattr(_tl, "reent", False)
    _tl.reent = True
    try:
        return orig(self, *args, **kwargs)
    finally:
        _tl.reent = prev


def _fresh(t):
    """t 是這次範圍裡剛搬好、會被 kitchen 的 detach clone 的 tensor（只在範圍裡記，離開時清掉）。"""
    fr = getattr(_tl, "fresh", None)
    if fr is not None:
        fr[id(t)] = t


def _fast_clone(self, *args, **kwargs):
    """範圍裡的 torch.Tensor.clone：kitchen 的 detach 對剛搬好的 tensor 做的 clone 回傳別名，其他照原本。"""
    orig = _G["orig_clone"]
    fr = getattr(_tl, "fresh", None)
    if not fr or args or kwargs or not getattr(_tl, "depth", 0) or fr.get(id(self)) is not self:
        return orig(self, *args, **kwargs)
    f1 = sys._getframe(1)
    f3 = f1.f_back
    f3 = f3.f_back if f3 is not None else None
    if f1.f_code is not _G["kc_clone"] or f3 is None or f3.f_code is not _G["kc_detach"]:
        ld = getattr(_tl, "loaded", None)
        if ld is not None and self.device.type == "cuda":
            ld.pop(self.data_ptr(), None)              # 真的複製了：這塊不會是之後那個 tensor 的別名，不必再抓著
        _STATE["pin_clone_n"] += 1
        return orig(self)
    _STATE["pin_alias_n"] += 1
    _STATE["pin_alias_bytes"] += self.numel() * self.element_size()
    return _G["torch"]._C.TensorBase.detach(self)


def _record_aliases(torch):
    """載入範圍結束時：這次搬上 GPU 的模組裡 QuantizedTensor 的內部 tensor，和這次從 slot 搬上去的 tensor 是同一塊記憶體、
    模組的同一個位置也對到同一個 slot 的，記進 _PMAP（下次卸載沒改過就交回 slot）。"""
    loaded = _tl.loaded
    seen = set()
    n = 0
    for root in _tl.load_mods:
        for m in root.modules():
            if id(m) in seen:
                continue
            seen.add(id(m))
            for name, p in m._parameters.items():
                q = getattr(p, "_qdata", None)
                if q is None:
                    continue
                ys = [(q, "_qdata")]
                prm = getattr(p, "_params", None)
                tf = getattr(prm, "_tensor_fields", None)
                if callable(tf):
                    try:
                        ys += [(getattr(prm, f, None), f) for f in tf()]
                    except Exception:
                        pass
                for t, field in ys:
                    if not isinstance(t, torch.Tensor) or t.device.type != "cuda" or id(t) in _PMAP:
                        continue
                    ent = loaded.get(t.data_ptr())
                    sk = _SLOTS.get((id(m), name, field))
                    if ent is None or sk is None or sk[0]() is not m:
                        continue
                    x, cpu = ent
                    if (cpu.data_ptr() != sk[1].data_ptr() or t.dtype != cpu.dtype or t.shape != cpu.shape
                            or not t.is_contiguous() or t.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()):
                        continue
                    _PMAP[id(t)] = (_pmap_ref(t), cpu, t.data_ptr(), _ver(t))
                    n += 1
    _STATE["pin_record_n"] += n


def _target_cpu(torch, args, kwargs):
    """Tensor.to 的參數若是「搬到 CPU、可帶同一個型別、non_blocking=False」→ (True, dtype 或 None)；否則 (False, None)。"""
    if len(args) > 3:
        return False, None
    names = ("device", "dtype", "non_blocking")
    vals = dict(zip(names, args))
    for k, v in kwargs.items():
        if k not in names or k in vals:
            return False, None
        vals[k] = v
    dev = vals.get("device")
    if dev is None or isinstance(dev, (torch.Tensor, torch.dtype, int, bool)):
        return False, None
    try:
        dev = torch.device(dev)
    except Exception:
        return False, None
    if dev.type != "cpu" or vals.get("non_blocking", False) is not False:
        return False, None
    dt = vals.get("dtype")
    if dt is not None and not isinstance(dt, torch.dtype):
        return False, None
    return True, dt


def _eligible(torch, x, min_bytes=MIN_BYTES):
    """一般的 GPU tensor、連續、至少 min_bytes：可以走快速路徑的外觀（型別與參數另外判斷）。
    pinned 的 slot 不限大小（min_bytes=1）：小的 tensor 原本每個都是一次同步的複製（固定成本約 0.3 ms）。"""
    return (x.device.type == "cuda" and x.numel() * x.element_size() >= min_bytes and x.layout == torch.strided
            and x.is_contiguous() and not x.is_conj() and not x.is_neg() and not x.is_quantized)


def _fast_to(self, *args, **kwargs):
    orig = _G["orig"]
    if not getattr(_tl, "depth", 0):
        return orig(self, *args, **kwargs)
    torch = _G["torch"]
    t = type(self)
    sub = None
    if t is not torch.Tensor and t is not torch.nn.Parameter:
        if not _plain_sub(t):
            return orig(self, *args, **kwargs)
        if getattr(_tl, "reent", False):           # 下面對子類別呼叫原本的 to 時，PyTorch 的 __torch_function__ 又查
            return orig(self, *args, **kwargs)         # torch.Tensor.to（就是這個函式）再呼叫一次：那一次直接照原本
        sub = t                                        # 例如 GGMLTensor：在一般的別名上搬，結果換回 t
    if _STATE["pin"] and self.device.type == "cpu":
        x = _pin_load(orig, self, torch, args, kwargs)
        if x is not None:
            return x
    ok, dt = _target_cpu(torch, args, kwargs)
    if not ok or self.device.type != "cuda":
        return _call_orig(orig, self, sub, args, kwargs)
    nbytes = self.numel() * self.element_size()
    if _STATE["pin"] and (dt is None or dt == self.dtype):
        cpu = _pin_unchanged(torch, self)
        if cpu is not None:                            # 從 slot 載入、GPU 上沒被改過：slot 就是最新的
            _PMAP.pop(id(self), None)
            _STATE["pin_reuse_n"] += 1
            _STATE["pin_reuse_bytes"] += nbytes
            _fresh(cpu)
            return cpu if sub is None else cpu.as_subclass(sub)
    pre = getattr(_tl, "pre", None)
    ent = pre.get(id(self)) if pre else None
    has = ent is not None and ent[0] is self           # Module.to 事先配好的（目的地或 pinned 的 slot）
    slot = has and len(ent) > 3                        # pinned 的 slot（小的 tensor 也有）
    if ((dt is not None and dt != self.dtype) or not (slot or _eligible(torch, self))
            or (self.requires_grad and torch.is_grad_enabled()) or torch._C._is_torch_function_mode_enabled()
            or (not has and (getattr(_tl, "short", False) or not _ram_ok(nbytes)))):   # 主記憶體不夠：不預先觸碰
        t0 = time.perf_counter()
        try:
            return _call_orig(orig, self, sub, args, kwargs)
        finally:
            _STATE["fallback_d2h_n"] += 1
            _STATE["fallback_d2h_bytes"] += nbytes
            _STATE["fallback_s"] += time.perf_counter() - t0
    t0 = time.perf_counter()
    ent = pre.pop(id(self), None) if pre else None
    if ent is not None and ent[0] is self:             # Module.to 事先配好、已經交給執行緒池觸碰的目的地（或 pinned 的 slot）
        dst, futs = ent[1], ent[2]
        _STATE["pre_n"] += 1
        if len(ent) > 3:                               # pinned 的 slot
            dst.copy_(_plain(self))
            _PMAP.pop(id(self), None)
            dt_s = time.perf_counter() - t0
            _STATE["pin_copy_n"] += 1
            _STATE["pin_copy_bytes"] += nbytes
            _STATE["pin_copy_s"] += dt_s
            _STATE["fast_n"] += 1
            _STATE["fast_bytes"] += nbytes
            _STATE["fast_s"] += dt_s
            _fresh(dst)
            return dst if sub is None else dst.as_subclass(sub)
    else:
        dst = torch.empty(self.size(), dtype=self.dtype, device="cpu")
        futs = _submit(dst.view(-1).view(torch.uint8))
    t1 = time.perf_counter()
    _finish(dst.view(-1).view(torch.uint8), futs)
    t2 = time.perf_counter()
    dst.copy_(_plain(self))
    t3 = time.perf_counter()
    _STATE["fast_n"] += 1
    _STATE["fast_bytes"] += nbytes
    _STATE["fast_s"] += t3 - t0
    _STATE["alloc_s"] += t1 - t0
    _STATE["wait_s"] += t2 - t1
    _STATE["copy_s"] += t3 - t2
    return dst if sub is None else dst.as_subclass(sub)


def _apply_order(m, seen, out):
    """nn.Module._apply 轉換 tensor 的順序：先子模組（遞迴），再自己的參數、buffer。out 收 (tensor, 位置的鍵, 模組)。"""
    for c in m.children():
        _apply_order(c, seen, out)
    for name, x in list(m._parameters.items()) + list(m._buffers.items()):
        if x is None:
            continue
        q = getattr(x, "_qdata", None)                 # comfy-kitchen 的 QuantizedTensor：搬裝置時對 _qdata 呼叫 .to，
        ys = [(x, None), (q, "_qdata")]                # 再對 _params 的 tensor 欄位（scale、block_scale…）各呼叫 .to
        prm = getattr(x, "_params", None) if q is not None else None
        tf = getattr(prm, "_tensor_fields", None)
        if callable(tf):
            try:
                ys += [(getattr(prm, f, None), f) for f in tf()]
            except Exception:
                pass
        for y, field in ys:
            if y is not None and id(y) not in seen:
                seen.add(id(y))
                out.append((y, (id(m), name, field), m))


def _module_to(self, *args, **kwargs):
    """卸載期間的 Module.to("cpu")：先照 _apply 的順序把要搬的 GPU tensor 的目的地全部配好、依序交給執行緒池觸碰，
    再照原本的 Module.to 搬（Tensor.to 拿到事先配好的目的地，觸碰和複製重疊）。"""
    orig = _G["orig_mod_to"]
    if not getattr(_tl, "depth", 0):
        return orig(self, *args, **kwargs)
    torch = _G["torch"]
    ok, dt = _target_cpu(torch, args, kwargs)
    if not ok or dt is not None or torch._C._is_torch_function_mode_enabled():
        lm = getattr(_tl, "load_mods", None)
        if lm is not None and _target_cuda(torch, args, kwargs) is not None:
            lm.append(self)                            # 範圍結束時掃它的 QuantizedTensor（_record_aliases）
        return orig(self, *args, **kwargs)
    if getattr(_tl, "pre", None) is None:
        _tl.pre = {}
    pre = _tl.pre
    mine = []
    order = []
    t0 = time.perf_counter()
    _apply_order(self, set(), order)
    todo = []
    mb = 1 if _STATE["pin"] else MIN_BYTES             # pinned 的 slot 不限大小；沒放進 slot 的照 MIN_BYTES
    for x, key, mod in order:
        t = type(x)
        if (t is torch.Tensor or t is torch.nn.Parameter or _plain_sub(t)) and id(x) not in pre and _eligible(torch, x, mb):
            todo.append((x, key, mod))
    short = False
    if _STATE["pin"] and todo:
        rest = []
        for x, key, mod in todo:
            if _pin_unchanged(torch, x) is not None:  # 沒被改過：Tensor.to 直接交回 slot
                continue
            n = x.numel() * x.element_size()
            rec = _PMAP.get(id(x))
            sk = _SLOTS.get(key)
            if rec is not None and rec[0]() is x and rec[1].numel() * rec[1].element_size() == n:
                slot = rec[1].view(-1).view(torch.uint8)                    # 改過：複製回同一個 slot
            elif sk is not None and sk[0]() is mod and sk[1].numel() == n:
                slot = sk[1]                           # 同一個模組的同一個位置（例如 kitchen 每次換新的內部 tensor）
            else:
                rest.append((x, key, mod))
                continue
            pre[id(x)] = (x, slot.view(x.dtype).view(x.size()), None, "slot")
            mine.append(id(x))
        sizes = [x.numel() * x.element_size() for x, _, _ in rest]
        need = sum(sizes)                              # 要新配的主記憶體（pinned 或照原本，都要這麼多）
        short = bool(sizes) and not _ram_ok(need, log=True)
        pmin = PIN_MIN_PART if getattr(_tl, "part", 0) else PIN_MIN
        slots = _pin_slots(sizes) if sizes and need >= pmin and not short else None
        if slots is not None:
            for (x, key, mod), sl in zip(rest, slots):
                pre[id(x)] = (x, sl.view(x.dtype).view(x.size()), None, "slot")
                _SLOTS[key] = (_mod_ref(mod), sl)
                mine.append(id(x))
            rest = []
        todo = rest
    todo = [] if short else [x for x, _, _ in todo if _eligible(torch, x)]
    if todo and not _STATE["pin"]:
        short = not _ram_ok(sum(x.numel() * x.element_size() for x in todo), log=True)
        if short:
            todo = []
    for x in todo:
        dst = torch.empty(x.size(), dtype=x.dtype, device="cpu")
        pre[id(x)] = (x, dst, _submit(dst.view(-1).view(torch.uint8), ahead=True))
        mine.append(id(x))
    _STATE["prep_s"] += time.perf_counter() - t0
    prev_short = getattr(_tl, "short", False)
    _tl.short = short                                  # 不夠時，Tensor.to 對沒有事先配好的也不預先觸碰
    try:
        return orig(self, *args, **kwargs)
    finally:
        _tl.short = prev_short
        for k in mine:                                 # 沒用到的（例如共用的參數、判斷不同）：取消、丟掉
            ent = pre.pop(k, None)
            if ent is not None:
                _STATE["pre_unused"] += 1
                for f in ent[2] or ():
                    f.cancel()


def _enter():
    torch = _G["torch"]
    with _lock:
        if _G["active"] == 0:
            # 進入時才記下當時的版本（其他插件可能也換過，例如 ptmem 的 Module.to），離開時還原成它
            _G["tensor_own"] = torch.Tensor.__dict__.get("to")
            _G["orig"] = torch.Tensor.to
            _G["orig_mod_to"] = torch.nn.Module.to
            torch.Tensor.to = _fast_to
            torch.nn.Module.to = _module_to
            if _STATE["pin"] and _G["kc_detach"] is not None:
                _G["clone_own"] = torch.Tensor.__dict__.get("clone")
                _G["orig_clone"] = torch.Tensor.clone  # 離開後也留著：別的執行緒剛拿到 _fast_clone 的還用得到
                torch.Tensor.clone = _fast_clone
                _G["clone_on"] = True
        _G["active"] += 1
    _tl.depth = getattr(_tl, "depth", 0) + 1


def _leave():
    torch = _G["torch"]
    _tl.depth -= 1
    with _lock:
        _G["active"] -= 1
        if _G["active"] == 0:
            if _G["tensor_own"] is None:
                del torch.Tensor.to                    # 回到 torch._C.TensorBase.to（torch.Tensor 本身沒有定義 to）
            else:
                torch.Tensor.to = _G["tensor_own"]
            torch.nn.Module.to = _G["orig_mod_to"]
            if _G.get("clone_on"):
                if _G["clone_own"] is None:
                    del torch.Tensor.clone             # 同上：torch.Tensor 本身沒有定義 clone
                else:
                    torch.Tensor.clone = _G["clone_own"]
                _G["clone_on"] = False


def _clean(owner):
    """owner（ModelPatcher 或 LoadedModel）的模型沒有套權重 patch（backup 是空的）→ True；不知道的（不是這兩種）也當 True
    （只靠版本計數）。"""
    p = owner if hasattr(owner, "backup") else getattr(owner, "model", None)
    if p is None or not hasattr(p, "backup"):
        return True
    return not p.backup and not getattr(p, "backup_buffers", None)


def window(fn):
    """把 fn 包成「執行期間是卸載的範圍」。"""
    part = getattr(fn, "__name__", "") == "partially_unload"   # 一個模組一次地卸：pinned 的門檻用 PIN_MIN_PART

    def wrapped(*args, **kwargs):
        outer = getattr(_tl, "depth", 0) == 0
        if getattr(_tl, "clean", None) is None:
            _tl.clean = []
        try:
            _tl.clean.append(_clean(args[0]) if args else True)
        except Exception:
            _tl.clean.append(False)
        if outer:
            s0 = (_STATE["fast_n"], _STATE["fast_bytes"], _STATE["fast_s"], _STATE["fallback_d2h_n"],
                  _STATE["fallback_d2h_bytes"])
            t0 = time.perf_counter()
            if _STATE["pin"]:
                _tl.fresh, _tl.loaded, _tl.load_mods = {}, {}, []
        if part:
            _tl.part = getattr(_tl, "part", 0) + 1
        _enter()
        try:
            return fn(*args, **kwargs)
        finally:
            _leave()
            _tl.clean.pop()
            if part:
                _tl.part -= 1
            if outer:
                if getattr(_tl, "loaded", None) and _tl.load_mods:
                    try:
                        _record_aliases(_G["torch"])
                    except Exception as e:             # 記不到只是下次卸載照樣複製
                        logging.warning("[Frankenstein] model moves: recording loaded tensors failed: %s", e)
                _tl.fresh = _tl.loaded = _tl.load_mods = None
                if _PMAP:
                    _pmap_gc()
                _STATE["windows"] += 1
                d = (_STATE["fast_n"] - s0[0], _STATE["fast_bytes"] - s0[1], _STATE["fast_s"] - s0[2],
                     _STATE["fallback_d2h_n"] - s0[3], _STATE["fallback_d2h_bytes"] - s0[4])
                if d[0] or d[3]:
                    _STATE["last"] = {"what": getattr(fn, "__qualname__", "?"), "s": round(time.perf_counter() - t0, 3),
                                      "fast_n": d[0], "fast_gb": round(d[1] / GB, 3), "fast_s": round(d[2], 3),
                                      "fallback_n": d[3], "fallback_gb": round(d[4] / GB, 3)}
    wrapped.__wrapped__ = fn
    wrapped.__name__ = getattr(fn, "__name__", "wrapped")
    wrapped.__qualname__ = getattr(fn, "__qualname__", "wrapped")
    return wrapped


def patch(torch, targets):
    """targets：[(類別或模組, 屬性名稱), ...]，把每個方法包成卸載的範圍。"""
    _G["torch"] = torch
    _G["orig"] = torch.Tensor.to                       # 實際用的是進入範圍時記下的（_enter）
    _G["orig_mod_to"] = torch.nn.Module.to
    _STATE["workers"] = _workers()
    try:                                               # kitchen 的 detach 與 Params.clone（_fast_clone 認呼叫鏈用）
        from comfy_kitchen.tensor import base as kb
        if all(hasattr(kb, a) for a in ("_handle_detach", "BaseLayoutParams", "QuantizedTensor")) and \
                hasattr(kb.QuantizedTensor, "_copy_with"):
            _G["kc_clone"] = kb.BaseLayoutParams.clone.__code__
            _G["kc_detach"] = kb._handle_detach.__code__
    except Exception:
        _G["kc_clone"] = _G["kc_detach"] = None
    for owner, name in targets:
        setattr(owner, name, window(getattr(owner, name)))


def enable_pin(on=True, cap=None):
    """pinned 主記憶體（卸載、載入兩個方向）；cap：pinned 的上限（位元組），預設主記憶體的 PIN_CAP_FRAC。"""
    try:
        import psutil
        _STATE["ram_total"] = int(psutil.virtual_memory().total)
    except Exception:
        pass
    if cap is None:
        cap = int(_STATE["ram_total"] * PIN_CAP_FRAC)
    _STATE["pin"] = bool(on) and cap > 0
    _STATE["pin_cap"] = cap


def install(pin=True):
    import sys
    if sys.platform != "win32":
        _STATE["reason"] = "not Windows"
        return False
    import torch
    import comfy.model_management as mm
    import comfy.model_patcher as mp
    if not torch.cuda.is_available():
        _STATE["reason"] = "no GPU"
        return False
    targets = [(mm.LoadedModel, "model_unload")]
    for name in ("partially_unload", "unpatch_model", "detach"):
        if hasattr(mp.ModelPatcher, name):
            targets.append((mp.ModelPatcher, name))
    if pin:                                            # 載入的範圍：來源是 pinned slot 的搬移要記下來
        targets.append((mm.LoadedModel, "model_load"))
        for name in ("partially_load", "load"):
            if hasattr(mp.ModelPatcher, name):
                targets.append((mp.ModelPatcher, name))
    patch(torch, targets)
    enable_pin(pin)
    _STATE.update(installed=True, reason="")
    logging.info("[Frankenstein] model unloading: destination memory is pre-touched by %d threads before GPU->CPU copies "
                 "(FRANKEN_MODEL_MOVE=0 turns it off)", _STATE["workers"])
    if _STATE["pin"]:
        logging.info("[Frankenstein] model moves: unloaded models (>= %d MB per unload) are kept in pinned system memory, "
                     "up to %.1f GB (FRANKEN_MODEL_PIN=0 turns it off)", PIN_MIN >> 20, _STATE["pin_cap"] / GB)
    return True


def installed():
    return _STATE["installed"]


# ---------------------------------------------------------------- 控制面的區段（只有狀態）

_ENABLED = True


def section_status():
    if _STATE["installed"]:
        s = _STATE
        text = "on (%d threads) — %d tensors %.2f GB in %.2f s (%.2f GB/s); other GPU->CPU moves: %d, %.2f GB" % (
            s["workers"], s["fast_n"], s["fast_bytes"] / GB, s["fast_s"],
            (s["fast_bytes"] / GB / s["fast_s"]) if s["fast_s"] else 0.0, s["fallback_d2h_n"], s["fallback_d2h_bytes"] / GB)
        if s["pin"]:
            text += ("; pinned: %.2f GB in %d block(s) (cap %.1f GB), unloads without a copy %.2f GB, copied %.2f GB, "
                     "loads from pinned %.2f GB" % (s["pin_bytes"] / GB, s["pin_blocks"], s["pin_cap"] / GB,
                                                    s["pin_reuse_bytes"] / GB, s["pin_copy_bytes"] / GB,
                                                    s["pin_load_bytes"] / GB))
        if s["short_n"]:
            text += "; system memory was short %d time(s) (%.2f GB moved without pinning or pre-touching)" % (
                s["short_n"], s["short_bytes"] / GB)
    elif not _ENABLED:
        text = "off (FRANKEN_MODEL_MOVE=0)"
    else:
        text = "not installed (%s)" % _STATE["reason"]
    st = {k: _STATE[k] for k in ("installed", "workers", "windows", "fast_n", "fast_bytes", "fast_s", "fallback_d2h_n",
                                 "fallback_d2h_bytes", "fallback_s", "pre_n", "pre_unused", "resident_n", "prep_s",
                                 "alloc_s", "wait_s", "copy_s", "last", "pin", "pin_cap", "pin_bytes", "pin_blocks",
                                 "pin_blocks_total", "pin_register_s", "pin_failed", "pin_reuse_n", "pin_reuse_bytes",
                                 "pin_copy_n", "pin_copy_bytes", "pin_copy_s", "pin_load_n", "pin_load_bytes",
                                 "short_n", "short_bytes", "short_last")}
    return {"features": {"model_move": _STATE["installed"]}, "model_move": st, "rows": [["Model unloading", text]]}


def register(enabled=True):
    global _ENABLED
    _ENABLED = bool(enabled)
    from .control import registry
    registry().SECTIONS["model_move"] = {
        "title": "Model unloading (Windows)", "order": 41, "plugin": "ComfyUI-Frankenstein-Patches",
        "fields": [],
        "note": ("When ComfyUI moves a model from the GPU to system memory, the destination memory is touched by several "
                 "threads before the copy, so Windows' page faults no longer run one by one inside the copy. The copied "
                 "bytes are unchanged. Environment variable FRANKEN_MODEL_MOVE=0 turns it off (read at startup). "
                 "Large unloaded models are kept in pinned (page-locked) system memory: moves in both directions are "
                 "faster, and unloading a model whose weights were not changed on the GPU needs no copy. The pinned "
                 "memory stays allocated while the model is on the GPU. FRANKEN_MODEL_PIN=0 turns this part off. "
                 "When a move would leave less free system memory than ComfyUI's RAM headroom (--cache-ram; at least "
                 "6 GB, at most 9.6 GB), that move "
                 "uses neither pinned memory nor pre-touching."),
        "status": section_status,
    }
    return True
