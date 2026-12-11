# prewarm.py - ComfyUI 啟動後，在背景先做掉每個程序第一次用到卷積時的固定成本
# 本檔由 Claude（AI）撰寫，2026-12-04。
#
# 問題：每個程序第一次用到 MIOpen 的卷積時，
#   - MIOpen 建第一個 handle 時載入 CK 分組卷積庫（MIOpenCKGroupedConv_<arch>，Windows 上 gfx1201 約 11 s：
#     HIP 在載入 DLL 時把裡面的 508 個 code object 全部載到 GPU）；
#   - MIOpen 的 GEMM 解法經 rocBLAS → hipBLASLt，fp32 每種轉置組合第一次呼叫約 2 s。
#   這些都在第一個用到卷積的節點裡（h3 的音訊 VAE、wan 的 WanVaceToVideo），使用者在那裡乾等。
# 做法：ComfyUI 的伺服器開始時（自訂節點都載入完之後）開一個背景執行緒，先把同一個庫載入程序裡（ctypes 載入同一個
#   檔案；之後 MIOpen 載入時拿到的就是已載入的模組），再做 rocBLAS 的小 GEMM。只是提早做，運算的數值不變，
#   所以預設開。環境變數 FRANKEN_PREWARM=0 關（載入時讀一次）。
# 注意：Windows 載入 DLL 期間持有 loader lock，其他執行緒在這段時間載入 DLL 或建新執行緒會等；所以等自訂節點都載完、
#   伺服器開始時才做。工作流在預先載入完成前就用到卷積時，MIOpen 的載入會等這邊做完，不會重做。
# 網頁（12-06）：aiohttp 送檔案時用 asyncio 的預設 executor，
#   第一個請求要建 executor 的執行緒，載入 CK 庫期間會等滿（port 打開後第一頁約 11.5 s）。所以載入前先把 executor 的
#   執行緒建好（EXECUTOR_THREADS 個，瀏覽器對同一個主機約開 6 個連線）：之後的請求拿閒著的執行緒，不用建新的。
import logging
import os
import threading
import time

_STATE = {"installed": False, "reason": "not installed", "running": False, "done": False,
          "steps": [], "error": None, "executor_threads": None}
_ENABLED = True
_KEEP = []          # 載入的庫留著（不卸載）
EXECUTOR_THREADS = 8


def _lib_dir():
    import rocm_sdk
    return os.path.dirname(str(rocm_sdk.find_libraries("miopen")[0]))


def _ck_path(device):
    import torch
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    name = ("MIOpenCKGroupedConv_%s.dll" if os.name == "nt" else "libMIOpenCKGroupedConv_%s.so") % arch
    d = os.environ.get("MIOPEN_CK_LIB_PATH") or _lib_dir()      # MIOpen 自己也先看這個環境變數
    return os.path.join(d, name)


def _warm_ck(device):
    import ctypes
    p = _ck_path(device)
    if not os.path.isfile(p):
        return "not found: %s" % p
    _KEEP.append(ctypes.CDLL(p))
    return os.path.basename(p)


def _rocblas_path():
    import glob
    d = _lib_dir()
    if os.name == "nt":
        return os.path.join(d, "rocblas.dll")
    found = sorted(glob.glob(os.path.join(d, "librocblas.so*")))
    return found[0] if found else os.path.join(d, "librocblas.so")


def _warm_rocblas(device):
    # fp32 的 strided batched GEMM，NN 與 NT（rocBLAS 的 column-major）各一次：這兩種經 hipBLASLt，第一次各約 2 s，載入的是
    # 三個工作流的卷積用到的同一種問題（小的非 batched sgemm 不經 hipBLASLt，做了也沒用；PyTorch 自己的 fp32 GEMM 有 P2 時
    # 也不經過同一條路）。用自己的 handle、目前的 stream，做完同步。
    import ctypes
    import torch
    p = _rocblas_path()
    if not os.path.isfile(p):
        return "not found: %s" % p
    lib = ctypes.CDLL(p)
    _KEEP.append(lib)
    lib.rocblas_create_handle.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.rocblas_set_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.rocblas_destroy_handle.argtypes = [ctypes.c_void_p]
    lib.rocblas_sgemm_strided_batched.argtypes = (
        [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
         ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int, ctypes.c_int64,
         ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int])
    h = ctypes.c_void_p()
    if lib.rocblas_create_handle(ctypes.byref(h)) != 0:
        return "rocblas_create_handle failed"
    try:
        stream = torch.cuda.current_stream(device)
        lib.rocblas_set_stream(h, ctypes.c_void_p(stream.cuda_stream))
        n = 64
        a = torch.zeros(2, n, n, device=device)
        c = torch.empty(2, n, n, device=device)
        one, zero = ctypes.c_float(1.0), ctypes.c_float(0.0)
        for ta, tb in ((111, 111), (111, 112)):          # rocblas_operation_none／transpose
            st = lib.rocblas_sgemm_strided_batched(h, ta, tb, n, n, n, ctypes.byref(one), a.data_ptr(), n, n * n,
                                                   a.data_ptr(), n, n * n, ctypes.byref(zero), c.data_ptr(), n,
                                                   n * n, 2)
            if st != 0:
                return "rocblas_sgemm_strided_batched returned %d" % st
        stream.synchronize()
    finally:
        lib.rocblas_destroy_handle(h)
    return os.path.basename(p)


STEPS = [("ck", _warm_ck), ("rocblas", _warm_rocblas)]


def _run(device):
    import torch
    _STATE["running"] = True
    try:
        with torch.cuda.device(device):
            for name, fn in STEPS:
                t0 = time.perf_counter()
                info = fn(device)
                dt = time.perf_counter() - t0
                _STATE["steps"].append({"step": name, "s": round(dt, 2), "info": info})
                logging.info("[Frankenstein] prewarm %s: %.1f s (%s)", name, dt, info)
        _STATE["done"] = True
    except Exception as e:
        _STATE["error"] = repr(e)
        logging.exception("[Frankenstein] prewarm failed")
    finally:
        _STATE["running"] = False


async def _warm_executor():
    """把 asyncio 預設 executor 的執行緒先建好：同時送 n 個工作、都等同一個 barrier，executor 只好建 n 個執行緒；
    做完之後它們閒著，之後的工作拿閒著的（concurrent.futures 的 ThreadPoolExecutor 先用閒著的才建新的）。回傳 (n, 秒)。"""
    import asyncio
    loop = asyncio.get_running_loop()
    cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    n = min(EXECUTOR_THREADS, cpus + 4)               # ThreadPoolExecutor 預設的 max_workers 是 min(32, CPU＋4)
    ex = getattr(loop, "_default_executor", None)     # 別人已經設了 executor 時，不超過它的上限（否則 barrier 等不到）
    n = min(n, getattr(ex, "_max_workers", n) or n)
    barrier = threading.Barrier(n)

    def wait():
        try:
            barrier.wait(2.0)
        except threading.BrokenBarrierError:
            pass

    t0 = time.perf_counter()
    await asyncio.gather(*[loop.run_in_executor(None, wait) for _ in range(n)])
    return n, time.perf_counter() - t0


def install():
    """伺服器開始時在背景預先載入；成功裝上回傳 True。"""
    import torch
    if getattr(torch.version, "hip", None) is None or not torch.cuda.is_available():
        _STATE["reason"] = "not ROCm / no GPU"
        return False
    if not torch.backends.cudnn.enabled:
        _STATE["reason"] = "MIOpen is disabled (COMFYUI_ENABLE_MIOPEN is not set)"
        return False
    import comfy.model_management as mm
    from server import PromptServer
    dev = mm.get_torch_device()
    if dev.type != "cuda":
        _STATE["reason"] = "ComfyUI device is %s" % dev
        return False

    async def on_startup(app):
        try:
            n, dt = await _warm_executor()            # 在載入 CK 庫之前（見檔頭「網頁」）
            _STATE["executor_threads"] = n
            logging.info("[Frankenstein] prewarm: %d asyncio executor threads created (%.3f s)", n, dt)
        except Exception:
            logging.exception("[Frankenstein] prewarm: creating the asyncio executor threads failed")
        threading.Thread(target=_run, args=(dev,), name="franken-prewarm", daemon=True).start()

    PromptServer.instance.app.on_startup.append(on_startup)
    _STATE["installed"] = True
    _STATE["reason"] = ""
    return True


def section_status():
    if _STATE["installed"]:
        if _STATE["error"]:
            text = "failed: %s" % _STATE["error"]
        elif _STATE["done"]:
            text = "done — " + ", ".join("%s %.1f s" % (s["step"], s["s"]) for s in _STATE["steps"])
        else:
            text = "running" if _STATE["running"] else "waiting for server start"
        if _STATE["executor_threads"]:
            text += "; %d asyncio executor threads created before loading" % _STATE["executor_threads"]
    elif not _ENABLED:
        text = "off (FRANKEN_PREWARM=0)"
    else:
        text = "not installed (%s)" % _STATE["reason"]
    return {"features": {"prewarm": _STATE["installed"]}, "prewarm": dict(_STATE), "rows": [["Prewarm", text]]}


def register(enabled=True):
    global _ENABLED
    _ENABLED = bool(enabled)
    from .control import registry
    registry().SECTIONS["prewarm"] = {
        "title": "Prewarm at startup", "order": 45, "plugin": "ComfyUI-Frankenstein",
        "fields": [],
        "note": ("When the server starts, a background thread loads MIOpen's CK grouped-convolution library and runs "
                 "small rocBLAS GEMMs, so the first convolution of the first workflow does not wait for them. "
                 "The web server's worker threads are created before that, so pages opened during the load do not wait. "
                 "Results are unchanged. Environment variable FRANKEN_PREWARM=0 turns it off (read at startup)."),
        "status": section_status,
    }
    return True
