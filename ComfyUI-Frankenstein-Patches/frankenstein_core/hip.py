# hip.py - 用 ctypes 呼叫 torch 已載入的同一份 HIP runtime（Windows amdhip64_7.dll、Linux libamdhip64.so.7），
# 載入 code object、發出 kernel
# 本檔由 Claude（AI）撰寫，2026-12-02（從早期的 fp8 Linear 原型抽出）。
#
# - 不需要編成 torch 擴充；kernel 發到 torch 目前的 stream（和 torch 的運算依序執行，12-02 驗證過）。
# - launch()：kernelParams 方式（HIP 依 code object 的 metadata 排參數）；launch_packed()：自己排好的參數區塊
#   （手寫組譯、metadata 不完整的 kernel，例如 frankenstein-wmma 的 frank_v2）。
# - flush()：Windows 的 PAL 後端才需要（記錄 event 讓它送出、接空 kernel 擋 #12571）；第一次呼叫時依實際的後端
#   決定一次（12-05），flush_mode() 回報決定的結果。
import ctypes
import os

import torch

BIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin")

_LAUNCH_BUFFER_POINTER, _LAUNCH_BUFFER_SIZE, _LAUNCH_END = 1, 2, 3
_DLL = None


def _lib_path():
    """HIP runtime 的位置：TheRock 的 wheel 用 rocm_sdk 找（和 torch 預先載入的是同一個檔）；沒有 rocm_sdk 時用
    檔名（Windows 會對到已載入的同名 DLL，Linux 依 soname 對到已載入的 .so）。"""
    try:
        import rocm_sdk
        ps = rocm_sdk.find_libraries("amdhip64")
        if ps:
            return str(ps[0])
    except Exception:                                                           # 沒裝 rocm_sdk、或找不到
        pass
    return "amdhip64_7.dll" if os.name == "nt" else "libamdhip64.so.7"


def dll():
    global _DLL
    if _DLL is None:
        p = _lib_path()
        d = ctypes.WinDLL(p) if os.name == "nt" else ctypes.CDLL(p)
        d.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        d.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        d.hipModuleLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p,
                                           ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
        d.hipEventCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        d.hipEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        for f in (d.hipModuleLoadData, d.hipModuleGetFunction, d.hipModuleLaunchKernel, d.hipEventCreateWithFlags,
                  d.hipEventRecord):
            f.restype = ctypes.c_int
        _DLL = d
    return _DLL


def require_gfx1201():
    torch.cuda.init()
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    if not arch.startswith("gfx1201"):
        raise RuntimeError("frankenstein-kernels: gfx1201 only, got %s" % arch)


class Module:
    """一個 code object（.co）。"""

    def __init__(self, name_or_path):
        path = name_or_path if os.path.isabs(name_or_path) else os.path.join(BIN_DIR, name_or_path)
        with open(path, "rb") as f:
            self._image = ctypes.create_string_buffer(f.read())                 # 載入期間保持存活
        self.path = path
        self.mod = ctypes.c_void_p()
        e = dll().hipModuleLoadData(ctypes.byref(self.mod), ctypes.cast(self._image, ctypes.c_void_p))
        if e:
            raise RuntimeError("hipModuleLoadData(%s) = %d" % (path, e))
        self._fn = {}

    def fn(self, name):
        f = self._fn.get(name)
        if f is None:
            f = ctypes.c_void_p()
            e = dll().hipModuleGetFunction(ctypes.byref(f), self.mod, name.encode())
            if e:
                raise RuntimeError("hipModuleGetFunction(%s) = %d" % (name, e))
            self._fn[name] = f
        return f


# torch 目前的 stream。torch.cuda.current_stream() 每次 6～10 µs（建一個 Python 的 Stream 物件），
# torch._C._cuda_getCurrentRawStream 是同一個值、約 0.2 µs（12-03 量；sdxl 這種一步上百個小 kernel 的模型，送出的
# CPU 時間會直接變成每步的時間）。沒有這個函式的 torch 照原本的寫法。
_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_GET_DEVICE = getattr(torch._C, "_cuda_getDevice", None)


def _stream():
    if _RAW_STREAM is not None and _GET_DEVICE is not None:
        return _RAW_STREAM(_GET_DEVICE())
    return torch.cuda.current_stream().cuda_stream


def launch(fn, grid, block, args):
    """args：ctypes 值的串列（依 kernel 參數順序）。grid：(x, y, z)；block：x。"""
    params = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    e = dll().hipModuleLaunchKernel(fn, grid[0], grid[1], grid[2], block, 1, 1, 0, _stream(), params, None)
    if e:
        raise RuntimeError("hipModuleLaunchKernel = %d" % e)


def launch_packed(fn, grid, block, args_struct):
    """args_struct：ctypes.Structure，照 kernel 的參數區塊排好。"""
    size = ctypes.c_size_t(ctypes.sizeof(args_struct))
    extra = (ctypes.c_void_p * 5)(_LAUNCH_BUFFER_POINTER, ctypes.addressof(args_struct), _LAUNCH_BUFFER_SIZE,
                                  ctypes.addressof(size), _LAUNCH_END)
    e = dll().hipModuleLaunchKernel(fn, grid[0], grid[1], grid[2], block, 1, 1, 0, _stream(), None, extra)
    if e:
        raise RuntimeError("hipModuleLaunchKernel = %d" % e)


_EV = None
_NOOP = None                                                                # (Module, 函式)：flush_noop.co 的 fk_noop
_EVENT_DISABLE_TIMING = 0x2                                                 # hipEventDisableTiming（torch.cuda.Event() 的預設）
_FLUSH_ENV = os.environ.get("FRANKEN_FLUSH", "").strip()                    # 載入時讀一次：沒設＝自動、1＝都做、0＝都不做
_FLUSH_MODE = None                                                          # 第一次 flush 時決定（flush_mode() 回報）


def _decide_flush():
    """flush 要做的兩件事：E＝記錄 event（讓 PAL 立刻送出）、N＝接一個空 kernel（擋 #12571）。回傳 dict。
    - Linux：HIP 只有 ROCr 後端，兩件都不做。
    - Windows：讀 amdhip64_7.dll 匯出的旗標 GPU_ENABLE_PAL。HIP 初始化時會把它改寫成實際用的後端（0＝ROCr、1＝PAL；
      設 2 而 ROCr 起不來時也改寫成 1），所以要在初始化之後讀；第一次 flush 時前面已經發過 kernel，HIP 必定初始化過。
      0：兩件都不做；1：兩件都做；讀不到或其他值：不確定，兩件都做（和 12-04 起的行為相同）。
    - N 可以拿掉的時候：#12952（flush() 不再作廢還在跑的 event）進了正式版之後，用版本門檻判斷（還沒合併，先不判斷）。
    這是 HIP 的內部行為（rocm-systems#14996 那類改動合併的話，旗標會保留環境變數原本的值），所以讀不到預期的值時
    一律保守。"""
    if _FLUSH_ENV == "1":
        return {"backend": "not checked", "event": True, "noop": True, "reason": "FRANKEN_FLUSH=1"}
    if _FLUSH_ENV == "0":
        return {"backend": "not checked", "event": False, "noop": False, "reason": "FRANKEN_FLUSH=0"}
    note = "" if _FLUSH_ENV in ("", "auto") else " (FRANKEN_FLUSH=%r not understood, using auto)" % _FLUSH_ENV
    if os.name != "nt":
        return {"backend": "ROCr", "event": False, "noop": False, "reason": "not Windows: HIP has only ROCr" + note}
    try:
        v = ctypes.c_uint.in_dll(dll(), "GPU_ENABLE_PAL").value
    except (ValueError, OSError):
        return {"backend": "unknown", "event": True, "noop": True,
                "reason": "GPU_ENABLE_PAL not exported by the HIP runtime: keep both" + note}
    if v == 0:
        return {"backend": "ROCr", "event": False, "noop": False, "reason": "GPU_ENABLE_PAL=0 after init" + note}
    if v == 1:
        return {"backend": "PAL", "event": True, "noop": True, "reason": "GPU_ENABLE_PAL=1 after init" + note}
    return {"backend": "unknown", "event": True, "noop": True,
            "reason": "GPU_ENABLE_PAL=%d after init: unknown, keep both%s" % (v, note)}


def flush_mode():
    """flush 決定的結果（dict：backend、event、noop、reason）；還沒呼叫過 flush 時是 None。不會觸發決定。"""
    return dict(_FLUSH_MODE) if _FLUSH_MODE is not None else None


def flush_mode_text():
    """flush_mode() 的一行說明（給控制面的狀態用）。"""
    m = _FLUSH_MODE
    if m is None:
        return "not decided yet (decided at the first flush)"
    what = " + ".join(w for w, on in (("event", m["event"]), ("no-op kernel", m["noop"])) if on) or "nothing"
    return "%s: %s (%s)" % (m["backend"], what, m["reason"])


def _flush_none():
    pass


def _flush_event():
    e = _DLL.hipEventRecord(_EV, _stream())
    if e:
        raise RuntimeError("hipEventRecord = %d" % e)


def _flush_noop():
    e = _DLL.hipModuleLaunchKernel(_NOOP[1], 1, 1, 1, 32, 1, 1, 0, _stream(), None, None)
    if e:
        raise RuntimeError("hipModuleLaunchKernel(fk_noop) = %d" % e)


def _flush_both():
    d = _DLL
    s = _stream()
    e = d.hipEventRecord(_EV, s)
    if e:
        raise RuntimeError("hipEventRecord = %d" % e)
    e = d.hipModuleLaunchKernel(_NOOP[1], 1, 1, 1, 32, 1, 1, 0, s, None, None)
    if e:
        raise RuntimeError("hipModuleLaunchKernel(fk_noop) = %d" % e)


def _flush_first():
    global _FLUSH_IMPL, _FLUSH_MODE, _EV, _NOOP
    d = dll()
    mode = _decide_flush()
    if mode["event"] and _EV is None:
        ev = ctypes.c_void_p()
        e = d.hipEventCreateWithFlags(ctypes.byref(ev), _EVENT_DISABLE_TIMING)
        if e:
            raise RuntimeError("hipEventCreateWithFlags = %d" % e)
        _EV = ev
    if mode["noop"] and _NOOP is None:
        m = Module("flush_noop.co")
        _NOOP = (m, m.fn("fk_noop"))
    _FLUSH_IMPL = {(True, True): _flush_both, (True, False): _flush_event, (False, True): _flush_noop,
                   (False, False): _flush_none}[(mode["event"], mode["noop"])]
    _FLUSH_MODE = mode
    _FLUSH_IMPL()


_FLUSH_IMPL = _flush_first


def flush():
    """讓 HIP 立刻把攢著的指令送給 GPU（Windows 的 PAL 後端只在 256 個指令或 marker 時送出；記錄 event 是 marker）。
    12-03 起直接呼叫 hipEventRecord（torch.cuda.Event.record() 會再查一次目前的 stream，每次多 6 µs）。
    12-04 起記錄之後接著發一個空 kernel（fk_noop）：HIP 記錄 event 時會把各引擎「最後一個 event」的紀錄作廢
    （ROCm/rocm-systems#12571），作廢之後如果緊接著走 SDMA 的複製（讀回 pageable 記憶體，或從 pageable 記憶體上傳），
    複製不會等前面還沒跑完的 kernel，讀到舊值或覆寫還在被讀的資料，而且不報錯。作廢之後先發一個運算 kernel，
    紀錄就又有效。這台（R9700、torch 2.15.0+rocm10.1.0）的重現：只記錄 event 讀回、上傳各 50/50 出錯，接空 kernel
    後 0/50（tests\\test_flush.py）。CPU 多約 6 µs，GPU 幾乎不花時間；不改數值。
    12-05 起兩件事依實際的後端決定（_decide_flush；ROCr 與 Linux 都不做），第一次呼叫時決定一次。"""
    _FLUSH_IMPL()
