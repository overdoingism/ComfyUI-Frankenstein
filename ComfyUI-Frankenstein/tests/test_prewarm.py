# test_prewarm.py - frankenstein_comfy.prewarm 的檢查（GPU；不需要 ComfyUI，直接呼叫背景執行緒做的那一段）：
#   - 找得到 CK 分組卷積庫與 rocBLAS（rocm_sdk 的 miopen 所在目錄），兩步都完成、沒有錯誤、狀態有記錄。
#   - 預先載入後 MIOpen 的卷積（fp32 的 1×1 與轉置卷積，經 rocBLAS）結果，和另一個沒有預先載入的全新程序逐位元相同。
#   - 12-06：載入前先建好 asyncio 預設 executor 的執行緒（_warm_executor），之後同時 n 個工作不再建新的；已經有上限較小的
#     executor 時照它的上限、不會等 barrier 逾時（這一段不用 GPU）。
#   - 12-07：第二次送 n 個工作之前，先等 executor 的 n 個執行緒都算成閒著（_settle_idle）。ThreadPoolExecutor 的執行緒
#     做完工作（future 已經有結果）之後，回到迴圈發現佇列空了才把自己算成閒著；gather 一回來就送，有時還沒算完，
#     executor 就再建一個（max_workers 是 min(32, CPU＋4)），這一項約 1/4 的機會失敗（8 → 9）。只是檢查的時機問題，
#     prewarm 本身不受影響（之後的網頁請求不會在執行緒剛做完的幾 ms 內一起來；真的來了也只是多建一個）。
# 本檔由 Claude（AI）撰寫，2026-12-05。用法：python -B tests\test_prewarm.py（ComfyUI 的 venv；MIOpen 要開，
#   和 ComfyUI 相同：設 COMFYUI_ENABLE_MIOPEN 的話 ComfyUI 才開，這裡 torch 預設就開）
import hashlib
import importlib.util
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = 0


def check(name, ok, detail=""):
    global fails
    print("%-72s %s %s" % (name, "OK" if ok else "FAIL", detail))
    if not ok:
        fails += 1


def load_prewarm():
    spec = importlib.util.spec_from_file_location("franken_prewarm", os.path.join(ROOT, "frankenstein_comfy",
                                                                                  "prewarm.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def conv_digest():
    import torch
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 64, 300, generator=g).cuda()
    w1 = torch.randn(128, 64, 1, generator=g).cuda()
    wt = torch.randn(128, 32, 10, generator=g).cuda()
    with torch.inference_mode():
        y = F.conv1d(x, w1)
        z = F.conv_transpose1d(y, wt, stride=5, padding=3)
    torch.cuda.synchronize()
    return hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest()[:16]


if len(sys.argv) > 1 and sys.argv[1] == "--child":
    import torch
    if sys.argv[2] == "warm":
        pw = load_prewarm()
        pw._run(torch.device("cuda", 0))
    print("DIGEST", conv_digest())
    sys.exit(0)

import asyncio  # noqa: E402
import concurrent.futures  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402


async def _settle_idle(loop, n, timeout=1.0):
    """等預設 executor 的 n 個執行緒都算成閒著（見檔頭 12-07）。看 CPython 的 _idle_semaphore；沒有這個屬性時等 0.2 s。"""
    sem = getattr(getattr(loop, "_default_executor", None), "_idle_semaphore", None)
    if sem is None or not hasattr(sem, "_value"):
        await asyncio.sleep(0.2)
        return
    t0 = time.perf_counter()
    while sem._value < n and time.perf_counter() - t0 < timeout:   # 逾時就照樣送，讓下一項檢查報出來
        await asyncio.sleep(0.001)


async def _executor_check(pre_set=None):
    """_warm_executor：建好 n 個執行緒；之後同時 n 個工作不再建新的。pre_set：先設一個上限較小的 executor。"""
    loop = asyncio.get_running_loop()
    if pre_set:
        loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(max_workers=pre_set))
    before = threading.active_count()
    n, dt = await pw0._warm_executor()
    made = threading.active_count() - before
    await _settle_idle(loop, n)
    b = threading.Barrier(n)
    await asyncio.gather(*[loop.run_in_executor(None, b.wait, 2.0) for _ in range(n)])
    again = threading.active_count() - before
    return n, dt, made, again


pw0 = load_prewarm()                               # 12-06：先建 asyncio executor 的執行緒（不用 GPU）
cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
n, dt, made, again = asyncio.run(_executor_check())
check("executor threads created before loading", n == min(pw0.EXECUTOR_THREADS, cpus + 4) and made == n and dt < 1.0,
      "n %d, made %d, %.3f s" % (n, made, dt))
check("then n concurrent jobs create no new thread", again == made, "%d -> %d" % (made, again))
t0 = time.perf_counter()
n, dt, made, again = asyncio.run(_executor_check(pre_set=3))
check("a smaller executor already set: n follows its limit, no wait", n == 3 and made == 3
      and time.perf_counter() - t0 < 1.5, "n %d, made %d, %.3f s" % (n, made, time.perf_counter() - t0))

os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
_tmp = tempfile.mkdtemp(prefix="franken-prewarm-test-")   # MIOpen 的 user db 與 kernel 快取（子程序共用），不寫進使用者的預設目錄
os.environ["MIOPEN_USER_DB_PATH"] = os.path.join(_tmp, "db")
os.environ["MIOPEN_CUSTOM_CACHE_DIR"] = os.path.join(_tmp, "kernels")
import torch  # noqa: E402

pw = load_prewarm()
dev = torch.device("cuda", 0)
check("CK library found", os.path.isfile(pw._ck_path(dev)), pw._ck_path(dev))
check("rocBLAS found", os.path.isfile(pw._rocblas_path()), pw._rocblas_path())
pw._run(dev)
steps = {s["step"]: s for s in pw._STATE["steps"]}
check("both steps ran", list(steps) == ["ck", "rocblas"], str(pw._STATE["steps"]))
check("no error, done", pw._STATE["error"] is None and pw._STATE["done"], str(pw._STATE["error"]))
check("step info is the file name", steps.get("ck", {}).get("info", "").startswith(("MIOpenCK", "libMIOpenCK")) and
      "rocblas" in steps.get("rocblas", {}).get("info", ""))

digests = {}
for mode in ("cold", "warm"):
    out = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), "--child", mode], capture_output=True,
                         text=True)
    d = [ln.split()[1] for ln in out.stdout.splitlines() if ln.startswith("DIGEST")]
    digests[mode] = d[0] if d else None
    check("child %s ran" % mode, out.returncode == 0 and d, out.stderr[-300:])
check("conv result same with and without prewarm (fresh processes)", digests["cold"] == digests["warm"] is not None,
      str(digests))
shutil.rmtree(_tmp, ignore_errors=True)
print("FAILS:", fails)
sys.exit(1 if fails else 0)
