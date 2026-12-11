# build.py - 把 kernels\*.hip 編成 gfx1201 的 code object（frankenstein_core\bin\*.co），並放入 frankenstein-wmma 的 code object
# 本檔由 Claude（AI）撰寫，2026-12-02。
# 用法：python tools\build.py [--clang <clang++.exe>] [--frank-dir <frankenstein-wmma 的 build 目錄>]
#   預設 clang：執行本檔的 python 裝的 rocm-sdk-devel（pip 套件 _rocm_sdk_devel）；
#   也可以用環境變數 FRANKEN_CLANG（clang++ 本身）或 FRANKEN_ROCM_DEVEL（_rocm_sdk_devel 的目錄）。
#   frankenstein-wmma（MIT）的 code object 由它自己的 tools\build.sh 產生（frank_v2：mkv1.py --frag；
#   frank_v2_{bf16,f16}、frank_v2_i8_{bf16,f16,f32}：mkepi.py），這裡只複製進來；目錄預設是
#   ..\..\src\frankenstein-wmma\build（相對於本 repo），也可以用環境變數 FRANKEN_WMMA_DIR。
#   路徑不寫死（2026-12-05）；code object 和作業系統無關。
import argparse
import importlib.util
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BIN = os.path.join(ROOT, "frankenstein_core", "bin")
KERNELS = ["gguf_dequant", "linear_quant", "weight_prep", "attn_fwd", "nvfp4_dequant", "flush_noop", "rms_rope", "swiglu", "adaln"]                 # 名稱＝kernels\<名稱>.hip → frankenstein_core\bin\<名稱>.co
FRANK = ["frank_v2", "frank_v2_bf16", "frank_v2_f16", "frank_v2_i8_bf16", "frank_v2_i8_f16", "frank_v2_i8_f32"]
DEFAULT_FRANK_DIR = os.environ.get("FRANKEN_WMMA_DIR") or os.path.normpath(
    os.path.join(ROOT, "..", "..", "src", "frankenstein-wmma", "build"))


def default_clang():
    if os.environ.get("FRANKEN_CLANG"):
        return os.environ["FRANKEN_CLANG"]
    devel = os.environ.get("FRANKEN_ROCM_DEVEL")
    if not devel:
        spec = importlib.util.find_spec("_rocm_sdk_devel")
        if spec is None or not spec.origin:
            return None
        devel = os.path.dirname(spec.origin)
    return os.path.join(devel, "lib", "llvm", "bin", "clang++.exe" if os.name == "nt" else "clang++")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clang", default=default_clang())
    ap.add_argument("--frank-dir", default=DEFAULT_FRANK_DIR)
    ap.add_argument("--only", default="", help="只編這幾個 kernel（逗號分隔，例如 nvfp4_dequant）；不複製 frankenstein-wmma")
    a = ap.parse_args()
    only = [x.strip() for x in a.only.split(",") if x.strip()]
    for x in only:
        if x not in KERNELS:
            sys.exit("unknown kernel %s (known: %s)" % (x, ", ".join(KERNELS)))
    if not a.clang or not os.path.exists(a.clang):
        sys.exit("clang not found (%s): run with a python that has rocm-sdk-devel, "
                 "or set FRANKEN_CLANG / FRANKEN_ROCM_DEVEL, or pass --clang" % a.clang)
    devel =os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(a.clang))))
    os.makedirs(BIN, exist_ok=True)
    for k in (only or KERNELS):
        out = os.path.join(BIN, k + ".co")
        cmd = [a.clang, "-x", "hip", os.path.join(ROOT, "kernels", k + ".hip"), "--offload-arch=gfx1201",
               "--offload-device-only", "--no-gpu-bundle-output", "-O3", "-std=c++17",
               "--rocm-path=" + devel, "--rocm-device-lib-path=" + os.path.join(devel, "lib", "llvm", "amdgcn", "bitcode"),
               "-fhip-fp32-correctly-rounded-divide-sqrt", "-Wall", "-o", out + ".tmp"]
        print(" ".join(cmd), flush=True)
        r = subprocess.run(cmd)
        if r.returncode:
            sys.exit(r.returncode)
        os.replace(out + ".tmp", out)                           # 完整了才改名
        print("built", out, os.path.getsize(out), "bytes", flush=True)
    for f in ([] if only else FRANK):
        src = os.path.join(a.frank_dir, f + ".co")
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(BIN, f + ".co"))
            print("copied", src)
        else:
            print("not found (kept the existing copy, if any):", src)


if __name__ == "__main__":
    main()
