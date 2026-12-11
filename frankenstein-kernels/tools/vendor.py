# vendor.py - 把 frankenstein_core（Python 介面＋編好的 code object）複製進 ComfyUI 插件，記錄來源 commit
# 本檔由 Claude（AI）撰寫，2026-12-02（kernel 獨立成 frankenstein-kernels，插件各放一份複本）。
# 用法：python tools\vendor.py <插件的目錄> [--allow-dirty]
# - 只複製 git 追蹤的檔案（frankenstein_core\ 底下，含 bin\*.co）和 third_party\ 的第三方授權。
# - 插件裡的 frankenstein_core\ 整個換掉（先寫到 .tmp 目錄，完整了才換）；VENDOR.txt 記錄來源 commit 與每個檔案的
#   git blob id（在插件的 repo 裡用 git hash-object <檔案> 核對，和換行設定無關）。
# - 來源有未提交的改動時拒絕（--allow-dirty 時照做，commit 後面標 +dirty）。
# - 插件裡已有 frankenstein_core\ 但沒有 VENDOR.txt（不是這個腳本放的）時拒絕，不覆蓋。
import argparse
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = "frankenstein_core"
EXTRA = ["third_party"]                     # 照原路徑複製到插件的根目錄


def git(*args):
    return subprocess.run(["git", "-C", ROOT] + list(args), check=True, capture_output=True, text=True,
                          encoding="utf-8").stdout


def tracked():
    """[(blob id, 路徑)]：git 追蹤的 frankenstein_core\\ 與 third_party\\ 的檔案。"""
    out = []
    for entry in git("ls-files", "-s", "-z", "--", PKG, *EXTRA).split("\0"):
        if entry:
            meta, path = entry.split("\t", 1)
            out.append((meta.split()[1], path))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dest", help="插件的根目錄（例如 repos\\ComfyUI-Frankenstein-GGUF）")
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args()
    dest = os.path.abspath(a.dest)
    if not os.path.isdir(dest):
        sys.exit("not a directory: %s" % dest)
    if os.path.normcase(dest) == os.path.normcase(ROOT):
        sys.exit("destination is this repository")

    files = tracked()
    dirty = git("status", "--porcelain", "--", PKG, *EXTRA).strip()
    if dirty and not a.allow_dirty:
        sys.exit("frankenstein-kernels has uncommitted changes (commit first, or --allow-dirty):\n" + dirty)
    commit = git("rev-parse", "HEAD").strip()
    date = git("log", "-1", "--format=%cI").strip()

    old = os.path.join(dest, PKG)
    if os.path.exists(old) and not os.path.exists(os.path.join(old, "VENDOR.txt")):
        sys.exit("%s exists but has no VENDOR.txt (not placed by this script); not overwriting" % old)

    tmp = old + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    lines = []
    for blob, f in files:
        if f.startswith(PKG + "/"):
            out = os.path.join(tmp, *f.split("/")[1:])
        else:
            out = os.path.join(dest, *f.split("/"))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copyfile(os.path.join(ROOT, f), out)
        lines.append("%s  %s" % (blob, f))
    with open(os.path.join(tmp, "VENDOR.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("frankenstein-kernels %s%s (%s)\n" % (commit, " +dirty" if dirty else "", date))
        fh.write("Copied by tools/vendor.py of frankenstein-kernels. Do not edit here: change frankenstein-kernels,\n"
                 "commit, and copy again.\n")
        fh.write("Git blob ids of the copied files (check with: git hash-object <file>):\n\n")
        fh.write("\n".join(lines) + "\n")
    if os.path.exists(old):
        shutil.rmtree(old)
    os.replace(tmp, old)
    print("vendored frankenstein-kernels %s%s -> %s (%d files)" % (commit[:7], " +dirty" if dirty else "", dest, len(files)))


if __name__ == "__main__":
    main()
