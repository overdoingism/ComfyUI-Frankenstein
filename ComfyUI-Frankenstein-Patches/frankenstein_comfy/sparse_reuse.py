# SPDX-License-Identifier: GPL-3.0-only
#
# sparse_reuse.py - ComfyUI 的 block-sparse attention（「Model Sparse Attention」節點）在 MiniMax H3 上分段算 qkv 時，
#   GGUF 的權重只準備一次（結果逐位元相同）
# 本檔由 Claude（AI）撰寫，2026-12-12。
#
# 授權：本檔包住 ComfyUI（Comfy-Org/ComfyUI，GPL-3.0）的 comfy_extras/nodes_sparse_attention.py 的 h3_sparse_attention，
#   所以和 ComfyUI 用同一個授權。
#   This file is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
#   License version 3 as published by the Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; without
#   even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See LICENSE.
#
# 原本：h3_sparse_attention 把 qkv 的投影分成每 4096 列一段（PRODUCER_CHUNK）直接送進 kernel，每段呼叫一次
#   attn.qkv_proj。GGUF 的 Linear 每次呼叫都反量化（＋LoRA），所以約 3.8 萬列（768×1344×124）時每個區塊準備 10 次；
#   sol-attn 模式第一次呼叫時 producer 還會跑兩趟。
# 做法：包住 h3_sparse_attention。qkv_proj 的類別有 franken_weight_reuse（ComfyUI-Frankenstein-GGUF 的 GGUF Linear）時，
#   執行期間開它的範圍，各段共用一次準備好的權重（同一個 tensor，逐位元相同）。多佔的顯存是準備好的 qkv 權重
#   （H3 的 bf16 約 0.23 GB）留到函式結束（out_proj 算完）；稀疏的路徑本來就不建完整的 Q、K、V（bf16 約 1.6 GB）。
#   權重不是 GGUF（沒有這個屬性）時照原本。
# 安全：ComfyUI 以檔案路徑當名稱把 comfy_extras 的模組放進 sys.modules；找出定義 h3_sparse_attention 的模組，比對它的
#   原始碼（去掉註解與空白的 token），和認得的版本（ComfyUI v0.48.0）不同就不裝。節點的區塊替換在執行時才從模組取
#   h3_sparse_attention，所以換掉模組的屬性就生效。
# 逐位元相同，所以預設開；環境變數 FRANKEN_SPARSE_REUSE=0 不裝（載入時讀一次）。
import functools
import logging
import sys

from .adaln import fingerprint

_STATE = {"installed": False, "reason": "not installed", "reuse": 0, "plain": 0, "modules": 0}
_ENABLED = False
_ORIG = {}                       # 模組 → 原本的 h3_sparse_attention

# 認得的 ComfyUI 版本的 h3_sparse_attention（token 串的 sha256 前 16 個字）
KNOWN_VERSIONS = {
    "v0.48.0": "34a361175220b15f",
}


def _find_modules():
    """sys.modules 裡定義了 h3_sparse_attention 的模組（ComfyUI 的 comfy_extras/nodes_sparse_attention.py；
    以檔案路徑或 comfy_extras.nodes_sparse_attention 為名，可能不只一份）。"""
    found = []
    for m in list(sys.modules.values()):
        try:
            d = vars(m)
        except TypeError:
            continue
        if callable(d.get("h3_sparse_attention")) and "make_h3_block_patch" in d and "SparseAttnPatch" in d:
            if not any(m is x for x in found):
                found.append(m)
    return found


def _wrap(orig):
    @functools.wraps(orig)
    def h3_sparse_attention(attn, *args, **kwargs):
        scope = getattr(type(getattr(attn, "qkv_proj", None)), "franken_weight_reuse", None)
        if scope is None:
            _STATE["plain"] += 1
            return orig(attn, *args, **kwargs)
        _STATE["reuse"] += 1
        with scope():
            return orig(attn, *args, **kwargs)

    h3_sparse_attention._franken_sparse_reuse = True
    return h3_sparse_attention


def install():
    mods = _find_modules()
    if not mods:
        _STATE["reason"] = "comfy_extras/nodes_sparse_attention.py is not loaded"
        return False
    todo = []
    for m in mods:
        cur = m.h3_sparse_attention
        if getattr(cur, "_franken_sparse_reuse", False):
            continue
        try:
            got = fingerprint(cur)
        except Exception as e:
            got = "error: %s" % e
        match = [v for v, h in KNOWN_VERSIONS.items() if h == got]
        if not match:
            _STATE["reason"] = ("ComfyUI's h3_sparse_attention source is not a known version (%s; known: %s): not patched"
                                % (got, ", ".join(KNOWN_VERSIONS)))
            return False
        todo.append((m, cur, match[0]))
    for m, cur, ver in todo:
        _ORIG[m] = cur
        m.h3_sparse_attention = _wrap(cur)
        _STATE["source"] = ver
    _STATE.update(installed=True, reason="", modules=len(_ORIG))
    if todo:
        logging.info("[Frankenstein] MiniMax H3 block-sparse attention: GGUF qkv weights are prepared once for all "
                     "chunks (FRANKEN_SPARSE_REUSE=0 turns it off)")
    return True


def uninstall():
    """測試用：還原 h3_sparse_attention。"""
    for m, orig in list(_ORIG.items()):
        if getattr(getattr(m, "h3_sparse_attention", None), "_franken_sparse_reuse", False):
            m.h3_sparse_attention = orig
    _ORIG.clear()
    _STATE.update(installed=False, reason="uninstalled", modules=0)


def installed():
    return _STATE["installed"]


# ---------------------------------------------------------------- 控制面的區段（只有狀態）
def section_status():
    if _STATE["installed"]:
        text = "on — %d H3 sparse attention calls with GGUF qkv weights prepared once, %d with other weights" % (
            _STATE["reuse"], _STATE["plain"])
    elif not _ENABLED:
        text = "off (FRANKEN_SPARSE_REUSE=0)"
    else:
        text = "not installed (%s)" % _STATE["reason"]
    return {"features": {"sparse_reuse": _STATE["installed"]}, "sparse_reuse": dict(_STATE),
            "rows": [["MiniMax H3 sparse attention: GGUF qkv weights prepared once", text]]}


def register(enabled=True):
    global _ENABLED
    _ENABLED = bool(enabled)
    from .control import registry
    registry().SECTIONS["sparse_reuse"] = {
        "title": "MiniMax H3 sparse attention: GGUF qkv weights prepared once", "order": 34,
        "plugin": "ComfyUI-Frankenstein-Patches",
        "fields": [],
        "note": ("ComfyUI's Model Sparse Attention node computes the MiniMax H3 qkv projection in 4096-row chunks, and a "
                 "GGUF Linear dequantizes its weight (plus LoRA) on every call. When on, the chunks of one block share "
                 "one prepared weight (ComfyUI-Frankenstein-GGUF's weight reuse scope), so the result is bit-identical. "
                 "On by default. Environment variable FRANKEN_SPARSE_REUSE=0 turns it off (read at startup). "
                 "This file is GPL-3.0-only, like the ComfyUI code it wraps."),
        "status": section_status,
    }
    return True
