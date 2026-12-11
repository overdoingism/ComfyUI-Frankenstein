# SPDX-License-Identifier: GPL-3.0-only
#
# adaln.py - MiniMax H3 的 DiT 區塊：adaLN 的 RMSNorm＋調變與閘門殘差合成 kernel（結果逐位元相同）
# 本檔由 Claude（AI）撰寫，2026-12-09。
#
# 授權：本檔換掉 ComfyUI（Comfy-Org/ComfyUI，GPL-3.0）的 comfy.ldm.minimax.model.DiTBlock.forward，照它的內容重寫，
#   所以和 ComfyUI 用同一個授權。
#   This file is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
#   License version 3 as published by the Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; without
#   even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See LICENSE.
#
# 原本（每個 DiT 區塊；segment 是 (a, b, row)）：
#   h = _mod_scale_shift(norm1(x), shift_msa, scale_msa, segs)   # rms_norm 寫一份 h，每段 mul_(1 ＋ scale.to(bf16))、add_(shift.to(bf16))
#   x = _mod_gate(x, gate_msa, attn(h), segs)                    # 每段 addcmul_(attn_out, gate.to(bf16))
#   h = _mod_scale_shift(norm2(x), shift_mlp, scale_mlp, segs)
#   return _mod_gate(x, gate_mlp, mlp(h), segs)
#   調變向量（f32）每段每次轉型一次（一層 18 次左右），mul_、add_、addcmul_、norm 各讀寫一趟。
# 做法：三個 kernel（frankenstein_core/adaln.py，frankenstein-kernels 的複本）：
#   norm1＋調變（讀 x、寫 h）、閘門＋norm2＋調變（讀 x、attn_out，寫 x、h）、閘門（讀 x、mlp_out，寫 x）；
#   調變向量直接讀 f32、在 kernel 裡轉成 bf16。RMSNorm 照 PyTorch 的 _fused_rms_norm 的歸約順序，其他照 PyTorch 的
#   逐元素運算捨入，所以結果和原本逐位元相同（frankenstein-kernels 的 tests/test_adaln.py）。
#   接不下的情況（x 不是 bf16／不連續、segment 的 row 是 tensor（每個 token 不同的時間步）、norm 的 weight 不是 bf16 等）
#   那一段走原本的函式。norm 的 weight 照 comfy.ops 的 RMSNorm 取（要轉型或有 weight_function 時經 cast_weight）。
# 安全：載入時比對 ComfyUI 的 DiTBlock.forward、_mod_row、_mod_scale_shift、_mod_gate 的原始碼（去掉註解與空白的 token），
#   和認得的版本（ComfyUI v0.47.3、v0.48.0）都不同就不裝。
#   v0.48.0 起 token 超過 MLP_CHUNK_TOKENS 時 MLP 分兩半算、結果寫回 h（fc1 的暫存減半）；認得的是 v0.48.0 時照做。
#   分兩半時，MLP 的 Linear 的類別有 franken_weight_reuse（ComfyUI-Frankenstein-GGUF 的 GGUF Linear）就開它的範圍：
#   GGUF 的權重每次呼叫都要反量化（＋LoRA），範圍內兩半共用一次的結果（逐位元相同；多佔的是兩層準備好的權重，
#   MLP 結束就放掉）。上游的寫法每半各準備一次，H3（GGUF＋LoRA）每步慢約 8%。
# 逐位元相同，所以預設開；環境變數 FRANKEN_ADALN=0 不裝（載入時讀一次）。
import contextlib
import hashlib
import inspect
import io
import logging
import textwrap
import tokenize

_STATE = {"installed": False, "reason": "not installed", "fused": 0, "fallback": 0, "kernel_error": None,
          "last_fallback": "", "mlp_halves": 0, "mlp_halves_reuse": 0}
_ENABLED = False
_ORIG = None
_FA = None                       # frankenstein_core.adaln（載入成功後）；False＝不能用
_MM = None                       # comfy.ldm.minimax.model
_RUN_EVERY_OP = None
_CHUNK = False                   # 認得的版本是不是 MLP 分兩半的（v0.48.0 起）

# 認得的 ComfyUI 版本的原始碼（token 串的 sha256 前 16 個字）；chunk＝MLP 分兩半（mm.MLP_CHUNK_TOKENS）
KNOWN_VERSIONS = {
    "v0.47.3": {"chunk": False, "src": {
        "DiTBlock.forward": "1f54be93e3523375",
        "_mod_row": "5a4220a213d951a5",
        "_mod_scale_shift": "1a88ba902bc591bf",
        "_mod_gate": "74363475f18bc0f2",
    }},
    "v0.48.0": {"chunk": True, "src": {
        "DiTBlock.forward": "17826032279493b9",
        "_mod_row": "5a4220a213d951a5",
        "_mod_scale_shift": "1a88ba902bc591bf",
        "_mod_gate": "74363475f18bc0f2",
    }},
}


def fingerprint(obj):
    src = textwrap.dedent(inspect.getsource(obj))
    skip = (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER)
    toks = [t.string for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type not in skip]
    return hashlib.sha256(" ".join(toks).encode()).hexdigest()[:16]


def _kernel():
    global _FA
    if _FA is None:
        try:
            from ..frankenstein_core import adaln as fa
            fa.load()
            _FA = fa
        except Exception as e:
            _FA = False
            _STATE["kernel_error"] = "%s: %s" % (type(e).__name__, e)
            logging.warning("[Frankenstein] adaLN kernel not available (%s); ComfyUI's DiT block is used",
                            _STATE["kernel_error"])
    return _FA


def _weight_ctx(norm, x):
    """同 comfy.ops 的 RMSNorm.forward 取 weight：要轉型或有 weight_function 時經 cast_weight，否則直接用。"""
    if norm.comfy_cast_weights or len(norm.weight_function) > 0 or len(norm.bias_function) > 0:
        return norm.cast_weight(x)
    return contextlib.nullcontext((norm.weight, None))


def _int_rows(segments):
    return all(isinstance(r, int) and not isinstance(r, bool) for _, _, r in segments)


def _reuse_scope(mlp):
    """MLP 分兩半時，權重只準備一次的範圍：子模組的類別有 franken_weight_reuse（ComfyUI-Frankenstein-GGUF 的 GGUF Linear）
    就用它；沒有（一般的權重、沒裝 GGUF 插件）就什麼都不做。"""
    for m in mlp.children():
        f = getattr(type(m), "franken_weight_reuse", None)
        if f is not None:
            _STATE["mlp_halves_reuse"] += 1
            return f()
    _STATE["mlp_halves"] += 1
    return contextlib.nullcontext()


def _fallback(why):
    _STATE["fallback"] += 1
    _STATE["last_fallback"] = why


def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
    mm = _MM
    attention = self.attn if attention is None else attention
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
    fa = _kernel() if (getattr(x, "is_cuda", False) and _int_rows(mod_segments)) else None
    used = 0
    # norm1 ＋ 調變
    h = None
    if fa:
        _RUN_EVERY_OP()
        with _weight_ctx(self.norm1, x) as (w, _):
            segs = [(a, b, shift_msa[r], scale_msa[r]) for a, b, r in mod_segments]
            if fa.supported(x, segs, w=w, eps=self.norm1.eps, nvec=2):
                h = fa.norm_mod(x, w, self.norm1.eps, segs)
                used += 1
    if h is None:
        h = mm._mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
    a_out = attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options)
    # 閘門 ＋ norm2 ＋ 調變
    h = None
    if fa:
        _RUN_EVERY_OP()
        with _weight_ctx(self.norm2, x) as (w, _):
            segs = [(a, b, gate_msa[r], shift_mlp[r], scale_mlp[r]) for a, b, r in mod_segments]
            if fa.supported(x, segs, o=a_out, w=w, eps=self.norm2.eps, nvec=3):
                h = fa.gate_norm_mod(x, a_out, w, self.norm2.eps, segs)
                used += 1
    if h is None:
        x = mm._mod_gate(x, gate_msa, a_out, mod_segments)
        h = mm._mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
    if _CHUNK and h.shape[0] > mm.MLP_CHUNK_TOKENS:
        # 同 ComfyUI v0.48.0：MLP 分兩半算、寫回 h（fc1 的 [tokens, 2 * ffn] 暫存減半）。
        # 權重每次呼叫都要準備的 Linear（GGUF：反量化＋LoRA）在範圍內只準備一次，兩半共用（逐位元相同）
        with _reuse_scope(self.mlp):
            for hs in h.tensor_split(2):
                hs.copy_(self.mlp(hs))
        m_out = h
    else:
        m_out = self.mlp(h)
    # 閘門
    out = None
    if fa:
        segs = [(a, b, gate_mlp[r]) for a, b, r in mod_segments]
        if fa.supported(x, segs, o=m_out, nvec=1):
            out = fa.gate(x, m_out, segs)
            used += 1
    if out is None:
        out = mm._mod_gate(x, gate_mlp, m_out, mod_segments)
    if used == 3:
        _STATE["fused"] += 1
    else:
        _fallback("kernel not available" if not fa else
                  "%d of 3 steps through ComfyUI (x %s %s %s)" % (3 - used, tuple(x.shape), x.dtype,
                                                                 "contiguous" if x.is_contiguous() else "strided"))
    return out


forward._franken_adaln = True


def install():
    global _ORIG, _MM, _RUN_EVERY_OP, _CHUNK
    try:
        import comfy.ldm.minimax.model as mm
        import comfy.ops as ops
    except Exception as e:
        _STATE["reason"] = "comfy.ldm.minimax.model not importable (%s)" % e
        return False
    cls = getattr(mm, "DiTBlock", None)
    if cls is None or not callable(getattr(ops, "run_every_op", None)):
        _STATE["reason"] = "comfy.ldm.minimax.model.DiTBlock not found"
        return False
    if getattr(cls.forward, "_franken_adaln", False):
        _STATE.update(installed=True, reason="")
        return True
    objs = {"DiTBlock.forward": cls.forward, "_mod_row": getattr(mm, "_mod_row", None),
            "_mod_scale_shift": getattr(mm, "_mod_scale_shift", None), "_mod_gate": getattr(mm, "_mod_gate", None)}
    got = {}
    for name, obj in objs.items():
        try:
            got[name] = fingerprint(obj) if obj is not None else None
        except Exception as e:
            got[name] = "error: %s" % e
    match = [v for v, k in KNOWN_VERSIONS.items() if k["src"] == got]
    if not match:
        _STATE["reason"] = ("ComfyUI's DiT block source is not a known version (%s; known: %s): not patched"
                            % (", ".join("%s %s" % kv for kv in got.items()), ", ".join(KNOWN_VERSIONS)))
        return False
    chunk = KNOWN_VERSIONS[match[0]]["chunk"]
    if chunk and not isinstance(getattr(mm, "MLP_CHUNK_TOKENS", None), int):
        _STATE["reason"] = "comfy.ldm.minimax.model.MLP_CHUNK_TOKENS not found: not patched"
        return False
    _MM, _RUN_EVERY_OP, _CHUNK = mm, ops.run_every_op, chunk
    _STATE["source"] = match[0]
    _ORIG = cls.forward
    cls.forward = forward
    _STATE.update(installed=True, reason="")
    logging.info("[Frankenstein] MiniMax H3 DiT: adaLN norm, modulation and gated residuals run as fused kernels "
                 "(FRANKEN_ADALN=0 turns it off)")
    return True


def uninstall():
    """測試用：還原 DiTBlock.forward。"""
    global _ORIG
    import comfy.ldm.minimax.model as mm
    if _ORIG is not None and getattr(mm.DiTBlock.forward, "_franken_adaln", False):
        mm.DiTBlock.forward = _ORIG
    _ORIG = None
    _STATE.update(installed=False, reason="uninstalled")


def installed():
    return _STATE["installed"]


# ---------------------------------------------------------------- 控制面的區段（只有狀態）
def section_status():
    if _STATE["installed"]:
        text = "on — %d DiT blocks fused, %d partly through ComfyUI" % (_STATE["fused"], _STATE["fallback"])
        if _STATE["last_fallback"]:
            text += " (last: %s)" % _STATE["last_fallback"]
        if _STATE["kernel_error"]:
            text += "; kernel not available (%s)" % _STATE["kernel_error"]
        if _STATE["mlp_halves"] or _STATE["mlp_halves_reuse"]:
            text += "; MLP in two halves %d times (%d with GGUF weights prepared once)" % (
                _STATE["mlp_halves"] + _STATE["mlp_halves_reuse"], _STATE["mlp_halves_reuse"])
    elif not _ENABLED:
        text = "off (FRANKEN_ADALN=0)"
    else:
        text = "not installed (%s)" % _STATE["reason"]
    return {"features": {"adaln": _STATE["installed"]}, "adaln": dict(_STATE),
            "rows": [["MiniMax H3 adaLN in fused kernels", text]]}


def register(enabled=True):
    global _ENABLED
    _ENABLED = bool(enabled)
    from .control import registry
    registry().SECTIONS["adaln"] = {
        "title": "MiniMax H3 adaLN in fused kernels", "order": 33, "plugin": "ComfyUI-Frankenstein-Patches",
        "fields": [],
        "note": ("Each MiniMax H3 DiT block runs RMSNorm, the adaLN scale/shift and the gated residual adds as "
                 "separate PyTorch ops (plus a dtype cast of the modulation vectors per segment). When on, they run "
                 "as three fused kernels that follow PyTorch's reduction order and rounding, so the result is "
                 "bit-identical. On by default. Environment variable FRANKEN_ADALN=0 turns it off (read at startup). "
                 "This file is GPL-3.0-only, like the ComfyUI code it patches."),
        "status": section_status,
    }
    return True
