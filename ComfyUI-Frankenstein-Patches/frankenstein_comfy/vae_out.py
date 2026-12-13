# SPDX-License-Identifier: GPL-3.0-only
#
# vae_out.py - MiniMax H3 影片 VAE 解碼時，每段解完的影格非同步搬回主記憶體（結果逐位元相同）
# 本檔由 Claude（AI）撰寫，2026-12-14。
#
# 授權：本檔換掉 ComfyUI（Comfy-Org/ComfyUI，GPL-3.0）的 comfy/ldm/minimax/vae.py 的 MiniMaxH3VideoVAE.decode_temporal，
#   內容是它的複本加上改動，所以和 ComfyUI 用同一個授權。
#   This file is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
#   License version 3 as published by the Free Software Foundation. It is distributed WITHOUT ANY WARRANTY; without
#   even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See LICENSE.
#
# 原本：decode_temporal 每解完一個時間區段，就把 f32 的影格（864×480 一段 17 格約 85 MB）用 copy_ 寫進主記憶體裡的
#   輸出 buffer（pageable）。這是同步的複製（約 3.8 GB/s，一段約 22 ms），CPU 等它做完才去排下一段的 kernel，
#   GPU 在複製與 CPU 排下一段的這段時間閒著。
# 做法：輸出 buffer 在主記憶體（不在 GPU）時，每段先非同步複製到 pinned 的暫存（兩塊輪流用）、記一個 event、flush
#   （Windows 的 PAL 後端才做，見 frankenstein_core/hip.py），接著就去排下一段；暫存要再用、或解碼結束時，才等那個
#   event，在 CPU 上把暫存搬進輸出 buffer。GPU 算下一段時 CPU 同時做這個搬移。影格的值和原本相同（只是換了搬的方式）。
#   多用的主記憶體是兩塊 pinned 暫存（一段的大小，864×480 約 170 MB），解碼結束就放掉（PyTorch 的 pinned 快取留著重用）。
#   配不到 pinned 記憶體、輸出 buffer 在 GPU 上時照原本。
# 安全：比對 decode_temporal 的原始碼（去掉註解與空白的 token），和認得的版本（ComfyUI v0.48.0）不同就不裝。
# 逐位元相同，所以預設開；環境變數 FRANKEN_VAE_ASYNC_OUT=0 不裝（載入時讀一次）。
import collections
import logging

import torch

from .adaln import fingerprint

_STATE = {"installed": False, "reason": "not installed", "decodes": 0, "async_parts": 0, "sync_parts": 0,
          "fallback": None}
_ENABLED = False
_ORIG = {}                       # 類別 → 原本的 decode_temporal

# 認得的 ComfyUI 版本的 MiniMaxH3VideoVAE.decode_temporal（token 串的 sha256 前 16 個字）
KNOWN_VERSIONS = {
    "v0.48.0": "f9322c6c5ff3309c",
}


class _Stage:
    """影格從 GPU 搬回主記憶體的暫存：非同步複製到 pinned 的 buffer，晚一步才在 CPU 上搬進輸出 buffer。"""

    def __init__(self, depth=2):
        self.depth = depth
        self.pending = collections.deque()      # (event, pinned buffer, 輸出 buffer 的那一段)
        self.free = []                           # 用完的 pinned buffer（形狀相同時重用）
        self.flush = None

    def _buffer(self, src):
        for i, b in enumerate(self.free):
            if b.shape == src.shape and b.dtype == src.dtype:
                return self.free.pop(i)
        return torch.empty(src.shape, dtype=src.dtype, pin_memory=True)

    def put(self, dst, src):
        while len(self.pending) >= self.depth:
            self._finish_one()
        buf = self._buffer(src)
        buf.copy_(src, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        self.pending.append((ev, buf, dst))
        if self.flush is None:
            try:
                from ..frankenstein_core import hip
                self.flush = hip.flush
            except Exception:
                self.flush = False
        if self.flush:
            self.flush()

    def _finish_one(self):
        ev, buf, dst = self.pending.popleft()
        ev.synchronize()
        dst.copy_(buf)
        self.free.append(buf)

    def drain(self):
        while self.pending:
            self._finish_one()

    def abandon(self):
        """出錯時：等 GPU 做完再放掉暫存（不寫進輸出 buffer）。"""
        try:
            torch.cuda.current_stream().synchronize()
        except Exception:
            pass
        self.pending.clear()
        self.free.clear()


def _make_stage(dec):
    if dec.is_cuda or not torch.cuda.is_available():
        return None
    try:
        torch.empty(1, pin_memory=True)
    except Exception as e:
        _STATE["fallback"] = "pinned memory not available: %s" % e
        return None
    return _Stage()


def decode_temporal(self, z, output_buffer=None):
    # ComfyUI v0.48.0 的 MiniMaxH3VideoVAE.decode_temporal 的複本；改動只在 write_part（與最後的 drain）
    import comfy.model_management
    chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
    split_count = int(self.token_drop > 0) + 1

    if output_buffer is None:
        # finalized chunks stream out of VRAM so the full video never sits on the GPU
        output_buffer = torch.empty(self.decode_output_shape(z.shape), dtype=torch.float32,
                                    device=comfy.model_management.intermediate_device())

    pad_tokens, num_chunks = self._decode_temporal_chunks(z.shape[2])
    if pad_tokens > 0:
        pad_z = z[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)
        z = torch.cat([z, pad_z], dim=2)

    dec = output_buffer
    dec_overlap = None
    write_pos = 0
    stage = _make_stage(dec) if z.is_cuda else None
    _STATE["decodes"] += 1

    def write_part(part):
        nonlocal write_pos
        part_frames = part.shape[2]
        if part_frames <= 0:
            return
        part = self._finalize_pixels(part)
        copy_frames = min(part_frames, max(0, dec.shape[2] - write_pos))
        if copy_frames > 0:
            dst = dec[:, :, write_pos:write_pos + copy_frames, :, :]
            src = part[:, :, :copy_frames, :, :]
            if stage is not None and src.is_cuda:
                stage.put(dst, src)
                _STATE["async_parts"] += 1
            else:
                dst.copy_(src)
                _STATE["sync_parts"] += 1
            write_pos += copy_frames

    try:
        for i in range(num_chunks):
            t_start_idx = i * self.tokens_chunk_size
            t_end_idx = t_start_idx + self.tokens_chunk_size + self.token_overlap
            clip_z = z[:, :, t_start_idx:t_end_idx, :, :]

            clip_dec = self._adaptive_decode(clip_z)

            for j in range(split_count):
                f_start_idx = j * chunk_dec
                f_end_idx = min(f_start_idx + chunk_dec, clip_dec.shape[2])
                clip_dec_chunk = clip_dec[:, :, f_start_idx:f_end_idx, :, :]
                clip_dec_chunk = clip_dec_chunk[:, :, self.frame_pre_padding:, :, :]

                if j == 0:
                    if dec_overlap is not None:
                        clip_dec_chunk = self.blend(
                            dec_overlap, clip_dec_chunk, self.frame_overlap, dim=-3
                        )
                        dec_overlap = None
                    write_part(clip_dec_chunk)
                else:
                    dec_overlap = clip_dec_chunk.contiguous()

            if i == num_chunks - 1 and dec_overlap is not None:
                write_part(dec_overlap)
                dec_overlap = None

            del clip_dec, clip_z, clip_dec_chunk
        if stage is not None:
            stage.drain()
    except BaseException:
        if stage is not None:
            stage.abandon()
        raise

    return dec


decode_temporal._franken_vae_out = True


def _vae_class():
    import comfy.ldm.minimax.vae as v
    return v.MiniMaxH3VideoVAE


def install():
    try:
        cls = _vae_class()
    except Exception as e:
        _STATE["reason"] = "comfy.ldm.minimax.vae.MiniMaxH3VideoVAE not available (%s)" % e
        return False
    cur = cls.__dict__.get("decode_temporal")
    if cur is None:
        _STATE["reason"] = "MiniMaxH3VideoVAE has no decode_temporal"
        return False
    if getattr(cur, "_franken_vae_out", False):
        return True
    try:
        got = fingerprint(cur)
    except Exception as e:
        got = "error: %s" % e
    match = [v for v, h in KNOWN_VERSIONS.items() if h == got]
    if not match:
        _STATE["reason"] = ("ComfyUI's MiniMaxH3VideoVAE.decode_temporal source is not a known version (%s; known: %s): "
                            "not patched" % (got, ", ".join(KNOWN_VERSIONS)))
        return False
    _ORIG[cls] = cur
    cls.decode_temporal = decode_temporal
    _STATE.update(installed=True, reason="", source=match[0])
    logging.info("[Frankenstein] MiniMax H3 video VAE: decoded frames go back to system memory asynchronously "
                 "(FRANKEN_VAE_ASYNC_OUT=0 turns it off)")
    return True


def uninstall():
    """測試用：還原 decode_temporal。"""
    for cls, orig in list(_ORIG.items()):
        if getattr(cls.__dict__.get("decode_temporal"), "_franken_vae_out", False):
            cls.decode_temporal = orig
    _ORIG.clear()
    _STATE.update(installed=False, reason="uninstalled")


def installed():
    return _STATE["installed"]


# ---------------------------------------------------------------- 控制面的區段（只有狀態）
def section_status():
    if _STATE["installed"]:
        text = "on — %d decodes, %d parts copied asynchronously, %d synchronously" % (
            _STATE["decodes"], _STATE["async_parts"], _STATE["sync_parts"])
        if _STATE["fallback"]:
            text += " (%s)" % _STATE["fallback"]
    elif not _ENABLED:
        text = "off (FRANKEN_VAE_ASYNC_OUT=0)"
    else:
        text = "not installed (%s)" % _STATE["reason"]
    return {"features": {"vae_async_out": _STATE["installed"]}, "vae_out": dict(_STATE),
            "rows": [["MiniMax H3 video VAE: frames copied back asynchronously", text]]}


def register(enabled=True):
    global _ENABLED
    _ENABLED = bool(enabled)
    from .control import registry
    registry().SECTIONS["vae_out"] = {
        "title": "MiniMax H3 video VAE: frames copied back asynchronously", "order": 36,
        "plugin": "ComfyUI-Frankenstein-Patches",
        "fields": [],
        "note": ("The MiniMax H3 video VAE decodes in time chunks and copies each chunk's frames into the output buffer "
                 "in system memory with a synchronous copy, so the GPU waits while the copy runs and while the CPU "
                 "queues the next chunk. When on, each chunk is first copied asynchronously into a pinned staging "
                 "buffer (two in turn) and moved into the output buffer on the CPU while the GPU decodes the next "
                 "chunk. The frames are bit-identical. On by default. Environment variable FRANKEN_VAE_ASYNC_OUT=0 "
                 "turns it off (read at startup). This file is GPL-3.0-only, like the ComfyUI code it replaces."),
        "status": section_status,
    }
    return True
