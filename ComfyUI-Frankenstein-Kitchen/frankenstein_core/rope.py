# rope.py - head dim 64／128 的 RMSNorm＋RoPE（kernels\rms_rope.hip），和 comfy-kitchen 0.2.41（0.2.42 的這部分相同）的
#   HIP 版逐位元相同
# 本檔由 Claude（AI）撰寫，2026-12-06（head dim 64）；2026-12-09 加 head dim 128（kitchen 的 wave32 版的算法）。
#
# rms_rope(q, k, freqs, q_scale, k_scale, eps, rot_dim, split_half, inplace)：參數同 comfy-kitchen 的 rms_rope 系列
#   （q、k：(batch, dim1, dim2, D)，D＝64 或 128；freqs：(fb, fd1, fd2, rot_dim/2, 2, 2)，前三維是 1 或和 q 相同；
#   scale：D 個元素）。回傳 (q_out, k_out)（k 是 None 時 k_out 也是 None）；inplace 時寫回 q、k。
#   不支援的情況回傳 None，由呼叫端走原本的路徑。檢查照 kitchen 的 dlpack_bindings.cpp（require_rope_shapes 等）。
#   head dim 128 另外要求：q、k 的最後一維連續、每列的起點 4 bytes 對齊；split half 時 rot_dim 是 4 的倍數。
#   2026-12-14：head dim 64 在符合 head dim 128 的條件時改用向量版（rms_rope_d64v_*，每個 lane 一次讀 4 bytes、一個 wave
#   處理連續幾列），結果和原本的 d64 版逐位元相同；不符合時照舊。D64_VEC＝False（或環境變數 FRANKEN_ROPE_D64V=0，
#   載入時讀一次）一律用原本的 d64 版（比較用）。
import ctypes
import os

import torch

from . import hip

HEAD_DIMS = (64, 128)
D64_VEC = os.environ.get("FRANKEN_ROPE_D64V", "1") != "0"
_XC = {torch.float16: "h", torch.bfloat16: "b"}
_SC = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}         # kitchen 的 dtype 編碼
_MOD = None
_FN = {}


class _Args(ctypes.Structure):                                          # kernels\rms_rope.hip 的 RopeArgs
    _fields_ = ([(n, ctypes.c_void_p) for n in ("q", "k", "f", "qs", "ks", "qo", "ko")]
                + [(n, ctypes.c_longlong) for n in ("rows", "dim1", "dim2", "fb", "fd1", "fd2",
                                                     "sx_b", "sx_d1", "sx_d2", "sx_d", "so_b", "so_d1", "so_d2", "so_d",
                                                     "sf_b", "sf_d1", "sf_d2", "sf_d", "sf_rot", "sf_pair")]
                + [("rot", ctypes.c_int), ("s_code", ctypes.c_int), ("eps", ctypes.c_float), ("has_k", ctypes.c_int)])


class _Args128(ctypes.Structure):                                       # kernels\rms_rope.hip 的 Rope128Args
    _fields_ = ([(n, ctypes.c_void_p) for n in ("q", "k", "f", "qs", "ks", "qo", "ko")]
                + [(n, ctypes.c_longlong) for n in ("rows", "dim1", "dim2", "fb", "fd1", "fd2",
                                                     "sx_b", "sx_d1", "sx_d2", "so_b", "so_d1", "so_d2",
                                                     "sf_b", "sf_d1", "sf_d2", "sf_d", "sf_rot", "sf_pair")]
                + [("rot", ctypes.c_int), ("s_code", ctypes.c_int), ("eps", ctypes.c_float), ("has_k", ctypes.c_int),
                   ("rpw", ctypes.c_int), ("fvec", ctypes.c_int)])


def _mod():
    global _MOD
    if _MOD is None:
        hip.require_gfx1201()
        _MOD = hip.Module("rms_rope.co")
    return _MOD


def _eff(t):
    """長度 1 的維度的 stride 不算（kitchen 的 require_rope_layout 也跳過）。"""
    return tuple(s if n > 1 else 0 for n, s in zip(t.shape, t.stride()))


def _vec_ok(t):
    """head dim 128：最後一維連續、每列的起點 4 bytes 對齊（以 32 位元讀寫兩個元素）。"""
    e = _eff(t)
    return t.stride(3) == 1 and t.data_ptr() % 4 == 0 and all(s % 2 == 0 for s in e[:3])


def supported(q, k, freqs, q_scale, k_scale=None, rot_dim=0, split_half=True):
    if not isinstance(q, torch.Tensor) or q.dim() != 4 or q.dtype not in _XC or not q.is_cuda:
        return False
    D = q.shape[3]
    if D not in HEAD_DIMS:
        return False
    rot = rot_dim if rot_dim > 0 else D
    if rot % 2 or rot > D:
        return False
    if D == 128:
        if split_half and rot % 4:
            return False
        if not _vec_ok(q):
            return False
    if not isinstance(freqs, torch.Tensor) or freqs.dim() != 6 or freqs.dtype not in _XC or freqs.device != q.device:
        return False
    if freqs.shape[3] != rot // 2 or freqs.shape[4] != 2 or freqs.shape[5] != 2:
        return False
    if any(freqs.shape[i] not in (1, q.shape[i]) for i in range(3)):
        return False
    if (not isinstance(q_scale, torch.Tensor) or q_scale.dim() != 1 or q_scale.numel() != D
            or q_scale.dtype not in _SC or q_scale.device != q.device):
        return False
    if k is not None:
        if not isinstance(k, torch.Tensor) or k.shape != q.shape or k.dtype != q.dtype or k.device != q.device:
            return False
        if _eff(k) != _eff(q):
            return False
        if D == 128 and not _vec_ok(k):
            return False
        ks = q_scale if k_scale is None else k_scale
        if (not isinstance(ks, torch.Tensor) or ks.dim() != 1 or ks.numel() != D or ks.dtype != q_scale.dtype
                or ks.device != q.device):
            return False
    rows = q.shape[0] * q.shape[1] * q.shape[2]
    return rows < 2 ** 31 - 8


RPW64 = 8                                                               # head dim 64 的向量版：一個 wave 連續處理幾列（偶數）


def _vec8_ok(t):
    """head dim 64 的向量版：最後一維連續、每列的起點 8 bytes 對齊（以 64 位元讀寫四個元素）。"""
    e = _eff(t)
    return t.stride(3) == 1 and t.data_ptr() % 8 == 0 and all(s % 4 == 0 for s in e[:3])


def _vec64(q, k, qo, ko, rot, split_half):
    """head dim 64 的向量版的條件（q、k 與輸出都要符合）；split half 時 rot_dim 是 8 的倍數。"""
    if not D64_VEC or (split_half and rot % 8):
        return False
    return all(t is None or _vec8_ok(t) for t in (q, k, qo, ko))


def _fvec(freqs):
    """freqs 的 (2, 2) 連續、每個 p 的起點 4 bytes 對齊：一次 32 位元讀 (fx0, fx1)。"""
    s = freqs.stride()
    e = _eff(freqs)
    return (s[5] == 1 and s[3] % 2 == 0 and s[4] % 2 == 0 and all(x % 2 == 0 for x in e[:3])
            and freqs.data_ptr() % 4 == 0)


def rms_rope(q, k, freqs, q_scale, k_scale=None, eps=1e-6, rot_dim=0, split_half=True, inplace=False):
    """呼叫前先用 supported(...) 檢查（這裡不再檢查）。"""
    D = q.shape[3]
    rot = rot_dim if rot_dim > 0 else D
    if k is not None and k_scale is None:
        k_scale = q_scale
    qs = q_scale.contiguous()
    ks = None if k is None else k_scale.contiguous()
    if inplace:
        qo, ko = q, k
    else:
        qo = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        ko = None if k is None else torch.empty(k.shape, dtype=k.dtype, device=k.device)
    rows = q.shape[0] * q.shape[1] * q.shape[2]
    if rows == 0:
        return qo, ko
    vec64 = D == 64 and _vec64(q, k, qo, ko, rot, split_half)
    name = "rms_rope_d%d%s_x%s_f%s_%s" % (D, "v" if vec64 else "", _XC[q.dtype], _XC[freqs.dtype],
                                         "s" if split_half else "i")
    fn = _FN.get(name)
    if fn is None:
        fn = _FN[name] = _mod().fn(name)
    sx, so, sf = q.stride(), qo.stride(), freqs.stride()
    ptrs = (q.data_ptr(), 0 if k is None else k.data_ptr(), freqs.data_ptr(), qs.data_ptr(),
            0 if k is None else ks.data_ptr(), qo.data_ptr(), 0 if k is None else ko.data_ptr())
    if D == 64 and not vec64:
        a = _Args(*ptrs, rows, q.shape[1], q.shape[2], freqs.shape[0], freqs.shape[1], freqs.shape[2],
                  sx[0], sx[1], sx[2], sx[3], so[0], so[1], so[2], so[3],
                  sf[0], sf[1], sf[2], sf[3], sf[4], sf[5],
                  rot, _SC[q_scale.dtype], float(eps), 0 if k is None else 1)
        hip.launch_packed(fn, ((rows + 7) // 8, 1, 1), 256, a)
        return qo, ko
    if D == 64:
        rpw = RPW64 if rows >= (1 << 15) else 2                         # 半個 wave 一列：一個 wave 至少兩列
    else:
        rpw = 8 if rows >= (1 << 18) else 1                             # 一個 wave 連續處理幾列
    a = _Args128(*ptrs, rows, q.shape[1], q.shape[2], freqs.shape[0], freqs.shape[1], freqs.shape[2],
                 sx[0], sx[1], sx[2], so[0], so[1], so[2],
                 sf[0], sf[1], sf[2], sf[3], sf[4], sf[5],
                 rot, _SC[q_scale.dtype], float(eps), 0 if k is None else 1, rpw, 1 if _fvec(freqs) else 0)
    waves = (rows + rpw - 1) // rpw
    hip.launch_packed(fn, ((waves + 7) // 8, 1, 1), 256, a)
    return qo, ko
