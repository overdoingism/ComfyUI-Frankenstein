# adaln.py - adaLN 的 RMSNorm＋調變與閘門殘差（kernels\adaln.hip），和 PyTorch 的運算逐位元相同
# 本檔由 Claude（AI）撰寫，2026-12-09。
#
# segs：[(a, b, vec, …), …]，列 a..b-1（x 的列號，各段相接、遞增）用同一組調變向量（1 維、N 個元素的 tensor；
#   f32／f16／bf16，各自連續）。函式：
#   norm_mod(x, w, eps, segs)         segs 的元素是 (a, b, shift, scale)：回傳 h＝bf16(bf16(rms_norm(x, w, eps) ×
#                                     bf16(1 ＋ bf16(scale))) ＋ bf16(shift))（同 PyTorch 的 rms_norm、mul_、add_）
#   gate_norm_mod(x, o, w, eps, segs) segs 的元素是 (a, b, gate, shift, scale)：先 x[a:b] ＋＝ o[a:b] × bf16(gate)（原地，
#                                     同 addcmul_），再對新的 x 做 norm_mod，回傳 h
#   gate(x, o, segs)                  segs 的元素是 (a, b, gate)：x[a:b] ＋＝ o[a:b] × bf16(gate)（原地）
#   都要先用 supported(...) 檢查；不支援時呼叫端走原本的路徑。
import ctypes

import torch

from . import hip

MAXSEG = 8
MAXN = 256 * 4 * 8
_VC = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}
_MOD = None
_FN = {}


class _Args(ctypes.Structure):                                          # kernels\adaln.hip 的 AdalnArgs
    _fields_ = ([(n, ctypes.c_void_p) for n in ("x", "o", "w", "xo", "h")]
                + [("row0", ctypes.c_longlong), ("seg_end", ctypes.c_longlong * MAXSEG)]
                + [(n, ctypes.c_void_p * MAXSEG) for n in ("shift", "scale", "gate")]
                + [("nseg", ctypes.c_int), ("vcode", ctypes.c_int), ("N", ctypes.c_int), ("eps", ctypes.c_float)])


def load():
    global _MOD
    if _MOD is None:
        hip.require_gfx1201()
        _MOD = hip.Module("adaln.co")
    return _MOD


def _fn(name):
    f = _FN.get(name)
    if f is None:
        f = _FN[name] = load().fn(name)
    return f


def _act_ok(t, N=None):
    return (isinstance(t, torch.Tensor) and t.is_cuda and t.dtype == torch.bfloat16 and t.dim() == 2
            and t.is_contiguous() and t.data_ptr() % 8 == 0 and (N is None or t.shape[1] == N)
            and not (t.requires_grad and torch.is_grad_enabled()))


def _vec_ok(v, N, dev, code):
    if not isinstance(v, torch.Tensor) or v.dim() != 1 or v.numel() != N or v.device != dev:
        return False
    if _VC.get(v.dtype) != code or v.stride(0) != 1:
        return False
    return v.data_ptr() % (16 if code == 0 else 8) == 0


def supported(x, segs, o=None, w=None, eps=None, nvec=2):
    """x：(rows, N) 的 bf16；segs 的每段 (a, b, vec×nvec)；o（閘門）、w（norm）要的話一起檢查。
    有 w（norm）時 segs 要涵蓋 x 的所有列（h 的每一列都由 kernel 寫）。"""
    if not _act_ok(x):
        return False
    N = x.shape[1]
    if N % 4 or N > MAXN or N == 0:
        return False
    if o is not None and (not _act_ok(o, N) or o.shape[0] != x.shape[0] or o.device != x.device):
        return False
    if w is not None:
        if (not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 or w.dim() != 1 or w.numel() != N
                or w.device != x.device or not w.is_contiguous() or w.data_ptr() % 8):
            return False
        if eps is None:
            return False
    if not segs:
        return False
    if w is not None and (segs[0][0] != 0 or segs[-1][1] != x.shape[0]):
        return False
    code = None
    prev = None
    for sg in segs:
        if len(sg) != 2 + nvec:
            return False
        a, b = sg[0], sg[1]
        if not isinstance(a, int) or not isinstance(b, int) or a >= b or a < 0 or b > x.shape[0]:
            return False
        if prev is not None and a != prev:
            return False
        prev = b
        for v in sg[2:]:
            if code is None:
                code = _VC.get(getattr(v, "dtype", None))
                if code is None:
                    return False
            if not _vec_ok(v, N, x.device, code):
                return False
    return True


def _launch(name, x, o, w, xo, h, eps, segs, slots):
    N = x.shape[1]
    code = _VC[segs[0][2].dtype]
    fn = _fn(name)
    for i in range(0, len(segs), MAXSEG):
        chunk = segs[i:i + MAXSEG]
        a = _Args()
        a.x, a.o, a.w = x.data_ptr(), 0 if o is None else o.data_ptr(), 0 if w is None else w.data_ptr()
        a.xo, a.h = 0 if xo is None else xo.data_ptr(), 0 if h is None else h.data_ptr()
        a.row0 = chunk[0][0]
        for j, sg in enumerate(chunk):
            a.seg_end[j] = sg[1]
            for slot, v in zip(slots, sg[2:]):
                getattr(a, slot)[j] = v.data_ptr()
        a.nseg, a.vcode, a.N, a.eps = len(chunk), code, N, float(0.0 if eps is None else eps)
        rows = chunk[-1][1] - chunk[0][0]
        hip.launch_packed(fn, (rows, 1, 1), 256, a)


def norm_mod(x, w, eps, segs):
    h = torch.empty_like(x)
    _launch("adaln_nm_bf16", x, None, w, None, h, eps, segs, ("shift", "scale"))
    return h


def gate_norm_mod(x, o, w, eps, segs):
    h = torch.empty_like(x)
    _launch("adaln_gnm_bf16", x, o, w, x, h, eps, segs, ("gate", "shift", "scale"))
    return h


def gate(x, o, segs):
    _launch("adaln_g_bf16", x, o, None, x, None, None, segs, ("gate",))
    return x
