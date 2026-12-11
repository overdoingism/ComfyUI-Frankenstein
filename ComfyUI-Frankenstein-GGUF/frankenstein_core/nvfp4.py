# nvfp4.py - NVFP4 權重的 GPU 反量化（kernels\nvfp4_dequant.hip），和 comfy-kitchen 的 eager 版逐位元相同
# 本檔由 Claude（AI）撰寫，2026-12-04。
#
# dequantize(qx, per_tensor_scale, block_scales, out_dtype, hi_first=True)：參數同 comfy_kitchen.dequantize_nvfp4。
#   qx：[rows, cols/2] uint8（GPU、連續、8-byte 對齊，cols 是 16 的倍數）；block_scales：F8_E4M3，cuBLAS 的 blocked 布局
#   （元素數＝rows 補到 128 × cols/16 補到 4，連續）；per_tensor_scale：一個元素的 f32（GPU）。
#   輸出 [rows, cols] 的 out_dtype（f32／f16／bf16），一個 kernel、不同步、不另配暫存。
#   不支援的情況回傳 None，由呼叫端走原本的路徑。
import ctypes

import torch

from . import hip

_CODE = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}
_MOD = None


def _mod():
    global _MOD
    if _MOD is None:
        hip.require_gfx1201()
        _MOD = hip.Module("nvfp4_dequant.co")
    return _MOD


def dequantize(qx, per_tensor_scale, block_scales, out_dtype, hi_first=True):
    code = _CODE.get(out_dtype)
    if code is None or not isinstance(qx, torch.Tensor) or qx.dtype != torch.uint8 or qx.dim() != 2:
        return None
    if not (qx.is_cuda and block_scales.is_cuda and per_tensor_scale.is_cuda):
        return None
    if block_scales.dtype != torch.float8_e4m3fn or per_tensor_scale.dtype != torch.float32 or per_tensor_scale.numel() != 1:
        return None
    if not (qx.device == block_scales.device == per_tensor_scale.device):
        return None
    rows, packed = qx.shape
    if packed % 8 or not qx.is_contiguous() or qx.data_ptr() % 8:
        return None
    if not block_scales.is_contiguous() or not per_tensor_scale.is_contiguous():
        return None
    cols16 = packed // 8                                    # 每列的區塊數（16 個值一塊）
    ncb = (cols16 + 3) // 4
    if block_scales.numel() != ((rows + 127) // 128) * 128 * ncb * 4:
        return None
    nblk = rows * cols16
    if nblk >= 2 ** 32 - 256:
        return None
    out = torch.empty((rows, packed * 2), dtype=out_dtype, device=qx.device)
    if nblk:
        hip.launch(_mod().fn("nvfp4_dq_o%d_h%d" % (code, 1 if hi_first else 0)), ((nblk + 255) // 256, 1, 1), 256,
                   [ctypes.c_void_p(qx.data_ptr()), ctypes.c_void_p(block_scales.data_ptr()),
                    ctypes.c_void_p(per_tensor_scale.data_ptr()), ctypes.c_void_p(out.data_ptr()),
                    ctypes.c_uint32(cols16), ctypes.c_uint32(ncb), ctypes.c_uint32(nblk)])
    return out
