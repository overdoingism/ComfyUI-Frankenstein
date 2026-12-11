# rotation.py - 量化 Linear 的 int8 加區塊 Hadamard 旋轉（有損，接了「int8 Hadamard rotation」節點才作用）
# 本檔由 Claude（AI）撰寫，2026-12-06。
#
#   y = x·Wᵀ = (x·Ĥ)·(W·Ĥ)ᵀ / b，Ĥ＝寬 b 的 Sylvester Hadamard（±1）排成的區塊對角矩陣，沿 K 旋轉。
#   旋轉把離群的通道攤到同一區塊的 b 個通道上，逐 token／逐列的 int8 縮放就不再被單一通道撐大。
# - 計算都在 frankenstein_core.linear／weight 的 kernel 裡：activation 的量化 kernel 在暫存器裡旋轉，GGUF 的權重準備 kernel
#   反量化（＋LoRA）後旋轉再量化，GEMM 不變；1/b 併進 activation 的縮放。本檔只管「這個模型在 apply_model 期間用哪個寬度」。
# - 條件不合的層（K 不是 b 的倍數、K > 16384）不旋轉，照一般的 int8（quant_linear 判斷）。
# - 12-06 先做過 torch 的原型（旋轉用 f32 GEMM、捨入成 bf16／f16 後再走 int8 的 kernel）；kernel 版不經過那次捨入，誤差略小。
from ..frankenstein_core import linear as ql

BLOCKS = ql.ROT_BLOCKS           # (128, 256)
_ROT = []                        # 作用中的區塊寬度（巢狀的 apply_model 用堆疊）


def block():
    """作用中的區塊寬度；沒有作用時回 0。"""
    return _ROT[-1] if _ROT else 0


def wrapper(b):
    """APPLY_MODEL wrapper：這個模型在 apply_model 期間，量化 Linear 的 int8 層改走旋轉（格式是 fp8 時不作用）。"""
    if b not in BLOCKS:
        raise ValueError("block must be one of %s" % (BLOCKS,))

    def apply_model(executor, *args, **kwargs):
        _ROT.append(b)
        try:
            return executor(*args, **kwargs)
        finally:
            _ROT.pop()
    return apply_model
