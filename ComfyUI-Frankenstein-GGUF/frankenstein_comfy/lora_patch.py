# lora_patch.py - GGUF 權重上的 LoRA：套用合成一個 kernel（逐位元相同），以及作用在 activation 上的選項（有損）
# 本檔由 Claude（AI）撰寫，2026-12-03。
#
# ComfyUI-GGUF 不能事先把 LoRA 合進量化權重，所以每次 forward 每一層都在 GGMLLayer.get_weight 裡：反量化 →
# comfy.lora.calculate_weight（LoRAAdapter：diff＝up@down（f32 mm）、乘 strength·alpha、轉成權重的型別、加回）。
#
# 1. 合成（預設開，FRANKEN_GGUF_LORA=0 關；A/B 節點「weight prep unfused (A/B)」）：
#    GGMLLayer.get_weight 換成：diff 照 ComfyUI 用 cast_to_device＋torch.mm 算，之後「反量化＋乘、轉型、加回」一個 kernel
#    （frankenstein_core.weight.dequantize_lora）；有好幾個 LoRA 時，第二個起用 lora_apply（一個 kernel）。
#    數值和 ComfyUI 逐位元相同（kernel 庫的 tests\test_weight.py；本 repo 的 tests\test_lora.py 直接和 ComfyUI 的
#    calculate_weight 比）。只處理標準的 LoRA（LoRAAdapter、沒有 mid／DoRA／reshape、strength_model＝1、沒有 offset、
#    function）、2 維權重、f16／bf16、patch_dtype 沒設；其他照原本的函式。
# 2. 作用在 activation 上（有損，預設關；節點「LoRA on activations (lossy)」，或控制面的 lora_act 區段（全域設定））：
#    y＝x·Wᵀ（W 不含 LoRA）＋ s·(x·downᵀ)·upᵀ。權重本身不再加 LoRA，所以每層不用算權重大小的 up@down。
#    數值和 ComfyUI 不同（LoRA 不再和權重一起捨入成 bf16），由使用者看輸出決定要不要用。實際的套用在 quant_linear 的勾子裡。
# 3. up@down 用 LoRA 本身的型別（有損，12-04 起預設開）：
#    up、down 都是 bf16（或都是 f16）時，
#    diff＝torch.mm(up, down, out_dtype=f32)（不先轉 f32；乘積在 f32 裡是精確的，只差累加順序），其他型別照 1。
#    up@down 快 2.3～4.5 倍；誤差和 f32 同級，但不和 ComfyUI 逐位元相同。作用在 1 與 quant_linear 的權重準備。
#    預設開（FRANKEN_LORA_BF16=0 把預設改回 f32，control.LOWP_DEFAULT_ON）；節點「LoRA up@down in bf16 (lossy)」
#    （f32 可以關掉），或控制面的 lora_bf16 區段（和預設不同時插節點）。和 ComfyUI 比逐位元時要設成 f32。
import logging

import torch

from ..frankenstein_core import gguf as cg
from ..frankenstein_core import weight as wp
from . import control
from . import gguf_mods

_ORIG = None
_OPS = None              # 本 repo 的 ComfyUI-GGUF 的 ops 模組（找到一次就存起來）
_FORCE_ORIG = 0
ACT_MODES = ("on activations", "merged into weights")      # 節點「LoRA on activations」的選項（控制面的 lora_act 同一組）
_ACT = []                 # 作用中的「LoRA 作用在 activation 上」的計數器（巢狀的 apply_model 用堆疊）
LOWP_MODES = ("bf16/f16 inputs", "f32")    # 節點「LoRA up@down in bf16」的選項（控制面的 lora_bf16 同一組）
_LOWP = []                # 節點作用中：(開或關, 計數器)（同上；空的時候照 control.LOWP_DEFAULT_ON）
_SEEN = set()
_LORA_CLS = None
_DTYPES = (torch.float16, torch.bfloat16)


def _ops():
    global _OPS
    if _OPS is None:
        _OPS = gguf_mods.get("ops")
    return _OPS


def _lora_cls():
    global _LORA_CLS
    if _LORA_CLS is None:
        from comfy.weight_adapter.lora import LoRAAdapter
        _LORA_CLS = LoRAAdapter
    return _LORA_CLS


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def standard_loras(tensor, shape):
    """tensor.patches 全部是標準的 LoRA 時回傳 [(s, up, down)]（s＝strength·alpha，和 ComfyUI 同樣的 Python 運算）；
    沒有 patch 回 []；有任何不符合的回 None（由呼叫端走原本的路徑）。"""
    out = []
    cls = None
    for item in getattr(tensor, "patches", None) or []:
        try:
            patches, _key = item
        except (TypeError, ValueError):
            return None
        for p in patches:
            if not isinstance(p, tuple) or len(p) != 5:
                return None
            strength, v, strength_model, offset, function = p
            if offset is not None or function is not None or not _num(strength) or strength_model != 1.0:
                return None
            if cls is None:
                cls = _lora_cls()
            if type(v) is not cls:
                return None
            w = v.weights
            if not isinstance(w, (tuple, list)) or len(w) != 6:
                return None
            up, down, alpha, mid, dora, reshape = w
            if mid is not None or dora is not None or reshape is not None or (alpha is not None and not _num(alpha)):
                return None
            if not (isinstance(up, torch.Tensor) and isinstance(down, torch.Tensor) and up.dim() == 2 and down.dim() == 2
                    and up.shape[0] == shape[0] and down.shape[1] == shape[1] and up.shape[1] == down.shape[0]):
                return None
            a = alpha / down.shape[0] if alpha is not None else 1.0      # ComfyUI：alpha＝v[2] / mat2.shape[0]
            out.append((strength * a, up, down))
    return out


def lora_diff(up, down, device):
    """up@down；回傳連續的一維 f32。「up@down 用 LoRA 的型別」開著（節點，沒有節點時照預設）、up 與 down 同為 f16 或
    bf16 時用該型別的輸入、f32 累加與輸出（有損）；其他和 ComfyUI 的 LoRAAdapter 相同（cast_to_device 成 f32、torch.mm）。"""
    import comfy.model_management as mm
    if _LOWP:
        on, c = _LOWP[-1]
    else:
        on, c = control.LOWP_DEFAULT_ON, control.lowp_counters(model_call=False)
    if on and up.dtype == down.dtype and up.dtype in _DTYPES:
        c["lowp"] += 1
        mat1 = mm.cast_to_device(up, device, up.dtype)
        mat2 = mm.cast_to_device(down, device, down.dtype)
        return torch.mm(mat1.flatten(start_dim=1), mat2.flatten(start_dim=1), out_dtype=torch.float32).reshape(-1)
    c["f32" if on else "off"] += 1
    mat1 = mm.cast_to_device(up, device, torch.float32)
    mat2 = mm.cast_to_device(down, device, torch.float32)
    return torch.mm(mat1.flatten(start_dim=1), mat2.flatten(start_dim=1)).reshape(-1)


def apply_lora(w, diff, s):
    """w（一維、連續）就地套一個 LoRA；kernel 不能處理時用 torch 照 ComfyUI 的運算。"""
    if not wp.lora_apply(w, diff, s):
        w += (s * diff).type(w.dtype)


def compute_dtype(qtype, dtype, dequant_dtype):
    if int(qtype) == cg.BF16:
        return torch.float32
    if dequant_dtype == "target":
        dequant_dtype = dtype
    return torch.float16 if dequant_dtype is None else dequant_dtype


def _note(key, msg, *args):
    if key not in _SEEN:
        _SEEN.add(key)
        logging.info(msg, *args)


def install(native_dequant=True):
    """換掉 ComfyUI-GGUF 的 GGMLLayer.get_weight。native_dequant：CG1 的反量化是否開著（關著時不用合成的反量化 kernel）。"""
    global _ORIG
    if _ORIG is not None:
        return True
    ops = _ops()
    if ops is None:
        return False
    layer = ops.GGMLLayer
    orig = layer.get_weight
    gg_tensor = ops.GGMLTensor

    def get_weight(self, tensor, dtype):
        if (_FORCE_ORIG > 0 or tensor is None or not getattr(tensor, "patches", None) or self.patch_dtype is not None
                or dtype not in _DTYPES or not tensor.is_cuda):
            return orig(self, tensor, dtype)
        qtype = getattr(tensor, "tensor_type", None)
        if qtype is None or int(qtype) in (0, 1):                       # F32、F16：不是量化權重（ComfyUI-GGUF 不掛 patch）
            return orig(self, tensor, dtype)
        shape = tuple(getattr(tensor, "tensor_shape", tensor.shape))
        if len(shape) != 2:
            return orig(self, tensor, dtype)
        loras = standard_loras(tensor, shape)
        if not loras:
            return orig(self, tensor, dtype)
        numel = shape[0] * shape[1]
        w = None
        for s, up, down in loras:
            diff = lora_diff(up, down, tensor.device)
            if w is None:
                if native_dequant and cg.supports(qtype):
                    w = wp.dequantize_lora(tensor.data, qtype, numel, compute_dtype(qtype, dtype, self.dequant_dtype),
                                           dtype, diff, s)
                if w is not None:
                    _note(("fused", int(qtype), dtype), "[Frankenstein] GGUF %s + LoRA -> %s in one kernel", cg.name(qtype), dtype)
                    continue
                w = ops.dequantize_tensor(tensor, dtype, self.dequant_dtype)
                if isinstance(w, gg_tensor):
                    w = torch.Tensor(w)
                if w.dtype != dtype or not w.is_contiguous():
                    w = w.to(dtype).contiguous()
                w = w.reshape(-1)
                _note(("apply", int(qtype), dtype), "[Frankenstein] GGUF %s: LoRA applied with one kernel after dequant", int(qtype))
            apply_lora(w, diff, s)
            del diff
        return w.reshape(shape)

    layer.get_weight = get_weight
    _ORIG = orig
    logging.info("[Frankenstein] ComfyUI-GGUF LoRA on quantized weights -> fused kernel (bit-identical; FRANKEN_GGUF_LORA=0 disables)")
    logging.info("[Frankenstein] LoRA up@down default: %s (lossy when bf16/f16; FRANKEN_LORA_BF16=0 makes f32 the default)",
                 control.lowp_default())
    return True


def installed():
    return _ORIG is not None


def force_orig_wrapper(executor, *args, **kwargs):
    """A/B 量測用：apply_model 期間 LoRA 照 ComfyUI 原本的函式。"""
    global _FORCE_ORIG
    _FORCE_ORIG += 1
    try:
        return executor(*args, **kwargs)
    finally:
        _FORCE_ORIG -= 1


# ---------------------------------------------------------------- up@down 用 LoRA 的型別（有損，選項）

def _lowp_run(on, executor, args, kwargs):
    _LOWP.append((on, control.lowp_counters()))     # (開或關, 計數器（狀態 API 用；lora_diff 每次加一）)
    try:
        return executor(*args, **kwargs)
    finally:
        _LOWP.pop()


def lowp_wrapper(executor, *args, **kwargs):
    """節點 up_down＝bf16/f16 inputs。"""
    return _lowp_run(True, executor, args, kwargs)


def lowp_off_wrapper(executor, *args, **kwargs):
    """節點 up_down＝f32（原本的做法；預設開時用來關掉）。"""
    return _lowp_run(False, executor, args, kwargs)


# ---------------------------------------------------------------- LoRA 作用在 activation 上（有損，選項）

def act_active():
    return bool(_ACT)


def act_wrapper(executor, *args, **kwargs):
    from . import control
    _ACT.append(control.act_counters())       # 計數器（狀態 API 用）；勾子在真的改算 activation 的層加一
    try:
        return executor(*args, **kwargs)
    finally:
        _ACT.pop()


def act_loras(layer, x):
    """這一層可以把 LoRA 改成作用在 activation 上時回傳 [(s, up, down)]，否則 None（沒有 LoRA、不是標準 LoRA、型別不合）。"""
    w = getattr(layer, "weight", None)
    if w is None or not getattr(w, "patches", None) or layer.patch_dtype is not None or x.dtype not in _DTYPES:
        return None
    shape = tuple(getattr(w, "tensor_shape", w.shape))
    if len(shape) != 2 or x.shape[-1] != shape[1]:
        return None
    loras = standard_loras(w, shape)
    return loras or None


def weight_without_lora(layer, x):
    """反量化但不套 LoRA（走 ComfyUI-GGUF 的 dequantize_tensor，CG1 開著時就是 GPU kernel）＋bias（照 cast_bias_weight）。"""
    import comfy.model_management as mm
    import comfy.ops
    ops = _ops()
    device, dtype = x.device, x.dtype
    w = ops.dequantize_tensor(layer.weight.to(device), dtype, layer.dequant_dtype)
    if isinstance(w, ops.GGMLTensor):
        w = torch.Tensor(w)
    w = comfy.ops.cast_to(w, dtype, device, non_blocking=mm.device_supports_non_blocking(device), copy=False)
    return w, layer_bias(layer, x)


def layer_bias(layer, x):
    """bias，和 ComfyUI-GGUF 的 cast_bias_weight 相同。"""
    if layer.bias is None:
        return None
    import comfy.model_management as mm
    import comfy.ops
    device, dtype = x.device, x.dtype
    b = layer.get_weight(layer.bias.to(device), dtype)
    return comfy.ops.cast_to(b, dtype, device, non_blocking=mm.device_supports_non_blocking(device), copy=False)


def add_act(out, x, loras):
    """out（[..., M]，連續）＋＝ Σ s·(x·downᵀ)·upᵀ，在 x 的型別裡算（hipBLASLt：f32 累加，一次捨入）。"""
    x2 = x.reshape(-1, x.shape[-1])
    o2 = out.view(-1, out.shape[-1])
    for s, up, down in loras:
        d = down.to(x.device, dtype=x.dtype, non_blocking=True)
        u = up.to(x.device, dtype=x.dtype, non_blocking=True)
        t = torch.mm(x2, d.t())
        o2.addmm_(t, u.t(), alpha=s)
    return out
