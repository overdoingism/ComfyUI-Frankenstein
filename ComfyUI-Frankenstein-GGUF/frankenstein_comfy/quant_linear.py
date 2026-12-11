# quant_linear.py - 「Frankenstein: quantized Linear」：接了節點的模型在取樣時，GGUF 量化層的 Linear 改走 fp8 或 int8（有損）
# 本檔由 Claude（AI）撰寫，2026-12-02（由早期的 fp8 Linear 節點改寫，改用 frankenstein_core.linear）。
#
# 機制：
# - 節點複製模型，加一個 APPLY_MODEL wrapper：只有這個模型在 apply_model 期間才有作用中的格式（_ACTIVE）。
#   文字編碼器、VAE、沒接節點的模型都不受影響；節點旁路＝原本的路徑。
# - ComfyUI-GGUF 的 GGMLOps.Linear.forward_ggml_cast_weights 換成會看 _ACTIVE 的版本：沒有作用中的格式時直接呼叫原本的
#   函式（cast_bias_weight＋F.linear）；有的話權重照原樣反量化（含 LoRA）後走 frankenstein_core.linear，
#   形狀不合適的（K 不是 64 的倍數、M 不是 4 的倍數、f32 等）照原本的 F.linear。
#   較新的 ComfyUI 會把融合 Linear 的參數（input_act、act_weight、act_eps、residual、residual_scale）傳給 Linear：
#   沒有作用中的格式時原樣交給原本的函式；有的話照 ComfyUI 的 eager 做法在前後處理（comfy.ops._eager_input_act、_linear_residual）。
# - 每個量化 Linear 之後記錄一個 event：Windows 的 HIP（PAL 後端）只在 256 個指令或 marker 時才把指令送給 GPU，
#   不送出的話 kernel 要等到下一個同步點才跑。
# - 注意力的投影可以維持原本的精度（12-02）：
#   節點執行時依模組名稱標出注意力投影的角色（q、k、v、qkv＝合併的 q,k,v、o），作用中的設定帶著要保留的角色；
#   被保留的層照原本的路徑（反量化＋F.linear）。Q、K 的誤差會在 QKᵀ 相乘、再經 softmax 放大，所以最敏感。
# - 模型的輸出層（最後一層）不論設定一律維持原精度（2026-12-06 起；固定行為，沒有開關）：diffusion_model 的直接子模組裡名稱像輸出層的
#   （final_layer、head、proj_out、norm_out、out_layer、last…）之中的 Linear 角色是 head，照原本的路徑。
#   名稱一個都對不上時保守處理：不在重複區塊（直接子模組的 ModuleList）裡的 Linear 全部當 head（tag_roles）。
# - 權重準備合成一趟（12-03，逐位元相同，預設開，FRANKEN_QUANT_PREP=0 關）：GGUF →（LoRA）→ fp8／int8 片段在一個 kernel 裡
#   做完（frankenstein_core.weight.prepare_gguf），不再經過 bf16 的權重。條件不合（格式、形狀、非標準 LoRA、多個 LoRA）
#   時照原本的「cast_bias_weight → prepare_weight」；A/B 節點「weight prep unfused」期間也是。
# - LoRA 作用在 activation 上（lora_patch，有損，接了節點才作用）：同一個勾子裡處理，量化或不量化的層都可以用。
# - int8 加區塊 Hadamard 旋轉（12-06，有損）：int8 的層在權重準備（合成或分開的）與 activation 的量化 kernel 裡旋轉，
#   GEMM 不變；K 不是區塊寬度的倍數或 K > 16384 的層不旋轉（照一般的 int8）。
#   寬度：12-07 起節點的 rotation（預設 128，off＝不旋轉）帶在作用中的設定裡；另外接了「int8 Hadamard rotation」節點
#   （12-06 的做法，rotation 管）時那個節點的寬度優先（_rot_for）。
# - weight_reuse 的範圍內（2026-12-11）：同一層的權重準備（合成的或分開的）只做一次，第二次起用同一個結果。
import logging
import os

import torch

from ..frankenstein_core import hip
from ..frankenstein_core import linear as ql
from ..frankenstein_core import weight as wp
from . import gguf_mods
from . import lora_patch
from . import rotation
from . import weight_reuse

FORMATS = ("fp8", "int8")
# 注意力投影的處理：選項 → 維持原精度的角色。合併的 qkv（h3 的 attn.qkv_proj）含 V，「keep q,k」時整層保留。
ATTENTION = {
    "quantize": frozenset(),
    "keep q,k": frozenset({"q", "k", "qkv"}),
    "keep q,k,v,o": frozenset({"q", "k", "v", "qkv", "o"}),
    # 12-07（(b) 依層選格式，在 int8 旋轉之上）：旋轉之後誤差最大的是注意力的輸出投影（輸入是各頭的注意力輸出），
    # 只把它留在原精度。
    "keep o": frozenset({"o"}),
}
# 模組名稱最後一段 → 角色（祖先裡要有含 attn／attention 的名稱，例如 self_attn、cross_attn、attn、attn1）
_ROLE_LEAF = {
    "q": "q", "to_q": "q", "q_proj": "q", "query": "q",
    "k": "k", "to_k": "k", "k_proj": "k", "key": "k", "k_img": "k",
    "v": "v", "to_v": "v", "v_proj": "v", "value": "v", "v_img": "v",
    "qkv": "qkv", "qkv_proj": "qkv", "to_qkv": "qkv", "in_proj": "qkv",
    "o": "o", "o_proj": "o", "out_proj": "o", "to_out": "o", "proj": "o",
}
# 輸出層：diffusion_model 的直接子模組，名稱以「_」切開後有其中一段的（final_layer、final_linear、head、proj_out、
# norm_out、out_layer、last、output_proj…）。裡面的 Linear 角色是 head，不論設定都維持原精度（KEEP_ALWAYS）。
HEAD_TOKENS = frozenset({"final", "last", "head", "out", "output"})
KEEP_ALWAYS = frozenset({"head"})
_L = None
_ACTIVE = []          # 作用中的（格式, 保留的角色, 計數器, 旋轉寬度）（巢狀的 apply_model 用堆疊）
_ORIG = None
_SEEN = set()
PREP_FUSED = os.environ.get("FRANKEN_QUANT_PREP", "1") != "0"      # 載入時讀一次


def attention_role(name):
    """模組名稱 → 注意力投影的角色（q、k、v、qkv、o），不是注意力投影就回 None。"""
    parts = [p for p in name.split(".") if not p.isdigit()]           # 「to_out.0」→ to_out
    if len(parts) < 2:
        return None
    role = _ROLE_LEAF.get(parts[-1])
    if role is None or not any("attn" in p or "attention" in p for p in parts[:-1]):
        return None
    return role


def head_children(diffusion_model):
    """diffusion_model 的直接子模組裡，名稱像輸出層的（名稱的清單）。"""
    return [n for n, _ in diffusion_model.named_children() if HEAD_TOKENS & set(n.lower().split("_"))]


def tag_roles(diffusion_model):
    """標出 GGUF Linear 的角色（屬性 _franken_role，和設定無關），回傳 {角色: 層數}：head＝輸出層（一律維持原精度）、
    q／k／v／qkv／o＝注意力投影、None＝其他。名稱像輸出層的子模組裡一個 Linear 都沒有時，保守起見，
    不在直接子模組的 ModuleList（重複的區塊）裡的 Linear 全部當 head。"""
    gg = _find_gguf_ops()
    lin = gg.GGMLOps.Linear if gg is not None else torch.nn.Linear
    heads = tuple(n + "." for n in head_children(diffusion_model))
    blocks = tuple(n + "." for n, m in diffusion_model.named_children() if isinstance(m, torch.nn.ModuleList))
    layers = [(n, m) for n, m in diffusion_model.named_modules() if isinstance(m, lin)]
    fallback = not any((n + ".").startswith(heads) for n, _ in layers)
    counts = {}
    for name, mod in layers:
        if fallback:
            head = not (name + ".").startswith(blocks)
        else:
            head = (name + ".").startswith(heads)
        role = "head" if head else attention_role(name)
        mod._franken_role = role
        counts[role] = counts.get(role, 0) + 1
    if fallback and layers:
        logging.warning("[Frankenstein] quantized Linear: no output layer found by name (top-level modules: %s); "
                        "%d Linear layers outside the block lists kept at original precision",
                        [n for n, _ in diffusion_model.named_children()], counts.get("head", 0))
    return counts


def _engine():
    global _L
    if _L is None:
        _L = ql.QuantLinear()
    return _L


def _find_gguf_ops():
    """本 repo 的 ComfyUI-GGUF 的 ops 模組（12-06 起 fork 進來）；還沒匯入時回 None。"""
    return gguf_mods.get("ops")


def _note(key, msg, *args):
    if key not in _SEEN:
        _SEEN.add(key)
        logging.info(msg, *args)


def _prepare_fused(layer, x, fmt, skip_lora, rot=0):
    """GGUF →（LoRA）→ 量化片段一個 kernel：回傳 ((frag, alpha), bias)；條件不合回 None（由呼叫端走原本的路徑）。
    skip_lora：LoRA 改作用在 activation 上時，權重不含 LoRA。rot：int8 的區塊 Hadamard 的寬度（0＝不旋轉）。"""
    if (lora_patch._FORCE_ORIG > 0 or layer.patch_dtype is not None or x.dtype not in (torch.float16, torch.bfloat16)
            or not x.is_cuda):
        return None
    w = layer.weight
    qtype = getattr(w, "tensor_type", None)
    if qtype is None:
        return None
    shape = tuple(getattr(w, "tensor_shape", w.shape))
    if len(shape) != 2 or x.shape[-1] != shape[1]:
        return None
    m, k = shape
    ct = lora_patch.compute_dtype(qtype, x.dtype, layer.dequant_dtype)
    if not wp.prepare_supported(qtype, m, k, ct, x.dtype, fmt, rot):
        return None
    s, diff = 0.0, None
    if getattr(w, "patches", None) and not skip_lora:
        loras = lora_patch.standard_loras(w, shape)
        if loras is None or len(loras) > 1:
            return None
        if loras:
            s, up, down = loras[0]
            diff = lora_patch.lora_diff(up, down, x.device)
    wd = w.to(x.device)
    prepared = wp.prepare_gguf(wd.data, qtype, m, k, ct, x.dtype, fmt, diff, s, rot=rot)
    if prepared is None:
        return None
    bias = lora_patch.layer_bias(layer, x)
    if bias is not None and (bias.dtype != x.dtype or tuple(bias.shape) != (m,)):
        return None
    return prepared, bias


def install():
    global _ORIG
    if _ORIG is not None:
        return True
    gg = _find_gguf_ops()
    if gg is None:
        return False
    lin = gg.GGMLOps.Linear
    orig = lin.forward_ggml_cast_weights

    def forward_ggml_cast_weights(self, input, *args, **kwargs):
        if not _ACTIVE and not lora_patch.act_active():
            return orig(self, input, *args, **kwargs)
        if not args and not kwargs:
            return _forward_active(self, input)
        fused = dict(zip(("input_act", "act_weight", "act_eps", "residual", "residual_scale"), args), **kwargs)
        import comfy.ops
        if fused.get("input_act") is not None:
            input = comfy.ops._eager_input_act(input, fused["input_act"], fused.get("act_weight"), fused.get("act_eps", 0.0))
        out = _forward_active(self, input)
        if fused.get("residual") is not None:
            out = comfy.ops._linear_residual(out, fused["residual"], fused.get("residual_scale"))
        return out

    def _forward_active(self, input):
        act = lora_patch.act_active()
        loras = lora_patch.act_loras(self, input) if act else None       # LoRA 改作用在 activation 上（有損）
        if loras is not None:
            lora_patch._ACT[-1]["lora_layers"] += 1                      # 狀態 API 的計數（只加一個整數）
        fmt = None
        if _ACTIVE:
            fmt, keep, counts, node_rot = _ACTIVE[-1]
            role = getattr(self, "_franken_role", None)
            if role is not None and role in keep:
                counts["linear_kept"] += 1
                _note((role, fmt, "kept"), "[Frankenstein] Linear (%s) -> unchanged (kept at original precision)",
                      "output layer" if role == "head" else "attention " + role)
                fmt = None
        if fmt is None:                                                 # 不量化：只有 activation LoRA 時才到這裡
            if loras is None:
                return orig(self, input)
            weight, bias = lora_patch.weight_without_lora(self, input)
            _note(("act", tuple(weight.shape)), "[Frankenstein] Linear %s: LoRA on activations (rank %s)",
                  tuple(weight.shape), [int(d.shape[0]) for _, _, d in loras])
            out = lora_patch.add_act(torch.nn.functional.linear(input, weight, bias), input, loras)
            hip.flush()
            return out
        role = getattr(self, "_franken_role", None)
        L = _engine()
        rot = _rot_for(fmt, node_rot)                                   # int8 加區塊 Hadamard
        if rot and not ql.rot_supported(input.shape[-1], rot):
            _note(("rot-k", input.shape[-1], rot), "[Frankenstein] Linear K=%d: no rotation of width %d "
                  "(K must be a multiple of it and at most 16384)", input.shape[-1], rot)
            rot = 0
        # weight_reuse 的範圍內（例如一次呼叫拆成兩半），同一層的權重準備只做一次
        got = weight_reuse.cached(("quant_fused", id(self), fmt, rot, loras is not None, input.dtype, input.device),
                                  lambda: _prepare_fused(self, input, fmt, loras is not None, rot)) if PREP_FUSED else None
        if got is not None:
            prepared, bias = got
            ok = True
        else:
            if loras is not None:
                weight, bias = lora_patch.weight_without_lora(self, input)
            else:
                weight, bias = self.cast_bias_weight(input)
            ok = L.supported(input, weight, bias)
            prepared = None
        shape = tuple(getattr(self.weight, "tensor_shape", self.weight.shape))
        _note((tuple(shape), str(input.dtype), fmt, ok, role, got is not None, rot),
              "[Frankenstein] Linear %s x %s (%s) -> %s%s%s", tuple(shape), input.dtype,
              "attention " + role if role else "other", fmt if ok else "unchanged",
              " (weight prep fused)" if got is not None else "",
              " + Hadamard %d" % rot if ok and rot else "")
        if not ok:
            counts["linear_unsupported"] += 1
            out = torch.nn.functional.linear(input, weight, bias)
        else:
            counts["linear_quantized"] += 1
            if prepared is None:
                prepared = weight_reuse.cached(("quant_prep", id(self), fmt, rot, weight.dtype, weight.device),
                                               lambda: L.prepare_weight(weight, fmt, rot))
            out = L.linear(input, None, bias, fmt=fmt, prepared=prepared, rot=rot)
        if loras is not None:
            out = lora_patch.add_act(out, input, loras)
        hip.flush()
        return out

    lin.forward_ggml_cast_weights = forward_ggml_cast_weights
    _ORIG = orig
    logging.info("[Frankenstein] hooked ComfyUI-GGUF Linear (inactive unless a model goes through the quantized Linear node)")
    return True


def installed():
    return _ORIG is not None


def act_unfused_wrapper(executor, *args, **kwargs):
    """A/B 量測用：apply_model 期間量化 Linear 的量化照原本分開的兩個 kernel（每列縮放、量化＋片段排列；x 讀兩次）。
    數值和合成的 kernel 逐位元相同（frankenstein-kernels 的 tests\\test_linear.py 1b）。"""
    L = _engine()
    prev = L.fused
    L.fused = False
    try:
        return executor(*args, **kwargs)
    finally:
        L.fused = prev


def _rot_for(fmt, node_rot):
    """這一層用的旋轉寬度（0＝不旋轉）：只有 int8；「int8 Hadamard rotation」節點（rotation.block()）優先，
    沒接時用量化 Linear 節點的 rotation。"""
    if fmt != "int8":
        return 0
    return rotation.block() or node_rot


def wrapper(fmt, attention="quantize", rot=0):
    """rot：int8 的區塊 Hadamard 寬度（0＝不旋轉；fmt 不是 int8 時不作用）。"""
    keep = ATTENTION[attention] | KEEP_ALWAYS                         # 輸出層不論設定都維持原精度
    if rot and rot not in rotation.BLOCKS:
        raise ValueError("rotation must be 0 or one of %s" % (rotation.BLOCKS,))
    rot = rot if fmt == "int8" else 0
    from . import control

    def apply_model(executor, *args, **kwargs):
        # 每次 apply_model（每步、每個 cond 批次）取一次計數器，給狀態 API 回報實際走的路徑（每層只加一個整數）
        _ACTIVE.append((fmt, keep, control.run_counters(fmt, attention, rot), rot))
        try:
            return executor(*args, **kwargs)
        finally:
            _ACTIVE.pop()
    return apply_model
