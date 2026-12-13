# ComfyUI-Frankenstein-Patches

> This document and the code in this repository were written by Claude (AI).

**Patches to ComfyUI itself** for ComfyUI on **AMD Radeon AI PRO R9700 (gfx1201, RDNA4) / Windows / ROCm**: the Wan VACE skip; attention through a custom kernel (on by default); on Windows, a VRAM budget and pre-touching of system memory when offloading models, and offloaded large models kept in pinned system memory; reserving VRAM for encoding when loading the text encoder (MiniMax H3); sigmas always computed on the CPU (on by default); SwiGLU in a single pass (on by default); a fused adaLN kernel for MiniMax H3 (on by default); GGUF weights prepared only once when MiniMax H3 sparse attention computes qkv in chunks (on by default).

This code patches ComfyUI (GPL-3.0), so this repository uses the same license as ComfyUI: **GPL-3.0-only**. It was split out of ComfyUI-Frankenstein on 2026-12-07; the control plane (the `/frankenstein/` web page and HTTP API, the sidebar) and preloading stay in ComfyUI-Frankenstein (Apache-2.0).

Related repositories:

| repo | Contents | License |
|---|---|---|
| ComfyUI-Frankenstein | Control plane (`/frankenstein/`); preloading | Apache-2.0 |
| ComfyUI-Frankenstein-Patches (this repository) | Patches to ComfyUI itself | GPL-3.0-only |
| ComfyUI-Frankenstein-GGUF | Fork of ComfyUI-GGUF: native GGUF dequantization, quantized Linear (fp8/int8), LoRA | Apache-2.0 |
| ComfyUI-Frankenstein-Kitchen | Backend for comfy-kitchen | Apache-2.0 |
| frankenstein-kernels | HIP kernels and Python interface (not a ComfyUI plugin; each plugin carries its own copy) | Apache-2.0 |

This plugin registers its sections with the ComfyUI-Frankenstein control plane (`sys.modules["frankenstein_registry"]`; load order does not matter). Without ComfyUI-Frankenstein installed, the patches, nodes and environment variables still work; there is just no global setting and no web page.

## Contents

| Feature | Numerics | Default |
|---|---|---|
| Wan VACE: skip the VACE blocks when all strengths are 0 | **Bit-identical** to computing them | On |
| Attention: long self-attention during sampling goes through a custom kernel (frankenstein-kernels, gfx1201) | **Not bit-identical** to PyTorch: similar error in f16, smaller in bf16 | On (since 2026-12-06; can be turned off with a node or the global setting) |
| Attention: the same scope uses **AMD's own INT8 attention** instead (comfy-kitchen's `comfy_kitchen.int8_attention`; `kernel` = `amd_ck_int8`) | **Lossy**: Q, K, V quantized to int8, P quantized to uint8; each call is bit-identical to ComfyUI's `--use-ck-attention` | Off (used only when selected in a node or the global setting) |
| VRAM budget (Windows): when deciding how much of the models to offload, free VRAM is taken from the DXGI budget for this process | Computation unchanged; only the amount offloaded differs | On |
| Model offload (Windows): the GPU→CPU destination is pre-touched by several threads before copying | Copied bytes unchanged | On |
| Offloaded large models kept in one large block of pinned system memory (Windows): moves are faster in both directions, and weights not modified on the GPU are not copied on offload | Bytes unchanged; uses extra pinned system memory (see below) | On |
| Text encoder memory estimate: when loading the MiniMax H3 text encoder, reserve VRAM for encoding based on the number of tokens and reference images | Computation unchanged; only the amount offloaded differs | On |
| Text encoder streaming: when loading the text encoder, keep the resident diffusion model; weights that do not fit go through ComfyUI's partial loading | Output **bit-identical** to full loading | Off |
| Sigmas always computed on the CPU: the first run in a process (model on the CPU) and later runs (model on the GPU) use the same sigmas | The first run is the same as when not installed; from the second run on, results match the first run (`normal` and `sgm_uniform` schedules change) | On (since 2026-12-09) |
| SwiGLU in a single pass: SwiGLU in `comfy.ops` (MiniMax H3's DiT and video VAE) becomes one kernel | **Bit-identical** to the original | On |
| MiniMax H3 adaLN: RMSNorm + modulation and gated residuals in DiT blocks become three kernels | **Bit-identical** to the original | On |
| When MiniMax H3 sparse attention (ComfyUI's "Model Sparse Attention" node) computes qkv in chunks, GGUF weights are prepared only once | **Bit-identical** to the original | On |

Control plane sections (all registered by this plugin):

| Section | Settings |
|---|---|
| `attention` | `kernel` (off/on/amd_ck_int8, default on; amd_ck_int8 = AMD's INT8 attention, lossy), `head_dim_64` (off/on), `cross_attention` (off/on), the two scope options default to off; `p_precision` (f16/f16_offset/bf16_trunc, default f16_offset) |
| `swiglu`, `adaln`, `sparse_reuse`, `vae_out`, `vram_budget`, `model_move`, `te_stream`, `sigma_cpu`, `wan_vace` | (status only) |

### Wan VACE: skip the VACE blocks at strength 0

ComfyUI's `VaceWanModel` runs the VACE patch embedding and the VACE blocks on every forward (for 14B, 8 blocks on top of the 40 in the backbone, with the same sequence length as the backbone), and finally does `x += c_skip * strength`. When the strength of `WanVaceToVideo` is 0 (some merged Wan 2.2 VACE models recommend this for text-to-video), this term is 0 and the VACE blocks are wasted work, about 1/6 of the block compute.

- When all strengths are 0, the VACE block mapping is temporarily emptied for this forward: the backbone runs as usual and the VACE blocks are skipped; it is restored afterwards. The VACE patch embedding (one Conv3d) is still computed.
- The result is bit-identical to computing them: `tests/test_vace.py` builds a small model with ComfyUI's `VaceWanModel` and compares on the CPU; real outputs on hardware were also compared (see below).
- The environment variable `FRANKEN_VACE_SKIP=0` turns it off; the node for A/B is "Frankenstein: VACE always computed (A/B)".

Measured on the R9700 (ComfyUI, same session, 1 warm-up run + 1 measured run per setting; computing them uses the A/B node above):

| Workflow | Computed | Skipped | Per step |
|---|---|---|---|
| Wan 2.2 14B VACE (Q6_K) 640×480×37, 4 steps, strength 0, bf16 | 10.70 s/it | 8.92 s/it | −16.6% |
| Same as above, quantized Linear fp8 (ComfyUI-Frankenstein-GGUF) | 8.68 s/it | 7.26 s/it | −16.3% |

Sampling node: bf16 37.4 → 31.1 s, fp8 30.2 → 25.3 s; the decoded videos are bit-identical.

### Attention kernel

On AMD, ComfyUI's attention (`attention_pytorch`) calls `comfy.ops.scaled_dot_product_attention` every time, and the ROCm build of PyTorch uses AOTriton there. This plugin replaces this function with a dispatcher:

- Only during sampling with it "on" (each apply_model), and only when the kernel can handle the call, does it use the frankenstein-kernels attention (`frankenstein_core/attention.py`). **On by default** (since 2026-12-06; before that it was off by default and needed a node or the global setting).
  - Conditions the kernel can handle: q and kv both have at least 1024 tokens; head dim 128; f16 or bf16; same number of heads; no mask/dropout/causal. Self-attention in video models meets these.
  - Scope options (both default to off): with `head_dim_64` = on, head dim 64 also uses the kernel (SDXL); with `cross_attention` = on, cross-attention with short kv also uses the kernel (q still needs at least 1024 tokens).
  - Everything else uses the original function: text encoders, VAE, short sequences, etc.
- Switches:
  - Default: for a model without the node, sampling uses the kernel for the default scope (long self-attention, head dim 128). This works by replacing `comfy.model_base.BaseModel.apply_model`: when this call has no node wrapper and no outer level has decided, it pushes the default flag. On first use it checks that the kernel loads (gfx1201); if it cannot load, the default is off.
  - The node "Frankenstein: attention kernel" attached to a model (takes priority over the default): `kernel` = on uses the kernel, off forces PyTorch (for A/B); `head_dim_64` and `cross_attention` (optional, default off) are the scope options; `p_precision` (optional, default f16_offset) is the precision of P (see "Numerics").
  - Global setting: the `attention` section of the control plane (`kernel` default on; `head_dim_64` and `cross_attention` default off; `p_precision` default f16_offset). When it matches the defaults it does nothing; when it differs (`kernel` = off, a scope option turned on, or a changed P precision), it inserts a node set to these values into the submitted workflow; models that already have the node attached in the workflow follow that node. Requests that opt out of the global setting (`extra_data.frankenstein.global=false`) use the defaults.
  - Environment variable `FRANKEN_ATTN=0`: not installed at all (the node has no effect either).
  - Environment variable `FRANKEN_ATTN_OFFSET=0`: the default of `p_precision` goes back to `f16` (read once at load; the defaults of the field and the global setting change with it; values chosen in a node or the global setting take priority).
- Numerics: the kernel accumulates and computes softmax in f32, with a different accumulation order from AOTriton, so it is not bit-identical (off by default when it was built; on by default since 2026-12-06).
  - P: converted to f16 for f16 input. For bf16 input, both P and V are converted to f16 before PV; V beyond ±65504 saturates (the largest value seen in h3 is 1136).
  - P precision (`p_precision`, node and global setting; added 2026-12-08, default changed to `f16_offset` the same day):
    - `f16_offset` (default; with `FRANKEN_ATTN_OFFSET=0` the default is `f16`): P is multiplied by 2^15 before conversion to f16 (a power of 2, so exact; the row sum also adds the scaled values, so the final division cancels it). For rows with no P in the subnormal range, the output is bit-identical to `f16`; the tails of very peaked rows are kept. On real MiniMax H3 Q, K, V, the KL of the attention weights against f64 is the same as with only bf16 output rounding. Each attention call is 0.1–0.7% slower.
    - `f16` (the previous default): P is converted to f16 with round-to-nearest-even. In very peaked rows (largest weight 0.9 or more), P values below 2^-14 of the block maximum fall into f16 subnormals and lose significant digits, and values below about 2^-25 become 0: the error of these rows is several to over a hundred times that of normal rows, losing up to about 5e-5 of the weight.
    - `bf16_trunc`: for A/B testing only. For bf16 input with head dim 128, P is bf16 rounded toward zero, as PyTorch's SDPA does on ROCm (AOTriton): the weights are about 0.26% too small overall, and the output is too small along with them (about 0.9974 times). f16 input behaves like `f16`; head dim 64 does not use the kernel.
  - Real wan/h3 Q, K, V against an f32 reference: the f16 error is the same as AOTriton. For bf16, the worst relative error among the largest 1% of outputs is 3.9e-3–4.1e-3, almost exactly the error of rounding the output to bf16 itself (AOTriton 7.8e-3–1.04e-2).
  - Measured in isolation (R9700): self-attention f16 26.3 ms (AOTriton 37.3 ms), bf16 30.0 ms (42.6 ms).
- No extra VRAM: the output is allocated as one block, as in PyTorch, with no scratch buffers.
- Status: whether the default is on or off (and why it is off); in the most recent sampling run with it "on", how many attention calls used the kernel (by kind: head dim × self-attention/cross-attention), how many used PyTorch, and the shape of the last call that used PyTorch.

Measured (R9700, ComfyUI v0.46.4, one round per setting; on = with the "Frankenstein: attention kernel" node attached):

| Workflow | PyTorch (AOTriton) | attention kernel | Per step |
|---|---|---|---|
| Wan 2.2 14B VACE (Q6_K) 640×480×37, 4 steps, f16 | 8.951 s/it | 8.088 s/it | −9.6% |
| MiniMax H3 608×800×73, 8 steps, bf16 | 7.035 s/it | 6.390 s/it | −9.2% |

- Wan: 7 forwards over 4 steps; 280 self-attention calls used the kernel and 280 cross-attention calls used PyTorch. Output vs PyTorch is 39.8 dB, on par with the difference between two processes running the same setting (about 39 dB).
- H3: all 50 self-attention calls per step used the kernel. Output vs PyTorch is 17.8 dB; H3 follows a different trajectory even for very small differences, and PyTorch itself gets only 19.0 dB between two processes running the same setting.
  - The table was measured in one session after bf16 switched to an f16 P. Before the change (bf16 P), another session gave 6.995 → 6.408 s/it (−8.4%).
- The larger the shape and the larger the share of attention, the bigger the speedup (2026-12-06, H3 per step): 608×800×73 6.62 → 6.01 s/it (−9.1%), 864×480×243 27.18 → 22.90 (−15.7%), 768×1344×124 39.08 → 32.27 (−17.4%); VRAM used for sampling is the same as with AOTriton.

### AMD's INT8 attention (`kernel` = `amd_ck_int8`)

When `kernel` in the node or the global setting is set to `amd_ck_int8`, the same scope uses **AMD's own INT8 attention** instead of this plugin's kernel: `comfy_kitchen.int8_attention` from [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) (Apache-2.0), the same function that ComfyUI's `--use-ck-attention` uses. This plugin only selects it and does not contain its code.

- Numerics: Q, K, V are quantized to int8 (Q and K get a block Hadamard rotation first) and the softmax weights P to uint8, which is **lossy**. The q, k, v and scale passed in are the same as what ComfyUI passes with `--use-ck-attention`, so the output of each call within the scope is bit-identical (`tests/test_attn_amd.py`). Random inputs (bf16, 2048 tokens) against f32 SDPA: AMD's INT8 attention 31.8 dB, this plugin's kernel 55.6 dB.
- Differences from `--use-ck-attention`:
  - Only long self-attention during sampling is replaced; the scope options (`head_dim_64`, `cross_attention`) still apply, `p_precision` does not. Cross-attention, text encoders and VAE use the original function.
  - `--use-ck-attention` replaces all attention in the process and needs a ComfyUI restart to change; this option can be used for just one workflow (node), or turned on globally from the control plane, without a restart.
- Not used by default: used only when selected in a node or the global setting. If comfy-kitchen has no `int8_attention`, or this GPU does not support it, the node raises an error when it runs.
- Status: the per-kind counts are labeled `AMD int8` (for example `D128 self, AMD int8`).

Measured (R9700, ComfyUI v0.47.3, one round per setting; the numbers for this plugin's kernel and `--use-ck-attention` were measured in another session on the same day):

| Workflow | This plugin's kernel | `amd_ck_int8` | Per step | `--use-ck-attention` |
|---|---|---|---|---|
| Wan 2.2 14B VACE (Q6_K) 640×480×37, 4 steps | 8.002 s/it | 7.392 s/it | −7.6% | 7.565 s/it |
| MiniMax H3 608×800×73, 8 steps | 5.760 s/it | 5.284 s/it | −8.3% | 5.282 s/it |
| MiniMax H3 768×1344×124, 8 steps | 30.73 s/it | 24.54 s/it | −20.1% | 24.56 s/it |

- The larger the shape and the larger the share of attention, the bigger the difference.
- The output differs from this plugin's kernel (lossy), and also from `--use-ck-attention` (which also replaces cross-attention and the text encoder).

### VRAM budget (Windows)

When ComfyUI decides how much of the models to offload, it looks at `get_free_memory`, which is the free value of `torch.cuda.mem_get_info` plus the unused part of the PyTorch cache. HIP on Windows (the PAL backend) keeps freed memory in its own resource cache (by default up to 1/8 of VRAM), and `hipMemGetInfo` counts it as free, while WDDM still counts it toward this process's usage; it also does not subtract what other processes use on the same GPU. As a result ComfyUI does not offload enough, and partway through the computation WDDM pages VRAM out to system memory.

- Only while `comfy.model_management.free_memory` runs, the device's free VRAM becomes min(HIP free, DXGI Budget − CurrentUsage); the PyTorch cache part is unchanged. Other calls (sampling batch splitting, VAE tiling, how much fits at load) are unchanged.
- Which GPU's budget is read: the AMD adapter whose PCI address (obtained from the LUID via `D3DKMTQueryAdapterInfo`) matches the PCI address of ComfyUI's device in PyTorch (`pci_bus_id`, `pci_device_id`). Only when none matches is VRAM size used (within 10%), and there must be only one such adapter; if they cannot be told apart (for example two GPUs of the same model whose PCI addresses do not match), it is not installed.
- The environment variable `FRANKEN_VRAM_BUDGET=0` turns it off. The control plane section `vram_budget` shows status only.
- Measured (MiniMax H3, changing only the prompt): text encoding no longer pages, text encoding node 19.8 → 10.7 s.

### Model offload (Windows)

ComfyUI offloads a model with `Module.to("cpu")`: each weight gets a newly allocated block of regular memory, and HIP writes the data into it. On the first write to new memory, Windows handles a page fault for each page, and the HIP copy writes single-threaded on the calling thread, so all the page faults are serialized in the copy: a 13 MB weight copies to new memory at about 2.8 GB/s, and to memory that was already written at about 7 GB/s.

- Only during offload (`LoadedModel.model_unload`, `ModelPatcher.partially_unload`/`unpatch_model`/`detach`, on the same thread), `torch.Tensor.to` and `torch.nn.Module.to` change "a regular GPU tensor moved to the CPU without a dtype change" to: allocate the destination → 4 threads write one byte every 4 KB → `copy_`. `Module.to` first allocates the destinations for the whole module and hands them to the threads in order, so touching overlaps with the earlier copies. Memory already in the working set (`QueryWorkingSetEx`) is not touched.
- Everything else (tensor subclasses with their own `__torch_dispatch__`, dtype changes, non-contiguous, smaller than 1 MB...) uses the original `Tensor.to`. The tensors inside comfy-kitchen's `QuantizedTensor` also take this path; subclasses that only override methods at the Python level (GGUF's `GGMLTensor`) are moved through a plain alias, and the result is switched back to the original class.
- The result has the same bytes, shape, dtype and strides as `t.to("cpu")`; the total allocated is exactly the moved result, with no extra memory.
- The environment variable `FRANKEN_MODEL_MOVE=0` turns it off. The control plane section `model_move` shows status only (how much was moved, how fast).
- Measured in isolation (300 weights of 13 MB, whole-module `Module.to("cpu")`): new memory 2.8 → 6.5–7.3 GB/s; reused memory is the same as before.

#### Offloaded large models in pinned system memory (2026-12-10)

- When the GPU tensors to move in one offload (each at least 1 MB) total at least 256 MB, it allocates one block of regular memory that fits them exactly, has the threads above touch it, registers it as pinned with `cudaHostRegister`, gives each tensor a slot (`torch.frombuffer`: each has its own storage, so saving and "shared memory" checks behave as for regular tensors), and copies the GPU data in.
- Load (during `LoadedModel.model_load`, `ModelPatcher.partially_load`/`load`): tensors whose source is a slot are copied with `non_blocking`, and it records which slot the GPU tensor came from and its version counter.
- Next offload: if it is the same tensor and its address and version counter are unchanged (not modified on the GPU), the slot is handed back directly without copying; modified ones are copied back into the same slot.
  - ComfyUI loads in inference mode, and tensors created then have no version counter: such tensors skip the copy only when the `ModelPatcher` being moved has no weight patches applied (`backup` is empty, for example text encoders and VAE); models with LoRA or other patches applied are always copied back.
  - Slots are also keyed by "module, parameter name, internal field": when the same position gets a new object, it is copied back into the original slot instead of allocating a new block.
  - comfy-kitchen's `QuantizedTensor`: PyTorch always swaps tensor-subclass parameters when moving them, and the `nn.Parameter(...)` in that process calls `detach`; kitchen's `detach` clones fields such as scale and block_scale (the CPU copy is newly allocated regular memory every time, and the GPU copy is always a new tensor). During offload and load, when the clone target is a tensor that was just moved and the call chain is kitchen's `detach` → `_copy_with` → `Params.clone`, it returns an alias instead (the same semantics as PyTorch's own `detach`: no data copy); other clones are unchanged. At the end of a load, it records the internal tensors that share memory with what was just moved up from a slot and whose position also matches; at the next offload, unmodified ones are handed back to the slot.
  - Partial offload (`ModelPatcher.partially_unload`, moving one module at a time): each module of at least 4 MB gets its own small pinned block.
  - Tensors smaller than 1 MB (norm, bias, scales) also go into slots: originally each one is a synchronous copy, which adds up to about 2 s when there are many (about 7000 over three prompt changes on MiniMax H3).
- **Slots stay even when the model goes back to the GPU**: for a large model that has been offloaded, the pinned block keeps occupying as much system memory as the model (Windows cannot page out pinned memory), and is freed only when the model is discarded. The total is capped at 35% of system memory; beyond that, or if registration fails, it uses the original method above.
- Measured in isolation (300 × 13 MB, 3.9 GB): first offload 0.8–1.4 s (including allocation and registration), later loads 0.31 s (12 GB/s; originally about 0.7 s), offload of unmodified weights about 0 s.
- MiniMax H3 image-to-video (608×800×73) with repeated prompt changes: total pinned 21.7 GB (text encoder 14.6 GB, video VAE 4.8 GB, audio VAE 0.5 GB, partially offloaded DiT modules 1.75 GB); ComfyUI's private memory is about the same as with it off (about 28 GB vs 27 GB), and the working set is about 7 GB larger (the pinned part always stays in physical memory). Compared with pinning only large models (text encoder still copied on every offload, DiT partial offload and small tensors as before), measured in the same period, a prompt change is another 3.8–5.2 s faster (e.g. 64.8 → 59.6 s); the output is bit-identical.
- The environment variable `FRANKEN_MODEL_PIN=0` turns this part off (keeping only pre-touching). The `model_move` section of the control plane shows the pinned amount.

#### When system memory is short (2026-12-12)

- Before allocating new system memory (a new pinned block, a pre-touched destination), it checks available system memory: if it would fall below the headroom after allocating, this time it neither pins nor pre-touches, and uses ComfyUI's original `.to("cpu")`.
- Headroom: ComfyUI's RAM headroom (the first value of `--cache-ram`, by default 10% of system memory clamped to 2–10 GB; when available memory falls below it, ComfyUI starts dropping cached models), further clamped to 6–9.6 GB: machines with little system memory (with 32 GB, ComfyUI's headroom is only 3.2 GB) keep at least 6 GB, and large ones keep at most 9.6 GB.
- Tensors that already have a slot work as before (unmodified ones are handed back, modified ones copied back): no new memory is needed.
- Why: when only a few GB of system memory are available, pre-touching has to wait for Windows to page out memory to free physical pages (measured 57 s for 4.85 GB, versus about 1 s for 14.6 GB normally), and pinning then keeps that block from being paged out again.
- Available system memory: on Windows, `GlobalMemoryStatusEx` (same as psutil's `available`, about 1 µs per call; psutil 7.2 on Windows takes about 10 ms per call); on other platforms, ComfyUI's `virtual_memory_available` (which also checks the cgroup limit).
- Bytes unchanged. The `model_move` section of the control plane shows how many times memory was short and how much those moves were.

### Text encoder VRAM

When ComfyUI loads a text encoder, it reserves VRAM for encoding only if the model has its own `memory_estimation_function`; otherwise it keeps only the minimum inference amount (about 1.5 GB). The MiniMax H3 text encoder (Qwen3-VL-32B cut to 50 layers, NVFP4, about 14.6 GB) has none; with a long prompt plus reference images, encoding can exceed VRAM and get paged out by Windows to system memory.

- **Memory estimate** (on by default): wraps `comfy.sd.CLIP.load_model` and adds an estimate for the MiniMax H3 text encoder: 1.8 × (0.542 GB + 302.8 KB × L + 32.3 KB × P). L is the number of encoded tokens (text + vision), P is the number of patches in the vision tower. The coefficients were measured on the R9700 (allocated peaks for 9 inputs, fit error ≤ 0.03 GB; the factor 1.8 covers reserved). Attention uses the SDPA memory-efficient path, so there is no L² term. Models with their own estimate keep using it.
- **Streaming** (off by default): during the `load_models_gpu` call that loads the text encoder, offloading keeps the resident diffusion model (and the part of the text encoder already on the GPU) and offloads idle models first; when deciding how much fits on the GPU, it uses the DXGI budget (when "VRAM budget" is installed) and does not apply ComfyUI's `MIN_WEIGHT_MEMORY_RATIO` on AMD; it keeps an extra 1 GB for encoding (the DXGI budget drops by about 0.4 GB after loading, and partial loading needs its own scratch memory). Weights that do not fit are moved from system memory on every forward by ComfyUI's original partial loading. If no diffusion model is resident, or less than 1 GB of it can stay resident, it uses the original behavior.
- Numerics unchanged: the text encoding output is bit-identical between full loading and every kind of partial loading.
- The environment variable `FRANKEN_TE_ESTIMATE=0` turns off the estimate, and `FRANKEN_TE_STREAM=1` turns on streaming. The control plane section `te_stream` shows status only (the token count of the last load, the estimate, which model was kept, how much of the text encoder is on the GPU).

Measured (R9700, ComfyUI v0.46.4; MiniMax H3 ref2va 864×480×243, two reference images, a prompt of about 3000 characters, changing only the prompt, one round per setting): DXGI budget left at the end of encoding was 0.22 GB with neither on, 1.66 GB with the estimate only, and 0.93 GB with estimate + streaming; the output (frames, audio) and the time of each run were the same.

### SwiGLU in a single pass (on by default)

ComfyUI's `comfy.ops.linear_input_act(linear, x, "swiglu")` uses `INPUT_ACT_EAGER["swiglu"]` when the weights are not quantized: `gate, up = x.chunk(2, -1); silu(gate).mul_(up)`, which is two kernels (silu writes a temporary, and `mul_` reads it back). MiniMax H3's DiT (the FFN in each block) and the video VAE decoder both go through here.

- Replaces `INPUT_ACT_EAGER["swiglu"]`: for bf16/f16 on the GPU, contiguous, last dimension a multiple of 16, and no gradient needed, it uses `swiglu` from frankenstein-kernels (one kernel that reads gate and up once each and writes once), rounding the intermediate silu as PyTorch does, so the result is **bit-identical**; otherwise it calls the original function. The kernel is loaded on first use; if the GPU is not gfx1201, the original function is used from then on.
- Code that references `comfy.ops._swiglu_eager` directly (for example the MoE in ming_image) does not go through here; quantized weights (comfy-kitchen's `linear_input_act`) never went through here in the first place.
- On by default; with the environment variable `FRANKEN_SWIGLU=0` it is not installed. The control plane section `swiglu` shows status only (counts of calls through the kernel and through the original function).

Measured (R9700, MiniMax H3 768×1344×124): one SwiGLU call 9.24 → 5.34 ms (DiT, bf16), 1.01 → 0.63 ms (video VAE, f16).

### MiniMax H3 fused adaLN kernel (on by default)

ComfyUI's `comfy.ldm.minimax.model.DiTBlock.forward` does, per layer, two modulations after `RMSNorm` (`mul_(1 + scale)` and `add_(shift)` per segment) and two gated residuals (`addcmul_(out, gate)` per segment); the modulation vectors are f32 and are converted to bf16 for each segment every time. The norm writes a separate result, modulation and gating each do a read-write pass, and on top of that each layer has a dozen or so small cast kernels.

- Replaces `DiTBlock.forward` and does the same steps in three kernels (`adaln` from frankenstein-kernels): norm1 + modulation (reads x, writes h), gate + norm2 + modulation (reads x and the attention output, writes x and h), gate (reads x and the MLP output, writes x). The modulation vectors are read directly as f32 and converted to bf16 inside the kernel.
- RMSNorm follows the reduction order and `rsqrt` of PyTorch's `_fused_rms_norm` (256 threads per row on ROCm), and everything else rounds like PyTorch's elementwise ops, so the result is **bit-identical**.
- Cases it cannot handle use the original function for that step: the segment's row is a tensor (a different timestep per token), x is not bf16 or not contiguous, the norm weight is not bf16, the width is not a multiple of 4 or larger than 8192, and so on. The norm weight is fetched as `comfy.ops` RMSNorm does (through `cast_weight` when a cast is needed or there is a weight_function).
- At load, it compares the source of ComfyUI's `DiTBlock.forward`, `_mod_row`, `_mod_scale_shift` and `_mod_gate` (with comments and whitespace removed); if it differs from every known version (v0.47.3, v0.48.0), it is not installed. Since v0.48.0, when there are more than `MLP_CHUNK_TOKENS` (8192) tokens, the MLP is computed in two halves and the result is written back to h (halving the fc1 temporary); when the matched version is this one, it does the same, and the result is bit-identical to ComfyUI. When split in halves, if the class of the MLP's Linear has `franken_weight_reuse` (the GGUF Linear of ComfyUI-Frankenstein-GGUF), it opens that scope: GGUF weights are dequantized (+ LoRA) on every call, and within the scope the two halves share one result (bit-identical). The upstream code prepares the weights once per half: MiniMax H3 (GGUF + LoRA) 608×800×73 per step 5.688 → 6.144 s/it; with the scope, 5.783 s/it.
- On by default; with the environment variable `FRANKEN_ADALN=0` it is not installed. The control plane section `adaln` shows status only (number of blocks that ran fully on the kernels, number of blocks where a step used the original function, and why).

Measured (R9700, one layer of MiniMax H3 768×1344×124, microbenchmark): norm1 + modulation 4.0 → 1.4 ms, gate + norm2 + modulation 6.0 → 2.9 ms, gate 2.05 → 2.04 ms.

### MiniMax H3 sparse attention: GGUF qkv weights prepared only once (on by default)

ComfyUI's "Model Sparse Attention" node (`comfy_extras/nodes_sparse_attention.py`, since v0.48.0) splits the qkv projection on MiniMax H3 into chunks of 4096 rows (`PRODUCER_CHUNK`), calls `attn.qkv_proj` once per chunk, and writes directly into the int8 buffer of the comfy-kitchen sparse attention kernel. A GGUF Linear dequantizes (+ LoRA) on every call, so at 768×1344×124 (37,823 rows) the weights are prepared 10 times per block.

- Wraps `h3_sparse_attention`: when the class of `qkv_proj` has `franken_weight_reuse` (the GGUF Linear of ComfyUI-Frankenstein-GGUF), it opens that scope while running, so all chunks share weights prepared once (the same tensor), and the result is **bit-identical**. When the weights are not GGUF, it behaves as originally.
- Extra VRAM: the prepared qkv weights (about 0.23 GB in bf16 for H3) stay until the function ends; the sparse path never builds the full Q, K, V anyway (about 1.6 GB in bf16).
- ComfyUI puts `comfy_extras` modules into `sys.modules` using the file path as the name; at load, it finds the module that defines `h3_sparse_attention` and compares its source (with comments and whitespace removed); if it differs from the known version (v0.48.0), it is not installed. The node's block replacement fetches this function from the module at run time, so replacing the module attribute takes effect.
- On by default; with the environment variable `FRANKEN_SPARSE_REUSE=0` it is not installed. The control plane section `sparse_reuse` shows status only (number of calls with and without the scope).

Measured (R9700, MiniMax H3 Q5_1 + LoRA, 768×1344×124, 8 steps, spark-attn keeping 20%): sparse throughout, per step 22.34 → 19.93 s (−10.8%); with the first 2 steps dense, steps 1–7 total 170.6 → 155.5 s (−8.9%). Frames and audio are bit-identical to when it is not installed.

### MiniMax H3 video VAE: decoded frames moved back to system memory asynchronously (on by default)

ComfyUI's MiniMax H3 video VAE (`MiniMaxH3VideoVAE.decode_temporal` in `comfy/ldm/minimax/vae.py`) decodes in temporal segments, and after each segment writes the f32 frames into an output buffer in system memory (at 864×480, one 17-frame segment is about 85 MB). This is a synchronous copy: the CPU waits for it to finish before queuing the next segment's kernels, and the GPU sits idle during the copy and while the CPU queues the next segment.

- Replaces `decode_temporal` (with a copy of it that changes only the step that writes frames): when the output buffer is in system memory, each segment is first copied asynchronously into a pinned staging buffer (two used in turn), an event is recorded, and a flush is issued (only on the Windows PAL backend), and then it goes on to queue the next segment; only when the staging buffer is needed again, or when decoding ends, does it wait on that event and move the staging buffer into the output buffer on the CPU. The frames are **bit-identical**.
- The extra system memory is two pinned staging buffers, each the size of one segment (about 170 MB in total at 864×480), freed when decoding ends. If the output buffer is on the GPU, or pinned memory cannot be allocated, it behaves as originally. If an error occurs midway through decoding, it waits for the GPU to finish before raising the exception.
- At load, it compares the source of `decode_temporal` (with comments and whitespace removed); if it differs from the known version (v0.48.0), it is not installed.
- On by default; with the environment variable `FRANKEN_VAE_ASYNC_OUT=0` it is not installed. The control plane section `vae_out` shows status only (number of decodes, number of segments moved asynchronously and synchronously).

Measured (R9700, MiniMax H3 864×480×243, 1 sampling step, one session per setting, second run measured): VAE decode 22.69 → 21.29 s (−6.2%; the vectorized RMSNorm + RoPE of ComfyUI-Frankenstein-Kitchen was also turned on, and a microbenchmark puts its share at about 0.5 s); the video is bit-identical.

### Sigmas always computed on the CPU (on by default)

ComfyUI's KSampler computes the sigmas before sampling with the model's `model_sampling`, so they are computed on the device where the model is: on the first run in a process, the model is still on the CPU (it is loaded to the GPU only after the sigmas are computed), and later, with the model resident on the GPU, they are computed on the GPU. The `normal` and `sgm_uniform` schedules go through `model_sampling.sigma()` (interpolating `log_sigmas` and then taking `exp`), and CPU and GPU `exp` differ by 1 ulp for some values, so with the same seed the first run's output differs from later runs (for SDXL with 20 steps, steps 1 and 3 differ).

- Replaces `comfy.samplers.calculate_sigmas`: when `model_sampling` has tensors not on the CPU, it makes a shallow copy with the tensors replaced by CPU copies and computes with that; the original submodule is untouched. If everything is already on the CPU, it calls the original as is. So from the second run on, results match the first run, and the first run is the same as when not installed.
- Covers paths that go through `calculate_sigmas`: KSampler, KSamplerAdvanced, BasicScheduler, and schedulers that other plugins register in `SCHEDULER_HANDLERS`. Not covered: SDTurboScheduler (calls `model_sampling.sigma()` directly), `percent_to_sigma` (ControlNet, conditioning time ranges).
- It changes the output from the second run on (to match the first run). On by default since 2026-12-09; the environment variable `FRANKEN_SIGMA_CPU=0` turns it off. The control plane section `sigma_cpu` shows status only (how many calls, and how many computed with the CPU copy).

On the R9700, when not installed, the `normal` and `sgm_uniform` sigmas differ between CPU and GPU for `ModelSamplingDiscrete` (SDXL, SD1.5) and `ModelSamplingContinuousEDM` (SVD); flow models (SD3, Flux) and Stable Cascade match. `karras`, `simple`, `beta`, `exponential` and `ddim_uniform` all match.

## Requirements

- ComfyUI (tested with v0.48.0; v0.47.3 also works). The Wan VACE skip uses ComfyUI's `comfy.ldm.wan.model.VaceWanModel`.
- Attention kernel: gfx1201 (R9700), a ROCm build of PyTorch (tested with `2.15.0+rocm10.1.0`). The kernels are in `frankenstein_core/` (a copy of frankenstein-kernels).
- Global setting and web page: ComfyUI-Frankenstein (optional).


### Tested versions

These are only the versions we tested and built with; other versions are not guaranteed to work, and following this list does not guarantee a reproducible build.

| Component | Version |
|---|---|
| GPU | AMD Radeon AI PRO R9700 (gfx1201, 32 GB) |
| OS / driver | Windows 10 x64 / AMD Software: PRO Edition 26.10.36 (Linux not tested yet) |
| Python | 3.13.15 |
| PyTorch | 2.15.0+rocm10.1.0 (AMD's package repository `https://stable.repo.amd.com/rocm/whl-next/`; we use our own build of the same version with patches, see the PyTorch patches; the plugins do not depend on those patches) |
| ROCm | 10.1.0 (pip packages `rocm-sdk-core`, `rocm-sdk-libraries`, `rocm-sdk-device-gfx1201`) |
| ComfyUI | v0.48.0 (`96489a738aa2b10cf8505d63348543d5d9e0595a`) |
| comfy-kitchen | 0.2.43 |
| frankenstein-wmma (`frankenstein_core/bin/frank_v2*.co`) | `f11bb7ffd6f32ed2c7975e2d21db6fab13940ccf` |

## Installation and settings

- Put it in ComfyUI's `custom_nodes`.
- Environment variables (read once at load): `FRANKEN_VACE_SKIP=0` turns off the Wan VACE skip; `FRANKEN_ATTN=0` does not install the attention dispatcher; `FRANKEN_VRAM_BUDGET=0` turns off the VRAM budget; `FRANKEN_MODEL_MOVE=0` turns off pre-touching on model offload (pinned included); `FRANKEN_MODEL_PIN=0` turns off only pinned; `FRANKEN_TE_ESTIMATE=0` turns off the text encoder memory estimate; `FRANKEN_TE_STREAM=1` turns on text encoder streaming; `FRANKEN_SIGMA_CPU=0` turns off always computing sigmas on the CPU; `FRANKEN_SWIGLU=0` does not install the SwiGLU kernel; `FRANKEN_ADALN=0` does not install the adaLN kernel; `FRANKEN_SPARSE_REUSE=0` does not install the sparse attention weight reuse; `FRANKEN_VAE_ASYNC_OUT=0` does not install the asynchronous move-back for the video VAE.
- Nodes:
  - "Frankenstein: VACE always computed (A/B)": for measurement; a model with it attached always computes the Wan VACE blocks during sampling.
  - "Frankenstein: attention kernel": a model with it attached follows the node's settings (`kernel` = off: force PyTorch; `amd_ck_int8`: AMD's INT8 attention; the scope options); models without it use the default (long self-attention through the custom kernel).
  - The node class names (`FrankenVaceCompute`, `FrankenAttention`) are the same as before the split, so old workflows still work.

## Tests

```
python -B tests\test_vace.py --comfy <ComfyUI directory>
python -B tests\test_attn.py
python -B tests\test_vram_budget.py
python -B tests\test_te_stream.py
python -B tests\test_model_move.py [--bench]
python -B tests\test_sigma_cpu.py --comfy <ComfyUI directory>
python -B tests\test_swiglu.py --comfy <ComfyUI directory>
python -B tests\test_adaln.py --comfy <ComfyUI directory>
python -B tests\test_sparse_reuse.py --comfy <ComfyUI directory>
python -B tests\test_vae_out.py --comfy <ComfyUI directory>
```

- `test_vace.py`: a small model on the CPU; skipping is bit-identical to computing.
- `test_attn.py`: the attention dispatcher (when it uses the kernel, when it uses the original function, and calling AMD's INT8 attention instead with `amd_ck_int8`), counters, node insertion by the global setting, and section fields; no GPU needed. Correctness of the kernel itself is tested in `tests/test_attention.py` of frankenstein-kernels; the behavior of the section through the control plane is tested in `tests/test_control.py` of ComfyUI-Frankenstein.
- `test_attn_amd.py` (GPU, `--comfy <ComfyUI directory>`): calls within the scope with `amd_ck_int8` are bit-identical to ComfyUI's `attention_comfy_kitchen_int8` (the function `--use-ck-attention` uses) (Wan and MiniMax H3 layouts, bf16/f16, cross-attention, head dim 64), and calls outside the scope use the original function.
- `test_vram_budget.py`: free VRAM is changed only during `free_memory` and unchanged at other times; adapter selection (PCI address, VRAM size, not installed when ambiguous); no GPU needed (when DXGI is available, it prints the matched adapter and the values read).
- `test_te_stream.py`: the estimate formula, when the diffusion model is kept, the settings during load and their restoration afterwards, and the same behavior as the original with both off; uses a fake `model_management`, no GPU or ComfyUI needed.
- `test_model_move.py`: GPU→CPU during offload is bit-identical to the original `t.to("cpu")`, with the same metadata (various dtypes, sizes, parameter styles, Module.to, kitchen's `QuantizedTensor`), and outside the scope it is exactly the original; pinned: offload and load are bit-identical, unmodified tensors are not copied and modified ones are, the same slot is reused each time a new parameter object replaces the old one, inference mode decides by `backup`, each tensor has its own storage, memory is freed after the model is discarded; kitchen's `QuantizedTensor` (alias on detach, internal tensors recorded after load, other clones within the scope still copied), Python-level-only subclasses (the GGMLTensor pattern: class and attributes unchanged, one small block per module on partial offload, the LoRA path); when system memory is short (available memory replaced with a fake value), new models are not pinned or pre-touched and match the original `.to("cpu")`, existing slots work as before, and the headroom follows the ComfyUI setting clamped to 6–9.6 GB; GPU needed. `--bench` measures whole-module offload and pinned moves.
- `test_sigma_cpu.py`: with several ComfyUI `model_sampling` types (SDXL, SD1.5, SD3, Flux, SVD, Stable Cascade) on the GPU, the replaced `calculate_sigmas` is bit-identical, for every built-in schedule, to the original result with them on the CPU; the original submodule stays on the GPU with unchanged contents; KSampler and BasicScheduler go through it; when already on the CPU it calls the original as is; GPU needed (only a few KB of VRAM).
- `test_swiglu.py`: once installed, SwiGLU in `comfy.ops` (DiT and VAE shapes, bf16/f16) uses the kernel and is bit-identical to the original; CPU, f32, non-contiguous, unsupported-width and gradient-requiring inputs use the original function (gradients work as usual); `uninstall()` restores; GPU needed. The bitwise comparison of the kernel itself is in `tests/test_swiglu.py` of frankenstein-kernels.
- `test_adaln.py`: once installed, MiniMax H3's `DiTBlock` is bit-identical to the original (modulation vectors in f32 and bf16, widths 512 and 5376, 3 segments); a segment row that is a tensor and an f16 x take the original path (same result); not installed when the ComfyUI source differs; `uninstall()` restores; GPU needed. The bitwise comparison of the kernel itself is in `tests/test_adaln.py` of frankenstein-kernels.
- `test_sparse_reuse.py`: installed only on a known ComfyUI version; after the module's `h3_sparse_attention` is replaced, the node's block replacement uses it; when the class of `qkv_proj` has `franken_weight_reuse`, the scope is opened once (and closed on exceptions too), otherwise it behaves as originally; not installed when the source differs; `uninstall()` restores. It does not run kernels, but needs to be able to import ComfyUI and comfy-kitchen. The bit-identical check is the real-hardware workflow (the measurements above).
- `test_vae_out.py`: installed only on a known ComfyUI version; using ComfyUI's `MiniMaxH3VideoVAE` (without loading weights) plus a fake decoder that is deliberately slow on the GPU, the replaced `decode_temporal` gives output bit-identical to the original (various temporal segment lengths, with and without `token_drop`, batch 1/2), and no unwritten frames are left in the output buffer; when the output buffer is on the GPU it behaves as originally; when an error occurs midway through decoding, the exception is still raised and later decodes work normally; not installed when the source differs; `uninstall()` restores; GPU needed. The real-hardware check is the H3 workflow (the measurements above).

## Layout

| Path | Contents |
|---|---|
| `__init__.py` | ComfyUI entry point: installs the patches, registers the nodes and the control plane sections |
| `frankenstein_comfy/` | `vace_skip.py` (Wan VACE skip), `attn_kernel.py` (attention dispatcher, node wrapper, its section), `vram_budget.py` (VRAM budget), `model_move.py` (pre-touching on model offload, pinned system memory), `te_stream.py` (text encoder VRAM), `sigma_cpu.py` (sigmas always computed on the CPU), `swiglu.py` (SwiGLU in a single pass), `adaln.py` (MiniMax H3 adaLN), `sparse_reuse.py` (weight reuse for MiniMax H3 sparse attention), `vae_out.py` (asynchronous move-back for the MiniMax H3 video VAE), `control.py` (registry for registering sections with the control plane, and node insertion tools) |
| `frankenstein_core/` | Copy of frankenstein-kernels (`VENDOR.txt` records the source commit; do not edit directly) |
| `third_party/` | Licenses for third-party files in the copy |
| `LICENSES/` | `Apache-2.0.txt`: full license text for `frankenstein_core/` |
| `tests/` | Checks |

## License

- This repository: GNU General Public License v3.0 only (`LICENSE`), the same as ComfyUI; except for the directories below.
- `frankenstein_core/`: a copy of frankenstein-kernels (Apache-2.0, `LICENSES/Apache-2.0.txt`); its `bin/frank_v2*.co` comes from frankenstein-wmma (MIT, `third_party/frankenstein-wmma/LICENSE`).
- Split out of ComfyUI-Frankenstein (Apache-2.0 at the time) on 2026-12-07: code that patches ComfyUI follows ComfyUI's license.
