# ComfyUI-Frankenstein-GGUF

> This document and the code in this repository were written by Claude (AI).

For ComfyUI on **AMD Radeon AI PRO R9700 (gfx1201, RDNA4) / Windows / ROCm**: makes GGUF models run faster. The kernels come from frankenstein-kernels (`frankenstein_core/` is a copy of it) and are loaded as code objects directly through ctypes, so no PyTorch extension needs to be compiled.

**This repo is a fork of [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) (city96, Apache-2.0) and can replace it** (since 2026-12-06; before that it was an add-on plugin for ComfyUI-GGUF):

- ComfyUI-GGUF's main (`6ea2651e`, 2026-01-12) is merged into this repo; `dequant.py`, `loader.py`, `nodes.py`, `ops.py` and `tools/` are unchanged, and 4 upstream PRs that are still open are also merged in (2026-12-10, see "License and sources"): #493 (adds minimax_h3 to the architecture list), #472 (caches the small dequantization constants on the device), #495 (on partial load, detaches mmap by copying in system memory instead of a round trip through the GPU), #496 (Linear accepts the fused Linear arguments passed by newer ComfyUI); `__init__.py` merges its node registration, and `pyproject.toml` uses this repo's name. The original documentation is in `README-ComfyUI-GGUF.md`.
- The node class names (the six nodes such as "Unet Loader (GGUF)") and the names in the modules (`IMG_ARCH_LIST`, `gguf_sd_loader`, `GGMLOps`, `GGUFModelPatcher`, etc.) are the same as in ComfyUI-GGUF: workflows work as is, and other plugins that find ComfyUI-GGUF by these names keep working.
- At load time it replaces the dequantization and hooks Linear (the features below) in its own copy of ComfyUI-GGUF; it no longer looks for a separately installed ComfyUI-GGUF.
- **Same as the original on other GPUs or on CPU** (since 2026-12-07): the kernels are used only on gfx1201; on NVIDIA, other AMD architectures and CPU (including ComfyUI's `--cpu`) no patches are installed, and dequantization, LoRA and Linear are all ComfyUI-GGUF's original functions. See "Requirements".
- **Do not install it together with the original ComfyUI-GGUF**: both register nodes with the same names, and the one loaded later (usually the original) overrides the one loaded first, so GGUF models are then loaded by the original and this repo's kernels have no effect. If this is detected when the first workflow is submitted, a warning is written to the log, and the `gguf_dequant` section of the control plane shows it too.

## Contents

| Feature | Numerics | Default |
|---|---|---|
| GGUF native dequantization (Q8_0, Q6_K, Q5_K, Q5_1, Q5_0, Q4_K, Q4_1, Q4_0, Q3_K, Q2_K, IQ4_XS, IQ4_NL, BF16: all formats ComfyUI-GGUF supports) | **Bit-identical** to ComfyUI-GGUF's original torch version | On |
| Quantized Linear: fp8 (e4m3) or int8 (frankenstein-wmma) | **Lossy**: weights quantized per channel, activations per token | Off (takes effect only when the workflow node is connected or the global setting is turned on) |
| LoRA on GGUF weights: dequantization + applying LoRA in one kernel; weight preparation for quantized Linear (dequantize (+ LoRA) → fp8/int8) in one kernel | **Bit-identical** to ComfyUI's original path | On |
| LoRA applied on activations (not added to the weights) | **Lossy** | Off (takes effect only when the workflow node is connected) |

### GGUF native dequantization

Each time ComfyUI-GGUF fetches a weight, it dequantizes it with about 30 small torch ops, including `torch.tensor([...], device=...)` calls that create small constants. On Windows, such a non-pinned host → GPU copy makes the CPU wait until the GPU has finished all its work, and since HIP (PAL backend) does not submit commands on its own, the CPU and GPU end up running serially.

Here, ComfyUI-GGUF's `dequantize_tensor` is replaced with one kernel:

- One kernel per format: it reads the quantized blocks in one pass and writes the result directly (about 420–570 GB/s).
- The order of operations follows ComfyUI-GGUF: by default it rounds step by step in f16 and converts to the target type only at the end; fma contraction is turned off. The output is bit-identical to the original (`tests/test_gguf.py` in frankenstein-kernels compares against real weights from model files).
- Unsupported cases (other formats, loading on CPU) use the original path.

Measured on R9700 (ComfyUI, A B B A in the same session, A = original torch dequantization, B = this repo; outputs bit-identical):

| Workflow | A | B | Per step |
|---|---|---|---|
| Wan 2.2 14B (Q6_K) 640×480×37, 4 steps | 13.96 s/it | 10.71 s/it | −23% |
| MiniMax H3 (Q5_1) 608×800×73, 8 steps | 9.32 s/it | 7.58 s/it | −19% |

### Quantized Linear (fp8/int8)

Node "Frankenstein: quantized Linear (fp8 / int8, lossy)": connect a GGUF model through this node, and during sampling its Linear layers use the frankenstein-wmma GEMM; bypassing the node gives the original path. Text encoders, VAE and models not connected to the node are not affected.

Node defaults (since 2026-12-07): `format` = int8, `rotation` = 128 (the block Hadamard rotation below), `attention` = keep o (the attention output projection stays at original precision). Of the combinations measured on R9700, this one has the smallest error after 1 sampling step (per step 3–9% slower than fp8 and 17–23% faster than bf16; see the measurements in the next two sections); to use the earlier settings, choose `format`, `rotation` = off and `attention` yourself.

- Weights are dequantized as usual (including LoRA) and then quantized per row, and activations are quantized per token; fp8 is e4m3 (scale = amax/448), int8 rounds to nearest even within ±127 (scale = amax/127).
- The GEMM uses the epilogue version of frankenstein-wmma: `out = round_T(fma(alpha[m]·Σ A·B, s_tok[n], bias[m]))`, written directly as bf16/f16.
- After each quantized Linear an event is recorded, so that HIP on Windows submits the commands to the GPU right away (numerics unchanged).
- Relative error vs f32 (random data): fp8 about 3.7%, int8 about 1.2%.
- Microbenchmark (including the weight quantization on each call, vs hipBLASLt bf16/f16): fp8 1.55–1.72×, int8 1.54–1.71×.

Measured on R9700 (ComfyUI, bf16, fp8, int8, int8, fp8, bf16 in the same session; bf16 already includes native dequantization):

| Workflow | bf16 | fp8 | int8 |
|---|---|---|---|
| Wan 2.2 14B (Q6_K) 640×480×37, 4 steps | 10.71 s/it | 8.70 s/it (−19%) | 8.64 s/it (−19%) |
| MiniMax H3 (Q5_1) 608×800×73, 8 steps | 7.49 s/it | 6.22 s/it (−17%) | 6.15 s/it (−18%) |

The output differs from bf16 (lossy); judge the image quality yourself.

#### int8 with block Hadamard rotation

The `rotation` input of the "quantized Linear" node (off / 128 / 256, default 128; since 2026-12-07). `rotation` is an optional input: API-format workflows saved earlier do not have it and get the default rotation; for plain int8, set `rotation` = off.

- In int8 layers, before quantization, both activations and weights get a Walsh–Hadamard rotation along K over every `block` values (y = (x·H)·(W·H)ᵀ): outlier channels are spread over the channels of the same block, so the per-token / per-row int8 scales are no longer inflated by a single channel.
- The rotation is done in the quantization and weight preparation kernels (`linear` and `weight` in frankenstein-kernels); the GEMM is unchanged.
- Layers where K is not a multiple of the width or K > 16384 use plain int8; it has no effect when `format` = fp8.
- The 12-06 approach was a separate node "Frankenstein: int8 Hadamard rotation (lossy)" (`block` = 128 / 256), connected together with "quantized Linear"; this node is kept for earlier workflows, and when it is connected its width takes precedence (the output is bit-identical to setting the "quantized Linear" `rotation` to the same width).

Measured on R9700 (ComfyUI, one round per setting; other items such as the attention kernel at their defaults; fp8 is from another session on the same day). "1 step" is the PSNR vs bf16 of the output when sampling runs only 1 step (the error of one model forward pass, not affected by divergence of the sampling trajectory):

| Workflow | fp8 | int8 | int8 + rotation 128 | int8 + rotation 256 |
|---|---|---|---|---|
| Wan 2.2 14B (Q6_K) 640×480×37, 4 steps | 6.14 s/it, 1 step 26.0 dB | 6.12 s/it, 1 step 24.2 dB | 6.37 s/it (+4%), 1 step 31.7 dB | 6.63 s/it (+8%), 1 step 32.7 dB |
| MiniMax H3 (Q5_1) 608×800×73, 8 steps | 4.53 s/it, 1 step 40.0 dB | 4.48 s/it, 1 step 40.0 dB | 4.59 s/it (+2.5%), 1 step 44.5 dB | 4.61 s/it (+3%), 1 step 45.3 dB |

With full sampling, the difference from bf16 is dominated by trajectory divergence; judge the image quality yourself.

#### Keeping attention projections at original precision (`attention` option)

Errors in the Q and K projections are amplified by the QKᵀ product and then by softmax, so these layers are more sensitive than other Linear layers. The node's `attention` option can make the attention projections use the original path:

| Option | Layers kept at original precision |
|---|---|
| `quantize` | None; everything is quantized |
| `keep q,k` | Q and K projections; a merged qkv (for example `attn.qkv_proj` in MiniMax H3) contains V and is kept as a whole layer |
| `keep q,k,v,o` | All attention projections |
| `keep o` (default, since 2026-12-07) | The attention output projection (o, out_proj, to_out, etc.). With int8 plus rotation, this is the layer with the largest error (its input is the per-head attention output) |

- Decided by module name: a layer counts only if the last part of its name is q, k, v, o, qkv, qkv_proj, out_proj, to_q, to_out, etc., and its parent's name contains attn. When the node runs, the log prints the number of layers of each kind.
- `keep o` with int8 plus rotation 128 (R9700, 1 run per setting): Wan 6.66 s/it (+4.3% vs rotation only), 1 step vs bf16 32.9 dB (rotation only: 31.7); H3 4.69 s/it (+2.7%), 1 step 46.4 dB (44.5).

Measured on R9700 (same session, 1 run per setting):

| Workflow | bf16 | int8 keep q,k | int8 keep q,k,v,o | fp8 keep q,k | fp8 keep q,k,v,o |
|---|---|---|---|---|---|
| Wan 2.2 14B (Q6_K) | 10.69 s/it | 9.20 (−14%) | 9.65 (−10%) | 9.17 (−14%) | 9.70 (−9%) |
| MiniMax H3 (Q5_1) | 7.62 s/it | 6.65 (−13%) | 6.88 (−10%) | 6.72 (−12%) | 6.89 (−10%) |

#### Global settings (requires ComfyUI-Frankenstein)

When ComfyUI-Frankenstein (the control plane: the `/frankenstein/` web page, HTTP API and ComfyUI sidebar) is installed, this plugin registers four sections with it:

| Section | Setting | Options | Default |
|---|---|---|---|
| `quant_linear` | `format` | off / fp8 / int8 | off |
| | `attention` | quantize / keep q,k / keep q,k,v,o / keep o | keep o |
| | `rotation` | off / 128 / 256 (int8 only) | 128 |
| `lora_act` | `lora` | merged into weights / on activations | merged into weights |
| `lora_bf16` | `up_down` | f32 / bf16/f16 inputs | bf16/f16 inputs |
| `gguf_dequant` | (status only) | | |

```
curl -X POST http://127.0.0.1:8188/frankenstein/api/settings -H "Content-Type: application/json" \
     -d '{"quant_linear": {"format": "int8"}}'
```

- When it is turned on, **every incoming workflow** (from the web page, comfy-mcp or scripts alike) gets the node above inserted automatically in front of the sampling nodes that take a MODEL (KSampler, BasicGuider, BasicScheduler…); multiple nodes that use the same model share one.
- Settings are applied when the workflow is submitted (queued): jobs already in the queue do not change if the settings are changed in between. The inserted nodes are part of the submitted workflow, so the workflow embedded in the output file also records the settings used at the time.
- **Nodes in the workflow take precedence**: if a model (per loader) already has a "quantized Linear" node connected in the workflow, nothing is inserted, not even for the other nodes that use the same model. To keep a workflow at original precision, connect a node with `format` = off. When a workflow has two models, each is decided separately.
- `lora_act` ("LoRA on activations", see below) follows the same rules: the inserted node is "LoRA on activations"; models that already have this node connected in the workflow get nothing inserted (`lora` = merged into weights forces the original behavior). When it is turned on together with `quant_linear`, both nodes are inserted.
- `lora_bf16` ("LoRA up@down in bf16", see below) is on by default, so it works the other way around: when set to f32 (different from the default), a "LoRA up@down in bf16" node with `up_down` = f32 is inserted; when it matches the default, nothing is inserted (without the node the default applies anyway, and the same goes for requests that skip the global settings for a single submission). Models that already have this node connected in the workflow get nothing inserted.
- The status (`sections.quant_linear.status` in `/frankenstein/api/status`) reports the paths the most recent quantized sampling actually took (Linear call counts by outcome: quantized, kept at original precision, unsupported shape); `sections.lora_act.status` reports how many Linear calls in the most recent sampling with LoRA on activations were actually computed that way; `sections.lora_bf16.status` reports, for the most recent sampling, how many `up@down` used bf16/f16 inputs and how many were computed in f32 (LoRA not bf16/f16, or set to f32).
- Without ComfyUI-Frankenstein there are no global settings; the nodes and environment variables work as usual.

### Weight preparation fused into one pass (LoRA, quantized Linear weights)

ComfyUI-GGUF cannot merge LoRA into the quantized weights in advance, so on every forward each layer has to do: dequantize → LoRA (f32 mm for `up@down`, multiply by strength, cast, add back: three weight-sized elementwise ops) → (for quantized Linear) per-row scaling, quantization + layout. The result is the same at every step, but it does not fit on a 32 GB card (a cache of quantized weights is larger than the original GGUF file), so instead each step makes just one pass:

- LoRA: `up@down` is computed with `torch.mm` as in ComfyUI (a hand-written f32 GEMM cannot reproduce the exact same accumulation order), followed by one kernel for "dequantize + multiply by strength, cast, add back". What is replaced is ComfyUI-GGUF's `GGMLLayer.get_weight`; only standard LoRA is handled (no DoRA, LoCon mid, reshape, offset or custom function, strength_model = 1), and everything else uses the original function.
- Quantized Linear: GGUF → (LoRA) → fp8/int8 fragments in one kernel (one workgroup per row; the values stay in registers to find amax and then get quantized), no longer going through bf16 weights. When the conditions are not met (BF16 format, k > 16384, multiple LoRAs, etc.), the original steps are used.
- Numerics are bit-identical to the original path: `tests/test_lora.py` compares directly against ComfyUI's `calculate_weight` (through ComfyUI-GGUF's original `get_weight`) and `QuantLinear.prepare_weight`; the checks of the kernels themselves are in `tests/test_weight.py` in frankenstein-kernels.

Measured on R9700 (ComfyUI; "Original" = with the "weight prep unfused (A/B)" node connected; H3 one round per setting, Wan the average of two rounds; outputs bit-identical to the original):

| Workflow | Original | Fused |
|---|---|---|
| MiniMax H3 (Q5_1 + turbo LoRA) bf16 | 7.63 s/it | 7.08 s/it (−7%) |
| MiniMax H3 fp8 (quantized Linear) | 6.39 s/it | 5.67 s/it (−11%) |
| Wan 2.2 14B (Q6_K, no LoRA) fp8 | 7.38 s/it | 7.09 s/it (−4%) |

### Preparing weights only once for split calls (bit-identical)

ComfyUI-GGUF's Linear redoes weight preparation on every call: dequantization (+ LoRA), and for quantized Linear also the fp8/int8 weight preparation. Code that splits one call into several chunks therefore redoes it for every chunk. For example, since ComfyUI v0.48.0 the MiniMax H3 DiT computes the MLP in two halves when there are more than 8192 tokens, which is such a case.

- `frankenstein_comfy/weight_reuse.py`: inside a scope (`scope()`), for the same layer with the same dtype/device/format, the second and later calls directly use the result prepared the first time (the same tensor). Outside a scope it works as before, redoing the preparation on every call.
- What is wrapped is `GGMLLayer.cast_bias_weight` (the weight and bias after dequantization + LoRA) and the quantized Linear weight preparation (both the fused and the separate versions). Each prepared result is newly allocated memory and is not overwritten by other layers.
- Callers do not need to import this plugin: `GGMLOps.Linear.franken_weight_reuse` is `scope` (the attribute does not exist when it is not installed). The MiniMax H3 adaLN patch in ComfyUI-Frankenstein-Patches opens this scope when the MLP is split into two halves.
- Extra VRAM used inside the scope = the prepared weights of the layers used during it; it is released when the scope ends.
- On by default (bit-identical); the environment variable `FRANKEN_GGUF_REUSE=0` skips installing it.

Measured on R9700 (MiniMax H3: Q5_1 + LoRA, hidden 5376, ffn 14336; extra peak VRAM and time for one MLP):

| Tokens | In one go | Two halves | Two halves + weights prepared once |
|---|---|---|---|
| 10572 | 1.28 GB / 46.6 ms | 0.86 GB / 53.8 ms | 1.14 GB / 46.4 ms |
| 37823 | 4.04 GB / 143.3 ms | 2.02 GB / 151.7 ms | 2.45 GB / 145.5 ms |

ComfyUI v0.48.0 per step: 608×800×73 (10572 tokens) two halves 6.144 s/it, with this feature 5.783 s/it (unsplit 5.688); 768×1344×124 (37823 tokens) 31.085 → 30.790 s/it (unsplit 30.725). Outputs are bit-identical.

### LoRA on activations (lossy)

Node "Frankenstein: LoRA on activations (lossy)", or the global setting `lora_act` (off by default): the LoRA of a GGUF model is not added to the weights; instead each layer computes `y += s·(x·downᵀ)·upᵀ` (this is also how llama.cpp applies LoRA). This removes the weight-sized `up@down` and add-back in each layer and replaces them with two small GEMMs (of rank size).

- Numerics differ from ComfyUI: the LoRA is no longer rounded to bf16 together with the weights. The error vs the exact value (f64) is of the same order as the original merge into the weights (`tests/test_lora.py` part 3), but the sampling trajectory diverges, so the output will not be the same.
- The LoRA delta is often smaller than half a bf16 ulp of the weight, so most of it is rounded away when it is merged into the weights. Measured with the MiniMax H3 turbo LoRA (5 sampled blocks): after merging into bf16 weights only 3–89% remains (about 66% weighted by ‖delta‖²), and the middle blocks keep only 3–35%. On activations the LoRA is kept in full. This is not specific to ComfyUI-GGUF: merging a LoRA into an ordinary bf16 model also rounds to bf16.
- Can be used together with "quantized Linear": the fp8/int8 weights do not include the LoRA, and the LoRA is added to the output at original precision.
- Only standard LoRA is handled; everything else uses the original path.

Measured on R9700 (ComfyUI, MiniMax H3 Q5_1 + turbo LoRA, 608×800×73, 8 steps): bf16 7.00 → 6.66 s/it (−5%, vs the already fused LoRA); fp8 5.67 → 5.37 s/it (−5%).

### LoRA up@down in bf16 (lossy)

**On by default** (the environment variable `FRANKEN_LORA_BF16=0` changes the default back to f32; read once at startup); node "Frankenstein: LoRA up@down in bf16 (lossy)" (`up_down` = f32 turns it off), or the global setting `lora_bf16`. For standard LoRA on GGUF models, when `up` and `down` are both bf16 (or both f16), each layer's `up@down` is multiplied directly in that type, with f32 accumulation and output (`torch.mm(up, down, out_dtype=torch.float32)`), instead of first converting both to f32. The following "dequantize + multiply by strength, cast, add back" is unchanged.

- The inputs are already bf16, so there is no extra rounding; the product of two bf16 values is exact in f32, and the only difference is the accumulation order. The error vs the exact value (f64) is of the same order as the f32 path (`tests/test_lora.py` part 4), but it is not bit-identical to ComfyUI, and the sampling trajectory diverges. For a bit-exact comparison with ComfyUI (for example with "weight prep unfused (A/B)"), also connect this node and set it to f32.
- LoRA of other types (f32, or up and down of different types) uses the original f32. It applies to both weight preparation paths (the fused LoRA kernel and the quantized Linear weight preparation); layers using "LoRA on activations" do not compute `up@down` and are not affected.
- Converting only to f16 is actually worse: some values of a bf16 LoRA are subnormal in f16, the error grows several times, and the speed is about the same as bf16. So no type conversion is done here.

Measured on R9700 (ComfyUI, MiniMax H3 Q5_1 + turbo LoRA (bf16), 608×800×73, 8 steps, one round per setting): bf16 6.96 → 6.58 s/it (−5.5%); fp8 5.42 → 5.07 s/it (−6.4%).

## Requirements

- GPU kernels: gfx1201, and PyTorch must be a ROCm build (tested with `2.15.0+rocm10.1.0`); the HIP runtime bundled with it is used (Windows `amdhip64_7.dll`, Linux `libamdhip64.so.7`).
- Other cases (NVIDIA, other AMD architectures (including gfx1200 of the RX 9060 series), no GPU, ComfyUI running on CPU, environment variable `FRANKEN_GGUF=0`):
  - Decided once at load time, and no patches are installed: dequantization, LoRA and Linear are all ComfyUI-GGUF's original functions, and the output is the same as the original.
  - This repo's nodes ("Frankenstein: …") have no effect and return the model unchanged; each kind of node writes one warning to the log. Workflows do not need to change.
  - The `gguf_dequant` section of the control plane (if installed) shows the reason.
- ComfyUI; Python packages per `requirements.txt` (`gguf`, plus `sentencepiece` and `protobuf` for loading tokenizers; same as ComfyUI-GGUF). Global settings also need ComfyUI-Frankenstein; without it this repo works as usual.
- ComfyUI-GGUF does not need to be installed separately (see above; do not install them together either).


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
| ComfyUI-GGUF (source of the fork) | city96/ComfyUI-GGUF main `6ea2651e7df66d7585f6ffee804b20e92fb38b8a`, plus upstream PRs #493, #472, #495, #496 that are not merged yet, merged in as is |
| Python packages | gguf 0.19.0, sentencepiece 0.2.2, protobuf 7.36.1 |
| frankenstein-wmma (`frankenstein_core/bin/frank_v2*.co`) | `f11bb7ffd6f32ed2c7975e2d21db6fab13940ccf` |

## Installation and settings

- Put it in ComfyUI's `custom_nodes`, or use `--extra-model-paths-config` to point to a `custom_nodes` directory that contains this repo. If ComfyUI-GGUF is already installed, move it out of `custom_nodes` first.
- Environment variables (read once at load time): `FRANKEN_GGUF=0` does not use the GPU kernels, and the whole plugin is the same as the original ComfyUI-GGUF (see "Requirements"); `FRANKEN_GGUF_NATIVE=0` turns off GGUF native dequantization; `FRANKEN_GGUF_LORA=0` turns off the fused LoRA kernel; `FRANKEN_QUANT_PREP=0` turns off the fused weight preparation for quantized Linear; `FRANKEN_GGUF_REUSE=0` does not install the scope that prepares weights only once for split calls.
- Nodes:
  - "Frankenstein: quantized Linear (fp8 / int8, lossy)": see above (`format` = int8 (default) / fp8 / off (off = no quantization, used to override the global setting), `attention` = keep o (default) / quantize / keep q,k / keep q,k,v,o, `rotation` = 128 (default) / 256 / off).
  - "Frankenstein: GGUF dequant via torch (A/B)": for measurement; models connected through it go back to the original torch dequantization during sampling.
  - "Frankenstein: weight prep unfused (A/B)": for measurement; for models connected through it, during sampling LoRA uses ComfyUI's original function and the quantized Linear weights use the original separate steps.
  - "Frankenstein: quantize unfused (A/B)": for measurement; for models connected through it, during sampling the quantization in quantized Linear (per-row scaling + quantization + fragment layout) uses the original two separate kernels (x is read twice). Since 12-03 the default is one fused kernel (x is read only once, bit-identical; `FRANKEN_LQ_FUSED=0` turns it off).
  - "Frankenstein: LoRA on activations (lossy)": see above (`lora` = on activations / merged into weights).
  - "Frankenstein: LoRA up@down in bf16 (lossy)": see above (`up_down` = bf16/f16 inputs / f32).
  - "Frankenstein: int8 Hadamard rotation (lossy)": see above (`block` = 128 / 256; the earlier approach, takes precedence when connected).

## Kernels (`frankenstein_core/`)

`frankenstein_core/` is a copy of frankenstein-kernels; the source commit is recorded in `frankenstein_core/VENDOR.txt`. Do not edit it directly: make the change in frankenstein-kernels, commit it, then copy it over with its `tools/vendor.py`. Kernel builds, bit-exactness tests and microbenchmarks are all in frankenstein-kernels.

## Tests

```
python -B tests\test_control.py [--workflows <directory of API-format workflows>]
python -B tests\test_fork.py [--comfyui <ComfyUI directory>]
python -B tests\test_lora.py [--comfyui <ComfyUI directory>]
python -B tests\test_rotation.py [--comfyui <ComfyUI directory>]
python -B tests\test_standalone.py [--comfyui <ComfyUI directory>]
python -B tests\test_weight_reuse.py [--comfyui <ComfyUI directory>]
```

- `test_fork.py`: imports this repo the way ComfyUI loads custom nodes and checks that it is still a drop-in replacement for ComfyUI-GGUF (node names, the module names other plugins use to find ComfyUI-GGUF, hooks installed on its own copy); no GPU needed.
- `test_standalone.py`: the check of whether the GPU kernels can be used (various GPU / PyTorch cases), and, when they cannot (ComfyUI set to CPU), that no patches are installed, the HIP runtime is not loaded, the nodes return the model unchanged, and the sections are still registered when the control plane is not installed; no GPU needed.

- `test_weight_reuse.py`: inside a scope the weights of the same layer are prepared only once, and the output is bit-identical to outside the scope (the normal path, and the fused and separate weight preparation for quantized Linear); needs a GPU and ComfyUI.
- `test_control.py`: the control plane sections (rules for inserting nodes, settings, counters, registration); needs neither a GPU nor ComfyUI.
- `test_lora.py`: bit-exact comparison of the fused LoRA and weight preparation against ComfyUI's original path; needs a GPU and ComfyUI (only imports `comfy` and this repo's ComfyUI-GGUF modules, does not start the server).
- `test_rotation.py`: the wiring of int8 with rotation (the node wrapper, fused and separate weight preparation being bit-identical, the "quantized Linear" `rotation` matching the rotation node, the cases without rotation, error on outlier data); needs a GPU and ComfyUI. The bit-exact comparison of the kernels themselves is in frankenstein-kernels.

## Layout

| Path | Contents |
|---|---|
| `__init__.py` | ComfyUI entry point: registers the nodes of ComfyUI-GGUF and of this repo, installs the patches, the control plane sections |
| `dequant.py`, `loader.py`, `nodes.py`, `ops.py`, `tools/`, `requirements.txt` | ComfyUI-GGUF (unchanged) |
| `README-ComfyUI-GGUF.md` | ComfyUI-GGUF's original README |
| `frankenstein_comfy/` | `gguf_patch.py` (dequantization), `lora_patch.py` (fused LoRA and LoRA on activations), `quant_linear.py` (quantized Linear hooks and node wrappers), `control.py` (control plane sections: inserting nodes when a workflow is submitted, status), `gguf_mods.py` (finds this repo's ComfyUI-GGUF modules), `hw.py` (whether the GPU kernels can be used), `rotation.py` (int8 block Hadamard) |
| `frankenstein_core/` | Copy of frankenstein-kernels (`VENDOR.txt`) |
| `tests/` | Checks |
| `third_party/` | Third-party licenses |

## License and sources

- License of this repo: Apache License 2.0 (`LICENSE`), the same as ComfyUI-GGUF and comfy-kitchen.
- The ComfyUI-GGUF parts (`dequant.py`, `loader.py`, `nodes.py`, `ops.py`, `tools/`, `requirements.txt`, `README-ComfyUI-GGUF.md`): city96/ComfyUI-GGUF, Apache-2.0, © City96; forked from main `6ea2651e` on 2026-12-06, unchanged (`tools/lcpp.patch` is a modification of llama.cpp (MIT)). The only modified files are `__init__.py` (merged node registration), `pyproject.toml` (name), `.gitignore` (merged) and this README; the changes were written by Claude (AI).
- ComfyUI-GGUF PRs merged in on 2026-12-10 (none of them merged upstream yet; under section 5 of Apache-2.0, contributions submitted upstream are under Apache-2.0, and the source fork of each PR is also Apache-2.0), with the original authors' commits kept:
  - #493 Allow minimax_h3 image models (LSDJesus): `loader.py`.
  - #472 Cache device-side constants in dequant kernels (lanslote): `dequant.py`.
  - #495 Detach mmap'd weights via CPU materialization instead of GPU round trip (Stanley-MD): `nodes.py`.
  - #496 Support fused-linear kwargs (input_act/residual) in GGMLOps.Linear (bpf1sf): `ops.py`; this repo's quantized Linear hook (`frankenstein_comfy/quant_linear.py`) follows suit and passes these arguments on to the original function, or handles them the way ComfyUI does when it takes effect.
- The GGUF block formats follow the ggml definitions (MIT); the order of operations in dequantization follows `dequant.py` of ComfyUI-GGUF (Apache-2.0), and the code is our own rewrite.
- The order of operations for LoRA follows `comfy/weight_adapter/lora.py` of ComfyUI (GPL-3.0, read only), and the code is our own; at run time it calls ComfyUI's `cast_to_device` and `torch.mm`. The approach of applying LoRA on activations was learned from llama.cpp (MIT).
- `frankenstein_core/bin/frank_v2*.co`: frankenstein-wmma (MIT, `third_party/frankenstein-wmma/LICENSE`, commit `f11bb7f`).
- This repo was split out of ComfyUI-Frankenstein (2026-12-02).
