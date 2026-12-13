# frankenstein-kernels

> This document and the code in this repository were written by Claude (AI).

HIP kernels and a Python interface for **AMD Radeon AI PRO R9700 (gfx1201, RDNA4) / Windows / ROCm** (the loading part also supports Linux, but has not been tested on real hardware). It calls the HIP runtime that PyTorch has already loaded through ctypes and loads code objects directly, so no PyTorch extension needs to be compiled; kernels are launched on torch's current stream.

This repo does not depend on ComfyUI. Each ComfyUI plugin (ComfyUI-Frankenstein-GGUF and others) keeps its own copy of `frankenstein_core` (see "Vendoring into plugins").

## Contents

| Module | Function | Numerics |
|---|---|---|
| `frankenstein_core.gguf` | Dequantization of GGUF quantized weights: Q8_0, Q6_K, Q5_K, Q5_1, Q5_0, Q4_K, Q4_1, Q4_0, Q3_K, Q2_K, IQ4_XS, IQ4_NL, BF16 | **Bit-identical** to the torch version in ComfyUI-GGUF (`dequant.py`) |
| `frankenstein_core.linear` | Quantized Linear: fp8 (e4m3) or int8; the GEMM uses the epilogue version of frankenstein-wmma and writes bf16/f16 output directly | **Lossy**: weights are quantized per row, activations per token |
| `frankenstein_core.weight` | Per-forward weight preparation fused into one pass: LoRA apply, GGUF dequantize + LoRA, GGUF (+ LoRA) → fp8/int8 fragments | **Bit-identical** to the "separate steps" (dequantize → ComfyUI's LoRA ops → weight quantization in `linear`) |
| `frankenstein_core.attention` | Attention forward (FlashAttention-2 style): f16/bf16, head dim 128 or 64, no mask; f32 accumulation and softmax | **Not bit-identical** to PyTorch's SDPA (different accumulation order); the error is similar to AOTriton for f16 and smaller than AOTriton for bf16 (smaller still with `p_f16=True`); deterministic |
| `frankenstein_core.nvfp4` | Dequantization of NVFP4 weights (E2M1 values + one E4M3 scale per 16 values (cuBLAS blocked layout) + a per-tensor f32 scale), output f32/f16/bf16 | **Bit-identical** to the eager version in comfy-kitchen (`dequantize_nvfp4`) |
| `frankenstein_core.rope` | RMSNorm + RoPE for head dim 64/128 (q and k together, split half or interleaved, can rotate only the first rot_dim dims), f16/bf16 | **Bit-identical** to the HIP version in comfy-kitchen (the `rms_rope` family) |
| `frankenstein_core.swiglu` | SwiGLU (`silu(gate) * up`, where gate and up are the first and second halves of the last dim) in one pass, f16/bf16 | **Bit-identical** to PyTorch's `silu(gate).mul_(up)` |
| `frankenstein_core.adaln` | adaLN: RMSNorm + modulation (scale, shift), gated residual, and both fused; bf16; modulation vectors segmented by row | **Bit-identical** to PyTorch's `rms_norm`, `mul_`, `add_`, `addcmul_` |
| `frankenstein_core.hip` | Load code objects (`Module`), launch kernels (`launch`, `launch_packed`), trigger submission (`flush`) | — |

### `gguf`

```python
from frankenstein_core import gguf
gguf.supports(qtype)                                   # GGML type number
out = gguf.dequantize(raw, qtype, numel, compute_dtype, out_dtype)   # returns None when unsupported
```

- `raw`: bytes of the quantized blocks (on the GPU, contiguous, start 4-byte aligned). `compute_dtype` follows the ComfyUI-GGUF rules (f16 when `dequant_dtype` is None; always f32 for the BF16 format).
- One kernel per format: it reads the quantized blocks once and writes the result directly (about 420–570 GB/s on R9700). The operation order follows ComfyUI-GGUF: round step by step in the compute type, and convert to the output type only at the end; fma contraction is turned off.

### `linear`

```python
from frankenstein_core import linear
L = linear.QuantLinear()
if L.supported(x, w, bias):
    y = L.linear(x, w, bias, fmt="fp8")                # or "int8"
```

- fp8: scale = amax/448 (e4m3, round to nearest even); int8: scale = amax/127 (round to nearest even, into ±127).
- `out = round_T(fma(alpha[m]·Σ A·B, s_tok[n], bias[m]))`, written directly to the bf16/f16 output.
- Supported shapes: K a multiple of 64, M a multiple of 4, bf16 or f16; anything else gives `supported() == False`, and the caller takes its original path.
- Relative error vs. f32 (random data): fp8 about 3.7%, int8 about 1.2%. Microbenchmark (including weight quantization on every call, vs. hipBLASLt bf16/f16): fp8 1.55–1.72×, int8 1.54–1.71×.
- Quantization (per-row scale + quantize + fragment layout, `quantize`) uses the fused kernel by default (`lq_fused_*`, x is read once), which is **bit-identical** to the two separate kernels (`lq_row_scale` + `lq_*_frag`); the separate ones are used when K > 16384. Microbenchmark (`bench/bench_quant.py`, h3/wan activation shapes): 0.62–0.71× the time. `L.fused = False` or the environment variable `FRANKEN_LQ_FUSED=0` (read once at load) selects the separate ones.
- int8 with block Hadamard (**lossy**, used only when `rot` is given explicitly): `L.linear(x, w, bias, fmt="int8", rot=128)` (or 256).
  - Both x and W get an unnormalized Walsh–Hadamard transform over every rot values along K, then are quantized per row: y = (x·Ĥ)(W·Ĥ)ᵀ/rot, with 1/rot folded into the activation scale. Outlier channels are spread over the channels of the same block, so a single channel no longer inflates the int8 scale.
  - The activation rotation happens inside the quantization kernel (`lq_fused_i8r*`, done in registers, x is read once); the GEMM is unchanged. Weights use `prepare_weight(w, "int8", rot)`; `prepared` must be prepared with the same rot.
  - Conditions: K a multiple of rot, K ≤ 16384 (`linear.rot_supported`); otherwise `linear` raises ValueError and `quantize_rot` returns None.
  - Data with 8 outlier channels (×50): error vs. f64 is about 6.4% for int8 and 1.1–1.2% with rotation (`tests/test_linear.py`). Activation quantization (wan/h3 shapes) takes 1.1–2.1× the time of the unrotated version.

### `weight`

```python
from frankenstein_core import weight
weight.lora_apply(w, diff, s)                                          # w (f16/bf16) in place: w ← T(w + T(diff·s))
w = weight.dequantize_lora(raw, qtype, numel, compute_dtype, out_dtype, diff, s)
frag, alpha = weight.prepare_gguf(raw, qtype, rows, k, compute_dtype, out_dtype, "fp8", diff, s)   # diff can be None
```

- `diff` = LoRA's up@down (f32, computed by the caller with `torch.mm`), `s` = strength·alpha. The operation order follows ComfyUI's LoRA (after the multiply, round to f32 first, then convert to the weight's type, then add back).
- The result of `prepare_gguf` equals `linear.QuantLinear.prepare_weight(dequantized (+ LoRA) weight)` and can be used directly as `linear(..., prepared=...)`. One workgroup per row, values stay in registers: k ≤ 16384, k a multiple of 64 and of the block size, row count a multiple of 4; the BF16 format is not supported.
- `prepare_gguf(..., "int8", diff, s, rot=128)` (or 256): after dequantize (+ LoRA), applies the same block Hadamard in registers and then quantizes; equals `QuantLinear.prepare_weight(dequantized (+ LoRA) weight, "int8", rot)`; k must also be a multiple of rot. Microbenchmark: without LoRA it takes 2.0–2.4× the time of the unrotated version; with LoRA about the same (the LoRA part takes most of the time).
- Unsupported cases return None (`lora_apply` returns False), and the caller takes its original path.
- Microbenchmark (`bench/bench_weight.py`, h3 shapes with LoRA, Q5_1): dequantize + LoRA about 3.4×, to fp8 fragments about 4.8×; wan shapes without LoRA (Q6_K) to fp8 fragments 2.1–3.8×.

### `attention`

```python
from frankenstein_core import attention
if attention.supported(q, k, v, attn_mask, dropout_p, is_causal):      # q: (B, H, Sq, D), k and v: (B, H, Skv, D), D = 128/64
    o = attention.forward(q, k, v, scale)                              # = F.scaled_dot_product_attention(q, k, v, scale=scale)
    o = attention.forward(q, k, v, scale, p_f16=True)                  # bf16 input: P and V in f16 for PV (experimental)
```

- Scope: f16 or bf16 (q, k, v of the same type), head dim 128 or 64, same number of heads, no mask/dropout/causal.
  - By default Sq must be at least 1024 (`min_seq`; shorter ones go to PyTorch); so must Skv (`min_kv`). The kernel itself accepts any length (keys in a partial block are masked out); for cross-attention pass `min_kv=1`.
  - `dims`: the head dims the caller accepts (default 128, 64).
- Memory layout: any stride per dim (in elements, a multiple of 8, last dim contiguous), start aligned to 16 bytes. Views of (B, S, H, D) memory can be used directly.
- The output is allocated as (B, Sq, H, D) memory and returned as a (B, H, Sq, D) view, the same as PyTorch's AOTriton path on ROCm.
- Method: K and V pass through LDS in blocks of 64 keys, one wave computes 16 queries, one workgroup has 8 waves.
  - WMMA computes Sᵀ = K·Qᵀ, and the layout of the result is used directly as the operand of Oᵀ += Vᵀ·Pᵀ.
  - P is converted to the input type (round to nearest even); everything else (QK and PV accumulation, softmax) is in f32.
  - Vᵀ is read transposed with gfx12's `global_load_tr_b128`.
- `p_f16=True` (experimental, affects only bf16 input): QK stays bf16, P becomes f16, V is converted to f16 when it is moved into LDS, and PV uses f16 WMMA.
  - V converts exactly within the f16 normal range; |V| above 65504 saturates at ±65504.
  - 16 real h3 samples: about 1% faster than bf16 P; the error is almost the same as "exact result rounded directly to bf16" (worst relative error over the largest 1%: 3.9e-3–4.1e-3; bf16 P: 4.7e-3–7.0e-3).
- Measured (R9700, real Q, K, V from wan/h3): self-attention 12k tokens × 40 heads (f16) 26.3 ms, AOTriton 37.3 ms; 10.8k tokens × 56 heads (bf16) 30.5 ms, AOTriton 42.6 ms.
- Head dim 64 and cross-attention (`bench\bench_attention.py`, random data, wall clock):
  - sdxl 1024² self-attention (f16): 4096 tokens × 10 heads × 2 is 0.93× AOTriton, 1024 tokens × 20 heads × 2 is 0.81×; bf16 at 4096 tokens is slower instead (1.07×).
  - kv 77 (sdxl text) is as fast as AOTriton (limited by memory bandwidth); wan's kv 512 is 0.92×.
- Submission (CPU): the arguments are packed into one struct, `hip` gets the stream with `torch._C._cuda_getCurrentRawStream` (`torch.cuda.current_stream()` costs 6–10 µs per call), and one `forward` takes about 19 µs.

### `nvfp4`

`dequantize(qx, per_tensor_scale, block_scales, out_dtype, hi_first=True)`: same arguments as comfy-kitchen's `dequantize_nvfp4`. One kernel, no sync, no extra temporary buffers (one thread handles one 16-value block); kitchen's eager version is a dozen or so torch ops, with int32 indices and output-sized temporaries in between. Unsupported inputs (not on the GPU, not contiguous, column count not a multiple of 16, scale size mismatch) return `None`, and the caller takes its original path.

- The math follows eager: `lut[n]` (output type) × (per-tensor.to(T) × block.to(T)), with each multiply rounded to the output type.
- Real weights of the h3 text encoder (Qwen3-VL 32B, NVFP4), f32 output: one layer (7 Linears) eager 28.7 ms → 4.2 ms (2026-12-04).

### `rope`

```python
from frankenstein_core import rope
if rope.supported(q, k, freqs, q_scale, k_scale, rot_dim, split_half=True):
    qo, ko = rope.rms_rope(q, k, freqs, q_scale, k_scale, eps, rot_dim, split_half=True, inplace=False)
```

- Same arguments as comfy-kitchen's `rms_rope_split_half` (`split_half=False` is the interleaved layout of `rms_rope`): q and k are (B, D1, D2, D) f16/bf16, D = 64 or 128 (any stride, e.g. slices of qkv; for D = 128 the last dim must be contiguous and the start of each row aligned to 4 bytes), freqs is (fb, fd1, fd2, rot/2, 2, 2) f16/bf16 (the first three dims are 1 or the same as q), scale is D values of f32/f16/bf16. k can be None; when k_scale is None, q_scale is used. `inplace=True` writes back to q and k.
- One wave per row (8 rows per workgroup); for head dim 64, kitchen uses one 64-thread block per row with an LDS tree reduction. H3 video VAE shape ([4,1797,32,64], qkv slices, in place, rot_dim 48): 0.56–0.66 ms, kitchen 1.02–1.49 ms (2026-12-06, wall clock).
- Bit-exactness: the sum of squares follows kitchen's tree (a lane holds x[l] and x[l+32], then an xor butterfly), rrms = `v_rsq_f32`(sum×(1/64) + eps); the rotated dims are x×(rrms×scale) (kitchen's source says x×rrms×scale, but the -ffast-math build computes rrms×scale first), the dims after rot_dim are (x×rrms)×scale (for f16 the product is rounded directly to f16). fp contract is off for the whole file, and f16 rounding uses inline asm (the compiler would fuse the multiply and the rounding into `v_fma_mix*`).
- Head dim 128 (2026-12-09, q and k of the H3 DiT): compared against kitchen's wave32 version (one wave per row, one lane reads/writes one element at a time). Here lane L reads/writes x[2L..2L+1] and x[64+2L..65+2L] at once, and one wave processes several consecutive rows; the sum of squares follows kitchen's order (lo = fma(x[j+64]², x[j]²), hi = fma(x[j+96]², x[j+32]²), lo + hi, then an xor butterfly, take lane 0), and after taking hi from lane L^16, the xor over j maps to an xor over lanes plus adding the two values in the same lane; for rsqrt, inputs below FLT_MIN are first scaled up by 2^24, as in kitchen; the rotated dims are x×(rrms×scale), the later dims (x×rrms)×scale (same as 64). For split half, partner dims exchange the normalized values with a shuffle. H3 DiT shape ([1,37823,56,128], bf16, rot_dim 96, in place): 4.1 ms (534 GB/s), kitchen 8.2–10.9 ms (2026-12-09, wall clock).
- Vector version for head dim 64 (2026-12-14): used when the last dim is contiguous, the start of each row is aligned to 8 bytes, and for split half rot_dim is a multiple of 8 (otherwise the d64 version above is used; `rope.D64_VEC = False` or the environment variable `FRANKEN_ROPE_D64V=0` always uses the d64 version). Half a wave (16 lanes) per row, lane l reads/writes x[4l..4l+3] at once, one wave computes two rows at the same time (the sum-of-squares reduction, rsq and broadcast are shared by the two rows), one wave processes several consecutive rows, scale is read once per wave, and freqs is not re-read across the heads of the same token; values read from freqs and values already rounded no longer get the (numerically identity) f16 rounding. Sum of squares: s = 32 is the same element in lane l^8, s = 16, 8, 4 are lane xor 4, 2, 1, s = 2, 1 are within the same lane; the association order matches the root of kitchen's tree, so the result is bit-identical to both the d64 version and kitchen. Two segment types of the H3 video VAE (qkv slices, in place, rot_dim 48): [4,1797,32,64] 0.573 → 0.289 ms (410 GB/s), [1,1797,32,64] 0.158 → 0.09 ms (wall clock; kitchen 0.99, 0.29 ms).
- For unsupported inputs (head dim not 64/128, f32 x or freqs, odd rot_dim, scale length mismatch, q and k differing in shape/type/stride, the two scales differing in type; for head dim 128: last dim not contiguous, row start not aligned to 4 bytes, split half rot_dim not a multiple of 4), `supported()` returns False, and the caller takes its original path.

### `swiglu`

```python
from frankenstein_core import swiglu
y = swiglu.swiglu(x)      # x: [..., 2n]; returns None when unsupported
```

- Same as `gate, up = x.chunk(2, -1); torch.nn.functional.silu(gate).mul_(up)`: PyTorch uses two kernels (silu writes a temporary, mul_ reads it back); here one kernel reads gate and up once each and writes the result once.
- Bit-exactness: silu follows PyTorch's formula `x / (1 + exp(-x))` (float), rounded to bf16/f16 (`__float2bfloat16`/`__float2half`, as used by c10 on ROCm), then multiplied by up and rounded once (the product of two 16-bit values is exact in float). The compile options are the same as PyTorch's HIP part (default fp contract, subnormals not flushed). All 65536 values of bf16 and f16 were compared.
- One thread handles 8 elements of the same row (16-byte reads/writes). MiniMax H3 shapes (R9700, wall clock, 2026-12-09): DiT FFN [37823, 28672] bf16 9.24 → 5.34 ms (609 GB/s), video VAE [4, 1797, 16384] f16 1.01 → 0.63 ms.
- Unsupported inputs (not f16/bf16, not on the GPU, not contiguous, last dim not a multiple of 16, not aligned to 16 bytes, requires grad) return `None`, and the caller takes its original path.

### `adaln`

```python
from frankenstein_core import adaln
# segs: [(a, b, vectors…), …]; rows a..b-1 use the same set of modulation vectors (1-D, N elements; f32/f16/bf16)
if adaln.supported(x, segs, w=w, eps=eps, nvec=2):            # segs elements: (a, b, shift, scale)
    h = adaln.norm_mod(x, w, eps, segs)                       # h = (rms_norm(x)×(1 + scale)) + shift
if adaln.supported(x, segs, o=o, w=w, eps=eps, nvec=3):       # (a, b, gate, shift, scale)
    h = adaln.gate_norm_mod(x, o, w, eps, segs)               # x += o×gate (in place), then norm + modulation
if adaln.supported(x, segs, o=o, nvec=1):                     # (a, b, gate)
    adaln.gate(x, o, segs)                                    # x += o×gate (in place)
```

- Target: the MiniMax H3 DiT block (ComfyUI's `comfy/ldm/minimax/model.py`): in each layer, after `rms_norm`, each segment does `mul_(1 + scale.to(bf16)).add_(shift.to(bf16))` and `addcmul_(out, gate.to(bf16))`. PyTorch does one pass each for norm, the type cast, mul_, add_ and addcmul_; here there is one workgroup per row, and the modulation vectors are read directly (f32 is converted to bf16 inside the kernel).
- Bit-exactness: RMSNorm follows PyTorch 2.15's `vectorized_layer_norm_kernel` (rms_norm; 256 threads on ROCm, thread t processes the t-th, (t + 256)-th, … 4-element vectors in order): sum of squares, shuffle down within a wave, a tree across waves, `s / N` (correctly rounded division), `v_rsq_f32`, output `bf16(w × (rstd × x))`; then `bf16(1 + bf16(scale))`, `bf16(y × m)`, `bf16(t + bf16(shift))`, `bf16(x + o × bf16(gate))`, each step rounded as in PyTorch. rstd was compared row by row against the values PyTorch returns (120k rows).
- One layer of MiniMax H3 768×1344×124 ([37823, 5376], 3 segments, f32 modulation vectors; R9700, wall clock, 2026-12-09): norm1 + modulation 4.0 → 1.4 ms, gate + norm2 + modulation 6.0 → 2.9 ms, gate 2.05 → 2.04 ms.
- For unsupported inputs (not bf16, not contiguous, width not a multiple of 4 or larger than 8192, segments not adjacent, segments not covering all rows when there is a norm, vector length or type mismatch, requires grad, eps is None), `supported()` returns False, and the caller takes its original path.

### `hip.flush()`

HIP on Windows (PAL backend) sends commands to the GPU only once a certain number have accumulated or when it reaches a marker. Recording an event after a run of kernels makes them submit right away, instead of waiting for the next sync point (numerics unchanged). It calls `hipEventRecord` directly (an event without timing).

Recording an event makes HIP invalidate each engine's "last event" record (ROCm/rocm-systems#12571): if a readback or upload of pageable memory (via SDMA) follows right after, the copy does not wait for earlier kernels that have not finished yet, so it reads stale values or overwrites data that is still being read, with no error reported. So after recording, `flush()` launches an empty kernel (`fk_noop` in `flush_noop.co`), which makes the record valid again (`tests/test_flush.py`: with only the event recorded, readback and upload each fail 50/50; with `flush()`, 0/50). One call costs about 4 µs of CPU time.

Only PAL needs these two things; the first call to `flush()` decides once based on the actual backend (2026-12-05): on Windows it reads `GPU_ENABLE_PAL` exported by the HIP runtime (HIP rewrites it at init to the backend actually in use: 0 = ROCr, 1 = PAL); PAL does both, ROCr does neither (no submission delay and no #12571); if it cannot be read or has another value, both are done. Linux has only ROCr, so neither is done. `hip.flush_mode()` reports the decision (`None` before the first call). Environment variable `FRANKEN_FLUSH` (read once at load): unset = auto, `1` = do both, `0` = do neither. flush does not change numerics, so the decision never affects the output.

## Requirements

- GPU: gfx1201. On other architectures, loading the kernels is refused.
- PyTorch: a ROCm build (tested with `2.15.0+rocm10.1.0`); it uses the HIP runtime that PyTorch has already loaded: with `rocm_sdk` (TheRock wheels) via `rocm_sdk.find_libraries("amdhip64")`, otherwise by file name (Windows `amdhip64_7.dll`, Linux `libamdhip64.so.7`).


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
| frankenstein-wmma | `f11bb7ffd6f32ed2c7975e2d21db6fab13940ccf` (`bin/frank_v2*.co` is generated by its `tools/build.sh` and copied here) |
| Compiler | the clang shipped with `rocm-sdk-devel` of ROCm 10.1.0 (clang 24.0.0) |

## Build

`frankenstein_core/bin/` holds the compiled code objects. To rebuild:

```
python tools\build.py [--clang <ROCm clang++.exe>] [--frank-dir <frankenstein-wmma build directory>]
```

- `kernels/*.hip` → `frankenstein_core/bin/*.co`; the default clang is the one from the rocm-sdk-devel installed in the python that runs `tools/build.py` (the environment variables `FRANKEN_CLANG` or `FRANKEN_ROCM_DEVEL` also work). The frankenstein-wmma code objects are copied by default from `../../src/frankenstein-wmma/build` (relative to this repo) (`FRANKEN_WMMA_DIR` changes it).
- `--only`: build only the given kernels (frankenstein-wmma is not copied).
- The frankenstein-wmma code objects are generated by its own `tools/build.sh`; here they are only copied in.

## Tests and measurement

```
python tests\test_gguf.py [--comfyui-gguf <ComfyUI-GGUF directory>] [--model <.gguf> ...]
python tests\test_linear.py [--quick]
python tests\test_attention.py [--quick]
python bench\bench_gguf.py
python bench\bench_linear.py
python bench\bench_quant.py
python bench\bench_attention.py
```

- `test_gguf.py` uses ComfyUI-GGUF's `dequant.py` as the reference (it only reads it and does not modify it), and compares bit for bit on both random blocks and real weights from model files; requires the `gguf` package.
- `test_weight.py`: the LoRA reference is ComfyUI's operation order (`w += (s·diff).type(w.dtype)`), the dequantization reference is the same as in `test_gguf.py`, and the quantized fragment reference is `linear.QuantLinear.prepare_weight`. The reference for the rotated version is dequantize (+ LoRA) → `ref_fwht` → reference quantization, and it is also compared with `prepare_weight(w, "int8", rot)`.
- `test_linear.py`: the quantization reference is the torch `ref_*`; the fused quantization is also checked to match the separate kernels at NC boundaries, for row counts not a multiple of 4/64, for the K > 16384 fallback, and for rows with NaN/inf. The reference for int8 with rotation is `ref_fwht` (butterflies in the same order as the kernel) + `ref_*`; both the quantization and the whole `linear` are compared bit for bit.
- `test_attention.py`: the reference is a direct f64 computation, and the error of PyTorch's SDPA against the same reference is listed alongside; it also checks determinism, no out-of-bounds writes, and the rejection conditions of `supported()`; for bf16 it also runs `p_f16=True` (error no larger than the bf16 version; V conversion: very large, beyond f16, subnormals). Head dim 128 and 64 are each run once, including shapes with kv 77, 98, 512.
- `test_nvfp4.py`: the reference is comfy-kitchen's eager version (only read); the random data covers all E4M3 bytes (subnormal, NaN), per-tensor scales that round to 0/inf, row counts not a multiple of 128, widths where the scale columns need padding, and both `hi_first` values; real weights from model files are also compared. Requires `comfy_kitchen` and `safetensors`.
- `test_rope.py`: the reference is comfy-kitchen's HIP version (`comfy_kitchen.backends.hip`, called directly, not through the registry); for head dim 64 and 128 each: type combinations of x/freqs/scale, split half/interleaved, rot_dim (64: 0/48/32/2; 128: 0/96/64/4), in place or not, qkv slices, q only, freqs broadcasting, values 1e-3–1e3; it also runs H3 VAE and H3 DiT shapes (`--big` uses the full DiT length); `--bench` measures time.
- `test_adaln.py`: the reference is PyTorch's `F.rms_norm`, `mul_`, `add_`, `addcmul_` (same as ComfyUI's H3 DiT block); widths 5376/3072/1024/128/8192/4, modulation vectors f32/f16/bf16, 1–11 segments (more than 8 segments are split into several calls), eps, per-row value magnitudes 1e-3–1e3; H3 DiT shapes (`--big` uses the full length); unsupported inputs return False; `--bench` measures time.
- `test_swiglu.py`: the reference is PyTorch's `silu(gate).mul_(up)`; all 65536 bit patterns of bf16 and f16 are used as gate (including subnormals, ±inf, NaN), with up set to 1, random values, and all bit patterns; random shapes (including 3-D, magnitudes 1e-3–1e4); unsupported inputs return `None`; `--big` adds real H3 shapes, `--bench` measures time.
- `test_flush.py`: a readback or upload of pageable memory right after `flush()` does not skip earlier kernels that have not finished; it also lists the controls of recording only an event (fails on PAL) and of doing nothing, and finally prints the flush decision. Under ROCr (`GPU_ENABLE_PAL=0`), the process hangs if there is no `torch.cuda.synchronize()` before it exits (also when it exits on an error midway).
- `bench_attention.py` uses wall clock: on Windows (PAL), when many small kernels are submitted back to back, times measured with HIP events are too short and cannot be trusted.
- All of them need a GPU.

## Vendoring into plugins

```
python tools\vendor.py <plugin directory>
```

- Copies `frankenstein_core/` (git-tracked files, including `bin/*.co`) to the plugin's `frankenstein_core/`, and the licenses in `third_party/` to the plugin's `third_party/`.
- `frankenstein_core/VENDOR.txt` records the source commit and the git blob id of each file (check with `git hash-object`). Do not edit the copy directly: change it here, commit, then copy again.
- Refuses when this repo has uncommitted changes (with `--allow-dirty` it proceeds and marks `+dirty`).

## Layout

| Path | Contents |
|---|---|
| `frankenstein_core/` | Python interface: `hip.py`, `gguf.py`, `linear.py`, `weight.py`, `attention.py`, `nvfp4.py`, `rope.py`, `swiglu.py`, `adaln.py`; `bin/` (code objects) |
| `kernels/` | HIP sources: `gguf_dequant.hip`, `linear_quant.hip`, `weight_prep.hip`, `attn_fwd.hip`, `nvfp4_dequant.hip`, `flush_noop.hip`, `rms_rope.hip`, `swiglu.hip`, `adaln.hip` |
| `tools/build.py`, `tools/vendor.py` | Build, copy into plugins |
| `tests/`, `bench/` | Bit-exact comparison, microbenchmarks |
| `third_party/` | Third-party licenses |

## License and sources

- License of this repo: Apache License 2.0 (`LICENSE`).
- The GGUF block formats follow ggml's definitions (MIT); the dequantization operation order follows `dequant.py` in ComfyUI-GGUF (Apache-2.0); the code is our own rewrite.
- `frankenstein_core/bin/frank_v2*.co`: frankenstein-wmma (MIT, `third_party/frankenstein-wmma/LICENSE`; `frank_v2` is generated by `tools/mkv1.py --frag`, `frank_v2_{bf16,f16}`/`frank_v2_i8_{bf16,f16,f32}` by `tools/mkepi.py`, commit `f11bb7f`).
- Attention (`attn_fwd.hip`): the algorithm is the FlashAttention-2 (Tri Dao et al.) forward pass with online softmax (Milakov & Gimelshein); the arrangement on gfx1201 (Sᵀ = K·Qᵀ, P does not go through LDS, rescaling is skipped when the max has not changed, a schedule that interleaves LDS reads with WMMA) is learned from the fp8 attention of [Llama-Frankenstein](https://github.com/overdoingism/llama-Frankenstein) (MIT); the code is our own rewrite.
- NVFP4 (`nvfp4_dequant.hip`): the format and operation order follow the eager `dequantize_nvfp4` and `from_blocked` in comfy-kitchen (Apache-2.0); the code is our own rewrite.
- RMSNorm + RoPE (`rms_rope.hip`): the algorithm and rounding follow the HIP `rms_rope.hip` and `rope_math.h` in comfy-kitchen 0.2.41 (Apache-2.0; this part is the same in 0.2.42) (from reading the source and the code objects built from it); the code is our own rewrite.
- SwiGLU (`swiglu.hip`): the silu formula and rounding follow `ActivationSiluKernel.cu` in PyTorch (BSD-3-Clause) and the c10 BFloat16/Half conversions (from reading the source); the code is our own.
- adaLN (`adaln.hip`): the RMSNorm reduction order follows `layer_norm_kernel.cu` in PyTorch (BSD-3-Clause) (`vectorized_layer_norm_kernel`, `compute_stats`; from reading the source), and the rounding of modulation and gating follows PyTorch's elementwise ops (`mul_`, `add_`, `addcmul_`, bf16 conversion); the code is our own.
- This repo was split out of ComfyUI-Frankenstein (2026-12-02).
