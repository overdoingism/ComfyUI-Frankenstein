# ComfyUI-Frankenstein-Kitchen

> This document and the code in this repository were written by Claude (AI).

For ComfyUI on **AMD Radeon AI PRO R9700 (gfx1201, RDNA4) / Windows / ROCm**: an extra backend for [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) (ComfyUI's quantization formats and operations). The kernels come from frankenstein-kernels (`frankenstein_core/` is a copy of it) and are loaded as code objects directly through ctypes, so no PyTorch extension has to be compiled.

At load time it registers a backend named `frankenstein` through kitchen's `registry.register` and puts it first in the priority order; no file of comfy-kitchen or ComfyUI is changed. kitchen picks, in priority order, the backend that "has this operation and whose constraints the arguments meet", so operations missing here, or inputs not supported here, are still handled by kitchen's original backends.

## Contents

| Operation | Numerics | Default |
|---|---|---|
| `dequantize_nvfp4`: dequantization of NVFP4 weights (E2M1 values, one E4M3 scale per 16 values (cuBLAS's blocked layout), a per-tensor f32 scale), output f32 / f16 / bf16 | **bit-identical** to kitchen's eager version | on |
| `rms_rope_split_half`, `rms_rope_split_half_`, `rms_rope`, `rms_rope_`: RMSNorm + RoPE for head dim 64 / 128 (q and k together; x and freqs are f16 / bf16) | **bit-identical** to kitchen's HIP version | on |

### NVFP4 dequantization

A model that ComfyUI runs in NVFP4 (for example MiniMax H3's text encoder, Qwen3-VL 32B) dequantizes its weights to the compute type before the GEMM on every forward. On this machine kitchen's HIP backend does not have this operation and ComfyUI turns off the cuda / triton backends, so it goes to eager: a dozen or so torch operations (unpacking the 4 bits, a table lookup, un-permuting the blocked scales, two multiplications), with int32 indices and output-sized temporaries in between.

Here one kernel does it all: one thread handles one block of 16 values (reads 8 bytes and 1 scale, writes 16 values), the arithmetic follows eager (`lut[n]` (output type) × (per-tensor.to(T) × block.to(T)), each multiplication rounded to the output type), with no synchronization and no memory allocated besides the output.

- Real weights of the h3 text encoder, f32 output: one layer (7 Linear) eager 28.7 ms → 4.2 ms.
- Inputs the kernel does not support (not contiguous, a column count that is not a multiple of 16, scales of the wrong size) go back to the backend kitchen would otherwise have picked.

### RMSNorm + RoPE (head dim 64 / 128)

MiniMax H3's video VAE (a ViT, 36 layers) calls `rms_rope_split_half_` before the attention of every layer (q and k are slices of qkv, in place, only the first 48 dimensions rotated). kitchen's HIP version has a one-wave-per-row version for head dim 128; for head dim 64 it uses one 64-thread block per row with a tree reduction in LDS. About 9% of a large-shape VAE decode is spent here, at only 1/9 of the bandwidth.

Here one wave handles one row (8 rows per workgroup). The sum of squares follows kitchen's tree order (with in-wave shuffles), and every rounding step follows the code object kitchen compiles to (including the association order changed by -ffast-math), so the results are bit-identical.

- The VAE's shape ([4,1797,32,64], f16, rot_dim 48, in place): 0.56–0.66 ms, kitchen 1.02–1.49 ms (microbenchmark, wall clock).
- Since 2026-12-14, when the row layout qualifies (last dimension contiguous, every row starting on an 8-byte boundary; the VAE's q and k both do), a vector version is used: half a wave per row, one lane reads and writes four elements at a time, one wave computes two rows at once, and the results are bit-identical as well. The VAE's two kinds of segment: [4,1797,32,64] 0.573 → 0.289 ms, [1,1797,32,64] 0.158 → 0.09 ms (microbenchmark, wall clock). The environment variable `FRANKEN_ROPE_D64V=0` goes back to the original version.

Head dim 128 (MiniMax H3's DiT, 50 layers, once per layer): kitchen's wave32 version reads and writes one element per lane at a time and branches on the type at run time; on the DiT's shape it reaches only about 1/3 of the bandwidth. Here each lane reads and writes two elements at a time (the order of the sum of squares follows kitchen's tree, rearranged with in-wave shuffles), one wave processes several consecutive rows, the scale is read once per wave, and freqs are not reread across the heads of the same token.

- The DiT's shape ([1,37823,56,128], bf16, rot_dim 96, q and k slices of qkv, in place): 4.1 ms, kitchen 8.2–10.9 ms (microbenchmark, wall clock).

- Inputs such as a head dim other than 64 / 128, q and k with different shapes / types / strides, the two scales of different types, a head dim 128 whose last dimension is not contiguous or whose rows do not start on a 4-byte boundary, or a head dim 128 split half whose rot_dim is not a multiple of 4, go back to the backend kitchen would otherwise have picked; when x or freqs is f32, kitchen does not pick this backend.

## Switches and status

- Environment variable `FRANKEN_KITCHEN=0`: the backend is not registered (read once when ComfyUI starts).
- With [ComfyUI-Frankenstein](../ComfyUI-Frankenstein) installed, its control plane (`/frankenstein/`) has a "comfy-kitchen backend" section: whether the backend is registered, how many calls the kernels handled and handed back, and the backends kitchen currently picks.

## Requirements

- GPU: gfx1201 (not registered on other architectures).
- PyTorch: the ROCm build (tested with `2.15.0+rocm10.1.0`); comfy-kitchen 0.2.43 (shipped with ComfyUI v0.48.0; 0.2.41 or later works).


### Tested versions

These are only the versions we tested and built with; other versions are not guaranteed to work, and following this list does not guarantee a reproducible build.

| Component | Version |
|---|---|
| GPU | AMD Radeon AI PRO R9700 (gfx1201, 32 GB) |
| OS / driver | Windows 10 x64 / AMD Software: PRO Edition 26.10.36 (Linux not tested yet) |
| Python | 3.13.15 |
| PyTorch | 2.15.0+rocm10.1.0 (AMD's package index `https://stable.repo.amd.com/rocm/whl-next/`; we use our own build of the same version with patches, see the PyTorch patches; the plugins do not depend on those patches) |
| ROCm | 10.1.0 (pip packages `rocm-sdk-core`, `rocm-sdk-libraries`, `rocm-sdk-device-gfx1201`) |
| ComfyUI | v0.48.0 (`96489a738aa2b10cf8505d63348543d5d9e0595a`) |
| comfy-kitchen | 0.2.43 |

## Tests

```
set HIP_VISIBLE_DEVICES=0
python -B tests\test_backend.py [--model <NVFP4 .safetensors>] [--layer 0]
```

Called through kitchen's public API and compared bit for bit with the eager version (random data and real weights from a model file); it also checks the priority order, that this backend is not picked on the CPU, and that unsupported inputs go back to the original backend. The rms_rope family is compared bit for bit with kitchen's HIP version itself (the H3 VAE shape, not in place, interleaved, in place, the H3 DiT shape with head dim 128, an unsupported rot_dim handed back); a more complete comparison is frankenstein-kernels' `tests/test_rope.py`.

## License and sources

- This repository's license: Apache License 2.0 (`LICENSE`), the same as comfy-kitchen and ComfyUI-GGUF.
- The NVFP4 format and the order of operations follow comfy-kitchen's (Apache-2.0) eager `dequantize_nvfp4` and `from_blocked`; the code was rewritten from scratch.
- The RMSNorm + RoPE algorithm and rounding follow comfy-kitchen 0.2.41's (Apache-2.0; this part is the same in 0.2.42) HIP `rms_rope.hip` and `rope_math.h`; the code was rewritten from scratch.
- `frankenstein_core/`: a copy of frankenstein-kernels (`frankenstein_core/VENDOR.txt` records the source commit); its `bin/frank_v2*.co` come from frankenstein-wmma (MIT, `third_party/frankenstein-wmma/LICENSE`).
