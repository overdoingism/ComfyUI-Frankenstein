# ComfyUI-Frankenstein

> This document was written by Claude (AI). 中文說明：[README.zh-TW.md](README.zh-TW.md)

Acceleration for ComfyUI on AMD RDNA4 (gfx1201: Radeon AI PRO R9700, RX 9070 series): ComfyUI plugins, a HIP kernel library, and patches to PyTorch and hipBLASLt. The RX 9070 series has not been tested; the RX 9060 series (gfx1200) is not supported.

This repository contains only our own code, not upstream's (ComfyUI, ComfyUI-GGUF, PyTorch, ROCm, etc.). Each part lists the upstream versions it is used with in its own README ("Tested versions", "Build environment"); these are only records: other versions are not guaranteed to work, and following these lists does not guarantee a reproducible build.

## Contents

| Folder | What it is | License |
|---|---|---|
| `ComfyUI-Frankenstein` (`a835f8a`) | Control plane: the `/frankenstein/` web page and HTTP API, the ComfyUI sidebar, MIOpen preloading | Apache-2.0 |
| `ComfyUI-Frankenstein-Patches` (`bc08bcb`) | Patches and nodes for ComfyUI itself (attention kernel, Wan VACE skip, model offloading, text encoder VRAM, MiniMax H3 adaLN and SwiGLU, etc.) | GPL-3.0-only |
| `ComfyUI-Frankenstein-GGUF` (`5f2fd59`) | Our part of the ComfyUI-GGUF fork: native GGUF dequantization, fused LoRA, quantized Linear (fp8 / int8) | Apache-2.0 |
| `ComfyUI-Frankenstein-Kitchen` (`8472c0d`) | A comfy-kitchen backend (NVFP4 dequantization, RMSNorm + RoPE) | Apache-2.0 |
| `frankenstein-kernels` (`2b15aaa`) | HIP kernels and their Python interface (no dependency on ComfyUI) | Apache-2.0 |
| `patches/2.15.0` | Patches to PyTorch 2.15.0 (ROCm) | BSD-3-Clause |
| `patches/rocm-10.1.0` | A patch to hipBLASLt (ROCm 10.1.0) | MIT |

- `ComfyUI-Frankenstein-GGUF` is a fork of [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) (city96, Apache-2.0); only our files are here. To use it as a ComfyUI custom node, it needs the files of ComfyUI-GGUF main `6ea2651e7df66d7585f6ffee804b20e92fb38b8a` with its PRs #493, #472, #495, #496 applied (`dequant.py`, `loader.py`, `nodes.py`, `ops.py`, `requirements.txt`, `tools/`), together with the `__init__.py` and `pyproject.toml` from here.
- `frankenstein_core/` in the plugins is a copy of `frankenstein-kernels` (copied by `frankenstein-kernels`' `tools/vendor.py`; `VENDOR.txt` records the source commit).
- `bin/frank_v2*.co` come from [frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma) (MIT).

## License

The folders have different licenses; see `LICENSE.md` at the root and the license file in each folder.
