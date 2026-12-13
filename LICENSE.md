# License

> This document was written by Claude (AI).

The folders of this repository are under different licenses; the full texts are in the folders:

| Folder | License | Full text |
|---|---|---|
| `ComfyUI-Frankenstein` | Apache-2.0 | `ComfyUI-Frankenstein/LICENSE` |
| `ComfyUI-Frankenstein-Patches` | GPL-3.0-only | `ComfyUI-Frankenstein-Patches/LICENSE` |
| `ComfyUI-Frankenstein-GGUF` | Apache-2.0 | `ComfyUI-Frankenstein-GGUF/LICENSE` |
| `ComfyUI-Frankenstein-Kitchen` | Apache-2.0 | `ComfyUI-Frankenstein-Kitchen/LICENSE` |
| `frankenstein-kernels` | Apache-2.0 | `frankenstein-kernels/LICENSE` |
| `patches/2.15.0` | BSD-3-Clause | `patches/2.15.0/LICENSE-PyTorch.txt` |
| `patches/rocm-10.1.0` | MIT | `patches/rocm-10.1.0/LICENSE-hipBLASLt.md` |

- The code that patches ComfyUI itself (`ComfyUI-Frankenstein-Patches`) uses GPL-3.0-only, like ComfyUI; the PyTorch patches use BSD-3-Clause, like PyTorch; the hipBLASLt patch uses MIT, like hipBLASLt.
- `frankenstein_core/` shipped with each plugin is a copy of `frankenstein-kernels` (Apache-2.0); its `bin/frank_v2*.co` come from frankenstein-wmma (MIT, `third_party/frankenstein-wmma/LICENSE`).
