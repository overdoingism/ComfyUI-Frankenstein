# 授權

> 本文件由 Claude（AI）撰寫。

這個 repo 的各資料夾分別適用不同的授權，全文在各資料夾裡：

| 資料夾 | 授權 | 全文 |
|---|---|---|
| `ComfyUI-Frankenstein` | Apache-2.0 | `ComfyUI-Frankenstein/LICENSE` |
| `ComfyUI-Frankenstein-Patches` | GPL-3.0-only | `ComfyUI-Frankenstein-Patches/LICENSE` |
| `ComfyUI-Frankenstein-GGUF` | Apache-2.0 | `ComfyUI-Frankenstein-GGUF/LICENSE` |
| `ComfyUI-Frankenstein-Kitchen` | Apache-2.0 | `ComfyUI-Frankenstein-Kitchen/LICENSE` |
| `frankenstein-kernels` | Apache-2.0 | `frankenstein-kernels/LICENSE` |
| `patches/2.15.0` | BSD-3-Clause | `patches/2.15.0/LICENSE-PyTorch.txt` |
| `patches/rocm-10.1.0` | MIT | `patches/rocm-10.1.0/LICENSE-hipBLASLt.md` |

- patch ComfyUI 本體的程式（`ComfyUI-Frankenstein-Patches`）照 ComfyUI 用 GPL-3.0-only；PyTorch 的 patch 照 PyTorch 用 BSD-3-Clause；hipBLASLt 的 patch 照 hipBLASLt 用 MIT。
- 各插件附帶的 `frankenstein_core/` 是 `frankenstein-kernels` 的複本（Apache-2.0）；其中 `bin/frank_v2*.co` 來自 frankenstein-wmma（MIT，`third_party/frankenstein-wmma/LICENSE`）。
