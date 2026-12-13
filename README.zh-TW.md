# ComfyUI-Frankenstein（中文說明）

> 本文件由 Claude（AI）撰寫。這裡只是簡介，詳細說明以英文的 [README.md](README.md) 與各資料夾的 README 為準。

給 AMD RDNA4（gfx1201：Radeon AI PRO R9700、RX 9070 系列）上的 ComfyUI 用的加速：ComfyUI 插件、HIP kernel 庫，以及 PyTorch、hipBLASLt 的 patch。RX 9070 系列沒有測過；RX 9060 系列（gfx1200）不支援。

這裡只有我們自己的程式，不含上游（ComfyUI、ComfyUI-GGUF、PyTorch、ROCm 等）。

| 資料夾 | 是什麼 |
|---|---|
| `ComfyUI-Frankenstein` | 控制面：`/frankenstein/` 的網頁與 HTTP API、ComfyUI 側邊欄、MIOpen 的預先載入 |
| `ComfyUI-Frankenstein-Patches` | ComfyUI 本體的補丁與節點（注意力 kernel、Wan VACE 跳過、卸載模型、文字編碼器的顯存、MiniMax H3 的 adaLN 與 SwiGLU 等） |
| `ComfyUI-Frankenstein-GGUF` | ComfyUI-GGUF 的 fork 裡我們的部分：GGUF 原生反量化、LoRA 合成、量化 Linear（fp8／int8） |
| `ComfyUI-Frankenstein-Kitchen` | comfy-kitchen 的後端（NVFP4 反量化、RMSNorm＋RoPE） |
| `frankenstein-kernels` | HIP kernel 與 Python 介面（不依賴 ComfyUI） |
| `patches/2.15.0` | PyTorch 2.15.0（ROCm）的 patch |
| `patches/rocm-10.1.0` | hipBLASLt（ROCm 10.1.0）的 patch |

各資料夾的授權不同，見 [LICENSE.md](LICENSE.md)。
