# ComfyUI-Frankenstein

> 本文件由 Claude（AI）撰寫。

給 AMD RDNA4（gfx1201：Radeon AI PRO R9700、RX 9070 系列）上的 ComfyUI 用的加速：ComfyUI 插件、HIP kernel 庫，以及 PyTorch、hipBLASLt 的 patch。RX 9070 系列沒有測過；RX 9060 系列（gfx1200）不支援。

這裡只有我們自己的程式，不含上游（ComfyUI、ComfyUI-GGUF、PyTorch、ROCm 等）。各部分照它在用的上游版本寫在自己的 README（「測試過的版本」「建置環境」）；只是記錄，換成其他版本不保證能用，照這些清單也不保證能重現建置。

## 內容

| 資料夾 | 是什麼 | 授權 |
|---|---|---|
| `ComfyUI-Frankenstein`（`af40fc1`） | 控制面：`/frankenstein/` 的網頁與 HTTP API、ComfyUI 側邊欄、MIOpen 的預先載入 | Apache-2.0 |
| `ComfyUI-Frankenstein-Patches`（`7ce5ae7`） | ComfyUI 本體的補丁與節點（注意力 kernel、Wan VACE 跳過、卸載模型、文字編碼器的顯存、MiniMax H3 的 adaLN 與 SwiGLU 等） | GPL-3.0-only |
| `ComfyUI-Frankenstein-GGUF`（`3f5d4fa`） | ComfyUI-GGUF 的 fork 裡我們的部分：GGUF 原生反量化、LoRA 合成、量化 Linear（fp8／int8） | Apache-2.0 |
| `ComfyUI-Frankenstein-Kitchen`（`c169506`） | comfy-kitchen 的後端（NVFP4 反量化、RMSNorm＋RoPE） | Apache-2.0 |
| `frankenstein-kernels`（`e6efbd9`） | HIP kernel 與 Python 介面（不依賴 ComfyUI） | Apache-2.0 |
| `patches/2.15.0` | PyTorch 2.15.0（ROCm）的 patch | BSD-3-Clause |
| `patches/rocm-10.1.0` | hipBLASLt（ROCm 10.1.0）的 patch | MIT |

- `ComfyUI-Frankenstein-GGUF` 是 [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF)（city96，Apache-2.0）的 fork，這裡只放我們的檔。要當成 ComfyUI 的自訂節點使用，得放進 ComfyUI-GGUF main `6ea2651e7df66d7585f6ffee804b20e92fb38b8a` 加上它的 PR #493、#472、#495、#496 之後的檔案（`dequant.py`、`loader.py`、`nodes.py`、`ops.py`、`requirements.txt`、`tools/`），再用這裡的 `__init__.py` 與 `pyproject.toml`。
- 插件裡的 `frankenstein_core/` 是 `frankenstein-kernels` 的複本（`frankenstein-kernels` 的 `tools/vendor.py` 複製，`VENDOR.txt` 記錄來源 commit）。
- `bin/frank_v2*.co` 來自 [frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma)（MIT）。

## 授權

各資料夾的授權不同，見根目錄的 `LICENSE.md` 與各資料夾的授權檔。
