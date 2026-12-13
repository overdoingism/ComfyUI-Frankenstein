# ComfyUI-Frankenstein-Kitchen

> 本文件與本 repo 的程式由 Claude（AI）撰寫。

給 **AMD Radeon AI PRO R9700（gfx1201，RDNA4）／Windows／ROCm** 上的 ComfyUI 用：[comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)（ComfyUI 的量化格式與運算）的一個額外後端。kernel 來自 frankenstein-kernels（`frankenstein_core/` 是它的複本），用 ctypes 直接載入 code object，不需要編譯 PyTorch 擴充。

載入時經 kitchen 的 `registry.register` 登記一個名為 `frankenstein` 的後端、排在優先順序的最前面；不改 comfy-kitchen 與 ComfyUI 的任何檔案。kitchen 依優先順序挑「有這個運算、參數符合限制」的後端，所以這裡沒有的運算、或不支援的輸入，照樣由 kitchen 原本的後端處理。

## 內容

| 運算 | 數值 | 預設 |
|---|---|---|
| `dequantize_nvfp4`：NVFP4 權重的反量化（E2M1 值、每 16 個值一個 E4M3 scale（cuBLAS 的 blocked 布局）、per-tensor f32 scale），輸出 f32／f16／bf16 | 和 kitchen 的 eager 版**逐位元相同** | 開 |
| `rms_rope_split_half`、`rms_rope_split_half_`、`rms_rope`、`rms_rope_`：head dim 64／128 的 RMSNorm＋RoPE（q、k 一起；x 與 freqs 是 f16／bf16） | 和 kitchen 的 HIP 版**逐位元相同** | 開 |

### NVFP4 反量化

ComfyUI 用 NVFP4 的模型（例如 MiniMax H3 的文字編碼器 Qwen3-VL 32B）每次 forward 都把權重反量化成計算型別再做 GEMM。這台機器上 kitchen 的 HIP 後端沒有這個運算、cuda／triton 後端被 ComfyUI 關掉，所以走 eager：十來個 torch 運算（拆 4 位元、查表、反排列 blocked 的 scale、兩次乘法），中間有 int32 的索引與輸出大小的暫存。

這裡一個 kernel 做完：一個 thread 處理一個 16 值的區塊（讀 8 bytes 與 1 個 scale，寫 16 個值），運算照 eager（`lut[n]`（輸出型別）×（per-tensor.to(T) × block.to(T)），每個乘法捨入到輸出型別），不同步、除了輸出不另配記憶體。

- h3 文字編碼器的實際權重，f32 輸出：一層（7 個 Linear）eager 28.7 ms → 4.2 ms。
- kernel 不支援的輸入（不連續、欄數不是 16 的倍數、scale 的大小不符）交回 kitchen 原本會選的後端。

### RMSNorm＋RoPE（head dim 64／128）

MiniMax H3 的影片 VAE（ViT，36 層）每層的注意力前呼叫 `rms_rope_split_half_`（q、k 是 qkv 的切片、原地、只轉前 48 維）。kitchen 的 HIP 版在 head dim 128 有一個 wave 一列的版本，head dim 64 則是一列一個 64 執行緒的 block、LDS 的樹狀歸約，大形狀的 VAE 解碼約 9% 的時間在這裡、只有頻寬的 1/9。

這裡一個 wave 一列（一個 workgroup 8 列），平方和照 kitchen 的樹狀順序（再用 wave 內的 shuffle），每一步的捨入照 kitchen 編出來的 code object（含 -ffast-math 改過的結合順序），所以結果逐位元相同。

- VAE 的形狀（[4,1797,32,64]，f16，rot_dim 48，原地）：0.56～0.66 ms，kitchen 1.02～1.49 ms（微基準，wall clock）。
- 2026-12-14 起列的排列合條件時（最後一維連續、每列的起點 8 bytes 對齊；VAE 的 q、k 都合）改用向量版：半個 wave 一列、一個 lane 一次讀寫四個元素，一個 wave 同時算兩列，結果同樣逐位元相同。VAE 的兩種段：[4,1797,32,64] 0.573 → 0.289 ms、[1,1797,32,64] 0.158 → 0.09 ms（微基準，wall clock）。環境變數 `FRANKEN_ROPE_D64V=0` 改回原本的版本。

head dim 128（MiniMax H3 的 DiT，50 層，每層一次）：kitchen 的 wave32 版一個 lane 每次讀寫一個元素、型別在執行時分支，DiT 的形狀約只到頻寬的 1/3。這裡每個 lane 一次讀寫兩個元素（平方和的順序照 kitchen 的樹，用 wave 內的 shuffle 重排）、一個 wave 連續處理幾列，scale 每個 wave 讀一次，freqs 在同一個 token 的各個頭之間不重讀。

- DiT 的形狀（[1,37823,56,128]，bf16，rot_dim 96，q、k 是 qkv 的切片、原地）：4.1 ms，kitchen 8.2～10.9 ms（微基準，wall clock）。

- head dim 不是 64／128、q、k 的形狀／型別／stride 不同、兩個 scale 型別不同、head dim 128 的最後一維不連續或列的起點沒有 4 bytes 對齊、head dim 128 的 split half 的 rot_dim 不是 4 的倍數等輸入交回 kitchen 原本會選的後端；x 或 freqs 是 f32 時 kitchen 不選本後端。

## 開關與狀態

- 環境變數 `FRANKEN_KITCHEN=0`：不登記後端（ComfyUI 啟動時讀一次）。
- 有裝 [ComfyUI-Frankenstein](../ComfyUI-Frankenstein) 時，它的控制面（`/frankenstein/`）有一個「comfy-kitchen backend」區段：是否登記、kernel 處理與交回的次數、kitchen 目前選的後端。

## 需求

- GPU：gfx1201（其他架構不登記）。
- PyTorch：ROCm 版（測試用的是 `2.15.0+rocm10.1.0`）；comfy-kitchen 0.2.43（ComfyUI v0.48.0 附帶；0.2.41 起都可以）。


### 測試過的版本

只記錄我們測試與建置時用的版本；換成其他版本不保證能用，照這份清單也不保證能重現建置。

| 元件 | 版本 |
|---|---|
| GPU | AMD Radeon AI PRO R9700（gfx1201，32 GB） |
| 作業系統／驅動 | Windows 10 x64／AMD Software: PRO Edition 26.10.36（Linux 還沒測過） |
| Python | 3.13.15 |
| PyTorch | 2.15.0+rocm10.1.0（AMD 的套件庫 `https://stable.repo.amd.com/rocm/whl-next/`；我們自己用的是同版加了 patch 的自編版，見 PyTorch 的 patch，插件不依賴那些 patch） |
| ROCm | 10.1.0（pip 套件 `rocm-sdk-core`、`rocm-sdk-libraries`、`rocm-sdk-device-gfx1201`） |
| ComfyUI | v0.48.0（`96489a738aa2b10cf8505d63348543d5d9e0595a`） |
| comfy-kitchen | 0.2.43 |

## 測試

```
set HIP_VISIBLE_DEVICES=0
python -B tests\test_backend.py [--model <NVFP4 的 .safetensors>] [--layer 0]
```

經 kitchen 的公開 API 呼叫，和 eager 版逐位元比對（隨機資料與模型檔的實際權重）；另查優先順序、CPU 上不選本後端、不支援的輸入交回原本的後端。rms_rope 系列和 kitchen 的 HIP 版本身逐位元比對（H3 VAE 的形狀、不原地、交錯、原地、head dim 128 的 H3 DiT 形狀、不支援的 rot_dim 交回）；更完整的比對在 frankenstein-kernels 的 `tests/test_rope.py`。

## 授權與來源

- 本 repo 的授權：Apache License 2.0（`LICENSE`），和 comfy-kitchen、ComfyUI-GGUF 相同。
- NVFP4 的格式與運算順序依 comfy-kitchen（Apache-2.0）的 eager 版 `dequantize_nvfp4` 與 `from_blocked`；程式是自己重寫的。
- RMSNorm＋RoPE 的算法與捨入依 comfy-kitchen 0.2.41（Apache-2.0；0.2.42 的這部分相同）的 HIP 版 `rms_rope.hip`、`rope_math.h`；程式是自己重寫的。
- `frankenstein_core/`：frankenstein-kernels 的複本（`frankenstein_core/VENDOR.txt` 記錄來源 commit）；其中 `bin/frank_v2*.co` 來自 frankenstein-wmma（MIT，`third_party/frankenstein-wmma/LICENSE`）。
