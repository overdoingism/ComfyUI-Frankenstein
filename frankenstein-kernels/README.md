# frankenstein-kernels

> 本文件與本 repo 的程式由 Claude（AI）撰寫。

**AMD Radeon AI PRO R9700（gfx1201，RDNA4）／Windows／ROCm** 上的 HIP kernel 與 Python 介面（載入的部分也支援 Linux，沒有實機測過）。用 ctypes 呼叫 PyTorch 已載入的 HIP runtime、直接載入 code object，不需要編譯 PyTorch 擴充；kernel 發到 torch 目前的 stream。

本 repo 不依賴 ComfyUI。ComfyUI 的插件（ComfyUI-Frankenstein-GGUF 等）各自放一份 `frankenstein_core` 的複本（見「放進插件」）。

## 內容

| 模組 | 功能 | 數值 |
|---|---|---|
| `frankenstein_core.gguf` | GGUF 量化權重的反量化：Q8_0、Q6_K、Q5_K、Q5_1、Q5_0、Q4_K、Q4_1、Q4_0、Q3_K、Q2_K、IQ4_XS、IQ4_NL、BF16 | 和 ComfyUI-GGUF 的 torch 版本（`dequant.py`）**逐位元相同** |
| `frankenstein_core.linear` | 量化 Linear：fp8（e4m3）或 int8，GEMM 用 frankenstein-wmma 的 epilogue 版、直接輸出 bf16／f16 | **有損**：權重逐列、activation 逐 token 量化 |
| `frankenstein_core.weight` | 權重每次 forward 的準備合成一趟：LoRA 套用、GGUF 反量化＋LoRA、GGUF（＋LoRA）→ fp8／int8 片段 | 和「分開的步驟」（反量化 → ComfyUI 的 LoRA 運算 → `linear` 的權重量化）**逐位元相同** |
| `frankenstein_core.attention` | 注意力前向（FlashAttention-2 式）：f16／bf16、head dim 128 或 64、不帶 mask；f32 累加與 softmax | 和 PyTorch 的 SDPA **不逐位元相同**（累加順序不同）；誤差 f16 和 AOTriton 相當、bf16 比 AOTriton 小（`p_f16=True` 時更小）；確定性 |
| `frankenstein_core.nvfp4` | NVFP4 權重的反量化（E2M1 值＋每 16 個一個 E4M3 scale（cuBLAS 的 blocked 布局）＋per-tensor f32 scale），輸出 f32／f16／bf16 | 和 comfy-kitchen 的 eager 版（`dequantize_nvfp4`）**逐位元相同** |
| `frankenstein_core.rope` | head dim 64／128 的 RMSNorm＋RoPE（q、k 一起，split half 或交錯，可只轉前 rot_dim 維），f16／bf16 | 和 comfy-kitchen 的 HIP 版（`rms_rope` 系列）**逐位元相同** |
| `frankenstein_core.swiglu` | SwiGLU（`silu(gate) * up`，gate、up 是最後一維的前後兩半）一趟算完，f16／bf16 | 和 PyTorch 的 `silu(gate).mul_(up)` **逐位元相同** |
| `frankenstein_core.adaln` | adaLN：RMSNorm＋調變（scale、shift）、閘門殘差、兩者合成，bf16，調變向量依列分段 | 和 PyTorch 的 `rms_norm`、`mul_`、`add_`、`addcmul_` **逐位元相同** |
| `frankenstein_core.hip` | 載入 code object（`Module`）、發出 kernel（`launch`、`launch_packed`）、促成送出（`flush`） | — |

### `gguf`

```python
from frankenstein_core import gguf
gguf.supports(qtype)                                   # GGML 型別編號
out = gguf.dequantize(raw, qtype, numel, compute_dtype, out_dtype)   # 不支援的情況回傳 None
```

- `raw`：量化區塊的位元組（GPU 上、連續、起點 4-byte 對齊）。`compute_dtype` 照 ComfyUI-GGUF 的規則（`dequant_dtype` 為 None 時是 f16；BF16 格式一律 f32）。
- 每種格式一支 kernel，一次讀量化區塊、直接寫出結果（R9700 上約 420～570 GB/s）。運算順序照 ComfyUI-GGUF：在計算型別裡逐步捨入，最後才轉成輸出型別；關掉 fma 合併。

### `linear`

```python
from frankenstein_core import linear
L = linear.QuantLinear()
if L.supported(x, w, bias):
    y = L.linear(x, w, bias, fmt="fp8")                # 或 "int8"
```

- fp8：縮放＝amax／448（e4m3，就近取偶）；int8：縮放＝amax／127（就近取偶到 ±127）。
- `out = round_T(fma(alpha[m]·Σ A·B, s_tok[n], bias[m]))`，直接寫進 bf16／f16 的輸出。
- 支援的形狀：K 是 64 的倍數、M 是 4 的倍數、bf16 或 f16；其他回 `supported() == False`，由呼叫端走原本的路徑。
- 對 f32 的相對誤差（隨機資料）：fp8 約 3.7%、int8 約 1.2%。微基準（含每次的權重量化，對 hipBLASLt 的 bf16／f16）：fp8 1.55～1.72 倍、int8 1.54～1.71 倍。
- 量化（每列縮放＋量化＋片段排列，`quantize`）預設用合成的 kernel（`lq_fused_*`，x 只讀一次），和分開的兩個 kernel（`lq_row_scale`＋`lq_*_frag`）**逐位元相同**；K > 16384 時用分開的。微基準（`bench/bench_quant.py`，h3／wan 的 activation 形狀）：0.62～0.71 倍的時間。`L.fused = False` 或環境變數 `FRANKEN_LQ_FUSED=0`（載入時讀一次）用分開的。
- int8 加區塊 Hadamard（**有損**，要明確指定 `rot` 才用）：`L.linear(x, w, bias, fmt="int8", rot=128)`（或 256）。
  - x 與 W 都沿 K 每 rot 個值做未正規化的 Walsh–Hadamard，再逐列量化：y＝(x·Ĥ)(W·Ĥ)ᵀ／rot，1／rot 併進 activation 的縮放。離群的通道攤到同一區塊的通道上，int8 的縮放不再被單一通道撐大。
  - activation 的旋轉在量化的 kernel 裡（`lq_fused_i8r*`，在暫存器裡做，x 只讀一次）；GEMM 不變。權重用 `prepare_weight(w, "int8", rot)`，`prepared` 要用同樣的 rot 準備。
  - 條件：K 是 rot 的倍數、K ≤ 16384（`linear.rot_supported`）；不合時 `linear` 丟 ValueError、`quantize_rot` 回 None。
  - 有 8 個離群通道（×50）的資料：對 f64 的誤差 int8 約 6.4%、旋轉 1.1～1.2%（`tests/test_linear.py`）。activation 的量化（wan／h3 的形狀）是不旋轉的 1.1～2.1 倍時間。

### `weight`

```python
from frankenstein_core import weight
weight.lora_apply(w, diff, s)                                          # w（f16／bf16）就地：w ← T(w + T(diff·s))
w = weight.dequantize_lora(raw, qtype, numel, compute_dtype, out_dtype, diff, s)
frag, alpha = weight.prepare_gguf(raw, qtype, rows, k, compute_dtype, out_dtype, "fp8", diff, s)   # diff 可以是 None
```

- `diff`＝LoRA 的 up@down（f32，由呼叫端用 `torch.mm` 算），`s`＝strength·alpha。運算順序照 ComfyUI 的 LoRA（乘完先捨入成 f32 再轉成權重的型別，再加回）。
- `prepare_gguf` 的結果等於 `linear.QuantLinear.prepare_weight(反量化（＋LoRA）的權重)`，可以直接當 `linear(..., prepared=...)` 用。一個 workgroup 一列，值留在暫存器：k ≤ 16384、k 是 64 與區塊大小的倍數、列數是 4 的倍數；不支援 BF16 格式。
- `prepare_gguf(..., "int8", diff, s, rot=128)`（或 256）：反量化（＋LoRA）後在暫存器裡做同樣的區塊 Hadamard 再量化，等於 `QuantLinear.prepare_weight(反量化（＋LoRA）的權重, "int8", rot)`；k 還要是 rot 的倍數。微基準：沒有 LoRA 時是不旋轉的 2.0～2.4 倍時間，有 LoRA 時差不多（LoRA 的部分佔大半）。
- 不支援的情況回傳 None（`lora_apply` 回 False），由呼叫端走原本的路徑。
- 微基準（`bench/bench_weight.py`，含 LoRA 的 h3 形狀 Q5_1）：反量化＋LoRA 約 3.4 倍、到 fp8 片段約 4.8 倍；沒有 LoRA 的 wan 形狀（Q6_K）到 fp8 片段 2.1～3.8 倍。

### `attention`

```python
from frankenstein_core import attention
if attention.supported(q, k, v, attn_mask, dropout_p, is_causal):      # q：(B, H, Sq, D)，k、v：(B, H, Skv, D)，D＝128／64
    o = attention.forward(q, k, v, scale)                              # ＝ F.scaled_dot_product_attention(q, k, v, scale=scale)
    o = attention.forward(q, k, v, scale, p_f16=True)                  # bf16 輸入：P、V 用 f16 做 PV（實驗）
```

- 範圍：f16 或 bf16（q、k、v 同型別）、head dim 128 或 64、頭數相同、不帶 mask／dropout／causal。
  - Sq 預設至少 1024（`min_seq`，短的交給 PyTorch）；Skv 預設也是（`min_kv`），kernel 本身接受任何長度（不滿一塊的 key 遮掉），交叉注意力給 `min_kv=1`。
  - `dims`：呼叫端要接受的 head dim（預設 128、64）。
- 排列：各維的 stride 任意（元素為單位、8 的倍數、最後一維連續），起點對齊 16 bytes。(B, S, H, D) 記憶體的 view 可以直接用。
- 輸出配成 (B, Sq, H, D) 的記憶體，回傳 (B, H, Sq, D) 的 view，和 PyTorch 在 ROCm 上的 AOTriton 路徑一樣。
- 做法：K、V 每 64 個 key 一塊經過 LDS，一個 wave 算 16 個 query，一個 workgroup 8 個 wave。
  - 用 WMMA 算 Sᵀ＝K·Qᵀ，結果的排列直接當 Oᵀ += Vᵀ·Pᵀ 的運算元。
  - P 轉成輸入的型別（就近取偶），其他（QK、PV 的累加，softmax）用 f32。
  - Vᵀ 用 gfx12 的 `global_load_tr_b128` 轉置讀取。
- `p_f16=True`（實驗，只影響 bf16 輸入）：QK 照 bf16，P 改成 f16，V 在搬進 LDS 時轉成 f16，PV 用 f16 的 WMMA。
  - V 在 f16 的正規範圍內轉換精確，|V| 超過 65504 的飽和在 ±65504。
  - h3 的 16 筆真實資料：比 bf16 的 P 快約 1%；誤差和「精確結果直接捨入成 bf16」幾乎相同（最大 1% 的最差相對誤差 3.9e-3～4.1e-3，bf16 的 P 4.7e-3～7.0e-3）。
- 實測（R9700，wan／h3 的真實 Q、K、V）：自注意力 1.2 萬 token × 40 頭（f16）26.3 ms，AOTriton 37.3 ms；1.08 萬 token × 56 頭（bf16）30.5 ms，AOTriton 42.6 ms。
- head dim 64、交叉注意力（`bench\bench_attention.py`，隨機資料，wall clock）：
  - sdxl 1024² 的自注意力（f16）：4096 token × 10 頭 × 2 是 AOTriton 的 0.93 倍、1024 token × 20 頭 × 2 是 0.81 倍；bf16 的 4096 token 反而慢（1.07 倍）。
  - kv 77（sdxl 的文字）和 AOTriton 一樣快（受記憶體頻寬限制）；wan 的 kv 512 是 0.92 倍。
- 送出（CPU）：參數打包成一個 struct，`hip` 取 stream 用 `torch._C._cuda_getCurrentRawStream`（`torch.cuda.current_stream()` 每次 6～10 µs），一次 `forward` 約 19 µs。

### `nvfp4`

`dequantize(qx, per_tensor_scale, block_scales, out_dtype, hi_first=True)`：參數同 comfy-kitchen 的 `dequantize_nvfp4`。一個 kernel、不同步、不另配暫存（一個 thread 處理一個 16 值的區塊）；kitchen 的 eager 版是十來個 torch 運算，中間有 int32 的索引與輸出大小的暫存。不支援的輸入（不在 GPU 上、不連續、欄數不是 16 的倍數、scale 的大小不符）回傳 `None`，由呼叫端走原本的路徑。

- 運算照 eager：`lut[n]`（輸出型別）×（per-tensor.to(T) × block.to(T)），每個乘法捨入到輸出型別。
- h3 文字編碼器（Qwen3-VL 32B，NVFP4）的實際權重，f32 輸出：一層（7 個 Linear）eager 28.7 ms → 4.2 ms（2026-12-04）。

### `rope`

```python
from frankenstein_core import rope
if rope.supported(q, k, freqs, q_scale, k_scale, rot_dim, split_half=True):
    qo, ko = rope.rms_rope(q, k, freqs, q_scale, k_scale, eps, rot_dim, split_half=True, inplace=False)
```

- 參數同 comfy-kitchen 的 `rms_rope_split_half`（`split_half=False` 是 `rms_rope` 的交錯排列）：q、k 是 (B, D1, D2, D) 的 f16／bf16，D＝64 或 128（stride 任意，例如 qkv 的切片；D＝128 時最後一維要連續、每列的起點 4 bytes 對齊），freqs 是 (fb, fd1, fd2, rot/2, 2, 2) 的 f16／bf16（前三維是 1 或和 q 相同），scale 是 D 個 f32／f16／bf16。k 可以是 None；k_scale 是 None 時用 q_scale。`inplace=True` 寫回 q、k。
- 一個 wave 一列（一個 workgroup 8 列）；kitchen 在 head dim 64 是一列一個 64 執行緒的 block、LDS 樹狀歸約。H3 影片 VAE 的形狀（[4,1797,32,64]，qkv 切片、原地、rot_dim 48）：0.56～0.66 ms，kitchen 1.02～1.49 ms（2026-12-06，wall clock）。
- 逐位元：平方和照 kitchen 的樹（lane 持有 x[l]、x[l+32]，再 xor 蝴蝶），rrms＝`v_rsq_f32`(sum×(1/64)＋eps)；轉的維度是 x×(rrms×scale)（kitchen 原始碼寫 x×rrms×scale，-ffast-math 的編譯結果先算 rrms×scale），rot_dim 之後的維度是 (x×rrms)×scale（f16 是乘積直接捨入成 f16）。全檔關掉 fp contract，f16 的捨入用 inline asm（編譯器會把乘法和捨入合成 `v_fma_mix*`）。
- head dim 128（2026-12-09，H3 DiT 的 q、k）：對照 kitchen 的 wave32 版（一個 wave 一列、一個 lane 每次讀寫一個元素）。這裡 lane L 一次讀寫 x[2L..2L+1] 與 x[64+2L..65+2L]，一個 wave 連續處理幾列；平方和照 kitchen 的順序（lo＝fma(x[j+64]², x[j]²)、hi＝fma(x[j+96]², x[j+32]²)，lo＋hi 之後 xor 蝴蝶、取 lane 0），從 lane L^16 取 hi 後，j 的 xor 對應 lane 的 xor 再加上同一個 lane 的兩個值；rsqrt 在輸入小於 FLT_MIN 時照 kitchen 先放大 2^24；轉的維度 x×(rrms×scale)、之後的維度 (x×rrms)×scale（同 64）。split half 的夥伴維度用 shuffle 交換正規化後的值。H3 DiT 的形狀（[1,37823,56,128]，bf16，rot_dim 96，原地）：4.1 ms（534 GB/s），kitchen 8.2～10.9 ms（2026-12-09，wall clock）。
- head dim 64 的向量版（2026-12-14）：最後一維連續、每列的起點 8 bytes 對齊、split half 的 rot_dim 是 8 的倍數時用（其他照上面的 d64 版；`rope.D64_VEC = False` 或環境變數 `FRANKEN_ROPE_D64V=0` 一律用 d64 版）。半個 wave（16 lanes）一列、lane l 一次讀寫 x[4l..4l+3]，一個 wave 同時算兩列（平方和的歸約、rsq、廣播兩列共用），一個 wave 連續處理幾列，scale 每個 wave 讀一次，freqs 在同一個 token 的各個頭之間不重讀；從 freqs 讀出的值與已經捨入過的值不再做（數值上是恆等的）f16 捨入。平方和：s＝32 是 lane l^8 的同一個元素，s＝16、8、4 是 lane 的 xor 4、2、1，s＝2、1 在同一個 lane 裡，結合順序和 kitchen 的樹根相同，所以結果和 d64 版、kitchen 都逐位元相同。H3 影片 VAE 的兩種段（qkv 切片、原地、rot_dim 48）：[4,1797,32,64] 0.573 → 0.289 ms（410 GB/s）、[1,1797,32,64] 0.158 → 0.09 ms（wall clock，kitchen 0.99、0.29 ms）。
- 不支援的輸入（head dim 不是 64／128、f32 的 x 或 freqs、奇數 rot_dim、scale 長度不符、q、k 的形狀／型別／stride 不同、兩個 scale 型別不同；head dim 128 的最後一維不連續、列的起點沒有 4 bytes 對齊、split half 的 rot_dim 不是 4 的倍數）`supported()` 回 False，由呼叫端走原本的路徑。

### `swiglu`

```python
from frankenstein_core import swiglu
y = swiglu.swiglu(x)      # x：[..., 2n]；不支援時回傳 None
```

- 同 `gate, up = x.chunk(2, -1); torch.nn.functional.silu(gate).mul_(up)`：PyTorch 是兩個 kernel（silu 寫一份暫存，mul_ 再讀回來），這裡一個 kernel 讀 gate、up 各一次、寫一次結果。
- 逐位元：silu 照 PyTorch 的寫法 `x / (1 + exp(-x))`（float），捨入成 bf16／f16（ROCm 上 c10 用的 `__float2bfloat16`／`__float2half`）再乘 up 捨入一次（兩個 16 位元值的乘積在 float 裡是精確的）。編譯選項和 PyTorch 的 HIP 部分相同（預設的 fp contract、不 flush 次正規數）。bf16、f16 的 65536 個值全部比過。
- 一個 thread 處理同一列的 8 個元素（16 bytes 的讀寫）。MiniMax H3 的形狀（R9700，wall clock，2026-12-09）：DiT 的 FFN [37823, 28672] bf16 9.24 → 5.34 ms（609 GB/s）、影片 VAE [4, 1797, 16384] f16 1.01 → 0.63 ms。
- 不支援的輸入（不是 f16／bf16、不在 GPU、不連續、最後一維不是 16 的倍數、沒有 16 bytes 對齊、需要梯度）回傳 `None`，由呼叫端走原本的路徑。

### `adaln`

```python
from frankenstein_core import adaln
# segs：[(a, b, 向量…), …]，列 a..b-1 用同一組調變向量（1 維、N 個元素；f32／f16／bf16）
if adaln.supported(x, segs, w=w, eps=eps, nvec=2):            # segs 的元素 (a, b, shift, scale)
    h = adaln.norm_mod(x, w, eps, segs)                       # h＝(rms_norm(x)×(1＋scale))＋shift
if adaln.supported(x, segs, o=o, w=w, eps=eps, nvec=3):       # (a, b, gate, shift, scale)
    h = adaln.gate_norm_mod(x, o, w, eps, segs)               # x ＋＝ o×gate（原地），再 norm＋調變
if adaln.supported(x, segs, o=o, nvec=1):                     # (a, b, gate)
    adaln.gate(x, o, segs)                                    # x ＋＝ o×gate（原地）
```

- 對象是 MiniMax H3 的 DiT 區塊（ComfyUI 的 `comfy/ldm/minimax/model.py`）：每層 `rms_norm` 後每段 `mul_(1 ＋ scale.to(bf16)).add_(shift.to(bf16))`、`addcmul_(out, gate.to(bf16))`。PyTorch 是 norm、轉型、mul_、add_、addcmul_ 各一趟；這裡一列一個 workgroup，調變向量直接讀（f32 在 kernel 裡轉成 bf16）。
- 逐位元：RMSNorm 照 PyTorch 2.15 的 `vectorized_layer_norm_kernel`（rms_norm；ROCm 上 256 個執行緒，執行緒 t 依序處理第 t、t＋256、… 個 4 元素向量）：平方和、wave 內 shuffle down、wave 之間的樹、`s / N`（正確捨入的除法）、`v_rsq_f32`，輸出 `bf16(w × (rstd × x))`；之後 `bf16(1 ＋ bf16(scale))`、`bf16(y × m)`、`bf16(t ＋ bf16(shift))`、`bf16(x ＋ o × bf16(gate))`，每一步照 PyTorch 捨入。rstd 用 PyTorch 回傳的值逐列比對過（12 萬列）。
- MiniMax H3 768×1344×124 的一層（[37823, 5376]，3 段，f32 的調變向量；R9700，wall clock，2026-12-09）：norm1＋調變 4.0 → 1.4 ms、閘門＋norm2＋調變 6.0 → 2.9 ms、閘門 2.05 → 2.04 ms。
- 不支援的輸入（不是 bf16、不連續、寬度不是 4 的倍數或大於 8192、段不相接、有 norm 時段沒涵蓋全部的列、向量長度或型別不符、需要梯度、eps 是 None）`supported()` 回 False，由呼叫端走原本的路徑。

### `hip.flush()`

Windows 的 HIP（PAL 後端）只在累積到一定數量的指令或遇到 marker 時才把指令送給 GPU。在一段 kernel 之後記錄一個 event，可以讓它們馬上送出，不必等到下一個同步點（不改數值）。直接呼叫 `hipEventRecord`（不計時的 event）。

記錄 event 會讓 HIP 作廢各引擎「最後一個 event」的紀錄（ROCm/rocm-systems#12571）：之後如果緊接著讀回或上傳 pageable 記憶體（走 SDMA），複製不會等前面還沒跑完的 kernel，讀到舊值或覆寫還在被讀的資料，而且不報錯。所以 `flush()` 記錄之後接著發一個空 kernel（`flush_noop.co` 的 `fk_noop`），紀錄就又有效（`tests/test_flush.py`：只記錄 event 時讀回、上傳各 50/50 出錯，`flush()` 0/50）。一次的 CPU 時間約 4 µs。

這兩件事只有 PAL 需要，第一次呼叫 `flush()` 時依實際的後端決定一次（2026-12-05）：Windows 讀 HIP runtime 匯出的 `GPU_ENABLE_PAL`（HIP 初始化時把它改寫成實際用的後端：0＝ROCr、1＝PAL），PAL 兩件都做，ROCr 都不做（沒有送出延遲，也沒有 #12571）；讀不到或是其他值時兩件都做。Linux 只有 ROCr，都不做。`hip.flush_mode()` 回報決定的結果（還沒呼叫過時是 `None`）。環境變數 `FRANKEN_FLUSH`（載入時讀一次）：沒設＝自動，`1`＝都做，`0`＝都不做。flush 不改數值，怎麼決定都不影響輸出。

## 需求

- GPU：gfx1201。其他架構會拒絕載入 kernel。
- PyTorch：ROCm 版（測試用的是 `2.15.0+rocm10.1.0`），使用它已載入的 HIP runtime：有 `rocm_sdk`（TheRock 的 wheel）時用 `rocm_sdk.find_libraries("amdhip64")`，沒有時用檔名（Windows `amdhip64_7.dll`、Linux `libamdhip64.so.7`）。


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
| frankenstein-wmma | `f11bb7ffd6f32ed2c7975e2d21db6fab13940ccf`（`bin/frank_v2*.co` 由它的 `tools/build.sh` 產生、複製進來） |
| 編譯器 | ROCm 10.1.0 的 `rocm-sdk-devel` 附的 clang（clang 24.0.0） |

## 建置

`frankenstein_core/bin/` 放編好的 code object。重新編譯：

```
python tools\build.py [--clang <ROCm 的 clang++.exe>] [--frank-dir <frankenstein-wmma 的 build 目錄>]
```

- `kernels/*.hip` → `frankenstein_core/bin/*.co`；預設 clang 是執行 `tools/build.py` 的 python 裝的 rocm-sdk-devel（也可以用環境變數 `FRANKEN_CLANG` 或 `FRANKEN_ROCM_DEVEL`）。frankenstein-wmma 的 code object 預設從 `../../src/frankenstein-wmma/build`（相對於本 repo）複製（`FRANKEN_WMMA_DIR` 可改）。
- `--only`：只編指定的 kernel（不複製 frankenstein-wmma）。
- frankenstein-wmma 的 code object 由它自己的 `tools/build.sh` 產生，這裡只複製進來。

## 測試與量測

```
python tests\test_gguf.py [--comfyui-gguf <ComfyUI-GGUF 目錄>] [--model <.gguf> ...]
python tests\test_linear.py [--quick]
python tests\test_attention.py [--quick]
python bench\bench_gguf.py
python bench\bench_linear.py
python bench\bench_quant.py
python bench\bench_attention.py
```

- `test_gguf.py` 用 ComfyUI-GGUF 的 `dequant.py` 當參考（只讀它，不改），隨機區塊與模型檔的實際權重都逐位元比對；要有 `gguf` 套件。
- `test_weight.py`：LoRA 的參考是 ComfyUI 的運算順序（`w += (s·diff).type(w.dtype)`），反量化的參考同 `test_gguf.py`，量化片段的參考是 `linear.QuantLinear.prepare_weight`。旋轉版的參考是反量化（＋LoRA）→ `ref_fwht` → 參考的量化，另和 `prepare_weight(w, "int8", rot)` 比。
- `test_linear.py`：量化的參考是 torch 的 `ref_*`；合成的量化另外核對 NC 的邊界、列數不是 4／64 的倍數、K > 16384 退回、NaN／inf 的列和分開的 kernel 相同。int8 加旋轉的參考是 `ref_fwht`（和 kernel 相同順序的蝶形）＋`ref_*`，量化與整個 `linear` 都逐位元比對。
- `test_attention.py`：參考值是 f64 的直接算法，並列出 PyTorch 的 SDPA 對同一個參考值的誤差；另查確定性、不寫出界、`supported()` 的拒絕條件；bf16 另外跑 `p_f16=True`（誤差不大於 bf16 版、V 的轉換：很大、超過 f16、次正規數）。head dim 128 與 64 各跑一份，含 kv 77、98、512 的形狀。
- `test_nvfp4.py`：參考是 comfy-kitchen 的 eager 版（只讀它）；隨機資料含所有 E4M3 位元組（次正規、NaN）、會捨成 0／inf 的 per-tensor scale、列數不是 128 的倍數、scale 的欄要補的寬度、`hi_first` 兩種；另比對模型檔的實際權重。要有 `comfy_kitchen` 與 `safetensors`。
- `test_rope.py`：參考是 comfy-kitchen 的 HIP 版（`comfy_kitchen.backends.hip`，直接呼叫，不經 registry）；head dim 64 與 128 各自：x／freqs／scale 的型別組合、split half／交錯、rot_dim（64：0／48／32／2；128：0／96／64／4）、原地與否、qkv 切片、只有 q、freqs 的廣播、數值 1e-3～1e3，另跑 H3 VAE 與 H3 DiT 的形狀（`--big` 用 DiT 的完整長度）；`--bench` 量時間。
- `test_adaln.py`：參考是 PyTorch 的 `F.rms_norm`、`mul_`、`add_`、`addcmul_`（同 ComfyUI 的 H3 DiT 區塊）；寬度 5376／3072／1024／128／8192／4、調變向量 f32／f16／bf16、1～11 段（超過 8 段分次）、eps、每列數值大小 1e-3～1e3；H3 DiT 的形狀（`--big` 用完整長度）；不支援的輸入回 False；`--bench` 量時間。
- `test_swiglu.py`：參考是 PyTorch 的 `silu(gate).mul_(up)`；bf16、f16 的 65536 個位元樣式都當 gate（含次正規、±inf、NaN），up 用 1、隨機、全部位元樣式；隨機形狀（含 3 維、幅度 1e-3～1e4）；不支援的輸入回 `None`；`--big` 加 H3 的實際形狀，`--bench` 量時間。
- `test_flush.py`：`flush()` 之後緊接著讀回、上傳 pageable 記憶體，不會跳過前面還沒跑完的 kernel；另列出只記錄 event（PAL 上會出錯）與什麼都不做的對照，最後印出 flush 決定的結果。ROCr（`GPU_ENABLE_PAL=0`）下，程序結束前沒有 `torch.cuda.synchronize()` 會卡死（中途出錯結束時也一樣）。
- `bench_attention.py` 用 wall clock：Windows（PAL）上連續送很多小 kernel 時，HIP event 量到的時間偏短，不可信。
- 都要用 GPU。

## 放進插件

```
python tools\vendor.py <插件的目錄>
```

- 把 `frankenstein_core/`（git 追蹤的檔案，含 `bin/*.co`）複製到插件的 `frankenstein_core/`，`third_party/` 的授權複製到插件的 `third_party/`。
- `frankenstein_core/VENDOR.txt` 記錄來源 commit 與每個檔案的 git blob id（用 `git hash-object` 核對）。複本不要直接改：在這裡改、commit，再複製一次。
- 本 repo 有未提交的改動時拒絕（`--allow-dirty` 時照做，標 `+dirty`）。

## 目錄

| 路徑 | 內容 |
|---|---|
| `frankenstein_core/` | Python 介面：`hip.py`、`gguf.py`、`linear.py`、`weight.py`、`attention.py`、`nvfp4.py`、`rope.py`、`swiglu.py`、`adaln.py`；`bin/`（code object） |
| `kernels/` | HIP 原始碼：`gguf_dequant.hip`、`linear_quant.hip`、`weight_prep.hip`、`attn_fwd.hip`、`nvfp4_dequant.hip`、`flush_noop.hip`、`rms_rope.hip`、`swiglu.hip`、`adaln.hip` |
| `tools/build.py`、`tools/vendor.py` | 編譯、複製進插件 |
| `tests/`、`bench/` | 逐位元比對、微基準 |
| `third_party/` | 第三方授權 |

## 授權與來源

- 本 repo 的授權：Apache License 2.0（`LICENSE`）。
- GGUF 區塊格式依 ggml 的定義（MIT）；反量化的運算順序依 ComfyUI-GGUF（Apache-2.0）的 `dequant.py`，程式是自己重寫的。
- `frankenstein_core/bin/frank_v2*.co`：frankenstein-wmma（MIT，`third_party/frankenstein-wmma/LICENSE`；`frank_v2` 由 `tools/mkv1.py --frag`、`frank_v2_{bf16,f16}`／`frank_v2_i8_{bf16,f16,f32}` 由 `tools/mkepi.py` 產生，commit `f11bb7f`）。
- 注意力（`attn_fwd.hip`）：演算法是 FlashAttention-2（Tri Dao 等）的前向與 online softmax（Milakov & Gimelshein）；gfx1201 上的排列（Sᵀ＝K·Qᵀ、P 不經過 LDS、最大值沒變時跳過縮放、LDS 讀取與 WMMA 交錯的排程）學 [Llama-Frankenstein](https://github.com/overdoingism/llama-Frankenstein) 的 fp8 注意力（MIT），程式是自己重寫的。
- NVFP4（`nvfp4_dequant.hip`）：格式與運算順序依 comfy-kitchen（Apache-2.0）的 eager 版 `dequantize_nvfp4` 與 `from_blocked`，程式是自己重寫的。
- RMSNorm＋RoPE（`rms_rope.hip`）：算法與捨入依 comfy-kitchen 0.2.41（Apache-2.0；0.2.42 的這部分相同）的 HIP 版 `rms_rope.hip`、`rope_math.h`（讀原始碼與它編出來的 code object），程式是自己重寫的。
- SwiGLU（`swiglu.hip`）：silu 的寫法與捨入依 PyTorch（BSD-3-Clause）的 `ActivationSiluKernel.cu` 與 c10 的 BFloat16／Half 轉換（讀原始碼），程式是自己寫的。
- adaLN（`adaln.hip`）：RMSNorm 的歸約順序依 PyTorch（BSD-3-Clause）的 `layer_norm_kernel.cu`（`vectorized_layer_norm_kernel`、`compute_stats`；讀原始碼），調變與閘門的捨入依 PyTorch 的逐元素運算（`mul_`、`add_`、`addcmul_`、bf16 轉換），程式是自己寫的。
- 本 repo 從 ComfyUI-Frankenstein 拆出（2026-12-02）。
