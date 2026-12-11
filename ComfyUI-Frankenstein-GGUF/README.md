# ComfyUI-Frankenstein-GGUF

> 本文件與本 repo 的程式由 Claude（AI）撰寫。

給 **AMD Radeon AI PRO R9700（gfx1201，RDNA4）／Windows／ROCm** 上的 ComfyUI 用：讓 GGUF 模型跑得更快。kernel 來自 frankenstein-kernels（`frankenstein_core/` 是它的複本），用 ctypes 直接載入 code object，不需要編譯 PyTorch 擴充。

**本 repo 是 [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF)（city96，Apache-2.0）的 fork，可以取代它**（2026-12-06 起；之前是 ComfyUI-GGUF 的附加插件）：

- ComfyUI-GGUF 的 main（`6ea2651e`，2026-01-12）併進本 repo；`dequant.py`、`loader.py`、`nodes.py`、`ops.py`、`tools/` 照原樣，另外併進上游還開著的 4 個 PR（2026-12-10，見「授權與來源」）：#493（minimax_h3 加進架構清單）、#472（反量化的小常數放在裝置上快取）、#495（部分載入時解開 mmap 改在主記憶體複製，不經 GPU 來回）、#496（Linear 收較新的 ComfyUI 傳來的融合 Linear 參數）；`__init__.py` 合併了它的節點註冊，`pyproject.toml` 換成本 repo 的名稱。原版的說明在 `README-ComfyUI-GGUF.md`。
- 節點的類別名稱（「Unet Loader (GGUF)」等六個）、模組裡的名稱（`IMG_ARCH_LIST`、`gguf_sd_loader`、`GGMLOps`、`GGUFModelPatcher` 等）都和 ComfyUI-GGUF 相同：工作流照用，靠這些名稱找 ComfyUI-GGUF 的其他插件也照常運作。
- 載入時在自己的那份 ComfyUI-GGUF 上替換反量化、在 Linear 掛勾子（下面的功能）；不再去找另外裝的 ComfyUI-GGUF。
- **在其他 GPU 或 CPU 上和原版相同**（2026-12-07 起）：kernel 只在 gfx1201 上用；NVIDIA、其他 AMD 架構、CPU（含 ComfyUI 的 `--cpu`）上不裝任何補丁，反量化、LoRA、Linear 都是 ComfyUI-GGUF 原本的函式。見「需求」。
- **不要和原版 ComfyUI-GGUF 一起裝**：兩邊註冊同名的節點，後載入的（通常是原版）會蓋掉先載入的，GGUF 模型就改由原版載入、本 repo 的 kernel 不作用。第一次送出工作流時查到這種情形會在 log 警告，控制面的 `gguf_dequant` 區段也會顯示。

## 內容

| 功能 | 數值 | 預設 |
|---|---|---|
| GGUF 原生反量化（Q8_0、Q6_K、Q5_K、Q5_1、Q5_0、Q4_K、Q4_1、Q4_0、Q3_K、Q2_K、IQ4_XS、IQ4_NL、BF16：ComfyUI-GGUF 支援的全部格式） | 和 ComfyUI-GGUF 原本的 torch 版本**逐位元相同** | 開 |
| 量化 Linear：fp8（e4m3）或 int8（frankenstein-wmma） | **有損**：權重逐通道、activation 逐 token 量化 | 關（接了工作流節點、或打開全域設定才作用） |
| GGUF 權重上的 LoRA：反量化＋套 LoRA 一個 kernel；量化 Linear 的權重準備（反量化（＋LoRA）→ fp8／int8）一個 kernel | 和 ComfyUI 原本的路徑**逐位元相同** | 開 |
| LoRA 作用在 activation 上（不加進權重） | **有損** | 關（接了工作流節點才作用） |

### GGUF 原生反量化

ComfyUI-GGUF 每次取用權重時，用大約 30 個 torch 小運算做反量化，其中還有 `torch.tensor([...], device=...)` 建立小常數。在 Windows 上，這種非 pinned 的主機 → GPU 複製會讓 CPU 等 GPU 做完所有工作，加上 HIP（PAL 後端）不主動送出指令，CPU 與 GPU 變成串行。

這裡把 ComfyUI-GGUF 的 `dequantize_tensor` 換成一個 kernel：

- 每種格式一支 kernel，一次讀量化區塊、直接寫出結果（約 420～570 GB/s）。
- 運算順序照 ComfyUI-GGUF：預設在 f16 裡逐步捨入，最後才轉成目標型別；關掉 fma 合併。和原本的輸出逐位元相同（frankenstein-kernels 的 `tests/test_gguf.py` 用模型檔的實際權重比對）。
- 不支援的情況（其他格式、CPU 上的載入）照原本的路徑。

R9700 上的實測（ComfyUI，同一個 session 裡 A B B A，A＝原本的 torch 反量化、B＝本 repo；輸出逐位元相同）：

| 工作流 | A | B | 每步 |
|---|---|---|---|
| Wan 2.2 14B（Q6_K）640×480×37，4 步 | 13.96 s/it | 10.71 s/it | −23% |
| MiniMax H3（Q5_1）608×800×73，8 步 | 9.32 s/it | 7.58 s/it | −19% |

### 量化 Linear（fp8／int8）

節點「Frankenstein: quantized Linear (fp8 / int8, lossy)」：把 GGUF 模型接進這個節點，取樣時它的 Linear 改走 frankenstein-wmma 的 GEMM，旁路就是原本的路徑；文字編碼器、VAE、沒接節點的模型都不受影響。

節點的預設（2026-12-07 起）：`format`＝int8、`rotation`＝128（下面的區塊 Hadamard 旋轉）、`attention`＝keep o（注意力的輸出投影維持原精度）。這是 R9700 上量過的組合裡取樣 1 步誤差最小的（每步比 fp8 慢 3～9%、比 bf16 快 17～23%；見下面兩節的實測）；要照之前的設定，自己選 `format`、`rotation`＝off、`attention`。

- 權重照原樣反量化（含 LoRA）後逐列量化，activation 逐 token 量化；fp8 是 e4m3（縮放＝amax／448），int8 是就近取偶到 ±127（縮放＝amax／127）。
- GEMM 用 frankenstein-wmma 的 epilogue 版：`out = round_T(fma(alpha[m]·Σ A·B, s_tok[n], bias[m]))`，直接寫成 bf16／f16。
- 每個量化 Linear 之後記錄一個 event，讓 Windows 的 HIP 馬上把指令送給 GPU（不改數值）。
- 對 f32 的相對誤差（隨機資料）：fp8 約 3.7%、int8 約 1.2%。
- 微基準（含每次的權重量化，對 hipBLASLt 的 bf16／f16）：fp8 1.55～1.72 倍、int8 1.54～1.71 倍。

R9700 上的實測（ComfyUI，同一個 session 裡 bf16、fp8、int8、int8、fp8、bf16；bf16 已含原生反量化）：

| 工作流 | bf16 | fp8 | int8 |
|---|---|---|---|
| Wan 2.2 14B（Q6_K）640×480×37，4 步 | 10.71 s/it | 8.70 s/it（−19%） | 8.64 s/it（−19%） |
| MiniMax H3（Q5_1）608×800×73，8 步 | 7.49 s/it | 6.22 s/it（−17%） | 6.15 s/it（−18%） |

輸出和 bf16 不同（有損），畫質要自己判斷。

#### int8 加區塊 Hadamard 旋轉

「quantized Linear」節點的 `rotation`（off／128／256，預設 128；2026-12-07 起）。`rotation` 是選填欄位：之前存的 API 格式工作流沒有這一欄，照預設旋轉；要一般的 int8，設 `rotation`＝off。

- int8 的層在量化前，activation 與權重都沿 K 每 `block` 個值做 Walsh–Hadamard 旋轉（y＝(x·H)·(W·H)ᵀ）：離群的通道攤到同一區塊的通道上，逐 token／逐列的 int8 縮放不再被單一通道撐大。
- 旋轉在量化與權重準備的 kernel 裡做（frankenstein-kernels 的 `linear`、`weight`），GEMM 不變。
- K 不是寬度的倍數或 K > 16384 的層照一般的 int8；`format`＝fp8 時不作用。
- 12-06 的做法是另一個節點「Frankenstein: int8 Hadamard rotation (lossy)」（`block`＝128／256），和「quantized Linear」一起接；這個節點留給之前的工作流，接了時它的寬度優先（輸出和「quantized Linear」的 `rotation` 設成同樣的寬度逐位元相同）。

R9700 上的實測（ComfyUI，每種設定一輪；注意力 kernel 等其他項目照預設；fp8 是同一天另一個 session）。「1 步」是取樣只跑 1 步的輸出對 bf16 的 PSNR（一次模型前向的誤差，不受取樣軌跡分岔影響）：

| 工作流 | fp8 | int8 | int8＋旋轉 128 | int8＋旋轉 256 |
|---|---|---|---|---|
| Wan 2.2 14B（Q6_K）640×480×37，4 步 | 6.14 s/it，1 步 26.0 dB | 6.12 s/it，1 步 24.2 dB | 6.37 s/it（+4%），1 步 31.7 dB | 6.63 s/it（+8%），1 步 32.7 dB |
| MiniMax H3（Q5_1）608×800×73，8 步 | 4.53 s/it，1 步 40.0 dB | 4.48 s/it，1 步 40.0 dB | 4.59 s/it（+2.5%），1 步 44.5 dB | 4.61 s/it（+3%），1 步 45.3 dB |

完整取樣的輸出和 bf16 的差距被軌跡分岔主導，畫質要自己判斷。

#### 注意力的投影維持原精度（`attention` 選項）

Q、K 投影的誤差會在 QKᵀ 相乘、再經 softmax 放大，比其他 Linear 敏感。節點的 `attention` 選項可以讓注意力的投影照原本的路徑算：

| 選項 | 維持原精度的層 |
|---|---|
| `quantize` | 沒有，全部量化 |
| `keep q,k` | Q、K 投影；合併的 qkv（例如 MiniMax H3 的 `attn.qkv_proj`）含 V，整層保留 |
| `keep q,k,v,o` | 注意力的投影全部 |
| `keep o`（預設，2026-12-07 起） | 注意力的輸出投影（o、out_proj、to_out 等）。int8 加旋轉之後誤差最大的是這一層（輸入是各頭的注意力輸出） |

- 依模組名稱判斷：名稱最後一段是 q、k、v、o、qkv、qkv_proj、out_proj、to_q、to_out 等，而且上層名稱含 attn 的才算。節點執行時 log 會印出各類層的數量。
- `keep o` 配 int8 加旋轉 128（R9700，每種設定 1 次）：Wan 6.66 s/it（只有旋轉 +4.3%），1 步對 bf16 32.9 dB（只有旋轉 31.7）；H3 4.69 s/it（+2.7%），1 步 46.4 dB（44.5）。

R9700 上的實測（同一個 session，每種設定 1 次）：

| 工作流 | bf16 | int8 keep q,k | int8 keep q,k,v,o | fp8 keep q,k | fp8 keep q,k,v,o |
|---|---|---|---|---|---|
| Wan 2.2 14B（Q6_K） | 10.69 s/it | 9.20（−14%） | 9.65（−10%） | 9.17（−14%） | 9.70（−9%） |
| MiniMax H3（Q5_1） | 7.62 s/it | 6.65（−13%） | 6.88（−10%） | 6.72（−12%） | 6.89（−10%） |

#### 全域設定（需要 ComfyUI-Frankenstein）

裝了 ComfyUI-Frankenstein（控制面：`/frankenstein/` 的網頁、HTTP API、ComfyUI 側邊欄）時，本插件向它註冊四個區段：

| 區段 | 設定 | 選項 | 預設 |
|---|---|---|---|
| `quant_linear` | `format` | off／fp8／int8 | off |
| | `attention` | quantize／keep q,k／keep q,k,v,o／keep o | keep o |
| | `rotation` | off／128／256（只對 int8） | 128 |
| `lora_act` | `lora` | merged into weights／on activations | merged into weights |
| `lora_bf16` | `up_down` | f32／bf16/f16 inputs | bf16/f16 inputs |
| `gguf_dequant` | （只有狀態） | | |

```
curl -X POST http://127.0.0.1:8188/frankenstein/api/settings -H "Content-Type: application/json" \
     -d '{"quant_linear": {"format": "int8"}}'
```

- 打開後，**每個送進來的工作流**（網頁、comfy-mcp、腳本都一樣）會在吃 MODEL 的取樣節點（KSampler、BasicGuider、BasicScheduler…）前自動插入上面的節點；同一個模型的多個使用者共用一個。
- 設定在工作流送出（排進佇列）時套用：已經排著的工作不會因為中途改設定而變。插入的節點在送出的工作流裡，所以輸出檔內嵌的工作流也記得當時的設定。
- **工作流裡的節點優先**：某個模型（以載入器為單位）在工作流裡已經接了「quantized Linear」節點，就不再插入，連同一個模型的其他使用者也不插。要讓某個工作流維持原精度，接一個 `format`＝off 的節點。工作流裡有兩個模型時各自判斷。
- `lora_act`（「LoRA on activations」，見下）同樣的規則：插入的是「LoRA on activations」節點；工作流裡接了這個節點的模型不插（`lora`＝merged into weights 可以強制原本的做法）。和 `quant_linear` 一起開時兩個節點都插。
- `lora_bf16`（「LoRA up@down in bf16」，見下）預設開，所以反過來：設成 f32（和預設不同）時插入 `up_down`＝f32 的「LoRA up@down in bf16」節點；和預設相同時不插（沒有節點時本來就照預設，單次不套用的請求也一樣）。工作流裡接了這個節點的模型不插。
- 狀態（`/frankenstein/api/status` 的 `sections.quant_linear.status`）回報最近一次量化取樣實際走的路徑（每種設定的 Linear 呼叫數：量化、保留原精度、形狀不支援）；`sections.lora_act.status` 回報最近一次 LoRA 作用在 activation 上的取樣有幾次 Linear 呼叫真的這樣算；`sections.lora_bf16.status` 回報最近一次的取樣有幾次 `up@down` 用 bf16／f16 輸入、幾次照 f32 算（LoRA 不是 bf16／f16、或設成 f32）。
- 沒裝 ComfyUI-Frankenstein 時沒有全域設定；節點與環境變數照常可用。

### 權重準備合成一趟（LoRA、量化 Linear 的權重）

ComfyUI-GGUF 不能事先把 LoRA 合進量化權重，所以每次 forward 每一層都要：反量化 → LoRA（`up@down` 的 f32 mm、乘強度、轉型、加回，三個權重大小的 elementwise）→（量化 Linear 時）逐列縮放、量化＋排列。結果每一步都一樣，但在 32 GB 的卡上存不下（量化後的權重快取比 GGUF 原檔還大），所以改成每步只走一趟：

- LoRA：`up@down` 照 ComfyUI 用 `torch.mm` 算（f32 GEMM 的累加順序自己寫做不到一模一樣），之後「反量化＋乘強度、轉型、加回」一個 kernel。換掉的是 ComfyUI-GGUF 的 `GGMLLayer.get_weight`；只處理標準的 LoRA（沒有 DoRA、LoCon 的 mid、reshape、offset、自訂 function，strength_model＝1），其他照原本的函式。
- 量化 Linear：GGUF →（LoRA）→ fp8／int8 片段一個 kernel（一個 workgroup 一列，值留在暫存器裡求 amax 再量化），不再經過 bf16 的權重。條件不合（BF16 格式、k > 16384、多個 LoRA 等）照原本的步驟。
- 數值和原本的路徑逐位元相同：`tests/test_lora.py` 直接和 ComfyUI 的 `calculate_weight`（經 ComfyUI-GGUF 原本的 `get_weight`）、`QuantLinear.prepare_weight` 比對；kernel 本身的檢查在 frankenstein-kernels 的 `tests/test_weight.py`。

R9700 上的實測（ComfyUI；「原本」＝接「weight prep unfused (A/B)」節點；H3 每種設定一輪，Wan 兩輪的平均；輸出和原本逐位元相同）：

| 工作流 | 原本 | 合成 |
|---|---|---|
| MiniMax H3（Q5_1＋turbo LoRA）bf16 | 7.63 s/it | 7.08 s/it（−7%） |
| MiniMax H3 fp8（量化 Linear） | 6.39 s/it | 5.67 s/it（−11%） |
| Wan 2.2 14B（Q6_K，沒有 LoRA）fp8 | 7.38 s/it | 7.09 s/it（−4%） |

### 分段呼叫時權重只準備一次（逐位元相同）

ComfyUI-GGUF 的 Linear 每次呼叫都重做權重的準備：反量化（＋LoRA）；量化 Linear 時再做 fp8／int8 的權重準備。把一次呼叫拆成幾段的程式因此每段都重做一次。例如 ComfyUI v0.48.0 起，MiniMax H3 的 DiT 在 token 超過 8192 時 MLP 分兩半算，就是這種情況。

- `frankenstein_comfy/weight_reuse.py`：範圍（`scope()`）內同一層、同樣的 dtype／device／格式，第二次起直接用第一次準備好的結果（同一個 tensor）。範圍外照原本，每次呼叫重做。
- 包的是 `GGMLLayer.cast_bias_weight`（反量化＋LoRA 後的權重與 bias），以及量化 Linear 的權重準備（合成的、分開的都包）。準備的結果每次都是新配的記憶體，不會被別層蓋掉。
- 呼叫端不用 import 本插件：`GGMLOps.Linear.franken_weight_reuse` 就是 `scope`（沒裝時沒有這個屬性）。ComfyUI-Frankenstein-Patches 的 MiniMax H3 adaLN 補丁在 MLP 分兩半時開這個範圍。
- 範圍內多佔的顯存＝這段期間用到的層準備好的權重，範圍結束就放掉。
- 預設開（逐位元相同）；環境變數 `FRANKEN_GGUF_REUSE=0` 不裝。

R9700 上的實測（MiniMax H3：Q5_1＋LoRA，hidden 5376、ffn 14336；一次 MLP 多用的顯存峰值與時間）：

| token 數 | 一次算 | 分兩半 | 分兩半＋權重只準備一次 |
|---|---|---|---|
| 10572 | 1.28 GB／46.6 ms | 0.86 GB／53.8 ms | 1.14 GB／46.4 ms |
| 37823 | 4.04 GB／143.3 ms | 2.02 GB／151.7 ms | 2.45 GB／145.5 ms |

ComfyUI v0.48.0 每步：608×800×73（10572 token）分兩半 6.144 s/it、加上本功能 5.783 s/it（不分段 5.688）；768×1344×124（37823 token）31.085 → 30.790 s/it（不分段 30.725）。輸出逐位元相同。

### LoRA 作用在 activation 上（有損）

節點「Frankenstein: LoRA on activations (lossy)」，或全域設定 `lora_act`（預設關）：GGUF 模型的 LoRA 不加進權重，改成每層 `y += s·(x·downᵀ)·upᵀ`（llama.cpp 也是這樣套 LoRA）。省掉每層權重大小的 `up@down` 與加回，換成兩個小 GEMM（rank 大小）。

- 數值和 ComfyUI 不同：LoRA 不再和權重一起捨入成 bf16。對精確值（f64）的誤差和原本的合進權重同一個量級（`tests/test_lora.py` 第 3 部分），但取樣的軌跡會分岔，輸出不會相同。
- LoRA 的增量常常比權重的 bf16 半個 ulp 還小，合進權重時大部分被捨掉。MiniMax H3 的 turbo LoRA 實測（抽 5 個區塊）：合進 bf16 權重後只留下 3～89%（依 ‖增量‖² 加權約 66%），中段的區塊只留 3～35%。作用在 activation 上時 LoRA 是完整的。這不是 ComfyUI-GGUF 特有的：一般的 bf16 模型合 LoRA 也是捨入成 bf16。
- 可以和「quantized Linear」一起用：fp8／int8 的權重不含 LoRA，LoRA 以原精度加在輸出上。
- 只處理標準 LoRA；其他照原本的路徑。

R9700 上的實測（ComfyUI，MiniMax H3 Q5_1＋turbo LoRA，608×800×73，8 步）：bf16 7.00 → 6.66 s/it（−5%，對已合成的 LoRA）；fp8 5.67 → 5.37 s/it（−5%）。

### LoRA 的 up@down 用 bf16（有損）

**預設開**（環境變數 `FRANKEN_LORA_BF16=0` 把預設改回 f32，啟動時讀一次）；節點「Frankenstein: LoRA up@down in bf16 (lossy)」（`up_down`＝f32 可以關掉），或全域設定 `lora_bf16`。GGUF 模型的標準 LoRA，`up` 與 `down` 同為 bf16（或同為 f16）時，每層的 `up@down` 直接用這個型別相乘、f32 累加與輸出（`torch.mm(up, down, out_dtype=torch.float32)`），不先把兩個都轉成 f32。之後的「反量化＋乘強度、轉型、加回」照舊。

- 輸入本來就是 bf16，沒有額外的捨入；兩個 bf16 的乘積在 f32 裡是精確的，差別只在累加順序。對精確值（f64）的誤差和 f32 路徑同級（`tests/test_lora.py` 第 4 部分），但和 ComfyUI 不逐位元相同，取樣的軌跡會分岔。要和 ComfyUI 逐位元比（例如「weight prep unfused (A/B)」）時，同時接這個節點設成 f32。
- 其他型別的 LoRA（f32、up 與 down 型別不同）照原本的 f32。作用在權重準備的兩條路上（合成的 LoRA kernel、量化 Linear 的權重準備）；「LoRA on activations」的層不算 `up@down`，不受影響。
- 只轉成 f16 反而不好：bf16 的 LoRA 有一部分值在 f16 是次正規數，誤差變成幾倍，速度和 bf16 差不多。所以這裡不做型別轉換。

R9700 上的實測（ComfyUI，MiniMax H3 Q5_1＋turbo LoRA（bf16），608×800×73，8 步，每種設定一輪）：bf16 6.96 → 6.58 s/it（−5.5%）；fp8 5.42 → 5.07 s/it（−6.4%）。

## 需求

- GPU kernel：gfx1201，PyTorch 要是 ROCm 版（測試用的是 `2.15.0+rocm10.1.0`），使用它附帶的 HIP runtime（Windows `amdhip64_7.dll`、Linux `libamdhip64.so.7`）。
- 其他情況（NVIDIA、其他 AMD 架構（包括 RX 9060 系列的 gfx1200）、沒有 GPU、ComfyUI 跑在 CPU 上、環境變數 `FRANKEN_GGUF=0`）：
  - 載入時判斷一次，不裝任何補丁：反量化、LoRA、Linear 都是 ComfyUI-GGUF 原本的函式，輸出和原版相同。
  - 本 repo 的節點（「Frankenstein: …」）不作用，原樣傳回模型；每種節點在 log 警告一次。工作流不用改。
  - 控制面（有裝的話）的 `gguf_dequant` 區段寫出原因。
- ComfyUI；Python 套件照 `requirements.txt`（`gguf`，載入 tokenizer 時另要 `sentencepiece`、`protobuf`；和 ComfyUI-GGUF 相同）。全域設定另外要 ComfyUI-Frankenstein；沒裝它時本 repo 照常可用。
- 不用另外裝 ComfyUI-GGUF（見上，也不要一起裝）。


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
| ComfyUI-GGUF（fork 的來源） | city96/ComfyUI-GGUF main `6ea2651e7df66d7585f6ffee804b20e92fb38b8a`，另外原樣合併了上游還沒合併的 PR #493、#472、#495、#496 |
| Python 套件 | gguf 0.19.0、sentencepiece 0.2.2、protobuf 7.36.1 |
| frankenstein-wmma（`frankenstein_core/bin/frank_v2*.co`） | `f11bb7ffd6f32ed2c7975e2d21db6fab13940ccf` |

## 安裝與設定

- 放進 ComfyUI 的 `custom_nodes`，或用 `--extra-model-paths-config` 指定一個含本 repo 的 `custom_nodes` 目錄。原本裝了 ComfyUI-GGUF 的話，先把它移出 `custom_nodes`。
- 環境變數（載入時讀一次）：`FRANKEN_GGUF=0` 不用 GPU kernel，整個插件和 ComfyUI-GGUF 原版相同（見「需求」）；`FRANKEN_GGUF_NATIVE=0` 關掉 GGUF 原生反量化；`FRANKEN_GGUF_LORA=0` 關掉 LoRA 的合成 kernel；`FRANKEN_QUANT_PREP=0` 關掉量化 Linear 的權重準備合成；`FRANKEN_GGUF_REUSE=0` 不裝分段呼叫時權重只準備一次的範圍。
- 節點：
  - 「Frankenstein: quantized Linear (fp8 / int8, lossy)」：見上（`format`＝int8（預設）／fp8／off（off＝不量化，用來蓋過全域設定），`attention`＝keep o（預設）／quantize／keep q,k／keep q,k,v,o，`rotation`＝128（預設）／256／off）。
  - 「Frankenstein: GGUF dequant via torch (A/B)」：量測用，接了它的模型在取樣時改回原本的 torch 反量化。
  - 「Frankenstein: weight prep unfused (A/B)」：量測用，接了它的模型在取樣時，LoRA 照 ComfyUI 原本的函式、量化 Linear 的權重照原本分開的步驟。
  - 「Frankenstein: quantize unfused (A/B)」：量測用，接了它的模型在取樣時，量化 Linear 的量化（每列縮放＋量化＋片段排列）照原本分開的兩個 kernel（x 讀兩次）。12-03 起預設用合成的一個 kernel（x 只讀一次，逐位元相同；`FRANKEN_LQ_FUSED=0` 關）。
  - 「Frankenstein: LoRA on activations (lossy)」：見上（`lora`＝on activations／merged into weights）。
  - 「Frankenstein: LoRA up@down in bf16 (lossy)」：見上（`up_down`＝bf16/f16 inputs／f32）。
  - 「Frankenstein: int8 Hadamard rotation (lossy)」：見上（`block`＝128／256；之前的做法，接了時優先）。

## kernel（`frankenstein_core/`）

`frankenstein_core/` 是 frankenstein-kernels 的複本，來源 commit 記在 `frankenstein_core/VENDOR.txt`。不要直接改：在 frankenstein-kernels 改、commit，再用它的 `tools/vendor.py` 複製過來。kernel 的建置、逐位元測試與微基準都在 frankenstein-kernels。

## 測試

```
python -B tests\test_control.py [--workflows <API 格式工作流的目錄>]
python -B tests\test_fork.py [--comfyui <ComfyUI 目錄>]
python -B tests\test_lora.py [--comfyui <ComfyUI 目錄>]
python -B tests\test_rotation.py [--comfyui <ComfyUI 目錄>]
python -B tests\test_standalone.py [--comfyui <ComfyUI 目錄>]
python -B tests\test_weight_reuse.py [--comfyui <ComfyUI 目錄>]
```

- `test_fork.py`：照 ComfyUI 載入自訂節點的方式匯入本 repo，檢查它還是 ComfyUI-GGUF 的相容替代品（節點名稱、其他插件找 ComfyUI-GGUF 時用的模組名稱、勾子裝在自己的那份上）；不用 GPU。
- `test_standalone.py`：GPU kernel 能不能用的判斷（各種 GPU／PyTorch 的情況），以及不能用時（ComfyUI 設成 CPU）沒有裝任何補丁、沒有載入 HIP runtime、節點原樣傳回模型、沒裝控制面時區段照樣登記；不用 GPU。

- `test_weight_reuse.py`：範圍內同一層的權重只準備一次，輸出和範圍外逐位元相同（一般路徑、量化 Linear 的合成與分開的權重準備）；要 GPU 與 ComfyUI。
- `test_control.py`：控制面的區段（插入節點的規則、設定、計數器、註冊），不用 GPU、不用 ComfyUI。
- `test_lora.py`：LoRA 與權重準備的合成和 ComfyUI 原本的路徑逐位元比對；要 GPU 與 ComfyUI（只匯入 `comfy` 與本 repo 的 ComfyUI-GGUF 模組，不啟動伺服器）。
- `test_rotation.py`：int8 加旋轉的接法（節點的 wrapper、合成與分開的權重準備逐位元相同、「quantized Linear」的 `rotation` 和旋轉節點相同、不旋轉的情況、離群資料的誤差）；要 GPU 與 ComfyUI。kernel 本身的逐位元比對在 frankenstein-kernels。

## 目錄

| 路徑 | 內容 |
|---|---|
| `__init__.py` | ComfyUI 的進入點：註冊 ComfyUI-GGUF 與本 repo 的節點、安裝補丁、控制面的區段 |
| `dequant.py`、`loader.py`、`nodes.py`、`ops.py`、`tools/`、`requirements.txt` | ComfyUI-GGUF（照原樣） |
| `README-ComfyUI-GGUF.md` | ComfyUI-GGUF 原本的 README |
| `frankenstein_comfy/` | `gguf_patch.py`（反量化）、`lora_patch.py`（LoRA 的合成與作用在 activation 上）、`quant_linear.py`（量化 Linear 的勾子與節點的 wrapper）、`control.py`（控制面的區段：送出工作流時插入節點、狀態）、`gguf_mods.py`（找本 repo 的 ComfyUI-GGUF 模組）、`hw.py`（GPU kernel 能不能用）、`rotation.py`（int8 的區塊 Hadamard） |
| `frankenstein_core/` | frankenstein-kernels 的複本（`VENDOR.txt`） |
| `tests/` | 檢查 |
| `third_party/` | 第三方授權 |

## 授權與來源

- 本 repo 的授權：Apache License 2.0（`LICENSE`），和 ComfyUI-GGUF、comfy-kitchen 相同。
- ComfyUI-GGUF 的部分（`dequant.py`、`loader.py`、`nodes.py`、`ops.py`、`tools/`、`requirements.txt`、`README-ComfyUI-GGUF.md`）：city96/ComfyUI-GGUF，Apache-2.0，© City96；2026-12-06 從 main `6ea2651e` fork，照原樣（`tools/lcpp.patch` 是對 llama.cpp（MIT）的修改）。改過的只有 `__init__.py`（合併節點的註冊）、`pyproject.toml`（名稱）、`.gitignore`（合併）與本 README，改動由 Claude（AI）撰寫。
- 2026-12-10 併進的 ComfyUI-GGUF PR（都還沒被上游合併；依 Apache-2.0 第 5 條，提交給上游的貢獻適用 Apache-2.0，各 PR 的來源 fork 也都是 Apache-2.0），保留原作者的 commit：
  - #493 Allow minimax_h3 image models（LSDJesus）：`loader.py`。
  - #472 Cache device-side constants in dequant kernels（lanslote）：`dequant.py`。
  - #495 Detach mmap'd weights via CPU materialization instead of GPU round trip（Stanley-MD）：`nodes.py`。
  - #496 Support fused-linear kwargs (input_act/residual) in GGMLOps.Linear（bpf1sf）：`ops.py`；本 repo 的量化 Linear 勾子（`frankenstein_comfy/quant_linear.py`）跟著把這些參數交給原本的函式，或在作用時照 ComfyUI 的做法處理。
- GGUF 區塊格式依 ggml 的定義（MIT）；反量化的運算順序依 ComfyUI-GGUF（Apache-2.0）的 `dequant.py`，程式是自己重寫的。
- LoRA 的運算順序依 ComfyUI（GPL-3.0，只讀）的 `comfy/weight_adapter/lora.py`，程式是自己寫的；執行時呼叫 ComfyUI 的 `cast_to_device` 與 `torch.mm`。LoRA 作用在 activation 上的做法跟 llama.cpp（MIT）學的。
- `frankenstein_core/bin/frank_v2*.co`：frankenstein-wmma（MIT，`third_party/frankenstein-wmma/LICENSE`，commit `f11bb7f`）。
- 本 repo 從 ComfyUI-Frankenstein 拆出（2026-12-02）。
