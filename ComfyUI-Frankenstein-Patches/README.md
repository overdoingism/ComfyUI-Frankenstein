# ComfyUI-Frankenstein-Patches

> 本文件與本 repo 的程式由 Claude（AI）撰寫。

給 **AMD Radeon AI PRO R9700（gfx1201，RDNA4）／Windows／ROCm** 上的 ComfyUI 用的 **ComfyUI 本體的補丁**：Wan VACE 的跳過；注意力改走自寫的 kernel（預設開）；Windows 上卸載模型時的顯存預算與主記憶體的預先觸碰、卸下的大模型放在 pinned 主記憶體；載入文字編碼器時為編碼預留顯存（MiniMax H3）；sigma 一律在 CPU 上算（預設開）；SwiGLU 一趟算完（預設開）；MiniMax H3 的 adaLN 合成 kernel（預設開）；MiniMax H3 的稀疏注意力分段算 qkv 時 GGUF 的權重只準備一次（預設開）。

這些程式 patch ComfyUI（GPL-3.0），所以本 repo 和 ComfyUI 用同一個授權：**GPL-3.0-only**。2026-12-07 從 ComfyUI-Frankenstein 拆出來；控制面（`/frankenstein/` 的網頁與 HTTP API、側邊欄）與預先載入留在 ComfyUI-Frankenstein（Apache-2.0）。

相關的 repo：

| repo | 內容 | 授權 |
|---|---|---|
| ComfyUI-Frankenstein | 控制面（`/frankenstein/`）；預先載入 | Apache-2.0 |
| ComfyUI-Frankenstein-Patches（本 repo） | ComfyUI 本體的補丁 | GPL-3.0-only |
| ComfyUI-Frankenstein-GGUF | ComfyUI-GGUF 的 fork：GGUF 原生反量化、量化 Linear（fp8／int8）、LoRA | Apache-2.0 |
| ComfyUI-Frankenstein-Kitchen | comfy-kitchen 的後端 | Apache-2.0 |
| frankenstein-kernels | HIP kernel 與 Python 介面（不是 ComfyUI 插件；插件各放一份複本） | Apache-2.0 |

本插件的區段向 ComfyUI-Frankenstein 的控制面註冊（`sys.modules["frankenstein_registry"]`，載入順序不影響）。沒裝 ComfyUI-Frankenstein 時補丁、節點與環境變數照常作用，只是沒有全域設定與網頁。

## 內容

| 功能 | 數值 | 預設 |
|---|---|---|
| Wan VACE：strength 全為 0 時跳過 VACE 區塊 | 和照算**逐位元相同** | 開 |
| 注意力：取樣時長的自注意力改走自寫的 kernel（frankenstein-kernels，gfx1201） | 和 PyTorch **不逐位元相同**：f16 誤差相當、bf16 較小 | 開（2026-12-06 起；節點或全域設定可以關） |
| 注意力：同樣的範圍改用 **AMD 自己的 INT8 注意力**（comfy-kitchen 的 `comfy_kitchen.int8_attention`；`kernel`＝`amd_ck_int8`） | **有損**：Q、K、V 量化成 int8、P 量化成 uint8；每次呼叫和 ComfyUI 的 `--use-ck-attention` 逐位元相同 | 關（節點或全域設定選了才用） |
| 顯存預算（Windows）：決定卸載多少模型時，空閒顯存改用 DXGI 給這個程序的預算 | 運算不變，只差卸載的多寡 | 開 |
| 卸載模型（Windows）：GPU→CPU 的目的地先由幾個執行緒預先觸碰再複製 | 複製的位元組不變 | 開 |
| 卸下的大模型放在一大塊 pinned 主記憶體（Windows）：搬移兩個方向都比較快，GPU 上沒被改過的權重卸載時不複製 | 位元組不變；多佔 pinned 的主記憶體（見下） | 開 |
| 文字編碼器的記憶體估計：載入 MiniMax H3 的文字編碼器時，依 token 與參考圖的數量為編碼預留顯存 | 運算不變，只差卸載的多寡 | 開 |
| 文字編碼器的串流：載入文字編碼器時保住常駐的擴散模型，放不下的權重走 ComfyUI 的部分載入 | 輸出和全部載入**逐位元相同** | 關 |
| sigma 一律在 CPU 上算：程序裡第一次跑（模型在 CPU）和之後（模型在 GPU）用同一組 sigma | 第一次和不裝時相同；第二次起改成和第一次相同（`normal`、`sgm_uniform` 排程會變） | 開（2026-12-09 起） |
| SwiGLU 一趟算完：`comfy.ops` 的 SwiGLU（MiniMax H3 的 DiT 與影片 VAE）改成一個 kernel | 和原本**逐位元相同** | 開 |
| MiniMax H3 的 adaLN：DiT 區塊的 RMSNorm＋調變與閘門殘差改成三個 kernel | 和原本**逐位元相同** | 開 |
| MiniMax H3 的稀疏注意力（ComfyUI 的「Model Sparse Attention」節點）分段算 qkv 時，GGUF 的權重只準備一次 | 和原本**逐位元相同** | 開 |

控制面的區段（都由本插件註冊）：

| 區段 | 設定 |
|---|---|
| `attention` | `kernel`（off／on／amd_ck_int8，預設 on；amd_ck_int8＝AMD 的 INT8 注意力，有損）、`head_dim_64`（off／on）、`cross_attention`（off／on），範圍的兩個預設 off；`p_precision`（f16／f16_offset／bf16_trunc，預設 f16_offset） |
| `swiglu`、`adaln`、`sparse_reuse`、`vae_out`、`vram_budget`、`model_move`、`te_stream`、`sigma_cpu`、`wan_vace` | （只有狀態） |

### Wan VACE：strength 0 時跳過 VACE 區塊

ComfyUI 的 `VaceWanModel` 每次 forward 都跑 VACE 的 patch embedding 和 VACE 區塊（14B 是主幹 40 個之外再 8 個，序列長度和主幹相同），最後 `x += c_skip * strength`。`WanVaceToVideo` 的 strength 是 0 時（有些 Wan 2.2 VACE 整合模型建議文生影片這樣用），這一項是 0，VACE 區塊等於白算，約佔區塊計算的 1/6。

- strength 全為 0 時，這次 forward 暫時清空 VACE 區塊的對應表，主幹照跑、VACE 區塊跳過；結束後還原。VACE 的 patch embedding（一次 Conv3d）仍會算。
- 結果和照算逐位元相同：`tests/test_vace.py` 用 ComfyUI 的 `VaceWanModel` 建小模型在 CPU 上比對；實機輸出也比對過（見下）。
- 環境變數 `FRANKEN_VACE_SKIP=0` 關掉；A/B 用的節點「Frankenstein: VACE always computed (A/B)」。

R9700 上的實測（ComfyUI，同一個 session，每種設定暖機 1 次＋量 1 次；照算用上面的 A/B 節點）：

| 工作流 | 照算 | 跳過 | 每步 |
|---|---|---|---|
| Wan 2.2 14B VACE（Q6_K）640×480×37，4 步，strength 0，bf16 | 10.70 s/it | 8.92 s/it | −16.6% |
| 同上，量化 Linear fp8（ComfyUI-Frankenstein-GGUF） | 8.68 s/it | 7.26 s/it | −16.3% |

取樣節點 bf16 37.4 → 31.1 s、fp8 30.2 → 25.3 s；解碼後的影片逐位元相同。

### 注意力 kernel

ComfyUI 在 AMD 上的注意力（`attention_pytorch`）每次呼叫 `comfy.ops.scaled_dot_product_attention`，ROCm 的 PyTorch 在這裡走 AOTriton。本插件把這個函式換成一個轉接：

- 只在「開」的取樣期間（每次 apply_model）、而且 kernel 接得下時，走 frankenstein-kernels 的注意力（`frankenstein_core/attention.py`）。**預設開**（2026-12-06 起；之前預設關、要接節點或打開全域設定）。
  - 接得下的條件：q、kv 都至少 1024 個 token；head dim 128；f16 或 bf16；頭數相同；不帶 mask／dropout／causal。影片模型的自注意力符合。
  - 範圍的選項（都預設 off）：`head_dim_64`＝on 時 head dim 64 也走 kernel（SDXL）；`cross_attention`＝on 時 kv 短的交叉注意力也走 kernel（q 仍至少 1024 個 token）。
  - 其他一律照原本的函式：文字編碼器、VAE、短序列等。
- 開關：
  - 預設：沒接節點的模型，取樣時照預設的範圍（長的自注意力、head dim 128）走 kernel。做法是換掉 `comfy.model_base.BaseModel.apply_model`：這次呼叫沒有節點的 wrapper、外層也沒有決定時，推預設的旗標。第一次用到時檢查 kernel 載得起來（gfx1201），載不起來就預設關。
  - 節點「Frankenstein: attention kernel」接在模型上（優先於預設）：`kernel`＝on 用 kernel，off 強制用 PyTorch（A/B 用）；`head_dim_64`、`cross_attention`（選填，預設 off）是範圍的選項；`p_precision`（選填，預設 f16_offset）是 P 的精度（見「數值」）。
  - 全域設定：控制面的 `attention` 區段（`kernel` 預設 on；`head_dim_64`、`cross_attention` 預設 off；`p_precision` 預設 f16_offset）。和預設相同時什麼都不做；不同時（`kernel`＝off，或打開範圍的選項、改了 P 的精度）在送出的工作流裡插入設成這個值的節點；工作流裡自己接了節點的模型以節點為準。不吃全域設定的請求（`extra_data.frankenstein.global=false`）照預設。
  - 環境變數 `FRANKEN_ATTN=0`：完全不裝（節點也不作用）。
  - 環境變數 `FRANKEN_ATTN_OFFSET=0`：`p_precision` 的預設改回 `f16`（載入時讀一次；欄位與全域設定的預設跟著改，節點與全域設定選的值優先）。
- 數值：kernel 的累加與 softmax 用 f32，和 AOTriton 的累加順序不同，所以不逐位元相同（做的時候預設關；2026-12-06 起預設開）。
  - P：f16 輸入轉成 f16。bf16 輸入時 P 和 V 都轉成 f16 再做 PV；V 超過 ±65504 的飽和（h3 看到的最大值是 1136）。
  - P 的精度（`p_precision`，節點與全域設定；2026-12-08 加，同日預設改成 `f16_offset`）：
    - `f16_offset`（預設；`FRANKEN_ATTN_OFFSET=0` 時預設是 `f16`）：P 先乘 2^15 再轉 f16（2 的冪，精確；列總和也加乘過的值，最後相除就抵消）。沒有 P 落在次正規數的列，輸出和 `f16` 逐位元相同；很尖的列的尾端留下來。MiniMax H3 的真實 Q、K、V 上，注意力權重對 f64 的 KL 和只有 bf16 輸出捨入時相同。注意力每次慢 0.1～0.7%。
    - `f16`（之前的預設）：P 就近取偶轉成 f16。很尖的列（最大的權重 0.9 以上）裡，比該塊最大值小 2^-14 以上的 P 落在 f16 的次正規數、有效位數變少，小於約 2^-25 的變成 0：這些列的誤差是一般列的數倍到上百倍，最多少掉約 5e-5 的權重。
    - `bf16_trunc`：只供 A/B 測試。bf16 輸入、head dim 128 時 P 用 bf16、朝零捨入，照 PyTorch 的 SDPA 在 ROCm 上（AOTriton）的做法：權重整體偏小約 0.26%，輸出跟著偏小（約 0.9974 倍）。f16 輸入照 `f16`；head dim 64 不走 kernel。
  - wan／h3 的真實 Q、K、V 對 f32 參考值：f16 的誤差和 AOTriton 相同。bf16 最大 1% 的輸出裡最差的相對誤差 3.9e-3～4.1e-3，幾乎就是輸出捨成 bf16 本身的誤差（AOTriton 7.8e-3～1.04e-2）。
  - 單獨量（R9700）：自注意力 f16 26.3 ms（AOTriton 37.3 ms）、bf16 30.0 ms（42.6 ms）。
- 不另外佔顯存：輸出和 PyTorch 一樣配一塊，沒有暫存。
- 狀態：預設開或關（關的原因）；最近一次「開」的取樣裡，多少次注意力走了 kernel（依種類：head dim × 自注意力／交叉注意力）、多少次照 PyTorch，以及最後一次照 PyTorch 的形狀。

實測（R9700，ComfyUI v0.46.4，每種設定一輪；開＝接「Frankenstein: attention kernel」節點）：

| 工作流 | PyTorch（AOTriton） | attention kernel | 每步 |
|---|---|---|---|
| Wan 2.2 14B VACE（Q6_K）640×480×37，4 步，f16 | 8.951 s/it | 8.088 s/it | −9.6% |
| MiniMax H3 608×800×73，8 步，bf16 | 7.035 s/it | 6.390 s/it | −9.2% |

- Wan：4 步共 7 次 forward，自注意力 280 次走 kernel，交叉注意力 280 次照 PyTorch。輸出對 PyTorch 39.8 dB，和兩個程序跑同一設定的差距（約 39 dB）同級。
- H3：每步 50 次自注意力都走 kernel。輸出對 PyTorch 17.8 dB；H3 對很小的差異也會走出不同的軌跡，PyTorch 自己在兩個程序跑同一設定也只有 19.0 dB。
  - 表中是 bf16 改用 f16 的 P 之後，在同一個 session 量的。改之前（bf16 的 P）在另一個 session 是 6.995 → 6.408 s/it（−8.4%）。
- 形狀越大、注意力的佔比越高，加速越多（2026-12-06，H3 每步）：608×800×73 6.62 → 6.01 s/it（−9.1%）、864×480×243 27.18 → 22.90（−15.7%）、768×1344×124 39.08 → 32.27（−17.4%）；取樣用的顯存和 AOTriton 相同。

### AMD 的 INT8 注意力（`kernel`＝`amd_ck_int8`）

節點或全域設定的 `kernel` 選 `amd_ck_int8` 時，同樣的範圍不用本插件的 kernel，改用 **AMD 自己的 INT8 注意力**：[comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)（Apache-2.0）的 `comfy_kitchen.int8_attention`，也就是 ComfyUI 的 `--use-ck-attention` 用的那個函式。本插件只負責選它，不含它的程式。

- 數值：Q、K、V 量化成 int8（Q、K 先做區塊 Hadamard 旋轉）、softmax 的權重 P 量化成 uint8，**有損**。傳進去的 q、k、v、scale 和 `--use-ck-attention` 時 ComfyUI 傳的相同，所以範圍內每次呼叫的輸出逐位元相同（`tests/test_attn_amd.py`）。隨機輸入（bf16，2048 個 token）對 f32 的 SDPA：AMD 的 INT8 注意力 31.8 dB，本插件的 kernel 55.6 dB。
- 和 `--use-ck-attention` 的差別：
  - 只換取樣時長的自注意力；範圍的選項（`head_dim_64`、`cross_attention`）照用，`p_precision` 不用。交叉注意力、文字編碼器、VAE 都照原本的函式。
  - `--use-ck-attention` 把程序裡所有的注意力都換掉，要重開 ComfyUI 才能換；這個選項可以只用在一個工作流（節點），或從控制面全域打開，不用重開。
- 預設不用：只有節點或全域設定選了才用。comfy-kitchen 沒有 `int8_attention`、或這張卡不支援時，節點執行時就報錯。
- 狀態：依種類的計數標成 `AMD int8`（例如 `D128 self, AMD int8`）。

實測（R9700，ComfyUI v0.47.3，每種設定一輪；本插件的 kernel 與 `--use-ck-attention` 的數字是同一天另一個 session 量的）：

| 工作流 | 本插件的 kernel | `amd_ck_int8` | 每步 | `--use-ck-attention` |
|---|---|---|---|---|
| Wan 2.2 14B VACE（Q6_K）640×480×37，4 步 | 8.002 s/it | 7.392 s/it | −7.6% | 7.565 s/it |
| MiniMax H3 608×800×73，8 步 | 5.760 s/it | 5.284 s/it | −8.3% | 5.282 s/it |
| MiniMax H3 768×1344×124，8 步 | 30.73 s/it | 24.54 s/it | −20.1% | 24.56 s/it |

- 形狀越大、注意力的佔比越高，差越多。
- 輸出和本插件的 kernel 不同（有損），和 `--use-ck-attention` 也不同（那邊連交叉注意力與文字編碼器都換了）。

### 顯存預算（Windows）

ComfyUI 決定要卸載多少模型時看 `get_free_memory`，也就是 `torch.cuda.mem_get_info` 的 free 加上 PyTorch 快取裡沒在用的量。Windows 的 HIP（PAL 後端）把釋放的記憶體留在自己的資源快取（預設最多顯存的 1/8），`hipMemGetInfo` 把它算成空閒，WDDM 卻仍算在這個程序的用量上；它也不扣同一張卡上其他程序用掉的量。ComfyUI 因此卸得不夠，算到一半顯存被 WDDM 換頁到系統記憶體。

- 只在 `comfy.model_management.free_memory` 執行期間，裝置的空閒顯存改成 min(HIP 的 free, DXGI 的 Budget − CurrentUsage)，PyTorch 快取的部分照舊。其他呼叫（取樣的分批、VAE 的分塊、載入時能放多少）不變。
- 讀哪一張卡的預算：ComfyUI 用的裝置在 PyTorch 裡的 PCI 位址（`pci_bus_id`、`pci_device_id`），和每個 AMD 配接器的 PCI 位址（由 LUID 經 `D3DKMTQueryAdapterInfo` 取得）相同的那個。對不到時才用顯存大小（差 10% 以內），而且這樣的配接器只能有一個；分不出來（例如兩張同型號的卡又對不到 PCI 位址）就不裝。
- 環境變數 `FRANKEN_VRAM_BUDGET=0` 關掉。控制面區段 `vram_budget` 只有狀態。
- 實測（MiniMax H3，只換提示詞）：文字編碼不再換頁，文字編碼節點 19.8 → 10.7 s。

### 卸載模型（Windows）

ComfyUI 卸載模型是 `Module.to("cpu")`：每個權重新配置一塊一般記憶體，再由 HIP 把資料寫進去。Windows 第一次寫新記憶體時要逐頁處理 page fault，而 HIP 的複製在呼叫的執行緒上單執行緒地寫，page fault 全部串在複製裡：13 MB 的權重複製到新記憶體約 2.8 GB/s，複製到寫過的記憶體約 7 GB/s。

- 只在卸載期間（`LoadedModel.model_unload`、`ModelPatcher.partially_unload`／`unpatch_model`／`detach`，同一個執行緒），`torch.Tensor.to` 與 `torch.nn.Module.to` 對「一般的 GPU tensor 搬到 CPU、不換型別」改成：配好目的地 → 4 個執行緒每 4 KB 寫一個位元組 → `copy_`。`Module.to` 先把整個模組的目的地配好、依序交給執行緒，觸碰和前面的複製重疊。已在 working set 裡的記憶體（`QueryWorkingSetEx`）不觸碰。
- 其他（有自己的 `__torch_dispatch__` 的 tensor 子類別、要換型別、非連續、小於 1 MB…）照原本的 `Tensor.to`。comfy-kitchen 的 `QuantizedTensor` 內部的 tensor 也走這條路；只在 Python 層覆寫方法的子類別（GGUF 的 `GGMLTensor`）在一般的別名上搬、結果換回原本的類別。
- 結果和 `t.to("cpu")` 的位元組、形狀、型別、strides 都相同；配的總量就是搬完的結果，不多佔記憶體。
- 環境變數 `FRANKEN_MODEL_MOVE=0` 關掉。控制面區段 `model_move` 只有狀態（搬了多少、多快）。
- 單獨量（300 個 13 MB 的權重，整個模組 `Module.to("cpu")`）：新記憶體 2.8 → 6.5～7.3 GB/s；重複利用的記憶體和原本相同。

#### 卸下的大模型放在 pinned 主記憶體（2026-12-10）

- 一次卸載要搬的 GPU tensor（每個至少 1 MB）合計至少 256 MB 時，配一塊剛好放得下的一般記憶體、先由上面的執行緒觸碰、再用 `cudaHostRegister` 註冊成 pinned，每個 tensor 一個 slot（`torch.frombuffer`：各自的 storage，存檔與「共用記憶體」的檢查都和一般的 tensor 相同），GPU 的資料複製進去。
- 載入（`LoadedModel.model_load`、`ModelPatcher.partially_load`／`load` 的期間）：來源是 slot 的 tensor 改成 `non_blocking` 的複製，並記下 GPU 上的那個 tensor 來自哪個 slot、它的版本計數。
- 下次卸載：同一個 tensor、位址與版本計數都沒變（GPU 上沒有被改過）就直接交回 slot、不複製；改過的複製回同一個 slot。
  - ComfyUI 在 inference mode 裡載入，那時產生的 tensor 沒有版本計數：這種 tensor 只在這次搬移的 `ModelPatcher` 沒有套任何權重 patch（`backup` 是空的，例如文字編碼器、VAE）時才不複製；套了 LoRA 等 patch 的模型一律複製回去。
  - slot 也依「模組、參數名稱、內部欄位」記著：同一個位置換成新的物件時複製回原本的 slot、不再配新的一塊。
  - comfy-kitchen 的 `QuantizedTensor`：PyTorch 搬 tensor 子類別的參數時一律 swap，過程中的 `nn.Parameter(...)` 會呼叫 `detach`，kitchen 的 `detach` 把 scale、block_scale 等欄位 clone 一份（CPU 那份每次都是新配的一般記憶體，GPU 那份都是新的 tensor）。卸載、載入的期間，這個 clone 的對象是剛搬好的 tensor、呼叫鏈是 kitchen 的 `detach` → `_copy_with` → `Params.clone` 時，改成回傳別名（和 PyTorch 本身 `detach` 的語意相同：不複製資料）；其他的 clone 照原本。載入結束時，把和這次從 slot 搬上去的是同一塊記憶體、位置也對得上的內部 tensor 記下來，下次卸載沒改過就交回 slot。
  - 部分卸載（`ModelPatcher.partially_unload`，一個模組一次地搬）：每個模組至少 4 MB 就各配一小塊 pinned。
  - 小於 1 MB 的 tensor（norm、bias、縮放）也放進 slot：原本每個都是一次同步的複製，數量多時（MiniMax H3 換三次提示詞約 7000 個）合計約 2 s。
- **slot 在模型回到 GPU 時也留著**：卸下過的大模型，pinned 的那塊一直佔著和它一樣大的主記憶體（pinned 的記憶體 Windows 不能換頁出去），模型被丟掉時才釋放。總量不超過主記憶體的 35%；超過、註冊失敗照上面原本的做法。
- 單獨量（300 個 13 MB，3.9 GB）：第一次卸載 0.8～1.4 s（含配置與註冊）、之後載入 0.31 s（12 GB/s；原本約 0.7 s）、沒改過的卸載約 0 s。
- MiniMax H3 的 image-to-video（608×800×73）連續換提示詞：pinned 的總量 21.7 GB（文字編碼器 14.6 GB、影片 VAE 4.8 GB、聲音 VAE 0.5 GB、DiT 部分卸載的模組 1.75 GB），ComfyUI 的私有記憶體和關掉時差不多（約 28 GB 對 27 GB），working set 多約 7 GB（pinned 的部分一直留在實體記憶體）。和只有大模型放 pinned 的時候（文字編碼器每次卸載仍複製、DiT 部分卸載與小的 tensor 照原本）比，同一時段換一次提示詞再快 3.8～5.2 s（例：64.8 → 59.6 s）；輸出逐位元相同。
- 環境變數 `FRANKEN_MODEL_PIN=0` 關掉這部分（只留預先觸碰）。控制面的 `model_move` 區段顯示 pinned 的量。

#### 主記憶體不夠時（2026-12-12）

- 要新配主記憶體之前（新的 pinned 塊、預先觸碰的目的地），先看可用的主記憶體：配完之後會低於餘量，這次就不 pin、也不預先觸碰，照 ComfyUI 原本的 `.to("cpu")`。
- 餘量：ComfyUI 的 RAM 餘量（`--cache-ram` 的第一個值，預設主記憶體的 10%、夾在 2～10 GB；可用量低於它時 ComfyUI 開始丟快取裡的模型），再夾在 6～9.6 GB：主記憶體小的機器（32 GB 時 ComfyUI 的餘量只有 3.2 GB）至少留 6 GB，大的至多留 9.6 GB。
- 已經有 slot 的照舊（沒改過的交回、改過的複製回去）：不用新的記憶體。
- 起因：可用的主記憶體只剩幾 GB 時，預先觸碰要等 Windows 換頁騰出實體頁（實測 4.85 GB 57 s，平常 14.6 GB 約 1 s），pinned 又讓這塊不能再被換出去。
- 可用的主記憶體：Windows 用 `GlobalMemoryStatusEx`（和 psutil 的 `available` 相同，一次約 1 µs；psutil 7.2 在 Windows 一次約 10 ms），其他平台用 ComfyUI 的 `virtual_memory_available`（另外看 cgroup 的上限）。
- 位元組不變。控制面的 `model_move` 區段顯示不夠的次數與那些搬移的量。

### 文字編碼器的顯存

ComfyUI 載入文字編碼器時，只有模型自帶 `memory_estimation_function` 才為編碼預留顯存，否則只留最低推論量（約 1.5 GB）。MiniMax H3 的文字編碼器（Qwen3-VL-32B 截到 50 層，NVFP4，約 14.6 GB）沒有；長提示詞加參考圖時，編碼可能超出顯存、被 Windows 換頁到系統記憶體。

- **記憶體估計**（預設開）：包住 `comfy.sd.CLIP.load_model`，對 MiniMax H3 的文字編碼器補上估計：1.8 ×（0.542 GB ＋ 302.8 KB × L ＋ 32.3 KB × P）。L 是編碼的 token 數（文字＋視覺），P 是視覺塔的 patch 數。係數是在 R9700 上量的（9 組輸入的 allocated 峰值，擬合誤差 ≤ 0.03 GB；乘 1.8 涵蓋 reserved）。注意力走 SDPA 的 memory-efficient 路徑，沒有 L² 項。自帶估計的模型照用它自己的。
- **串流**（預設關）：載入文字編碼器的那次 `load_models_gpu` 期間，卸載時保住常駐的擴散模型（和文字編碼器已在卡上的部分），先卸閒著的模型；決定能放多少在卡上時用 DXGI 的預算（有「顯存預算」時），不套 ComfyUI 在 AMD 上的 `MIN_WEIGHT_MEMORY_RATIO`；為編碼多留 1 GB（載入後 DXGI 的預算會少約 0.4 GB，部分載入另有暫存）。放不下的權重由 ComfyUI 原本的部分載入每次前向從主記憶體搬。擴散模型沒有常駐、或能常駐的量不到 1 GB 時照原本的做法。
- 數值不變：全部載入和各種部分載入的文字編碼輸出逐位元相同。
- 環境變數 `FRANKEN_TE_ESTIMATE=0` 關掉估計，`FRANKEN_TE_STREAM=1` 打開串流。控制面區段 `te_stream` 只有狀態（最近一次載入的 token 數、估計、保住了哪個模型、文字編碼器在卡上多少）。

實測（R9700，ComfyUI v0.46.4；MiniMax H3 ref2va 864×480×243、兩張參考圖、約 3000 字的提示詞，只換提示詞時，每種設定一輪）：編碼結束時 DXGI 預算還剩的量，不開 0.22 GB、只開估計 1.66 GB、估計＋串流 0.93 GB；輸出（影格、音訊）與每次的時間相同。

### SwiGLU 一趟算完（預設開）

ComfyUI 的 `comfy.ops.linear_input_act(linear, x, "swiglu")` 在權重沒有量化時走 `INPUT_ACT_EAGER["swiglu"]`：`gate, up = x.chunk(2, -1); silu(gate).mul_(up)`，兩個 kernel（silu 寫一份暫存，`mul_` 再讀回來）。MiniMax H3 的 DiT（每個區塊的 FFN）與影片 VAE 的解碼器都走這裡。

- 換掉 `INPUT_ACT_EAGER["swiglu"]`：bf16／f16、在 GPU、連續、最後一維是 16 的倍數、不需要梯度時走 frankenstein-kernels 的 `swiglu`（一個 kernel，讀 gate、up 各一次、寫一次），中間的 silu 照 PyTorch 捨入，結果**逐位元相同**；其他情況呼叫原本的函式。kernel 第一次用到時才載入，不是 gfx1201 時之後都走原本的函式。
- 直接引用 `comfy.ops._swiglu_eager` 的程式（例如 ming_image 的 MoE）不經過這裡；量化權重（comfy-kitchen 的 `linear_input_act`）本來就不經過這裡。
- 預設開；環境變數 `FRANKEN_SWIGLU=0` 不裝。控制面區段 `swiglu` 只有狀態（走 kernel 與走原本函式的次數）。

實測（R9700，MiniMax H3 768×1344×124）：一次 SwiGLU 9.24 → 5.34 ms（DiT，bf16）、1.01 → 0.63 ms（影片 VAE，f16）。

### MiniMax H3 的 adaLN 合成 kernel（預設開）

ComfyUI 的 `comfy.ldm.minimax.model.DiTBlock.forward` 每層做兩次 `RMSNorm` 後的調變（每個 segment `mul_(1 ＋ scale)`、`add_(shift)`）與兩次閘門殘差（每個 segment `addcmul_(out, gate)`）；調變向量是 f32，每個 segment 每次先轉成 bf16。norm 另寫一份結果、調變與閘門各讀寫一趟，加上一層十幾個轉型的小 kernel。

- 換掉 `DiTBlock.forward`，同樣的步驟改成三個 kernel（frankenstein-kernels 的 `adaln`）：norm1＋調變（讀 x、寫 h）、閘門＋norm2＋調變（讀 x 與注意力的輸出，寫 x 與 h）、閘門（讀 x 與 MLP 的輸出，寫 x）。調變向量直接讀 f32、在 kernel 裡轉成 bf16。
- RMSNorm 照 PyTorch 的 `_fused_rms_norm`（ROCm 上一列 256 個執行緒）的歸約順序與 `rsqrt`，其他照 PyTorch 的逐元素運算捨入，結果**逐位元相同**。
- 接不下的情況那一步走原本的函式：segment 的 row 是 tensor（每個 token 的時間步不同）、x 不是 bf16 或不連續、norm 的 weight 不是 bf16、寬度不是 4 的倍數或大於 8192 等。norm 的 weight 照 `comfy.ops` 的 RMSNorm 取（要轉型或有 weight_function 時經 `cast_weight`）。
- 載入時比對 ComfyUI 的 `DiTBlock.forward`、`_mod_row`、`_mod_scale_shift`、`_mod_gate` 的原始碼（去掉註解與空白），和認得的版本（v0.47.3、v0.48.0）都不同就不裝。v0.48.0 起 token 超過 `MLP_CHUNK_TOKENS`（8192）時 MLP 分兩半算、結果寫回 h（fc1 的暫存減半）；認得的是這版時照做，結果和 ComfyUI 逐位元相同。分兩半時，MLP 的 Linear 的類別有 `franken_weight_reuse`（ComfyUI-Frankenstein-GGUF 的 GGUF Linear）就開它的範圍：GGUF 的權重每次呼叫都要反量化（＋LoRA），範圍內兩半共用一次的結果（逐位元相同）。上游的寫法每半各準備一次，MiniMax H3（GGUF＋LoRA）608×800×73 每步 5.688 → 6.144 s/it；開範圍後 5.783 s/it。
- 預設開；環境變數 `FRANKEN_ADALN=0` 不裝。控制面區段 `adaln` 只有狀態（全部走 kernel 的區塊數、有一步走原本函式的區塊數與原因）。

實測（R9700，MiniMax H3 768×1344×124 的一層，微基準）：norm1＋調變 4.0 → 1.4 ms、閘門＋norm2＋調變 6.0 → 2.9 ms、閘門 2.05 → 2.04 ms。

### MiniMax H3 的稀疏注意力：GGUF 的 qkv 權重只準備一次（預設開）

ComfyUI 的「Model Sparse Attention」節點（`comfy_extras/nodes_sparse_attention.py`，v0.48.0 起）在 MiniMax H3 上把 qkv 的投影分成每 4096 列一段（`PRODUCER_CHUNK`），每段呼叫一次 `attn.qkv_proj`，直接寫進 comfy-kitchen 稀疏注意力 kernel 的 int8 載體。GGUF 的 Linear 每次呼叫都反量化（＋LoRA），所以 768×1344×124（37,823 列）每個區塊要準備 10 次。

- 包住 `h3_sparse_attention`：`qkv_proj` 的類別有 `franken_weight_reuse`（ComfyUI-Frankenstein-GGUF 的 GGUF Linear）時，執行期間開它的範圍，各段共用一次準備好的權重（同一個 tensor），結果**逐位元相同**。權重不是 GGUF 時照原本。
- 多佔的顯存：準備好的 qkv 權重（H3 的 bf16 約 0.23 GB）留到函式結束；稀疏的路徑本來就不建完整的 Q、K、V（bf16 約 1.6 GB）。
- ComfyUI 以檔案路徑當名稱把 `comfy_extras` 的模組放進 `sys.modules`；載入時找出定義 `h3_sparse_attention` 的模組，比對它的原始碼（去掉註解與空白），和認得的版本（v0.48.0）不同就不裝。節點的區塊替換在執行時才從模組取這個函式，所以換掉模組的屬性就生效。
- 預設開；環境變數 `FRANKEN_SPARSE_REUSE=0` 不裝。控制面區段 `sparse_reuse` 只有狀態（開了範圍與沒開的呼叫次數）。

實測（R9700，MiniMax H3 Q5_1＋LoRA，768×1344×124、8 步，spark-attn 保留 20%）：全程稀疏時每步 22.34 → 19.93 s（−10.8%）；前 2 步不稀疏時第 1～7 步合計 170.6 → 155.5 s（−8.9%）。影格與音訊和不裝時逐位元相同。

### MiniMax H3 影片 VAE：解碼的影格非同步搬回主記憶體（預設開）

ComfyUI 的 MiniMax H3 影片 VAE（`comfy/ldm/minimax/vae.py` 的 `MiniMaxH3VideoVAE.decode_temporal`）分時間區段解碼，每段解完就把 f32 的影格寫進主記憶體裡的輸出 buffer（864×480 一段 17 格約 85 MB）。這是同步的複製：CPU 等它做完才排下一段的 kernel，GPU 在複製與 CPU 排下一段的這段時間閒著。

- 換掉 `decode_temporal`（它的複本，只改寫影格的那一步）：輸出 buffer 在主記憶體時，每段先非同步複製到 pinned 的暫存（兩塊輪流用）、記一個 event、flush（Windows 的 PAL 後端才做），接著就去排下一段；暫存要再用、或解碼結束時才等那個 event，在 CPU 上把暫存搬進輸出 buffer。影格**逐位元相同**。
- 多用的主記憶體是兩塊 pinned 暫存（一段的大小，864×480 約 170 MB），解碼結束就放掉。輸出 buffer 在 GPU 上、或配不到 pinned 記憶體時照原本。解碼中途出錯時等 GPU 做完再丟出例外。
- 載入時比對 `decode_temporal` 的原始碼（去掉註解與空白），和認得的版本（v0.48.0）不同就不裝。
- 預設開；環境變數 `FRANKEN_VAE_ASYNC_OUT=0` 不裝。控制面區段 `vae_out` 只有狀態（解碼的次數、非同步與同步搬的段數）。

實測（R9700，MiniMax H3 864×480×243，取樣 1 步，每種設定一個 session，量第二次）：VAE 解碼 22.69 → 21.29 s（−6.2%；同時打開了 ComfyUI-Frankenstein-Kitchen 的 RMSNorm＋RoPE 向量版，微基準估其中約 0.5 s），影片逐位元相同。

### sigma 一律在 CPU 上算（預設開）

ComfyUI 的 KSampler 在取樣前用模型身上的 `model_sampling` 算 sigma，所以在模型所在的裝置上算：程序裡第一次跑時模型還在 CPU（算完 sigma 才載到 GPU），之後模型常駐 GPU 就在 GPU 上算。`normal`、`sgm_uniform` 排程經 `model_sampling.sigma()`（`log_sigmas` 插值後取 `exp`），CPU 與 GPU 的 `exp` 有些值差 1 ulp，所以同一個種子第一次和之後的輸出不同（SDXL 20 步差在第 1、3 步）。

- 換掉 `comfy.samplers.calculate_sigmas`：`model_sampling` 有不在 CPU 上的 tensor 時，做一份淺複本、tensor 換成 CPU 上的複本，用它算；原本的子模組不動。已經都在 CPU 上就原樣呼叫。所以第二次起和第一次相同，第一次和不裝時相同。
- 涵蓋經 `calculate_sigmas` 的路徑：KSampler、KSamplerAdvanced、BasicScheduler，以及其他插件登記進 `SCHEDULER_HANDLERS` 的排程。不涵蓋：SDTurboScheduler（直接呼叫 `model_sampling.sigma()`）、`percent_to_sigma`（ControlNet、條件的時間範圍）。
- 會改變第二次起的輸出（改成和第一次相同）。2026-12-09 起預設開，環境變數 `FRANKEN_SIGMA_CPU=0` 關掉。控制面區段 `sigma_cpu` 只有狀態（呼叫幾次、幾次用 CPU 的複本算）。

在 R9700 上，不裝時 `normal`、`sgm_uniform` 的 sigma 在 CPU 與 GPU 上不同的有 `ModelSamplingDiscrete`（SDXL、SD1.5）與 `ModelSamplingContinuousEDM`（SVD）；flow 類（SD3、Flux）與 Stable Cascade 相同。`karras`、`simple`、`beta`、`exponential`、`ddim_uniform` 都相同。

## 需求

- ComfyUI（測試用的是 v0.48.0；v0.47.3 也可以）。Wan VACE 的跳過用到 ComfyUI 的 `comfy.ldm.wan.model.VaceWanModel`。
- 注意力 kernel：gfx1201（R9700）、ROCm 版的 PyTorch（測試用的是 `2.15.0+rocm10.1.0`）。kernel 在 `frankenstein_core/`（frankenstein-kernels 的複本）。
- 全域設定與網頁：ComfyUI-Frankenstein（選用）。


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
| frankenstein-wmma（`frankenstein_core/bin/frank_v2*.co`） | `f11bb7ffd6f32ed2c7975e2d21db6fab13940ccf` |

## 安裝與設定

- 放進 ComfyUI 的 `custom_nodes`。
- 環境變數（載入時讀一次）：`FRANKEN_VACE_SKIP=0` 關掉 Wan VACE 的跳過；`FRANKEN_ATTN=0` 不裝注意力的轉接；`FRANKEN_VRAM_BUDGET=0` 關掉顯存預算；`FRANKEN_MODEL_MOVE=0` 關掉卸載模型的預先觸碰（連同 pinned）；`FRANKEN_MODEL_PIN=0` 只關掉 pinned；`FRANKEN_TE_ESTIMATE=0` 關掉文字編碼器的記憶體估計；`FRANKEN_TE_STREAM=1` 打開文字編碼器的串流；`FRANKEN_SIGMA_CPU=0` 關掉 sigma 一律在 CPU 上算；`FRANKEN_SWIGLU=0` 不裝 SwiGLU 的 kernel；`FRANKEN_ADALN=0` 不裝 adaLN 的 kernel；`FRANKEN_SPARSE_REUSE=0` 不裝稀疏注意力的權重重用；`FRANKEN_VAE_ASYNC_OUT=0` 不裝影片 VAE 的非同步搬回。
- 節點：
  - 「Frankenstein: VACE always computed (A/B)」：量測用，接了它的模型在取樣時照算 Wan 的 VACE 區塊。
  - 「Frankenstein: attention kernel」：接了它的模型照節點的設定（`kernel`＝off：強制用 PyTorch；`amd_ck_int8`：AMD 的 INT8 注意力；範圍的選項）；沒接的照預設（長的自注意力走自寫的 kernel）。
  - 節點的類別名稱（`FrankenVaceCompute`、`FrankenAttention`）和拆出來之前相同，舊的工作流照用。

## 測試

```
python -B tests\test_vace.py --comfy <ComfyUI 的目錄>
python -B tests\test_attn.py
python -B tests\test_vram_budget.py
python -B tests\test_te_stream.py
python -B tests\test_model_move.py [--bench]
python -B tests\test_sigma_cpu.py --comfy <ComfyUI 的目錄>
python -B tests\test_swiglu.py --comfy <ComfyUI 的目錄>
python -B tests\test_adaln.py --comfy <ComfyUI 的目錄>
python -B tests\test_sparse_reuse.py --comfy <ComfyUI 的目錄>
python -B tests\test_vae_out.py --comfy <ComfyUI 的目錄>
```

- `test_vace.py`：CPU 上的小模型，跳過和照算逐位元相同。
- `test_attn.py`：注意力的轉接（什麼時候走 kernel、什麼時候照原本的函式，`amd_ck_int8` 時改呼叫 AMD 的 INT8 注意力）、計數器、全域設定插入節點、區段的欄位；不用 GPU。kernel 本身的正確性在 frankenstein-kernels 的 `tests/test_attention.py`；區段經過控制面的行為在 ComfyUI-Frankenstein 的 `tests/test_control.py`。
- `test_attn_amd.py`（GPU，`--comfy <ComfyUI 的目錄>`）：`amd_ck_int8` 在範圍內的呼叫和 ComfyUI 的 `attention_comfy_kitchen_int8`（`--use-ck-attention` 用的函式）逐位元相同（Wan、MiniMax H3 的排列，bf16／f16，交叉注意力、head dim 64），範圍外照原本的函式。
- `test_vram_budget.py`：只在 `free_memory` 期間改空閒顯存、其他時候不變；配接器的選法（PCI 位址、顯存大小、分不出來時不裝）；不用 GPU（有 DXGI 時印出對到的配接器與讀到的數字）。
- `test_te_stream.py`：估計式、什麼時候保住擴散模型、載入期間的設定與結束後的還原、兩個都關時和原本相同；用假的 `model_management`，不用 GPU、不用 ComfyUI。
- `test_model_move.py`：卸載期間的 GPU→CPU 和原本的 `t.to("cpu")` 逐位元、外觀相同（各種 dtype、大小、參數寫法、Module.to、kitchen 的 `QuantizedTensor`），範圍外完全是原本的；pinned：卸載、載入逐位元相同，沒改過的不複製、改過的複製，每次換新參數物件時用回同一個 slot，inference mode 裡依 `backup` 決定，各自的 storage，模型丟掉後釋放；kitchen 的 `QuantizedTensor`（detach 時的別名、載入後記下內部 tensor、範圍裡其他的 clone 照樣複製）、只在 Python 層的子類別（GGMLTensor 的寫法：類別與屬性不變、部分卸載每個模組一小塊、套 LoRA 的路徑）；主記憶體不夠時（可用量換成假的值）新的模型不 pin、不預先觸碰、和原本的 `.to("cpu")` 相同，已有的 slot 照舊，餘量照 ComfyUI 的設定、夾在 6～9.6 GB；要 GPU。`--bench` 量整個模組的卸載與 pinned 的搬移。
- `test_sigma_cpu.py`：ComfyUI 的幾種 `model_sampling`（SDXL、SD1.5、SD3、Flux、SVD、Stable Cascade）放在 GPU 上，換掉後的 `calculate_sigmas` 在所有內建排程都和放在 CPU 上時原本的結果逐位元相同；原本的子模組留在 GPU、內容不變；KSampler、BasicScheduler 經過它；已經在 CPU 上時原樣呼叫；要 GPU（顯存只用幾 KB）。
- `test_swiglu.py`：裝上後 `comfy.ops` 的 SwiGLU（DiT、VAE 的形狀，bf16／f16）走 kernel、和原本逐位元相同；CPU、f32、不連續、寬度不合、需要梯度的輸入照原本的函式（梯度照常）；`uninstall()` 還原；要 GPU。kernel 本身的逐位元比對在 frankenstein-kernels 的 `tests/test_swiglu.py`。
- `test_adaln.py`：裝上後 MiniMax H3 的 `DiTBlock` 和原本逐位元相同（調變向量 f32 與 bf16、寬度 512 與 5376、3 段）；segment 的 row 是 tensor、f16 的 x 走原本的路徑（結果相同）；ComfyUI 的原始碼不同時不裝；`uninstall()` 還原；要 GPU。kernel 本身的逐位元比對在 frankenstein-kernels 的 `tests/test_adaln.py`。
- `test_sparse_reuse.py`：認得的 ComfyUI 版本才裝；換掉模組的 `h3_sparse_attention` 後節點的區塊替換會用到它；`qkv_proj` 的類別有 `franken_weight_reuse` 時開一次範圍（例外時也會關），沒有時照原本；原始碼不同時不裝；`uninstall()` 還原。不跑 kernel，但要能 import ComfyUI 與 comfy-kitchen。逐位元相同的檢查是實機的工作流（上面的實測）。
- `test_vae_out.py`：認得的 ComfyUI 版本才裝；用 ComfyUI 的 `MiniMaxH3VideoVAE`（不載入權重）加一個在 GPU 上故意算慢的假解碼器，換掉的 `decode_temporal` 和原本的輸出逐位元相同（時間切段的各種長度、有沒有 `token_drop`、batch 1／2），輸出 buffer 沒有留下沒寫到的格；輸出 buffer 在 GPU 時照原本；解碼中途出錯時照樣丟出例外、之後再解碼照常；原始碼不同時不裝；`uninstall()` 還原；要 GPU。實機的檢查是 H3 的工作流（上面的實測）。

## 目錄

| 路徑 | 內容 |
|---|---|
| `__init__.py` | ComfyUI 的進入點：安裝補丁、註冊節點與控制面的區段 |
| `frankenstein_comfy/` | `vace_skip.py`（Wan VACE 的跳過）、`attn_kernel.py`（注意力的轉接、節點的 wrapper、它的區段）、`vram_budget.py`（顯存預算）、`model_move.py`（卸載模型的預先觸碰、pinned 主記憶體）、`te_stream.py`（文字編碼器的顯存）、`sigma_cpu.py`（sigma 一律在 CPU 上算）、`swiglu.py`（SwiGLU 一趟算完）、`adaln.py`（MiniMax H3 的 adaLN）、`sparse_reuse.py`（MiniMax H3 稀疏注意力的權重重用）、`vae_out.py`（MiniMax H3 影片 VAE 的非同步搬回）、`control.py`（向控制面註冊區段用的登記處與插入節點的工具） |
| `frankenstein_core/` | frankenstein-kernels 的複本（`VENDOR.txt` 記錄來源 commit；不要直接改） |
| `third_party/` | 複本裡第三方檔案的授權 |
| `LICENSES/` | `Apache-2.0.txt`：`frankenstein_core/` 的授權全文 |
| `tests/` | 檢查 |

## 授權

- 本 repo：GNU General Public License v3.0 only（`LICENSE`），和 ComfyUI 相同；下面的目錄除外。
- `frankenstein_core/`：frankenstein-kernels（Apache-2.0，`LICENSES/Apache-2.0.txt`）的複本；其中 `bin/frank_v2*.co` 來自 frankenstein-wmma（MIT，`third_party/frankenstein-wmma/LICENSE`）。
- 2026-12-07 從 ComfyUI-Frankenstein（當時 Apache-2.0）拆出：patch ComfyUI 的程式比照 ComfyUI 的授權。
