# ComfyUI-Frankenstein

> 本文件與本 repo 的程式由 Claude（AI）撰寫。

給 **AMD Radeon AI PRO R9700（gfx1201，RDNA4）／Windows／ROCm** 上的 ComfyUI 用的控制面與預先載入。

- **控制面**：和 ComfyUI 同一個埠的 `/frankenstein/` 網頁與 HTTP API、ComfyUI 側邊欄的 Frankenstein 面板。人和 AI 代理用同一份全域設定；其他 Frankenstein 插件（ComfyUI-Frankenstein-Patches 的注意力 kernel、ComfyUI-Frankenstein-GGUF 的全域量化 Linear…）向它註冊自己的設定與狀態。
- **預先載入**：啟動後在背景預先載入卷積用的庫，第一個工作流的第一個卷積不用再等。

ComfyUI 本體的補丁（Wan VACE 的跳過、注意力 kernel、顯存預算、卸載模型、文字編碼器的顯存、sigma 一律在 CPU 上算）2026-12-07 搬到 ComfyUI-Frankenstein-Patches：patch ComfyUI 的程式和 ComfyUI 用同一個授權（GPL-3.0-only），本 repo 留 Apache-2.0。

相關的 repo：

| repo | 內容 | 授權 |
|---|---|---|
| ComfyUI-Frankenstein（本 repo） | 控制面；預先載入 | Apache-2.0 |
| ComfyUI-Frankenstein-Patches | ComfyUI 本體的補丁與它們的節點 | GPL-3.0-only |
| ComfyUI-Frankenstein-GGUF | ComfyUI-GGUF 的 fork：GGUF 原生反量化、量化 Linear（fp8／int8）、LoRA | Apache-2.0 |
| ComfyUI-Frankenstein-Kitchen | comfy-kitchen 的後端 | Apache-2.0 |
| frankenstein-kernels | HIP kernel 與 Python 介面（不是 ComfyUI 插件；插件各放一份複本） | Apache-2.0 |

## 內容

| 功能 | 數值 | 預設 |
|---|---|---|
| 預先載入：伺服器開始時在背景載入 MIOpen 的 CK 分組卷積庫、做 rocBLAS 的小 GEMM | 只是提早做，結果不變 | 開 |
| 控制面（`/frankenstein/`） | 本身不改數值 | 一直在；各區段的預設由註冊的插件決定 |

### 控制面：網頁與 HTTP API

設定只有一份，人和 AI 代理可以同時用：

- 網頁：`http://<ComfyUI 的位址>/frankenstein/`（各區段的設定、狀態、API 範例；每 3 秒更新）。
- ComfyUI 側邊欄的 Frankenstein 面板（閃電圖示）。
- HTTP API（和 ComfyUI 同一個埠；ComfyUI 也會掛一份在 `/api/frankenstein/...`）：

```
curl http://127.0.0.1:8188/frankenstein/api/settings
curl -X POST http://127.0.0.1:8188/frankenstein/api/settings -H "Content-Type: application/json" \
     -d '{"quant_linear": {"format": "fp8", "attention": "keep q,k"}}'
curl http://127.0.0.1:8188/frankenstein/api/status
```

| 方法與路徑 | 內容 |
|---|---|
| `GET /frankenstein/api/settings` | `{"settings": {區段: {key: value}}, "choices": {區段: {key: [選項]}}}`（已註冊、有設定欄位的區段） |
| `POST /frankenstein/api/settings` | 部分設定（只給要改的欄位）；值不合法時回 400，設定不變 |
| `GET /frankenstein/api/status` | `settings`、`choices`、`sections`（每個區段的標題、欄位、狀態）、`features`（各區段回報的開關合併）、`last_queued`（最近一次送出的工作流：時間、prompt id、來源、是否單次不套用、每個區段的處理結果） |

- 設定在工作流送出（排進佇列）時套用：每個送進來的工作流（網頁、comfy-mcp、腳本都一樣）交給各區段處理。已經排著的工作不會因為中途改設定而變。
- 單次不套用：`/prompt` 的 body 加 `"extra_data": {"frankenstein": {"global": false}}`（量測腳本用），這時不交給任何區段。
- 設定存在 ComfyUI 使用者目錄的 `frankenstein.json`。檔案裡有、但目前沒註冊的區段原樣保留；值不合法的用預設值。
- 和 ComfyUI 自己的 API 一樣沒有登入：ComfyUI 開放給區網（`--listen`）時，區網上的人也能改這個設定。

目前註冊的區段：

| 區段 | 插件 | 設定 |
|---|---|---|
| `quant_linear` | ComfyUI-Frankenstein-GGUF | `format`（off／fp8／int8，預設 off）、`attention`（quantize／keep q,k／keep q,k,v,o／keep o，預設 keep o）、`rotation`（off／128／256，預設 128） |
| `lora_act` | ComfyUI-Frankenstein-GGUF | `lora`（merged into weights／on activations，預設 merged into weights） |
| `lora_bf16` | ComfyUI-Frankenstein-GGUF | `up_down`（f32／bf16/f16 inputs，預設 bf16/f16 inputs） |
| `gguf_dequant` | ComfyUI-Frankenstein-GGUF | （只有狀態） |
| `attention` | ComfyUI-Frankenstein-Patches | `kernel`（off／on，預設 on）、`head_dim_64`（off／on）、`cross_attention`（off／on），範圍的兩個預設 off；`p_precision`（f16／f16_offset／bf16_trunc，預設 f16_offset） |
| `kitchen_backend` | ComfyUI-Frankenstein-Kitchen | （只有狀態） |
| `vram_budget`、`model_move`、`te_stream`、`sigma_cpu`、`wan_vace` | ComfyUI-Frankenstein-Patches | （只有狀態） |
| `prewarm` | 本 repo | （只有狀態：每一步花了多久） |

### 給其他插件：註冊區段

共用的登記處是 `sys.modules["frankenstein_registry"]`（誰先載入誰建立，只放資料；不必 import 本插件，載入順序不影響）。區段放在它的 `SECTIONS`：

```python
import sys, types
reg = sys.modules.get("frankenstein_registry")
if reg is None:
    reg = types.ModuleType("frankenstein_registry")
    reg.SECTIONS = {}
    sys.modules["frankenstein_registry"] = reg
reg.SECTIONS["my_feature"] = {
    "title": "My feature", "order": 40, "plugin": "MyPlugin", "note": "…",
    "fields": [{"key": "mode", "label": "Mode", "choices": ["off", "on"], "default": "off"}],
    "on_prompt": on_prompt,    # (prompt, settings, info) -> {"result": "...", "rows": [[label, text]], ...}
    "status": status,          # () -> {"features": {name: bool}, "rows": [[label, text]], ...}
}
```

- `fields` 可以是空的（只有狀態）。控制面檢查值是否在 `choices` 裡、存檔、在網頁與側邊欄畫出下拉選單。
- `on_prompt` 收到 API 格式的 prompt（可以就地修改）、這個區段的有效設定、`info`（`prompt_id`、`extra_data`）。出錯時控制面還原它對 prompt 的修改、log 例外，其他區段照常。
- `status` 的 `rows` 顯示在網頁上，`features` 合併到狀態 API 的 `features`，其他欄位照樣放進 `sections.<名稱>.status`。

### 預先載入

每個程序第一次用到 MIOpen 的卷積時有兩段固定的成本，都落在第一個用到卷積的節點裡：

- MIOpen 建第一個 handle 時載入 CK 分組卷積庫（`MIOpenCKGroupedConv_<arch>`）。Windows 上 gfx1201 約 11 s：HIP 在載入這個 DLL 時把裡面的 code object 全部載到 GPU 上。
- MIOpen 的 GEMM 解法經 rocBLAS → hipBLASLt，fp32 的 strided batched NN、NT 第一次呼叫各約 2 s。

做法：

- ComfyUI 的伺服器開始時（自訂節點都載入完之後）開一個背景執行緒：先載入同一個 CK 庫（之後 MIOpen 載入時拿到的就是已載入的模組），再用自己的 rocBLAS handle 做兩個 64×64 的 fp32 strided batched GEMM（NN、NT）。
- 只是提早做，運算的結果不變。工作流在預先載入完成前就用到卷積時，MIOpen 的載入會等這邊做完，不會重做。
- MIOpen 沒有開（ComfyUI 在 AMD 上預設關，`COMFYUI_ENABLE_MIOPEN=1` 才開）時不做。
- 注意：Windows 載入 DLL 期間持有 loader lock，這約 11 s 裡別的執行緒要建新執行緒或載入 DLL 都會等它做完；GPU 的運算不受影響。
  - 網頁：aiohttp 送檔案時用 asyncio 的預設 executor，第一個請求要建 executor 的執行緒，所以伺服器剛開始時打開的第一頁會等到載入完（約 11.5 s）。2026-12-06 起載入前先把 8 個 executor 執行緒建好，之後的請求拿閒著的執行緒。
- 環境變數 `FRANKEN_PREWARM=0` 關掉。控制面區段 `prewarm` 只有狀態（每一步花了多久）。

實測（R9700，ComfyUI v0.46.4；全新程序第一次跑 MiniMax H3 608×800×73，每種設定一輪）：音訊 VAE 解碼節點 21.7 → 6.2 s，輸出（影格、音訊）和不預先載入時逐位元相同；同一個程序接著跑的 Wan、SDXL 也相同。

## 需求

- ComfyUI（測試用的是 v0.48.0）。控制面本身不需要 GPU。
- 預先載入：ROCm 版的 PyTorch（`rocm_sdk` 的 MIOpen、rocBLAS），ComfyUI 要打開 MIOpen（`COMFYUI_ENABLE_MIOPEN=1`）。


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

## 安裝與設定

- 放進 ComfyUI 的 `custom_nodes`。
- 環境變數（載入時讀一次）：`FRANKEN_PREWARM=0` 關掉預先載入。ComfyUI 本體的補丁的環境變數見 ComfyUI-Frankenstein-Patches。
- 本插件沒有節點（2026-12-07 之前的「Frankenstein: VACE always computed (A/B)」、「Frankenstein: attention kernel」搬到 ComfyUI-Frankenstein-Patches，類別名稱不變）。

## 測試

```
python -B tests\test_control.py [--workflows <API 格式工作流的目錄>] [--gguf-repo <ComfyUI-Frankenstein-GGUF 的目錄>] [--patches-repo <ComfyUI-Frankenstein-Patches 的目錄>]
python -B tests\test_prewarm.py
```

- `test_control.py`：控制面（設定、送出工作流的處理、狀態、HTTP API），不用 GPU、不用 ComfyUI；有 ComfyUI-Frankenstein-GGUF、ComfyUI-Frankenstein-Patches 時另外檢查它們的區段經過控制面的行為（預設找和本 repo 並排的目錄）。
- `test_prewarm.py`：預先載入的兩步都完成；有沒有預先載入，兩個全新程序的 MIOpen 卷積（經 rocBLAS）結果逐位元相同；要 GPU（MIOpen 的快取放在暫存目錄）。

## 目錄

| 路徑 | 內容 |
|---|---|
| `__init__.py` | ComfyUI 的進入點：預先載入、啟動控制面 |
| `frankenstein_comfy/` | `control.py`（控制面：登記處、設定、送出工作流時的處理、狀態）、`web_api.py`＋`page.html`（`/frankenstein/` 的網頁與 HTTP API）、`prewarm.py`（預先載入） |
| `web/js/frankenstein.js` | ComfyUI 側邊欄的 Frankenstein 面板 |
| `tests/` | 檢查 |

## 授權

- Apache License 2.0（`LICENSE`）。
- 2026-12-02 把 GGUF 的部分拆成 ComfyUI-Frankenstein-GGUF、kernel 拆成 frankenstein-kernels。
- 2026-12-07 把 patch ComfyUI 的程式拆成 ComfyUI-Frankenstein-Patches（GPL-3.0-only，和 ComfyUI 相同）。
