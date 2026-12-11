# patches\2.15.0：PyTorch 本體的 patch

> 本文件由 Claude（AI）撰寫，2026-12-07（2026-12-10 補上後兩個 patch）。

- 對象：ROCm/pytorch `40e7d0d1`（TheRock 的 HIPIFY commit `bb6167df`）。
- `P0-hipblaslt-scale-probe-windows.patch`：`cmake\public\LoadHIP.cmake`，hipBLASLt 縮放模式的偵測在 Windows 也做（`_scaled_mm` 的逐列縮放）。
- `P2-franken-blt-f32.patch`：`aten\src\ATen\hip\HIPBlas.cpp`，fp32 GEMM 依固定的優先清單選解（`FRANKEN_BLT_F32=1` 開）。
- `P2-franken-blt-lowp.patch`（套在 `P2-franken-blt-f32.patch` 之後）：同一個檔，bf16 GEMM 在列出的形狀換成輸出逐位元相同、較快的解（`FRANKEN_BLT_LOWP=1` 開）。
- `P6-franken-miopen-ws.patch`：`aten\src\ATen\native\miopen\Conv_miopen.cpp`，MIOpen Find 的 workspace（`FRANKEN_MIOPEN_WS=1` 開）。

開關在 wheel 本身都是預設關（環境變數沒設＝關），程序裡第一次用到時讀一次。

## 建置環境

只記錄我們建置時用的版本與環境；照這份清單不保證能重現建置。

| 項目 | 版本 |
|---|---|
| 原始碼 | ROCm/pytorch `release/2.15` 的 `40e7d0d13b7e4f9fc80b1d4876ed1400d16eb694`，submodule 照該 commit |
| 建置腳本 | ROCm/TheRock `54a3311333df883a5f17b1570926c74531d9716b` 的 `external-builds/pytorch`（`pytorch_torch_repo.py checkout` 產生 HIPIFY 的 commit `bb6167dfd39b59718a62482b57a5ffd0e66351e1`，patch 對的是它；`build_prod_wheels.py` 編 wheel） |
| ROCm | 10.1.0（`rocm-sdk-devel` 的 `clang-cl`，clang 24.0.0） |
| MSVC／Windows SDK | 14.44（VS 的 v143 工具組）／10.0.26100 |
| Python／CMake／Ninja | 3.13.15／4.3.2／1.13.2 |
| 其他相依 | libuv 1.47.0；AOTriton 只編 gfx1201 |
| 輸出 | `torch-2.15.0+rocm10.1.0-cp313-cp313-win_amd64.whl`（整包、不拆 kpack） |

## 授權

這些 patch 改的是 PyTorch 的原始碼，授權比照 PyTorch：**BSD-3-Clause**，全文與著作權聲明在 `LICENSE-PyTorch.txt`（PyTorch 的 `LICENSE`，原樣複製）。改上游的程式碼，授權一律比照上游。

patch 檔本身是給 `git apply` 用的純 diff，所以授權標在這個目錄，不加進 patch 檔。
