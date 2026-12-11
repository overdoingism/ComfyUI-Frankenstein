# patches\rocm-10.1.0：AMD 函式庫本身的 hotfix

> 本文件由 Claude（AI）撰寫，2026-12-07。

- 對象：rocm-libraries `39d8d603` 的 hipBLASLt（`projects\hipblaslt`）。只重編 `libhipblaslt.dll`，工具鏈的設定照 TheRock。
- `H0001-hipblaslt-getAllSolutions-order.patch`：上游 ROCm/rocm-libraries#11340 的 backport，後備的 `getAllSolutions` 依解的編號排序。

## 建置環境

只記錄我們建置時用的版本與環境；照這份清單不保證能重現建置。

| 項目 | 版本 |
|---|---|
| 原始碼 | ROCm/rocm-libraries `39d8d60365d2272a5366f76ccb3bfba24b219eaf` 的 `projects/hipblaslt` |
| 工具鏈 | 照 ROCm/TheRock `54a3311333df883a5f17b1570926c74531d9716b` 的設定；ROCm 10.1.0 的 clang |
| 其他相依 | msgpack-cxx 7.0.0（只有標頭）、zlib 1.3.2（靜態庫） |
| 輸出 | `libhipblaslt.dll`（換掉 `rocm-sdk-libraries` 10.1.0 裡的同名檔） |

## 授權

這個 patch 改的是 hipBLASLt 的原始碼，授權比照 hipBLASLt：**MIT**，全文與著作權聲明在 `LICENSE-hipBLASLt.md`（hipBLASLt 的 `LICENSE.md`，原樣複製）。改上游的程式碼，授權一律比照上游。

patch 檔本身是給 `git apply` 用的純 diff，所以授權標在這個目錄，不加進 patch 檔。
