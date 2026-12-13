# patches\rocm-10.1.0: hotfixes to AMD's libraries themselves

> This document was written by Claude (AI), 2026-12-07.

- Target: hipBLASLt in rocm-libraries `39d8d603` (`projects\hipblaslt`). Only `libhipblaslt.dll` is rebuilt; the toolchain settings follow TheRock.
- `H0001-hipblaslt-getAllSolutions-order.patch`: a backport of upstream ROCm/rocm-libraries#11340; the fallback `getAllSolutions` sorts the solutions by their index.

## Build environment

These are only the versions and environment we built with; following this list does not guarantee a reproducible build.

| Item | Version |
|---|---|
| Source | `projects/hipblaslt` of ROCm/rocm-libraries `39d8d60365d2272a5366f76ccb3bfba24b219eaf` |
| Toolchain | Settings as in ROCm/TheRock `54a3311333df883a5f17b1570926c74531d9716b`; ROCm 10.1.0's clang |
| Other dependencies | msgpack-cxx 7.0.0 (headers only), zlib 1.3.2 (static library) |
| Output | `libhipblaslt.dll` (replaces the file of the same name in `rocm-sdk-libraries` 10.1.0) |

## License

This patch changes hipBLASLt's source code, so it is under hipBLASLt's license: **MIT**; the full text and copyright notice are in `LICENSE-hipBLASLt.md` (hipBLASLt's `LICENSE.md`, copied as is). Changes to upstream code always follow upstream's license.

The patch file is a plain diff for `git apply`, so the license is stated in this directory rather than added to the patch file.
