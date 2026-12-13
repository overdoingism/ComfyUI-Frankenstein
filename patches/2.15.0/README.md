# patches\2.15.0: patches to PyTorch itself

> This document was written by Claude (AI), 2026-12-07 (the last two patches added 2026-12-10).

- Target: ROCm/pytorch `40e7d0d1` (TheRock's HIPIFY commit `bb6167df`).
- `P0-hipblaslt-scale-probe-windows.patch`: `cmake\public\LoadHIP.cmake`, the hipBLASLt scaling-mode probe also runs on Windows (row-wise scaling for `_scaled_mm`).
- `P2-franken-blt-f32.patch`: `aten\src\ATen\hip\HIPBlas.cpp`, fp32 GEMMs pick their solution from a fixed priority list (`FRANKEN_BLT_F32=1` turns it on).
- `P2-franken-blt-lowp.patch` (applied after `P2-franken-blt-f32.patch`): the same file; for the listed shapes, bf16 GEMMs switch to a faster solution whose output is bit-identical (`FRANKEN_BLT_LOWP=1` turns it on).
- `P6-franken-miopen-ws.patch`: `aten\src\ATen\native\miopen\Conv_miopen.cpp`, the workspace for MIOpen's Find (`FRANKEN_MIOPEN_WS=1` turns it on).

In the wheel itself all the switches are off by default (environment variable not set = off) and are read once, the first time they are used in a process.

## Build environment

These are only the versions and environment we built with; following this list does not guarantee a reproducible build.

| Item | Version |
|---|---|
| Source | ROCm/pytorch `release/2.15` at `40e7d0d13b7e4f9fc80b1d4876ed1400d16eb694`, submodules as of that commit |
| Build scripts | ROCm/TheRock `54a3311333df883a5f17b1570926c74531d9716b`'s `external-builds/pytorch` (`pytorch_torch_repo.py checkout` produces the HIPIFY commit `bb6167dfd39b59718a62482b57a5ffd0e66351e1`, which the patches apply to; `build_prod_wheels.py` builds the wheel) |
| ROCm | 10.1.0 (`clang-cl` from `rocm-sdk-devel`, clang 24.0.0) |
| MSVC / Windows SDK | 14.44 (VS's v143 toolset) / 10.0.26100 |
| Python / CMake / Ninja | 3.13.15 / 4.3.2 / 1.13.2 |
| Other dependencies | libuv 1.47.0; AOTriton built for gfx1201 only |
| Output | `torch-2.15.0+rocm10.1.0-cp313-cp313-win_amd64.whl` (one wheel, kpack not split) |

## License

These patches change PyTorch's source code, so they are under PyTorch's license: **BSD-3-Clause**; the full text and copyright notice are in `LICENSE-PyTorch.txt` (PyTorch's `LICENSE`, copied as is). Changes to upstream code always follow upstream's license.

The patch files are plain diffs for `git apply`, so the license is stated in this directory rather than added to the patch files.
