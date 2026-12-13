# ComfyUI-Frankenstein

> This document and the code in this repository were written by Claude (AI).

Control plane and preload for ComfyUI on **AMD Radeon AI PRO R9700 (gfx1201, RDNA4) / Windows / ROCm**.

- **Control plane**: the `/frankenstein/` web page and HTTP API on the same port as ComfyUI, and the Frankenstein panel in the ComfyUI sidebar. People and AI agents use the same global settings; other Frankenstein plugins (the attention kernel in ComfyUI-Frankenstein-Patches, the global quantized Linear in ComfyUI-Frankenstein-GGUF…) register their own settings and status with it.
- **Preload**: after startup, the libraries used for convolution are preloaded in the background, so the first convolution of the first workflow no longer has to wait.

The patches to ComfyUI itself (Wan VACE skip, attention kernel, VRAM budget, model offload, text encoder VRAM, always computing sigma on the CPU) moved to ComfyUI-Frankenstein-Patches on 2026-12-07: code that patches ComfyUI uses the same license as ComfyUI (GPL-3.0-only), and this repo stays Apache-2.0.

Related repos:

| repo | Contents | License |
|---|---|---|
| ComfyUI-Frankenstein (this repo) | Control plane; preload | Apache-2.0 |
| ComfyUI-Frankenstein-Patches | Patches to ComfyUI itself and their nodes | GPL-3.0-only |
| ComfyUI-Frankenstein-GGUF | Fork of ComfyUI-GGUF: native GGUF dequantization, quantized Linear (fp8/int8), LoRA | Apache-2.0 |
| ComfyUI-Frankenstein-Kitchen | Backend for comfy-kitchen | Apache-2.0 |
| frankenstein-kernels | HIP kernels and a Python interface (not a ComfyUI plugin; each plugin keeps its own copy) | Apache-2.0 |

## Contents

| Feature | Numerics | Default |
|---|---|---|
| Preload: when the server starts, loads MIOpen's CK grouped convolution library and runs small rocBLAS GEMMs in the background | Only done earlier; results unchanged | On |
| Control plane (`/frankenstein/`) | Does not change numerics itself | Always present; the defaults of each section are set by the plugin that registers it |

### Control plane: web page and HTTP API

There is only one set of settings, and people and AI agents can use it at the same time:

- Web page: `http://<ComfyUI address>/frankenstein/` (settings and status of each section, API examples; refreshes every 3 seconds).
- The Frankenstein panel in the ComfyUI sidebar (lightning icon).
- HTTP API (same port as ComfyUI; ComfyUI also mounts a copy under `/api/frankenstein/...`):

```
curl http://127.0.0.1:8188/frankenstein/api/settings
curl -X POST http://127.0.0.1:8188/frankenstein/api/settings -H "Content-Type: application/json" \
     -d '{"quant_linear": {"format": "fp8", "attention": "keep q,k"}}'
curl http://127.0.0.1:8188/frankenstein/api/status
```

| Method and path | Contents |
|---|---|
| `GET /frankenstein/api/settings` | `{"settings": {section: {key: value}}, "choices": {section: {key: [options]}}}` (sections that are registered and have setting fields) |
| `POST /frankenstein/api/settings` | Partial settings (only the fields to change); an invalid value returns 400 and the settings stay unchanged |
| `GET /frankenstein/api/status` | `settings`, `choices`, `sections` (title, fields and status of each section), `features` (the switches reported by all sections, merged), `last_queued` (the most recently submitted workflow: time, prompt id, source, whether it was a per-prompt opt-out, and the processing result of each section) |

- Settings are applied when a workflow is submitted (queued): every incoming workflow (from the web page, comfy-mcp or scripts alike) is passed to each section for processing. Jobs already in the queue do not change when settings are changed midway.
- Per-prompt opt-out: add `"extra_data": {"frankenstein": {"global": false}}` to the `/prompt` body (used by measurement scripts); the workflow is then not passed to any section.
- Settings are saved in `frankenstein.json` in the ComfyUI user directory. Sections that are in the file but not currently registered are kept as is; invalid values fall back to the defaults.
- Like ComfyUI's own API, there is no login: when ComfyUI is exposed to the LAN (`--listen`), people on the LAN can also change these settings.

Currently registered sections:

| Section | Plugin | Settings |
|---|---|---|
| `quant_linear` | ComfyUI-Frankenstein-GGUF | `format` (off/fp8/int8, default off), `attention` (quantize / keep q,k / keep q,k,v,o / keep o, default keep o), `rotation` (off/128/256, default 128) |
| `lora_act` | ComfyUI-Frankenstein-GGUF | `lora` (merged into weights / on activations, default merged into weights) |
| `lora_bf16` | ComfyUI-Frankenstein-GGUF | `up_down` (f32 / bf16/f16 inputs, default bf16/f16 inputs) |
| `gguf_dequant` | ComfyUI-Frankenstein-GGUF | (status only) |
| `attention` | ComfyUI-Frankenstein-Patches | `kernel` (off/on, default on), `head_dim_64` (off/on), `cross_attention` (off/on), the two scope settings default to off; `p_precision` (f16/f16_offset/bf16_trunc, default f16_offset) |
| `kitchen_backend` | ComfyUI-Frankenstein-Kitchen | (status only) |
| `vram_budget`, `model_move`, `te_stream`, `sigma_cpu`, `wan_vace` | ComfyUI-Frankenstein-Patches | (status only) |
| `prewarm` | This repo | (status only: how long each step took) |

### For other plugins: registering a section

The shared registry is `sys.modules["frankenstein_registry"]` (whoever loads first creates it, and it holds only data; there is no need to import this plugin, and the load order does not matter). Sections go in its `SECTIONS`:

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

- `fields` can be empty (status only). The control plane checks that values are in `choices`, saves them, and draws drop-down menus on the web page and in the sidebar.
- `on_prompt` receives the API-format prompt (which it can modify in place), the effective settings of this section, and `info` (`prompt_id`, `extra_data`). On error, the control plane reverts its changes to the prompt and logs the exception; the other sections proceed as usual.
- The `rows` from `status` are shown on the web page, `features` is merged into the `features` of the status API, and other fields are put as is into `sections.<name>.status`.

### Preload

The first time each process uses MIOpen convolution, there are two fixed costs, both of which land in the first node that uses convolution:

- When MIOpen creates its first handle, it loads the CK grouped convolution library (`MIOpenCKGroupedConv_<arch>`). About 11 s for gfx1201 on Windows: when this DLL is loaded, HIP loads all the code objects inside it onto the GPU.
- MIOpen's GEMM solvers go through rocBLAS → hipBLASLt; the first calls of fp32 strided batched NN and NT take about 2 s each.

How it works:

- When the ComfyUI server starts (after all custom nodes have loaded), a background thread is started: it first loads the same CK library (when MIOpen loads it later, it gets the module that is already loaded), then runs two 64×64 fp32 strided batched GEMMs (NN, NT) with its own rocBLAS handle.
- It only does the work earlier; computation results are unchanged. If a workflow uses convolution before the preload finishes, MIOpen's loading waits for it to finish and does not redo it.
- Skipped when MIOpen is not enabled (ComfyUI keeps it off by default on AMD; it is on only with `COMFYUI_ENABLE_MIOPEN=1`).
- Note: Windows holds the loader lock while loading a DLL, so during these roughly 11 s any other thread that creates a new thread or loads a DLL waits until it finishes; GPU computation is not affected.
  - Web page: aiohttp uses asyncio's default executor to send files, and the first request has to create an executor thread, so the first page opened right after the server starts waits until the loading finishes (about 11.5 s). Since 2026-12-06, 8 executor threads are created before loading, and later requests take an idle thread.
- The environment variable `FRANKEN_PREWARM=0` turns it off. The control plane section `prewarm` has status only (how long each step took).

Measured (R9700, ComfyUI v0.46.4; first run of MiniMax H3 608×800×73 in a fresh process, one round per setting): audio VAE decode node 21.7 → 6.2 s; the output (frames, audio) is bit-identical to running without preload; the same holds for Wan and SDXL run afterwards in the same process.

## Requirements

- ComfyUI (tested with v0.48.0). The control plane itself does not need a GPU.
- Preload: a ROCm build of PyTorch (MIOpen and rocBLAS from `rocm_sdk`), and MIOpen must be enabled in ComfyUI (`COMFYUI_ENABLE_MIOPEN=1`).


### Tested versions

These are only the versions we tested and built with; other versions are not guaranteed to work, and following this list does not guarantee a reproducible build.

| Component | Version |
|---|---|
| GPU | AMD Radeon AI PRO R9700 (gfx1201, 32 GB) |
| OS / driver | Windows 10 x64 / AMD Software: PRO Edition 26.10.36 (Linux not tested yet) |
| Python | 3.13.15 |
| PyTorch | 2.15.0+rocm10.1.0 (AMD's package repository `https://stable.repo.amd.com/rocm/whl-next/`; we use our own build of the same version with patches, see the PyTorch patches; the plugins do not depend on those patches) |
| ROCm | 10.1.0 (pip packages `rocm-sdk-core`, `rocm-sdk-libraries`, `rocm-sdk-device-gfx1201`) |
| ComfyUI | v0.48.0 (`96489a738aa2b10cf8505d63348543d5d9e0595a`) |

## Installation and settings

- Put it in ComfyUI's `custom_nodes`.
- Environment variables (read once at load): `FRANKEN_PREWARM=0` turns off the preload. For the environment variables of the patches to ComfyUI itself, see ComfyUI-Frankenstein-Patches.
- This plugin has no nodes (the "Frankenstein: VACE always computed (A/B)" and "Frankenstein: attention kernel" nodes from before 2026-12-07 moved to ComfyUI-Frankenstein-Patches, with the same class names).

## Tests

```
python -B tests\test_control.py [--workflows <directory of API-format workflows>] [--gguf-repo <ComfyUI-Frankenstein-GGUF directory>] [--patches-repo <ComfyUI-Frankenstein-Patches directory>]
python -B tests\test_prewarm.py
```

- `test_control.py`: the control plane (settings, processing of submitted workflows, status, HTTP API); needs neither a GPU nor ComfyUI; when ComfyUI-Frankenstein-GGUF and ComfyUI-Frankenstein-Patches are available, it also checks how their sections behave through the control plane (by default it looks for directories next to this repo).
- `test_prewarm.py`: both preload steps complete; with and without preload, the MIOpen convolution (via rocBLAS) results of two fresh processes are bit-identical; needs a GPU (the MIOpen cache goes in a temporary directory).

## Layout

| Path | Contents |
|---|---|
| `__init__.py` | ComfyUI entry point: preload, start the control plane |
| `frankenstein_comfy/` | `control.py` (control plane: registry, settings, processing at workflow submission, status), `web_api.py` + `page.html` (web page and HTTP API for `/frankenstein/`), `prewarm.py` (preload) |
| `web/js/frankenstein.js` | The Frankenstein panel in the ComfyUI sidebar |
| `tests/` | Checks |

## License

- Apache License 2.0 (`LICENSE`).
- On 2026-12-02, the GGUF part was split out into ComfyUI-Frankenstein-GGUF and the kernels into frankenstein-kernels.
- On 2026-12-07, the code that patches ComfyUI was split out into ComfyUI-Frankenstein-Patches (GPL-3.0-only, same as ComfyUI).
