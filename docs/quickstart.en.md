# Quickstart

## Requirements

| Component | Requirement |
| --- | --- |
| Python | 3.10+ (complete Python include headers with `frameobject.h`) |
| Jittor / jittor-compat | `2.0.2` (the commit in `compatibility.json`) |
| FlashAttention source | `2.7.4.post1`, commit `5231d95fe1` (fetched or registered via `jittor-flash-attn setup`) |
| pybind11 | `>=2.11,<3` (installed automatically via `pyproject.toml`) |
| GPU | sm80 or newer; the bridge compiles the official CUDA kernels |

## Three steps to install and prewarm

```bash
# 1. Install (pulls pybind11 and installs the `jittor-flash-attn` CLI)
pip install -e /path/to/jittor-flash-attn

# 2. Fetch the pinned FlashAttention + CUTLASS checkout into cache and register it
#    (or point at an existing checkout with --source without re-downloading)
jittor-flash-attn setup
# or: jittor-flash-attn setup --source /path/to/flash-attention

# 3. Diagnose prerequisites and (optionally) prewarm in parallel
jittor-flash-attn doctor
jittor-flash-attn prewarm --head-dims 64,128 --dtypes bf16 --jobs 8
```

## Using in code

With the torch shim active, write standard `flash_attn` code with **zero code changes and zero env vars**:

```python
import torch
from flash_attn import flash_attn_func

out = flash_attn_func(q, k, v, causal=True)
```

Or call `install()` explicitly in scripts (auto-discovers the registered checkout, activates the shim,
returns the top-level `flash_attn` module, and fails fast with actionable errors):

```python
import jittor_flash_attn

flash_attn = jittor_flash_attn.install()
out = flash_attn.flash_attn_func(q, k, v, causal=True)
```

## Common failures

Run `jittor-flash-attn doctor` first to diagnose every prerequisite in one command:

| Symptom | Cause | Action |
| --- | --- | --- |
| `fatal error: frameobject.h: No such file` | incomplete Python headers or `pybind11>=3` | install `python3.11-dev` and keep `pybind11<3` |
| `No module named 'flash_attn_jittor_cuda'` | missing `pybind11` headers or `nvcc` build failure | run `jittor-flash-attn doctor` for the exact cause |
| `JITTOR_FLASH_ATTN_JITTOR_SRC is not usable: missing ...` | wrong checkout or missing `csrc/cutlass` submodule | re-run `jittor-flash-attn setup` |
| unexpectedly slow attention | bridge fell back to SDPA | set `JITTOR_FLASH_ATTN_REQUIRED=1` or use `install(required=True)` |
