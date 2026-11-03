# Jittor FlashAttention

[中文](README.md) · [Documentation](docs/index.en.md)

A pinned **FlashAttention** integration for **Jittor + jittor-compat**. Jittor's
compat layer carries a bridge that builds the **official** flash-attention CUDA
kernels and calls them on Jittor Vars, so code written against `flash_attn` runs
unchanged.

```python
import torch                                    # Jittor's compat shim
from flash_attn.flash_attn_interface import flash_attn_func

out = flash_attn_func(q, k, v, causal=True)     # q/k/v are Jittor-backed
```

## Versions and state

| Component | Version |
| --- | --- |
| This package | `2.0.0.dev1` |
| Jittor / jittor-compat | `2.0.2` (commit `0a23c2410`) |
| FlashAttention | `2.7.4.post1` (commit `5231d95fe1`) |

This repository owns the **pin and the admission** only: which upstream releases
are accepted, what its source tree has to look like, and what the bridge reads
from the environment. The kernels belong to the upstream sources and to Jittor's
native owners; nothing here reimplements them.

- Host contracts (pins, environment, source tree, package boundary): verified,
  see [`docs/testing.en.md`](docs/testing.en.md).
- CUDA device side: **unverified** in this checkout; it needs an sm80+ GPU and a
  FlashAttention source tree. See [`docs/validation.en.md`](docs/validation.en.md).

## Install

```bash
pip install pybind11                    # headers only; without them nothing compiles
git clone https://github.com/Dao-AILab/flash-attention   # then check out the pinned commit
pip install "jittor-flash-attn @ git+https://github.com/JittorEcosystem/jittor-flash-attn"
export JITTOR_FLASH_ATTN_JITTOR_SRC=/path/to/flash-attention
```

**pybind11 is a hard prerequisite**: the shim's `torch/extension.h` includes
`<pybind11/pybind11.h>` unconditionally, and without those headers no extension
compiles -- the symptom is `No module named 'flash_attn_jittor_cuda'`, which
names a missing Python module rather than a missing C++ header.

## Environment

| Variable | Meaning |
| --- | --- |
| `JITTOR_FLASH_ATTN_JITTOR_SRC` | the official source tree the bridge builds from |
| `JITTOR_FLASH_ATTN_JITTOR_REQUIRED` | `1` turns a failed build into an error instead of a silent SDPA fallback |
| `JITTOR_FLASH_ATTN_HEAD_DIMS` | warm-up hint, default `64,128` |
| `JITTOR_FLASH_ATTN_DTYPES` | warm-up hint, default `bf16,fp16` |
| `JITTOR_FLASH_ATTN_CAST_FLOAT32` | what a float32 q/k/v is cast to, e.g. `bf16` |

`jittor_flash_attn.build_environment(...)` builds the same mapping and
`install()` applies it, so the three places that used to spell these out cannot
drift apart.

## Usage

```python
import jittor_flash_attn

flash_attn = jittor_flash_attn.install(source_root="/path/to/flash-attention")
out = flash_attn.flash_attn_func(q, k, v, causal=True)
```

`install()` rejects a wrong source tree before the bridge runs, and names the
missing file; the bridge's own error would report a missing *Python module*.

## Documentation

- [Quickstart](docs/quickstart.en.md) · [Testing](docs/testing.en.md) ·
  [Support](docs/support.en.md) · [Validation](docs/validation.en.md) ·
  [Development](docs/development.en.md)

Raw logs, caches and upstream checkouts stay outside this repository.
