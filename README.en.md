# Jittor FlashAttention

[中文](README.md) · [Documentation](docs/index.en.md)

A pinned, runtime on-demand **FlashAttention** integration for **Jittor + jittor-compat**.
Jittor's compat bridge compiles the **official** flash-attention CUDA kernels and executes
them on Jittor Vars so code written against `flash_attn` runs unchanged.

```python
import torch                                    # Jittor's compat shim
from flash_attn import flash_attn_func

out = flash_attn_func(q, k, v, causal=True)     # q/k/v are Jittor-backed
```

## Three-step setup (no manual env vars)

```bash
# 1. Install the package (pulls pybind11>=2.11,<3 and installs the `jittor-flash-attn` CLI)
pip install "jittor-flash-attn @ git+https://github.com/JittorEcosystem/jittor-flash-attn"

# 2. Fetch and register the pinned official FlashAttention + CUTLASS source tree once
#    (or point at an existing checkout: `jittor-flash-attn setup --source /path/to/flash-attention`)
jittor-flash-attn setup

# 3. Verify build prerequisites (frameobject.h, pybind11, nvcc, GPU arch, source tree)
jittor-flash-attn doctor
```

Once set up, processes that activate the torch shim (deployed shim or
`jittor.compat.shim.activate()`) automatically discover the registered checkout via
`jittor.module_patches` — **no manual `export JITTOR_FLASH_ATTN_JITTOR_SRC` required**.
Passive registration never forces `REQUIRED=1` or pins `HEAD_DIMS`/`DTYPES`, so:
- CPU processes and unconfigured hosts keep their SDPA fallback intact;
- The first `flash_attn_func` call compiles only the requested `(head_dim, dtype)` on demand
  rather than building all 24 `.cu` files upfront.

To validate the source tree explicitly and forbid SDPA fallback in a script:

```python
import jittor_flash_attn

flash_attn = jittor_flash_attn.install()        # auto-discovers setup checkout & activates shim
out = flash_attn.flash_attn_func(q, k, v, causal=True)
```

## Versions and state

| Component | Version |
| --- | --- |
| This package | `2.0.0.dev1` |
| Jittor / jittor-compat | `2.0.2` (commit `0a23c2410`) |
| FlashAttention | `2.7.4.post1` (commit `5231d95fe1`) |

This repository owns the **pin, admission checks, managed source setup, and CLI** only;
the CUDA kernels belong to upstream FlashAttention and Jittor's compat layer.

- Host contracts (pins, environment, source tree, CLI, package boundary): verified,
  see [`docs/testing.en.md`](docs/testing.en.md).
- CUDA device side: `flash_attn_func` forward and backward are verified on RTX 4090
  (sm89, bf16, head_dim 64); the five packed/varlen entries and `flash_attn_with_kvcache`
  remain unverified on the pinned baseline. See [`docs/validation.en.md`](docs/validation.en.md).

## First compile, parallel builds, and prewarming

This bridge compiles **on demand** (no prebuilt wheels tied to Python ABI x CUDA x sm matrix)
and caches compiled objects and shared libraries on disk:

- **One-command parallel prewarm** (works from any installed wheel, e.g. during container build):
  ```bash
  jittor-flash-attn prewarm --head-dims 64,128 --dtypes bf16,fp16 --jobs 8
  ```
- **Build only what you use**: pass `--head-dims 128 --dtypes bf16` to prewarm a single shape,
  or leave env vars unset for automatic per-`(head_dim, dtype)` lazy compilation.
- **Measured timings (RTX 4090, sm89, with Jittor's parallel builder & shared `.o` cache)**:
  - Cold single-shape lazy compile (`head_dim=64, bf16`, default 8 parallel jobs): **~2.3 min**
    (vs **8.2 min** serial `--jobs 1` for the same shape);
  - Incremental new shape (`head_dim=128, bf16`): reuses 100% of existing `.o` files, compiling
    only the new shape's units (**~2.0 min**);
  - Full 4-combo prewarm (`64,128 x bf16,fp16`, 24 `.cu` files, `--jobs 8`): **~5.0 min**;
  - Steady-state cached forward (RTX 4090, causal, bf16): `2x512x8x64` **0.055 ms**,
    `4x1024x8x64` **0.074 ms**, `4x1024x8x128` **0.127 ms** (2–4.8x faster than SDPA).

## Optional environment variables

| Variable | Meaning |
| --- | --- |
| `JITTOR_FLASH_ATTN_JITTOR_SRC` / `JITTOR_FLASH_ATTN_SRC` | override the checkout registered by `jittor-flash-attn setup` |
| `JITTOR_FLASH_ATTN_JITTOR_REQUIRED` / `JITTOR_FLASH_ATTN_REQUIRED` | `1` turns a failed build into an error instead of a silent SDPA fallback |
| `JITTOR_FLASH_ATTN_HEAD_DIMS` | explicit head dims to compile (leave unset for lazy expansion) |
| `JITTOR_FLASH_ATTN_DTYPES` | explicit dtypes to compile (leave unset for lazy expansion) |
| `JITTOR_CPP_EXTENSION_JOBS` / `MAX_JOBS` | parallel `nvcc` worker count (auto-capped by CPU cores and RAM, default <= 8) |
| `JITTOR_FLASH_ATTN_CAST_FLOAT32` | target dtype for float32 q/k/v casting, e.g. `bf16` |

## Documentation

- [Quickstart](docs/quickstart.en.md) · [Testing](docs/testing.en.md) ·
  [Support](docs/support.en.md) · [Validation](docs/validation.en.md) ·
  [Development](docs/development.en.md)

Raw logs, caches and upstream checkouts stay outside this repository.
