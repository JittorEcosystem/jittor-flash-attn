# Quickstart

## Requirements

| Component | Requirement |
| --- | --- |
| Python | 3.10+ |
| Jittor / jittor-compat | `2.0.2` (the commit in `compatibility.json`) |
| FlashAttention source | `2.7.4.post1`, commit `5231d95fe1` |
| pybind11 | required; the shim's `torch/extension.h` includes it unconditionally |
| GPU | sm80 or newer; the bridge compiles the official CUDA kernels |

## Build prerequisites (check before the first compile)

The first call really compiles the official kernels with nvcc; these three are
what makes that possible:

| Prerequisite | Symptom when missing | Action |
| --- | --- | --- |
| the interpreter ships `python3.N-config` | `python3.11-config not found ...` | set `JT_BUILD_PYTHON_CONFIG_PATH=/path/to/python3.11-config` |
| a complete Python include tree (with `frameobject.h`) | `fatal error: frameobject.h: No such file` -- jittor's launch-origin tracer and pybind11 both need it | install `python3.11-dev`, or restore the header from a matching interpreter |
| `pybind11==2.13.6` | pybind11 3.x's `pybind11/conduit/wrap_include_python_h.h` needs that same deprecated header | install the version the runbook pins |

The cost of the first compile and the cache rules are in the README's "The
first use compiles" section; `tools/prewarm.py` can do it while an image is
built.

## Three steps

```bash
pip install pybind11
git clone https://github.com/Dao-AILab/flash-attention && git -C flash-attention checkout 5231d95fe1
pip install -e /path/to/jittor-flash-attn
```

```python
import jittor_flash_attn
flash_attn = jittor_flash_attn.install(source_root="/path/to/flash-attention")
out = flash_attn.flash_attn_func(q, k, v, causal=True)
```

`install()` does three things, and names which one failed:

1. checks the source tree for the 2.x layout (`csrc/flash_attn/flash_api.cpp` and
   `csrc/flash_attn/src/flash.h`);
2. writes the `JITTOR_FLASH_ATTN_*` environment without overwriting what is set;
3. imports `jittor`, then `flash_attn.flash_attn_interface`, and hands the module back.

## Common failures

| Symptom | Cause | Action |
| --- | --- | --- |
| `No module named 'flash_attn_jittor_cuda'` | pybind11 headers missing | `pip install pybind11` |
| `JITTOR_FLASH_ATTN_JITTOR_SRC is not usable: missing ...` | wrong or incomplete source tree | clone the pinned commit again |
| `TORCH_CHECK(x.is_cuda())` | the top-level `flash_attn_interface` resolved to the unbridged extension | turn on `JITTOR_FLASH_ATTN_JITTOR_REQUIRED=1` so the failure is explicit |
| training is a third of the reference speed | the bridge is not in effect and SDPA answered | as above; see how `docs/validation.en.md` records it |
