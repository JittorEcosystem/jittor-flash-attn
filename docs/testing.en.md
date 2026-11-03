# Testing

The host contracts need no Jittor, no PyTorch and no GPU -- which is what lets
them run in CI:

```bash
python tools/run_host_tests.py     # the four files under tests/
python tools/support_matrix.py --check
python tools/upstream_inventory.py
python -m build --outdir dist && python tools/check_package.py dist
```

| File | What it pins |
| --- | --- |
| `tests/test_pins.py` | `compatibility.json` and `pins.py` agree; versions are release-shaped; the training probe is a prefix of the public API missing only `flash_attn_with_kvcache` |
| `tests/test_environment.py` | the environment mapping's defaults and overrides |
| `tests/test_source_root.py` | the 2.x layout is accepted and a missing file is named |
| `tests/test_boundary.py` | importing the package pulls no jittor/torch; without a runtime the error names pybind11 and `JITTOR_FLASH_ATTN_JITTOR_SRC` |

There is no host test for the device side: kernel correctness can only come from
real execution and is recorded on the [validation page](validation.en.md), not
impersonated in a unit test.
