# Testing

The host contracts need no Jittor, no PyTorch and no GPU -- which is what lets
them run in CI:

```bash
python tools/run_host_tests.py     # the five files under tests/
python tools/support_matrix.py --check
python tools/upstream_inventory.py
python -m build --outdir dist && python tools/check_package.py dist
```

| File | What it pins |
| --- | --- |
| `tests/test_pins.py` | `compatibility.json`, `pins.py`, and the wheel fallback metadata agree; versions are release-shaped; the training probe is a prefix of the public API |
| `tests/test_environment.py` | lazy defaults (no eager `HEAD_DIMS`/`DTYPES` lock) and explicit override formatting |
| `tests/test_source_root.py` | the 2.x layout is accepted and a missing file is named |
| `tests/test_boundary.py` | importing the package pulls no jittor/torch; passive `register()` never forces `REQUIRED=1`; missing-runtime errors are explicit |
| `tests/test_cli.py` | `jittor-flash-attn setup` registration/discovery and structured `doctor --json` output |

There is no host test for the device side: kernel correctness can only come from
real execution and is recorded on the [validation page](validation.en.md), not
impersonated in a unit test.
