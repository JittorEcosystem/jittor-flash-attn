# Validation

Host contracts for this checkout are in `docs/testing.md`; device claims require real execution to fill in.

| id | task | state |
| --- | --- | --- |
| `unit-tests` | Host contracts (pins / environment / source root / boundary) | verified |
| `training-probe` | Forward+backward of the six dense/packed/varlen entries (CUDA) | unverified |
| `decode-cache` | `flash_attn_with_kvcache` decode path | unverified |
