# Support

The state is the declared support boundary, not what this checkout has run; every row's evidence is on the validation page.

| id | task | state |
| --- | --- | --- |
| `unit-tests` | Host contracts (pins / environment / source root / boundary) | verified |
| `training-probe` | Forward+backward of the six dense/packed/varlen entries (CUDA) | unverified |
| `decode-cache` | `flash_attn_with_kvcache` decode path | unverified |
