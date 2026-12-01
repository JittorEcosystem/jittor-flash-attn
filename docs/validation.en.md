# Validation

Host contracts for this checkout are in `docs/testing.md`; device claims require real execution to fill in.

| id | task | state |
| --- | --- | --- |
| `unit-tests` | Host contracts (pins / environment / source root / boundary) | verified |
| `flash-attn-func` | `flash_attn_func` forward+backward (bf16, head_dim 64/128, sm89) | verified 2026-12-01 (`cd9048efe`) |
| `packed-varlen` | The five packed / varlen entries forward+backward (bf16, head_dim 64, sm89) | verified 2026-12-01 (`cd9048efe`) |
| `decode-cache` | `flash_attn_with_kvcache` decode path | unverified |
