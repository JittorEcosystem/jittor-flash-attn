# 验证状态

本 checkout 的主机契约见 `docs/testing.md`；设备侧结论需要真实执行才能填写。

| id | 任务 | 状态 |
| --- | --- | --- |
| `unit-tests` | 主机契约（pin / 环境 / 源码树 / 边界） | 已验证 |
| `flash-attn-func` | `flash_attn_func` 前反向（bf16, head_dim 64/128, sm89） | 已验证 2026-12-01（`cd9048efe`） |
| `packed-varlen` | packed / varlen 五个入口前反向（bf16, head_dim 64, sm89） | 已验证 2026-12-01（`cd9048efe`） |
| `decode-cache` | `flash_attn_with_kvcache` 解码路径 | 未验证 |
