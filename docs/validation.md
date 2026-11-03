# 验证状态

本 checkout 的主机契约见 `docs/testing.md`；设备侧结论需要真实执行才能填写。

| id | 任务 | 状态 |
| --- | --- | --- |
| `unit-tests` | 主机契约（pin / 环境 / 源码树 / 边界） | 已验证 |
| `training-probe` | 官方六个 dense/packed/varlen 入口的前反向对拍（CUDA） | 未验证 |
| `decode-cache` | `flash_attn_with_kvcache` 解码路径 | 未验证 |
