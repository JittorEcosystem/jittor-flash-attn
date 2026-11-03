# 开发

- 改 pin：同时改 `compatibility.json` 与 `jittor_flash_attn/pins.py`，然后
  `python tools/run_host_tests.py`——两边不一致会被 `test_pins.py` 抓住。
- 加一个被接受的版本：先把它加进 `admitted_versions`，再真跑一次训练探针，把结论写进
  验证页；没有执行的版本不进入准入表。
- 支持页与验证页由 `tools/support_matrix.py` 生成，`--check` 会报出过期；
  任务顺序只在 `support/tasks.json` 里维护。
- 不在这里重写 kernel；上游或 ABI 变化时按上游提交重新构建并重测。
