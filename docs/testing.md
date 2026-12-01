# 测试

主机契约不需要 Jittor、PyTorch 或显卡，这是它们能进 CI 的前提：

```bash
python tools/run_host_tests.py     # tests/ 五个文件
python tools/support_matrix.py --check
python tools/upstream_inventory.py
python -m build --outdir dist && python tools/check_package.py dist
```

| 文件 | 钉住的事 |
| --- | --- |
| `tests/test_pins.py` | `compatibility.json` 与 `pins.py` 及 wheel 内置元数据一致；版本是发行版形状；训练探针是公开 API 的前缀 |
| `tests/test_environment.py` | 环境映射的按需默认行为（不强塞 `HEAD_DIMS`/`DTYPES`）与显式覆盖规则 |
| `tests/test_source_root.py` | 2.x 布局被接受，缺文件时报出名字 |
| `tests/test_boundary.py` | 导入本包不引入 jittor/torch；被动 `register()` 不强塞 `REQUIRED=1`；缺运行时报错清晰 |
| `tests/test_cli.py` | `jittor-flash-attn setup` 自动登记/发现与 `doctor --json` 结构化诊断 |

设备侧没有主机测试：kernel 的正确性只能由真实执行给出，记录在
[验证状态](validation.md)，不在单测里冒充。
