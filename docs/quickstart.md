# 快速开始

## 依赖

| 组件 | 要求 |
| --- | --- |
| Python | 3.10+ |
| Jittor / jittor-compat | `2.0.2`（`compatibility.json` 里的 commit） |
| FlashAttention 源码 | `2.7.4.post1`，commit `5231d95fe1` |
| pybind11 | 必须；shim 的 `torch/extension.h` 无条件包含它的头文件 |
| GPU | sm80 及以上；桥编译的是官方 CUDA kernel |

## 构建前提（首次编译前确认）

第一次调用会真的用 nvcc 编译官方 kernel，下面三条是它能不能编起来的前提：

| 前提 | 不满足时的症状 | 处理 |
| --- | --- | --- |
| 解释器带 `python3.N-config` | 报 `python3.11-config not found ...` | 设 `JT_BUILD_PYTHON_CONFIG_PATH=/path/to/python3.11-config` |
| Python 头文件完整（含 `frameobject.h`） | `fatal error: frameobject.h: No such file`——jittor 的 launch-origin tracer 和 pybind11 都要它 | 装 `python3.11-dev`，或从同版本解释器补回该头文件 |
| `pybind11==2.13.6` | 3.x 的 `pybind11/conduit/wrap_include_python_h.h` 同样依赖那个已弃用的头文件 | 按 runbook 钉的版本安装 |

首次编译的耗时与缓存规则见 README 的「首次使用要编译」一节；`tools/prewarm.py`
可以在镜像构建阶段把它编好。

## 三步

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

`install()` 会依次做三件事，任何一步失败都指名道姓：

1. 检查源码树是否为 `csrc/flash_attn/flash_api.cpp` + `csrc/flash_attn/src/flash.h` 的 2.x 布局；
2. 写入 `JITTOR_FLASH_ATTN_*` 环境（已存在的变量不覆盖）；
3. `import jittor`，再 `import flash_attn.flash_attn_interface`，把模块交回调用者。

## 常见失败

| 症状 | 原因 | 处理 |
| --- | --- | --- |
| `No module named 'flash_attn_jittor_cuda'` | pybind11 头文件缺失 | `pip install pybind11` |
| `JITTOR_FLASH_ATTN_JITTOR_SRC is not usable: missing ...` | 源码树不对或不完整 | 按上面的 commit 重新 clone |
| `TRCH_CHECK(x.is_cuda())` | 顶层 `flash_attn_interface` 解析到了未桥接的扩展 | 把 `JITTOR_FLASH_ATTN_JITTOR_REQUIRED=1` 打开，让失败显式化 |
| 训练速度只有三分之一 | 桥没生效，退回 SDPA | 同上；查 `docs/validation.md` 的记录方式 |
