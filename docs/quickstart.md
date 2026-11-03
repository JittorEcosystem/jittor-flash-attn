# 快速开始

## 依赖

| 组件 | 要求 |
| --- | --- |
| Python | 3.10+ |
| Jittor / jittor-compat | `2.0.2`（`compatibility.json` 里的 commit） |
| FlashAttention 源码 | `2.7.4.post1`，commit `5231d95fe1` |
| pybind11 | 必须；shim 的 `torch/extension.h` 无条件包含它的头文件 |
| GPU | sm80 及以上；桥编译的是官方 CUDA kernel |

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
