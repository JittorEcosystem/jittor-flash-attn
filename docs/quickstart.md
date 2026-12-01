# 快速开始

## 依赖

| 组件 | 要求 |
| --- | --- |
| Python | 3.10+（需带完整头文件含 `frameobject.h`） |
| Jittor / jittor-compat | `2.0.2`（`compatibility.json` 里的 commit） |
| FlashAttention 源码 | `2.7.4.post1`，commit `5231d95fe1`（由 `jittor-flash-attn setup` 自动拉取或登记） |
| pybind11 | `>=2.11,<3`（已写入 `pyproject.toml` 自动安装） |
| GPU | sm80 及以上；桥编译的是官方 CUDA kernel |

## 三步完成安装与首次预热

```bash
# 1. 安装（自动带入 pybind11 与命令行工具 jittor-flash-attn）
pip install -e /path/to/jittor-flash-attn

# 2. 自动拉取固定版本的 FlashAttention + CUTLASS 到缓存目录并登记
#    （如果本机已有 checkout，用 --source 指定即可，零重复下载）
jittor-flash-attn setup
# 或：jittor-flash-attn setup --source /path/to/flash-attention

# 3. 体检 +（可选）并发预热常用规格
jittor-flash-attn doctor
jittor-flash-attn prewarm --head-dims 64,128 --dtypes bf16 --jobs 8
```

## 在代码中使用

已激活 torch-shim 的环境直接按原生 PyTorch 写法使用，**不需要修改业务代码或设置环境变量**：

```python
import torch
from flash_attn import flash_attn_func

out = flash_attn_func(q, k, v, causal=True)
```

或者在普通脚本中显式调用 `install()`（自动发现 `setup` 登记的源码、激活 shim、返回顶层 `flash_attn` 模块，并在缺失前提时提前报错）：

```python
import jittor_flash_attn

flash_attn = jittor_flash_attn.install()
out = flash_attn.flash_attn_func(q, k, v, causal=True)
```

## 常见失败与排查

先跑一条 `jittor-flash-attn doctor` 即可一次定位全部前提：

| 症状 | 原因 | 处理 |
| --- | --- | --- |
| `fatal error: frameobject.h: No such file` | Python 开发头文件不完整或装了 `pybind11>=3` | 安装 `python3.11-dev` 并保持 `pybind11<3` |
| `No module named 'flash_attn_jittor_cuda'` | 缺少 `pybind11` 头文件或 `nvcc` 编译失败 | 运行 `jittor-flash-attn doctor` 查看具体缺失项 |
| `JITTOR_FLASH_ATTN_JITTOR_SRC is not usable: missing ...` | 源码树版本不对或未初始化 `csrc/cutlass` | 重新执行 `jittor-flash-attn setup` |
| 速度明显偏慢 | 未命中官方桥，退回了普通 SDPA | 设 `JITTOR_FLASH_ATTN_REQUIRED=1` 或用 `install(required=True)` 让失败显式化 |
