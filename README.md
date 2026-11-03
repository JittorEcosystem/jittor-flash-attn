# Jittor FlashAttention

[English](README.en.md) · [使用文档](docs/index.md)

为固定版本的 **FlashAttention** 提供 **Jittor + jittor-compat** 集成：Jittor 的
compat 层带着一座桥，直接把**官方** flash-attention 的 CUDA kernel 编译出来、在
Jittor Var 上调用，所以按 `flash_attn` 写的代码不用改一行。

```python
import torch                                    # Jittor 的 compat shim
from flash_attn.flash_attn_interface import flash_attn_func

out = flash_attn_func(q, k, v, causal=True)     # q/k/v 是 Jittor 张量
```

## 版本与状态

| 组件 | 版本 |
| --- | --- |
| 本包 | `2.0.0.dev1` |
| Jittor / jittor-compat | `2.0.2`（commit `0a23c2410`） |
| FlashAttention | `2.7.4.post1`（commit `5231d95fe1`） |

本仓库只负责**pin 与准入**：哪些上游版本被接受、源码树要长什么样、桥从环境里读什么。
kernel 属于上游源码与 Jittor 原生 owner，不在这里重写。

- 主机契约（pin、环境变量、源码树、包边界）：已验证，见 [`docs/testing.md`](docs/testing.md)。
- CUDA 设备侧：`flash_attn_func` 的前向与反向已在 4090（sm89、bf16、head_dim 64）上验证，
  数值与稳态耗时见下；其余五个 packed/varlen 入口与 `flash_attn_with_kvcache` 仍未验证，见
  [`docs/validation.md`](docs/validation.md)。

## 首次使用要编译（重要）

这条桥**没有预编译 wheel**：第一次真正调用（`install()` 之后的第一个
`flash_attn_func`）会用 nvcc 把官方 flash-attention 的 kernel 编一遍。

- 空闲机器上是数分钟量级；本机在 load≈200 时实测 **19.6 分钟**。
- 编完缓存在 `~/.cache/jittor/.../torch_extensions/flashattn_jittor/`，键是
  （官方 checkout 路径 + 它的 git HEAD，`JITTOR_FLASH_ATTN_HEAD_DIMS`，`JITTOR_FLASH_ATTN_DTYPES`）。
- 下列情况会**重新编译**：换机器或换容器、清缓存、checkout 被移动或更新、
  改动 head dims / dtypes。
- 所以部署时：在镜像构建阶段跑一次 `tools/prewarm.py` 并把缓存目录留在镜像里，
  或把缓存目录做成共享卷。只填实际用到的 head dims / dtypes 可以显著减少编译量
  （每个组合编一套）。
- 我们**不发布预编译二进制**：产物绑定 Python ABI × CUDA 主版本 × sm 架构，我们的
  机器有限，无法逐一构建并验证每一种组合。
- 编译只发生一次；缓存之后是毫秒级（4090，causal，bf16）：2×512×8×64 为
  **0.075 ms**（同一形状 jittor 自带融合 SDPA 0.173 ms），4×1024×8×64 为
  **0.062 ms**（SDPA 0.162 ms）。

## 安装

```bash
pip install pybind11==2.13.6           # runbook 钉的版本；3.x 依赖已被裁剪的 frameobject.h
git clone https://github.com/Dao-AILab/flash-attention   # 切到 pin 的 commit
pip install "jittor-flash-attn @ git+https://github.com/JittorEcosystem/jittor-flash-attn"
export JITTOR_FLASH_ATTN_JITTOR_SRC=/path/to/flash-attention
```

**pybind11 是硬性前提**：shim 的 `torch/extension.h` 无条件 `#include <pybind11/pybind11.h>`，
缺头文件时没有任何扩展能编译，而报错是 `No module named 'flash_attn_jittor_cuda'`——看上去
像少装了一个 Python 包，不像少了一个 C++ 头文件。

## 环境变量

| 变量 | 作用 |
| --- | --- |
| `JITTOR_FLASH_ATTN_JITTOR_SRC` | 官方源码树路径；桥从中编译 kernel |
| `JITTOR_FLASH_ATTN_JITTOR_REQUIRED` | `1` 时构建失败直接报错，不静默退回 SDPA |
| `JITTOR_FLASH_ATTN_HEAD_DIMS` | 预热 hint，默认 `64,128` |
| `JITTOR_FLASH_ATTN_DTYPES` | 预热 hint，默认 `bf16,fp16` |
| `JITTOR_FLASH_ATTN_CAST_FLOAT32` | float32 的 q/k/v 转成什么，例如 `bf16` |

`jittor_flash_attn.build_environment(...)` 生成同一份映射，`install()` 负责应用它们，
免得三处手写各漂各的。

## 用法

```python
import jittor_flash_attn

flash_attn = jittor_flash_attn.install(source_root="/path/to/flash-attention")
out = flash_attn.flash_attn_func(q, k, v, causal=True)
```

`install()` 在源码树不对时先于桥报错，并且指出缺的是哪个文件——桥自己的报错会说
"少了一个 Python 模块"。

## 文档

- [快速开始](docs/quickstart.md) · [测试](docs/testing.md) · [支持范围](docs/support.md) ·
  [验证状态](docs/validation.md) · [开发](docs/development.md)

原始日志、缓存和上游 checkout 不进入本仓库。
