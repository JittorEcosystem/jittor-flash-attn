# Jittor FlashAttention

[English](README.en.md) · [使用文档](docs/index.md)

为固定版本的 **FlashAttention** 提供 **Jittor + jittor-compat** 运行时按需编译集成：
Jittor 的 compat 桥直接把**官方** flash-attention CUDA kernel 编译并在 Jittor Var 上执行，
按 `flash_attn` 写的模型代码不用改一行。

```python
import torch                                    # Jittor 的 compat shim
from flash_attn import flash_attn_func

out = flash_attn_func(q, k, v, causal=True)     # q/k/v 是 Jittor 张量
```

## 三步上手（无需手写环境变量）

```bash
# 1. 安装本包（自动安装 pybind11>=2.11,<3 与 CLI `jittor-flash-attn`）
pip install "jittor-flash-attn @ git+https://github.com/JittorEcosystem/jittor-flash-attn"

# 2. 一次性拉取并登记固定版本的官方 FlashAttention + CUTLASS 源码
#    （如本机已有 checkout，改用：jittor-flash-attn setup --source /path/to/flash-attention）
jittor-flash-attn setup

# 3. 检查构建前提（frameobject.h、pybind11、nvcc、GPU 架构与源码）
jittor-flash-attn doctor
```

完成后，进程在激活 torch-shim（已部署 shim 或 `jittor.compat.shim.activate()`）时会自动通过
`jittor.module_patches` 发现登记好的源码树，**不需要手动 `export JITTOR_FLASH_ATTN_JITTOR_SRC`**。
本包被动注册时**不会**强塞 `REQUIRED=1` 或锁死 `HEAD_DIMS`/`DTYPES`，因此：
- 不会破坏无 GPU / 未配置源码的 CPU 或 SDPA fallback 进程；
- 首次真正调用 `flash_attn_func` 时只按实际用到的 `(head_dim, dtype)` 按需编译，不再一口气全编 24 个 `.cu`。

如果要在脚本里显式校验源码树并强制拒绝退回 SDPA，也可以调用：

```python
import jittor_flash_attn

flash_attn = jittor_flash_attn.install()        # 自动发现 setup 登记的源码并激活 shim
out = flash_attn.flash_attn_func(q, k, v, causal=True)
```

## 版本与状态

| 组件 | 版本 |
| --- | --- |
| 本包 | `2.0.0.dev1` |
| Jittor / jittor-compat | `2.0.2`（commit `cd9048efe`） |
| FlashAttention | `2.7.4.post1`（commit `5231d95fe1`） |

本仓库只负责**pin、准入、源码缓存管理与诊断/预热 CLI**；CUDA kernel 属于上游源码与
Jittor 核心兼容层，不在这里重写。

- 主机契约（pin、环境、源码树、CLI、包边界）：已验证，见 [`docs/testing.md`](docs/testing.md)。
- CUDA 设备侧：`flash_attn_func`（head_dim 64/128）及全部五个 packed/varlen 入口的前向与反向已在 RTX 4090（sm89、bf16、`cd9048efe`）上验证；`flash_attn_with_kvcache` 仍未验证，见 [`docs/validation.md`](docs/validation.md)。

## 首次编译、并发加速与预热

本桥采用**运行时按需编译**（不发布绑定 Python ABI × CUDA × sm 矩阵的预编译二进制），
首次调用某个 `(head_dim, dtype)` 会用 `nvcc` 编译官方 kernel 并落盘缓存：

- **镜像构建 / 共享机一键并发预热**：安装后直接运行内置 CLI（无需仓库内 `tools/prewarm.py`）：
  ```bash
  jittor-flash-attn prewarm --head-dims 64,128 --dtypes bf16,fp16 --jobs 8
  ```
- **仅编实际规格**：如果只用 `bf16` + `head_dim=128`，传 `--head-dims 128 --dtypes bf16`
  或直接留空按需编译即可。
- **并发与缓存耗时参考（RTX 4090, sm89，搭配 Jittor 并发编译与共享 `.o` 缓存）**：
  - 单规格按需冷编译（`head_dim=64, bf16`，默认 8 路并发）：约 **2.3 分钟**（同规格单核串行需 **8.2 分钟**）；
  - 增量扩展新规格（如追加 `head_dim=128, bf16`）：已有 `.o` 全部复用，仅并发编译新增单元（约 **2.0 分钟**）；
  - 全量 4 组预热（`64,128 × bf16,fp16`，24 个 `.cu`，`--jobs 8`）：约 **5.0 分钟**；
  - 缓存命中后稳态前向延迟（RTX 4090, causal, bf16）：`2×512×8×64` 约 **0.055 ms**，
    `4×1024×8×64` 约 **0.074 ms**，`4×1024×8×128` 约 **0.127 ms**（快于普通融合 SDPA 2–4.8×）。

## 常用环境变量（均为可选）

| 变量 | 作用 |
| --- | --- |
| `JITTOR_FLASH_ATTN_JITTOR_SRC` / `JITTOR_FLASH_ATTN_SRC` | 覆盖 `jittor-flash-attn setup` 登记的官方源码路径 |
| `JITTOR_FLASH_ATTN_JITTOR_REQUIRED` / `JITTOR_FLASH_ATTN_REQUIRED` | 设为 `1` 时构建失败直接报错，不静默退回 SDPA |
| `JITTOR_FLASH_ATTN_HEAD_DIMS` | 显式限定/预热 head dims（留空则按需增量编译） |
| `JITTOR_FLASH_ATTN_DTYPES` | 显式限定/预热 dtypes（留空则按需增量编译） |
| `JITTOR_CPP_EXTENSION_JOBS` / `MAX_JOBS` | 并发 `nvcc` 编译线程数（默认按核数与可用内存自动限流，最高 8） |
| `JITTOR_FLASH_ATTN_CAST_FLOAT32` | float32 输入的自动转换目标，例如 `bf16` |

## 文档

- [快速开始](docs/quickstart.md) · [测试](docs/testing.md) · [支持范围](docs/support.md) ·
  [验证状态](docs/validation.md) · [开发](docs/development.md)

原始日志、缓存和上游 checkout 不进入本仓库。
