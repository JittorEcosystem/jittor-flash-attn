# 示例

`attention.py` 用 `jittor_flash_attn.install()` 取到官方 API，跑一次带因果掩码的
前向和反向，并打印形状、dtype 与最大绝对误差（与 `jittor.nn.scaled_dot_product_attention`
的因果实现对比）。

```bash
export JITTOR_FLASH_ATTN_JITTOR_SRC=/path/to/flash-attention
python examples/attention.py
```

需要 sm80+ 显卡和 pin 住的上游源码树；没有 CUDA 时脚本会明确说明退出，不会静默
退回普通 SDPA。
