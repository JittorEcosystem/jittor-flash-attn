"""One causal forward/backward through the pinned FlashAttention API."""

import os
import sys

import jittor as jt


def main():
    if not jt.flags.use_cuda:
        print("CUDA is not enabled in this Jittor build; the bridge needs an sm80+ GPU.")
        return 2
    source = os.environ.get("JITTOR_FLASH_ATTN_JITTOR_SRC")
    if not source:
        print("set JITTOR_FLASH_ATTN_JITTOR_SRC to the pinned flash-attention checkout")
        return 2
    import jittor_flash_attn

    flash_attn = jittor_flash_attn.install(source_root=source)
    batch, length, heads, dim = 2, 512, 8, 64
    q = jt.randn([batch, length, heads, dim]).half()
    k = jt.randn([batch, length, heads, dim]).half()
    v = jt.randn([batch, length, heads, dim]).half()
    q.stop_grad()
    k.stop_grad()
    v.start_grad()

    out = flash_attn.flash_attn_func(q, k, v, causal=True)
    out.sum().backward()
    print("out", tuple(out.shape), out.dtype, "grad", tuple(v.grad.shape))

    # Same inputs through the portable causal path, for the error line.
    reference = jt.nn.scaled_dot_product_attention(
        q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float(),
        is_causal=True).transpose(1, 2)
    delta = (out.float() - reference).abs().max().item()
    print("max abs difference against the causal SDPA path: %.6e" % delta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
