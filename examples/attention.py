"""One causal forward/backward through the pinned FlashAttention API."""

import os
import sys

import jittor as jt


def main():
    if not jt.flags.use_cuda:
        print("CUDA is not enabled in this Jittor build; the bridge needs an sm80+ GPU.")
        return 2
    import jittor_flash_attn

    source = jittor_flash_attn.discover_source_root()
    if not source:
        print("run `jittor-flash-attn setup` or set JITTOR_FLASH_ATTN_SRC to the pinned checkout")
        return 2

    flash_attn = jittor_flash_attn.install(source_root=source)
    import torch
    import torch.nn.functional as F

    batch, length, heads, dim = 2, 512, 8, 64
    q = torch.randn((batch, length, heads, dim), dtype=torch.bfloat16, device="cuda")
    k = torch.randn((batch, length, heads, dim), dtype=torch.bfloat16, device="cuda")
    v = torch.randn((batch, length, heads, dim), dtype=torch.bfloat16, device="cuda", requires_grad=True)

    out = flash_attn.flash_attn_func(q, k, v, causal=True)
    out.sum().backward()
    print("backend:", flash_attn.flashattn_jittor_backend())
    print("out", tuple(out.shape), out.dtype, "grad", tuple(v.grad.shape))

    # Same inputs through the portable causal path, for the error line.
    reference = F.scaled_dot_product_attention(
        q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.detach().transpose(1, 2).float(),
        is_causal=True).transpose(1, 2)
    delta = (out.float() - reference).abs().max().item()
    print("max abs difference against the causal SDPA path: %.6e" % delta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
