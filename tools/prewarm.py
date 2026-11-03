#!/usr/bin/env python3
"""Compile the pinned kernels once, so a later start does not.

Run this while an image is built, or once on a machine whose cache is shared:

    JITTOR_FLASH_ATTN_JITTOR_SRC=/path/to/flash-attention \
    JITTOR_FLASH_ATTN_HEAD_DIMS=64,128 \
    JITTOR_FLASH_ATTN_DTYPES=bf16,fp16 \
    python tools/prewarm.py

It calls the same `install()` a user calls and prints where the compiled
extension landed and how long it took. Exit code 2 means CUDA (or the source
tree) is missing; there is nothing to warm on such a machine.
"""

import os
import sys
import time


def main():
    source = os.environ.get("JITTOR_FLASH_ATTN_JITTOR_SRC")
    if not source:
        print("set JITTOR_FLASH_ATTN_JITTOR_SRC to the pinned flash-attention checkout")
        return 2
    import jittor as jt

    if not jt.flags.use_cuda:
        print("CUDA is not enabled in this Jittor build; nothing to warm")
        return 2
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import jittor_flash_attn

    started = time.time()
    jittor_flash_attn.install(source_root=source)
    # `install()` resolves the stub; the first real call is what compiles a
    # kernel that has not been built yet. Warm the common shape explicitly.
    import flash_attn.flash_attn_interface as interface

    q = jt.randn([1, 128, 8, 64]).bfloat16()
    out = interface.flash_attn_func(q, q, q, causal=True)
    out.sync()
    print("warm in %.1f s" % (time.time() - started))
    print("cache: " + os.path.join(os.path.expanduser("~"), ".cache", "jittor"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
