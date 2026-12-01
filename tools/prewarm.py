#!/usr/bin/env python3
"""Compile the pinned kernels once, so a later start does not.

Prefer the installed CLI directly:

    jittor-flash-attn prewarm --head-dims 64,128 --dtypes bf16,fp16 --jobs 8

This script remains as a thin checkout wrapper forwarding to `jittor_flash_attn.cli`.
"""

import os
import sys


def main(argv=None):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from jittor_flash_attn.cli import main as cli_main

    args = list(sys.argv[1:] if argv is None else argv)
    return cli_main(["prewarm", *args])


if __name__ == "__main__":
    raise SystemExit(main())
