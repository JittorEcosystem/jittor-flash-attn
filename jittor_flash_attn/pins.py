"""The upstream and framework versions this integration is validated against.

One place for the pin: `compatibility.json` records it for a reader, and every
module here reads it from these constants so the two cannot drift.
"""

import json
import os
import pathlib

PACKAGE = "jittor-flash-attn"
MODULE = "jittor_flash_attn"
VERSION = "2.0.0.dev1"

FRAMEWORK_REPOSITORY = "https://github.com/Jittor/jittor"
FRAMEWORK_COMMIT = "0a23c2410cf3571e15200466b4caf4019f90d8cf"
FRAMEWORK_VERSION = "2.0.2"

UPSTREAM_PACKAGE = "flash-attention"
UPSTREAM_REPOSITORY = "https://github.com/Dao-AILab/flash-attention"
UPSTREAM_VERSION = "2.7.4.post1"
UPSTREAM_COMMIT = "5231d95fe13733fb534c01895f7ea88c6a6c7793"
ADMITTED_UPSTREAM_VERSIONS = (UPSTREAM_VERSION,)

#: Everything the pinned release exports; `agent/skills/flash-attention-torch-compat`
#: enumerates the same set from the checkout's `attention_api`.
PUBLIC_APIS = (
    "flash_attn_func",
    "flash_attn_kvpacked_func",
    "flash_attn_qkvpacked_func",
    "flash_attn_varlen_func",
    "flash_attn_varlen_kvpacked_func",
    "flash_attn_varlen_qkvpacked_func",
    "flash_attn_with_kvcache",
)

#: The ones the training probe exercises; `flash_attn_with_kvcache` decodes a
#: cache and has no training counterpart, so it is not part of that protocol.
EXECUTABLE_APIS = PUBLIC_APIS[:6]

#: A checkout the bridge can build: 2.x keeps `flash_api.cpp` and its kernels here.
REQUIRED_SOURCE_FILES = (
    "csrc/flash_attn/flash_api.cpp",
    "csrc/flash_attn/src/flash.h",
)


def compatibility():
    """The parsed `compatibility.json`, beside this checkout's root."""
    path = pathlib.Path(__file__).resolve().parents[1] / "compatibility.json"
    return json.loads(path.read_text(encoding="utf-8"))


def describe_versions():
    return {
        "framework": FRAMEWORK_VERSION,
        "framework_commit": FRAMEWORK_COMMIT,
        "upstream": UPSTREAM_VERSION,
        "upstream_commit": UPSTREAM_COMMIT,
    }


def check_source_root(root):
    """Whether `root` is a FlashAttention checkout the bridge can build.

    Returns None when it is, or a message naming the first missing file. The
    bridge reports a missing *Python module* when it cannot build, which reads
    like an installation problem rather than a wrong or incomplete checkout;
    this check runs before it so the message points at the tree.
    """
    path = pathlib.Path(os.fspath(root))
    if not path.is_dir():
        return "not a directory: %s" % path
    for relative in REQUIRED_SOURCE_FILES:
        if not (path / relative).is_file():
            return "missing %s under %s" % (relative, path)
    return None
