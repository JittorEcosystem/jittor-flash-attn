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
FRAMEWORK_COMMIT = "cd9048efed59742982cffb4427b448309880dc2e"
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

CUTLASS_HEADER = "csrc/cutlass/include/cutlass/cutlass.h"


def _bundled_compatibility():
    return {
        "schema_version": 1,
        "package": PACKAGE,
        "module": MODULE,
        "version": VERSION,
        "framework_source": {
            "repository": FRAMEWORK_REPOSITORY,
            "commit": FRAMEWORK_COMMIT,
            "version": FRAMEWORK_VERSION,
        },
        "upstream": {
            "package": UPSTREAM_PACKAGE,
            "repository": UPSTREAM_REPOSITORY,
            "default_version": UPSTREAM_VERSION,
            "admitted_versions": list(ADMITTED_UPSTREAM_VERSIONS),
            "commit": UPSTREAM_COMMIT,
            "source_layout": list(REQUIRED_SOURCE_FILES),
        },
        "entry_point": MODULE,
        "apis": {
            "public": list(PUBLIC_APIS),
            "training_probe": list(EXECUTABLE_APIS),
        },
        "prerequisites": {
            "python": ["pybind11>=2.11,<3"],
            "build": ["an nvcc matching the framework's CUDA wheel"],
            "environment": [
                "JITTOR_FLASH_ATTN_JITTOR_SRC",
                "JITTOR_FLASH_ATTN_JITTOR_REQUIRED",
                "JITTOR_FLASH_ATTN_HEAD_DIMS",
                "JITTOR_FLASH_ATTN_DTYPES",
                "JITTOR_CPP_EXTENSION_JOBS",
            ],
        },
        "validation": {
            "host": "pins, environment building, source-root checks, CLI, package boundary",
            "cuda": "flash_attn_func and all 5 packed/varlen entries forward+backward verified on sm89 (RTX 4090) at cd9048efed59; flash_attn_with_kvcache unverified",
            "rocm": "unsupported",
            "ascend": "unsupported",
        },
    }


def compatibility():
    """The parsed `compatibility.json` in a checkout, or the pinned metadata in a wheel."""
    path = pathlib.Path(__file__).resolve().parents[1] / "compatibility.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return _bundled_compatibility()


def check_cutlass_headers(root):
    """Whether `root` carries the CUTLASS submodule headers needed by nvcc."""
    path = pathlib.Path(os.fspath(root))
    header = path / CUTLASS_HEADER
    if not header.is_file():
        return "missing %s under %s" % (CUTLASS_HEADER, path)
    return None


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
