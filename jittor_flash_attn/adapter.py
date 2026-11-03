"""Resolve the official `flash_attn` API on Jittor, or say why not.

Nothing here imports `jittor` at module level: the host contracts (pins,
argument building, source-root checks) run on a machine with no Jittor install,
which is what makes them CI-cheap and honest about what they prove.
"""

import os

from .environment import VARIABLES, build_environment
from .pins import EXECUTABLE_APIS, PUBLIC_APIS, check_source_root

MISSING_RUNTIME = (
    "jittor is not importable, so the FlashAttention bridge cannot be resolved. "
    "Install the pinned framework (`pip install jittor-compat` from the commit in "
    "compatibility.json) or point JITTOR_SOURCE_ROOT at a checkout."
)

MISSING_BRIDGE = (
    "`import flash_attn` did not resolve to the Jittor bridge. Two causes dominate:\n"
    "  1. pybind11 headers are missing. The shim's torch/extension.h includes "
    "<pybind11/pybind11.h> unconditionally, and without it no extension compiles; the "
    "symptom is `No module named 'flash_attn_jittor_cuda'`. Run `pip install pybind11`.\n"
    "  2. JITTOR_FLASH_ATTN_JITTOR_SRC does not name a FlashAttention %s checkout "
    "(expected csrc/flash_attn/flash_api.cpp and csrc/flash_attn/src/flash.h).\n"
    "See docs/quickstart.md."
)


def apply_environment(**options):
    """Set the bridge variables this process does not already carry."""
    applied = build_environment(**options)
    for name, value in applied.items():
        os.environ.setdefault(name, value)
    return applied


def resolve(source_root=None, **options):
    """`install()`'s body: return the `flash_attn` module the process can use."""
    if source_root is not None:
        problem = check_source_root(source_root)
        if problem is not None:
            raise ValueError("JITTOR_FLASH_ATTN_JITTOR_SRC is not usable: " + problem)
        os.environ[VARIABLES["source_root"]] = os.fspath(source_root)
    apply_environment(**options)
    try:
        import jittor  # noqa: F401  (the bridge lives in jittor.compat.shim)
    except ImportError as error:
        raise ImportError(MISSING_RUNTIME) from error
    try:
        import flash_attn.flash_attn_interface as interface
    except ImportError as error:
        raise ImportError(MISSING_BRIDGE % os.environ.get(VARIABLES["source_root"], "<unset>")) from error
    return interface


def exported(interface):
    """Which pinned APIs the resolved module actually carries."""
    return tuple(name for name in PUBLIC_APIS if hasattr(interface, name))


def executable(interface):
    return tuple(name for name in EXECUTABLE_APIS if hasattr(interface, name))
