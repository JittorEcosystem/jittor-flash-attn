"""Resolve the official `flash_attn` API on Jittor, or say why not.

Nothing here imports `jittor` at module level: the host contracts (pins,
argument building, source-root checks) run on a machine with no Jittor install,
which is what makes them CI-cheap and honest about what they prove.
"""

import os

from .environment import VARIABLES, build_environment, discover_source_root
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
    "symptom is `No module named 'flash_attn_jittor_cuda'`. Run `pip install 'pybind11>=2.11,<3'`.\n"
    "  2. JITTOR_FLASH_ATTN_JITTOR_SRC does not name a FlashAttention %s checkout "
    "(expected csrc/flash_attn/flash_api.cpp and csrc/flash_attn/src/flash.h).\n"
    "Run `jittor-flash-attn setup` (or `jittor-flash-attn doctor`) — see docs/quickstart.md."
)


def apply_environment(**options):
    """Set explicit bridge variables this process does not already carry."""
    applied = build_environment(**options)
    for name, value in applied.items():
        os.environ.setdefault(name, value)
    return applied


def apply_passive_environment():
    """Safe entry-point hook for `jittor.module_patches`.

    Never forces `REQUIRED=1` or locks `HEAD_DIMS`/`DTYPES`: merely having
    `jittor-flash-attn` installed must not break CPU runs or SDPA fallbacks on
    unconfigured machines, nor force eager compilation of unused head dims.
    If a valid checkout has already been registered via `jittor-flash-attn setup`
    or cached under `$JITTOR_HOME/flash_attn`, seed `JITTOR_FLASH_ATTN_JITTOR_SRC`
    so bare `import torch; from flash_attn import flash_attn_func` works with
    zero manual exports.
    """
    discovered = discover_source_root()
    if not discovered:
        return {}
    os.environ.setdefault(VARIABLES["source_root"], discovered)
    return {VARIABLES["source_root"]: os.environ[VARIABLES["source_root"]]}


def _activate_torch_shim():
    """Ensure `flash_attn` stub is importable even without JITTOR_TORCH_SHIM=1."""
    try:
        from jittor.compat import shim as jt_shim
        jt_shim.activate()
    except Exception:
        pass


def resolve(source_root=None, **options):
    """`install()`'s body: return the top-level `flash_attn` module on Jittor."""
    if source_root is not None:
        problem = check_source_root(source_root)
        if problem is not None:
            raise ValueError("JITTOR_FLASH_ATTN_JITTOR_SRC is not usable: " + problem)
        resolved_source = os.path.abspath(os.path.expanduser(os.fspath(source_root)))
        os.environ[VARIABLES["source_root"]] = resolved_source
    else:
        resolved_source = discover_source_root()
        if resolved_source is not None:
            os.environ.setdefault(VARIABLES["source_root"], resolved_source)

    apply_environment(**options)
    try:
        import jittor  # noqa: F401  (the bridge lives in jittor.compat.shim)
    except ImportError as error:
        raise ImportError(MISSING_RUNTIME) from error

    _activate_torch_shim()
    try:
        import flash_attn
        import flash_attn.flash_attn_interface  # noqa: F401
    except ImportError as error:
        raise ImportError(
            MISSING_BRIDGE % os.environ.get(VARIABLES["source_root"], "<unset>")
        ) from error
    return flash_attn


def exported(interface):
    """Which pinned APIs the resolved module actually carries."""
    return tuple(name for name in PUBLIC_APIS if hasattr(interface, name))


def executable(interface):
    return tuple(name for name in EXECUTABLE_APIS if hasattr(interface, name))
