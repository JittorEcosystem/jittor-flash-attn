"""The official FlashAttention API on Jittor, pinned to one release.

`jittor-compat`'s shim carries the bridge: it builds the official CUDA kernels
from a FlashAttention source checkout and calls them on Jittor Vars, so code
written against `flash_attn` runs unchanged. This package owns the pin and the
admission: which upstream release the bridge is validated against, where its
source tree has to be, and what the bridge reads from the environment.
"""

from .environment import (
    DEFAULT_DTYPES,
    DEFAULT_HEAD_DIMS,
    SOURCE_ENV_ALIASES,
    VARIABLES,
    build_environment,
    cache_root,
    config_path,
    default_source_cache_dir,
    discover_source_root,
    save_source_root,
)
from .pins import (
    ADMITTED_UPSTREAM_VERSIONS,
    CUTLASS_HEADER,
    EXECUTABLE_APIS,
    FRAMEWORK_COMMIT,
    FRAMEWORK_VERSION,
    PUBLIC_APIS,
    UPSTREAM_COMMIT,
    UPSTREAM_REPOSITORY,
    UPSTREAM_VERSION,
    check_cutlass_headers,
    check_source_root,
    compatibility,
    describe_versions,
)

__version__ = "2.0.0.dev1"

__all__ = [
    "ADMITTED_UPSTREAM_VERSIONS",
    "CUTLASS_HEADER",
    "DEFAULT_DTYPES",
    "DEFAULT_HEAD_DIMS",
    "EXECUTABLE_APIS",
    "FRAMEWORK_COMMIT",
    "FRAMEWORK_VERSION",
    "PUBLIC_APIS",
    "SOURCE_ENV_ALIASES",
    "UPSTREAM_COMMIT",
    "UPSTREAM_REPOSITORY",
    "UPSTREAM_VERSION",
    "VARIABLES",
    "build_environment",
    "cache_root",
    "check_cutlass_headers",
    "check_source_root",
    "compatibility",
    "config_path",
    "default_source_cache_dir",
    "describe_versions",
    "discover_source_root",
    "doctor",
    "install",
    "prewarm",
    "register",
    "save_source_root",
    "setup_source",
]


def install(source_root=None, **options):
    """Resolve the pinned `flash_attn` API on this process's Jittor build."""
    from . import adapter

    return adapter.resolve(source_root=source_root, **options)


def setup_source(source_root=None, **options):
    """Register an existing pinned checkout or fetch it into the managed cache."""
    from . import cli

    return cli.setup_source(source_root=source_root, **options)


def prewarm(source_root=None, **options):
    """Compile the requested FlashAttention kernels ahead of time in parallel."""
    from . import cli

    return cli.prewarm(source_root=source_root, **options)


def doctor(source_root=None):
    """Inspect build prerequisites, source tree, and active FlashAttention backend."""
    from . import cli

    return cli.doctor(source_root=source_root)


def register(register_module_patch=None):
    """`jittor.module_patches` entry point.

    jittor-compat discovers this whenever a downstream library is imported. It
    only seeds the managed source path when already configured; it never sets
    `REQUIRED=1` or pins `HEAD_DIMS`/`DTYPES` passively, so unrelated processes
    keep working and first-use calls compile only the requested kernel shape.
    """
    from .adapter import apply_passive_environment

    applied = apply_passive_environment()
    if register_module_patch is not None:
        return None
    return applied
