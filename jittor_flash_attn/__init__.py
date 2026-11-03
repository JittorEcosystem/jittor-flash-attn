"""The official FlashAttention API on Jittor, pinned to one release.

`jittor-compat`'s shim carries the bridge: it builds the official CUDA kernels
from a FlashAttention source checkout and calls them on Jittor Vars, so code
written against `flash_attn` runs unchanged. This package owns the pin and the
admission: which upstream release the bridge is validated against, where its
source tree has to be, and what the bridge reads from the environment.
"""

from .environment import DEFAULT_DTYPES, DEFAULT_HEAD_DIMS, VARIABLES, build_environment
from .pins import (
    ADMITTED_UPSTREAM_VERSIONS,
    EXECUTABLE_APIS,
    FRAMEWORK_COMMIT,
    FRAMEWORK_VERSION,
    PUBLIC_APIS,
    UPSTREAM_COMMIT,
    UPSTREAM_REPOSITORY,
    UPSTREAM_VERSION,
    check_source_root,
    compatibility,
    describe_versions,
)

__version__ = "2.0.0.dev1"

__all__ = [
    "ADMITTED_UPSTREAM_VERSIONS",
    "DEFAULT_DTYPES",
    "DEFAULT_HEAD_DIMS",
    "EXECUTABLE_APIS",
    "FRAMEWORK_COMMIT",
    "FRAMEWORK_VERSION",
    "PUBLIC_APIS",
    "UPSTREAM_COMMIT",
    "UPSTREAM_REPOSITORY",
    "UPSTREAM_VERSION",
    "VARIABLES",
    "build_environment",
    "check_source_root",
    "compatibility",
    "describe_versions",
    "install",
    "register",
]


def install(source_root=None, **options):
    """Resolve the pinned `flash_attn` API on this process's Jittor build."""
    from . import adapter

    return adapter.resolve(source_root=source_root, **options)


def register(register_module_patch=None):
    """`jittor.module_patches` entry point.

    jittor-compat discovers this whenever a downstream library is imported. It
    only seeds the environment; the bridge builds on the first real call, so a
    process that never touches attention pays nothing.
    """
    from .adapter import apply_environment

    applied = apply_environment()
    if register_module_patch is not None:
        # The bridge installs itself through the shim's module hooks; nothing
        # here replaces a `flash_attn` attribute, so the patch list stays empty.
        return None
    return applied
