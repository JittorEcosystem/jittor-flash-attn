"""The environment the bridge reads, built in one place.

`jittor.compat.shim.backends.flash_attention` is configured entirely through
`JITTOR_FLASH_ATTN_*` variables; the same names appear in the runbook and in
`examples/`. A caller that sets them by hand in three places drifts, so this
module builds the mapping and `install()` applies it.
"""

VARIABLES = {
    "source_root": "JITTOR_FLASH_ATTN_JITTOR_SRC",
    "required": "JITTOR_FLASH_ATTN_JITTOR_REQUIRED",
    "head_dims": "JITTOR_FLASH_ATTN_HEAD_DIMS",
    "dtypes": "JITTOR_FLASH_ATTN_DTYPES",
    "cast_float32": "JITTOR_FLASH_ATTN_CAST_FLOAT32",
    "force_build": "JITTOR_FLASH_ATTN_FORCE_BUILD",
}

DEFAULT_HEAD_DIMS = "64,128"
DEFAULT_DTYPES = "bf16,fp16"


def build_environment(source_root=None, required=True, head_dims=DEFAULT_HEAD_DIMS,
                      dtypes=DEFAULT_DTYPES, cast_float32=None, force_build=None):
    """The variables to apply before the first `import flash_attn`.

    `required=True` turns a bridge that cannot build into a hard failure. The
    default is on because a silent fallback to the SDPA path is exactly the
    failure this pin exists to prevent: a server that "works" at a third of the
    speed, or a piecewise attention that differs in the last bits.
    """
    values = {
        "source_root": source_root,
        "required": "1" if required else "0",
        "head_dims": head_dims,
        "dtypes": dtypes,
        "cast_float32": cast_float32,
        "force_build": "1" if force_build else None,
    }
    return {VARIABLES[key]: str(value) for key, value in values.items() if value is not None}
