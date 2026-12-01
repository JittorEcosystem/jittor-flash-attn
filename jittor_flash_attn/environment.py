"""The environment and managed source cache the bridge reads, built in one place.

`jittor.compat.shim.backends.flash_attention` is configured through
`JITTOR_FLASH_ATTN_*` variables. Keeping discovery, cache layout, and variable
construction in one module avoids hand-written env drift across CLI, adapter,
and docs, while letting the bridge compile only the requested (head_dim, dtype)
on demand unless prewarmed explicitly.
"""

import json
import os
import pathlib

from .pins import UPSTREAM_COMMIT, check_source_root

VARIABLES = {
    "source_root": "JITTOR_FLASH_ATTN_JITTOR_SRC",
    "source_root_short": "JITTOR_FLASH_ATTN_SRC",
    "required": "JITTOR_FLASH_ATTN_JITTOR_REQUIRED",
    "required_short": "JITTOR_FLASH_ATTN_REQUIRED",
    "head_dims": "JITTOR_FLASH_ATTN_HEAD_DIMS",
    "dtypes": "JITTOR_FLASH_ATTN_DTYPES",
    "cast_float32": "JITTOR_FLASH_ATTN_CAST_FLOAT32",
    "force_build": "JITTOR_FLASH_ATTN_FORCE_BUILD",
    "jobs": "JITTOR_CPP_EXTENSION_JOBS",
}

SOURCE_ENV_ALIASES = (
    "JITTOR_FLASH_ATTN_JITTOR_SRC",
    "JITTOR_FLASH_ATTN_SRC",
    "FLASHATTN_JITTOR_SRC",
    "FLASH_ATTN_JITTOR_SRC",
    "FLASHATTNJITTOR_SRC",
)

DEFAULT_HEAD_DIMS = "64,128"
DEFAULT_DTYPES = "bf16,fp16"


def _format_csv(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple, set)):
        parts = [str(item).strip() for item in value if str(item).strip()]
        return ",".join(parts) if parts else None
    text = str(value).strip()
    return text or None


def cache_root():
    """Base directory for managed FlashAttention source checkouts and config."""
    jittor_home = os.environ.get("JITTOR_HOME")
    if jittor_home:
        return pathlib.Path(os.path.expanduser(jittor_home)) / "flash_attn"
    return pathlib.Path.home() / ".cache" / "jittor" / "flash_attn"


def default_source_cache_dir(commit=UPSTREAM_COMMIT):
    """Default checkout location populated by `jittor-flash-attn setup`."""
    return cache_root() / "src" / str(commit)[:12]


def config_path():
    """User-level JSON file remembering a registered FlashAttention checkout."""
    return cache_root() / "config.json"


def load_saved_source_root():
    """Return the source path saved by `jittor-flash-attn setup`, if present."""
    path = config_path()
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    value = data.get("source_root") if isinstance(data, dict) else None
    return str(value) if value else None


def save_source_root(root):
    """Persist a validated FlashAttention source checkout path for auto-discovery."""
    resolved = str(pathlib.Path(os.fspath(root)).expanduser().resolve())
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, ValueError):
            data = {}
    data["source_root"] = resolved
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return resolved


def discover_source_root(explicit=None):
    """Find a usable FlashAttention checkout without requiring manual exports.

    Search order:
      1. Explicit `explicit` path argument.
      2. Configured `JITTOR_FLASH_ATTN_*SRC` environment variables.
      3. Saved path from `jittor-flash-attn setup` (`config.json`).
      4. Default managed cache directory (`default_source_cache_dir()`).
    """
    candidates = []
    if explicit is not None:
        candidates.append(os.fspath(explicit))
    for name in SOURCE_ENV_ALIASES:
        raw = os.environ.get(name)
        if raw:
            candidates.append(raw)
    saved = load_saved_source_root()
    if saved:
        candidates.append(saved)
    candidates.append(os.fspath(default_source_cache_dir()))

    for candidate in candidates:
        expanded = os.path.expanduser(str(candidate))
        if check_source_root(expanded) is None:
            return os.path.abspath(expanded)
    return None


def build_environment(source_root=None, required=True, head_dims=None,
                      dtypes=None, cast_float32=None, force_build=None,
                      jobs=None):
    """Build bridge environment variables.

    `head_dims` and `dtypes` default to `None` so the runtime bridge compiles
    only the exact `(head_dim, dtype)` pairs the caller actually uses instead
    of building 24 CUDA kernels upfront. Pass explicit values (or use
    `jittor-flash-attn prewarm`) to precompile a fixed set ahead of time.
    """
    values = {
        "source_root": os.fspath(source_root) if source_root is not None else None,
        "required": None if required is None else ("1" if required else "0"),
        "head_dims": _format_csv(head_dims),
        "dtypes": _format_csv(dtypes),
        "cast_float32": cast_float32,
        "force_build": "1" if force_build else None,
        "jobs": str(int(jobs)) if jobs is not None else None,
    }
    return {VARIABLES[key]: str(value) for key, value in values.items() if value is not None}
