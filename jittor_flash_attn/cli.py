"""Command-line interface for setting up, diagnosing, and prewarming jittor-flash-attn.

Zero `jittor` or `torch` imports at module load time so host contract tests
stay fast and runtime-free.
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import sysconfig
import time

from . import adapter
from .environment import (
    DEFAULT_DTYPES,
    DEFAULT_HEAD_DIMS,
    VARIABLES,
    build_environment,
    config_path,
    default_source_cache_dir,
    discover_source_root,
    save_source_root,
)
from .pins import (
    UPSTREAM_COMMIT,
    UPSTREAM_REPOSITORY,
    UPSTREAM_VERSION,
    check_cutlass_headers,
    check_source_root,
)


def _run_git(args, cwd=None):
    cmd = ["git"] + (["-C", os.fspath(cwd)] if cwd is not None else []) + list(args)
    completed = subprocess.run(cmd, capture_output=True, text=True)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError("git command failed (%s): %s" % (" ".join(cmd), detail))
    return completed.stdout.strip()


def setup_source(source_root=None, *, destination=None,
                 repo_url=UPSTREAM_REPOSITORY, commit=UPSTREAM_COMMIT,
                 init_cutlass=True):
    """Register an existing checkout or fetch the pinned upstream source tree."""
    if source_root is not None:
        problem = check_source_root(source_root)
        if problem is not None:
            raise ValueError("JITTOR_FLASH_ATTN_JITTOR_SRC is not usable: " + problem)
        target = pathlib.Path(os.fspath(source_root)).expanduser().resolve()
        if init_cutlass and check_cutlass_headers(target) is not None and (target / ".git").exists():
            _run_git(["submodule", "update", "--init", "--depth", "1", "csrc/cutlass"], cwd=target)
        cutlass_problem = check_cutlass_headers(target)
        saved = save_source_root(target)
        return {
            "source_root": saved,
            "config_path": os.fspath(config_path()),
            "cutlass_ok": cutlass_problem is None,
            "cutlass_issue": cutlass_problem,
            "fetched": False,
        }

    target = pathlib.Path(
        os.fspath(destination) if destination is not None else default_source_cache_dir(commit)
    ).expanduser().resolve()
    fetched = False
    if check_source_root(target) is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        if not (target / ".git").exists():
            _run_git(["init", os.fspath(target)])
            _run_git(["remote", "add", "origin", repo_url], cwd=target)
        _run_git(["fetch", "--depth", "1", "origin", commit], cwd=target)
        _run_git(["checkout", "--force", "FETCH_HEAD"], cwd=target)
        fetched = True
    if init_cutlass and check_cutlass_headers(target) is not None and (target / ".git").exists():
        _run_git(["submodule", "update", "--init", "--depth", "1", "csrc/cutlass"], cwd=target)
    problem = check_source_root(target)
    if problem is not None:
        raise RuntimeError("fetched FlashAttention checkout is incomplete: " + problem)
    cutlass_problem = check_cutlass_headers(target)
    saved = save_source_root(target)
    return {
        "source_root": saved,
        "config_path": os.fspath(config_path()),
        "cutlass_ok": cutlass_problem is None,
        "cutlass_issue": cutlass_problem,
        "fetched": fetched,
    }


def _find_pybind11_status():
    try:
        import pybind11
        inc = pybind11.get_include()
        header = os.path.join(inc, "pybind11", "pybind11.h")
        return {
            "ok": os.path.isfile(header),
            "version": getattr(pybind11, "__version__", "unknown"),
            "include": inc,
        }
    except ImportError:
        return {"ok": False, "version": None, "include": None}


def doctor(source_root=None, *, probe_runtime=True):
    """Collect a full health report for the FlashAttention runtime bridge."""
    import contextlib
    import io

    py_inc = sysconfig.get_path("include") or ""
    frameobject = os.path.join(py_inc, "frameobject.h")
    pybind = _find_pybind11_status()

    explicit_problem = check_source_root(source_root) if source_root is not None else None
    discovered = None if explicit_problem else discover_source_root(source_root)
    cutlass_issue = check_cutlass_headers(discovered) if discovered else "source checkout missing"

    report = {
        "python": "%d.%d.%d" % sys.version_info[:3],
        "python_include": py_inc,
        "frameobject_h_ok": os.path.isfile(frameobject),
        "pybind11": pybind,
        "config_path": os.fspath(config_path()),
        "source_root": discovered,
        "source_ok": discovered is not None and explicit_problem is None,
        "source_issue": explicit_problem or (None if discovered else "run `jittor-flash-attn setup` or set JITTOR_FLASH_ATTN_SRC"),
        "cutlass_ok": cutlass_issue is None,
        "cutlass_issue": cutlass_issue,
        "pinned_upstream": "%s (%s)" % (UPSTREAM_VERSION, UPSTREAM_COMMIT[:10]),
        "jittor_importable": False,
        "cuda_enabled": False,
        "cuda_archs": [],
        "nvcc_path": None,
        "flash_backend": None,
        "compiled_head_dims": [],
        "compiled_dtypes": [],
        "build_dir": None,
        "object_cache_dir": None,
    }

    if not probe_runtime:
        return report

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            import jittor as jt
            from jittor import compiler as jt_compiler
        report["jittor_importable"] = True
        report["cuda_enabled"] = bool(getattr(jt.flags, "use_cuda", 0))
        report["cuda_archs"] = [int(a) for a in getattr(jt.flags, "cuda_archs", ())]
        report["nvcc_path"] = getattr(jt_compiler, "nvcc_path", None)
    except Exception as exc:
        report["jittor_error"] = str(exc)
        return report

    try:
        from jittor.compat.shim.backends import flash_attention as fa_backend
        if discovered:
            root_path = pathlib.Path(discovered)
            if hasattr(fa_backend, "_official_build_dir"):
                report["build_dir"] = fa_backend._official_build_dir(root_path)
            if hasattr(fa_backend, "_official_object_cache_dir"):
                report["object_cache_dir"] = fa_backend._official_object_cache_dir(root_path)
            if hasattr(fa_backend, "_official_head_dims"):
                report["compiled_head_dims"] = list(fa_backend._official_head_dims(root_path))
            if hasattr(fa_backend, "_official_dtypes"):
                report["compiled_dtypes"] = list(fa_backend._official_dtypes())
        report["flash_backend"] = fa_backend._BACKEND_NAME
    except Exception as exc:
        report["bridge_error"] = str(exc)
    return report


def prewarm(source_root=None, *, head_dims=DEFAULT_HEAD_DIMS,
            dtypes=DEFAULT_DTYPES, jobs=None, force_build=False):
    """Precompile official FlashAttention kernels in parallel and return timing info."""
    resolved = (
        os.path.abspath(os.path.expanduser(os.fspath(source_root)))
        if source_root is not None
        else discover_source_root()
    )
    if resolved is None:
        raise ValueError(
            "FlashAttention source checkout not found; run `jittor-flash-attn setup` "
            "or pass `--source /path/to/flash-attention`."
        )
    problem = check_source_root(resolved)
    if problem is not None:
        raise ValueError("JITTOR_FLASH_ATTN_JITTOR_SRC is not usable: " + problem)

    env_updates = build_environment(
        source_root=resolved,
        required=True,
        head_dims=head_dims,
        dtypes=dtypes,
        force_build=force_build,
        jobs=jobs,
    )
    for key, value in env_updates.items():
        os.environ[key] = value

    started = time.perf_counter()
    adapter.resolve(
        source_root=resolved,
        required=True,
        head_dims=head_dims,
        dtypes=dtypes,
        force_build=force_build,
        jobs=jobs,
    )
    import jittor as jt
    if not getattr(jt.flags, "use_cuda", 0):
        raise RuntimeError("CUDA is not enabled in this Jittor build; nothing to prewarm.")

    from jittor.compat.shim.backends import flash_attention as fa_backend
    backend = fa_backend.load_backend(force=True)
    if backend is None:
        raise RuntimeError(
            "FlashAttention official backend failed to build: %s"
            % (fa_backend.last_error() or "unknown error")
        )
    elapsed = time.perf_counter() - started
    root_path = pathlib.Path(resolved)
    return {
        "elapsed_sec": round(elapsed, 2),
        "backend": fa_backend.backend_name(),
        "source_root": resolved,
        "head_dims": list(getattr(backend, "_flashattn_jittor_head_dims", ())),
        "dtypes": list(getattr(backend, "_flashattn_jittor_dtypes", ())),
        "build_dir": (
            fa_backend._official_build_dir(root_path)
            if hasattr(fa_backend, "_official_build_dir")
            else None
        ),
        "object_cache_dir": (
            fa_backend._official_object_cache_dir(root_path)
            if hasattr(fa_backend, "_official_object_cache_dir")
            else None
        ),
    }


def _print_doctor(report):
    def mark(ok):
        return "OK" if ok else "MISSING"

    print("jittor-flash-attn doctor (pinned %s)" % report["pinned_upstream"])
    print("  python         : %s (frameobject.h: %s)" % (
        report["python"], mark(report["frameobject_h_ok"])))
    pb = report["pybind11"]
    print("  pybind11       : %s (%s)" % (
        mark(pb["ok"]), pb["version"] or "pip install 'pybind11>=2.11,<3'"))
    print("  source_root    : %s (%s)" % (
        mark(report["source_ok"]), report["source_root"] or report["source_issue"]))
    print("  cutlass        : %s (%s)" % (
        mark(report["cutlass_ok"]), "ready" if report["cutlass_ok"] else report["cutlass_issue"]))
    print("  jittor         : %s (cuda=%s, archs=%s, nvcc=%s)" % (
        mark(report["jittor_importable"]),
        report["cuda_enabled"],
        report["cuda_archs"],
        report["nvcc_path"] or "none",
    ))
    if report.get("object_cache_dir"):
        print("  object_cache   : %s" % report["object_cache_dir"])
    if report.get("build_dir"):
        print("  build_dir      : %s" % report["build_dir"])


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="jittor-flash-attn",
        description="Setup, diagnose, and prewarm the pinned FlashAttention runtime bridge on Jittor.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser("setup", help="Register an existing checkout or fetch the pinned upstream source.")
    p_setup.add_argument("--source", dest="source_root", default=None, help="Existing flash-attention checkout path.")
    p_setup.add_argument("--dest", dest="destination", default=None, help="Destination directory when fetching.")
    p_setup.add_argument("--no-cutlass", action="store_true", help="Skip initializing csrc/cutlass submodule.")

    p_prewarm = sub.add_parser("prewarm", help="Compile FlashAttention CUDA kernels ahead of time in parallel.")
    p_prewarm.add_argument("--source", dest="source_root", default=None, help="FlashAttention checkout path.")
    p_prewarm.add_argument("--head-dims", default=DEFAULT_HEAD_DIMS, help="Comma-separated head dims (default: %s)." % DEFAULT_HEAD_DIMS)
    p_prewarm.add_argument("--dtypes", default=DEFAULT_DTYPES, help="Comma-separated dtypes (default: %s)." % DEFAULT_DTYPES)
    p_prewarm.add_argument("--jobs", type=int, default=None, help="Parallel nvcc worker count (sets JITTOR_CPP_EXTENSION_JOBS).")
    p_prewarm.add_argument("--force", action="store_true", help="Force recompiling cached objects and .so.")

    p_doc = sub.add_parser("doctor", help="Check headers, pybind11, CUDA, source tree, and caches.")
    p_doc.add_argument("--source", dest="source_root", default=None, help="FlashAttention checkout path to inspect.")
    p_doc.add_argument("--no-runtime", action="store_true", help="Skip importing jittor (fast host-only check).")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON report.")

    args = parser.parse_args(argv)
    try:
        if args.command == "setup":
            info = setup_source(
                source_root=args.source_root,
                destination=args.destination,
                init_cutlass=not args.no_cutlass,
            )
            print("source_root : %s" % info["source_root"])
            print("config      : %s" % info["config_path"])
            print("cutlass     : %s" % ("OK" if info["cutlass_ok"] else info["cutlass_issue"]))
            return 0 if info["cutlass_ok"] else 2

        if args.command == "prewarm":
            info = prewarm(
                source_root=args.source_root,
                head_dims=args.head_dims,
                dtypes=args.dtypes,
                jobs=args.jobs,
                force_build=args.force,
            )
            print("warm in %.2f s (head_dims=%s, dtypes=%s)" % (
                info["elapsed_sec"],
                ",".join(str(d) for d in info["head_dims"]),
                ",".join(str(t) for t in info["dtypes"]),
            ))
            print("backend      : %s" % info["backend"])
            if info.get("object_cache_dir"):
                print("object_cache : %s" % info["object_cache_dir"])
            if info.get("build_dir"):
                print("build_dir    : %s" % info["build_dir"])
            return 0

        if args.command == "doctor":
            report = doctor(source_root=args.source_root, probe_runtime=not args.no_runtime)
            if args.json:
                print(json.dumps(report, indent=2, sort_keys=True))
            else:
                _print_doctor(report)
            ready = (
                report["frameobject_h_ok"]
                and report["pybind11"]["ok"]
                and report["source_ok"]
                and report["cutlass_ok"]
            )
            return 0 if ready else 2
    except (ValueError, RuntimeError, ImportError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
