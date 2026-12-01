"""Host tests for CLI setup, managed source discovery, and doctor diagnostics."""

import io
import json
import os
import pathlib
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import jittor_flash_attn as pkg
from jittor_flash_attn import cli


def _make_checkout(root, with_cutlass=True):
    root = pathlib.Path(root)
    (root / "csrc" / "flash_attn").mkdir(parents=True, exist_ok=True)
    (root / "csrc" / "flash_attn" / "src").mkdir(parents=True, exist_ok=True)
    (root / "csrc" / "flash_attn" / "flash_api.cpp").write_text("// api\n", encoding="utf-8")
    (root / "csrc" / "flash_attn" / "src" / "flash.h").write_text("// header\n", encoding="utf-8")
    if with_cutlass:
        cutlass = root / "csrc" / "cutlass" / "include" / "cutlass"
        cutlass.mkdir(parents=True, exist_ok=True)
        (cutlass / "cutlass.h").write_text("// cutlass\n", encoding="utf-8")
    return root


class TestCliAndDiscovery(unittest.TestCase):
    def test_setup_registers_existing_checkout_and_enables_passive_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = pathlib.Path(tmp) / "jt_home"
            src = _make_checkout(pathlib.Path(tmp) / "fa_src", with_cutlass=True)
            with mock.patch.dict(os.environ, {"JITTOR_HOME": str(home)}, clear=True):
                rc = cli.main(["setup", "--source", str(src)])
                self.assertEqual(rc, 0)
                self.assertEqual(pkg.discover_source_root(), str(src.resolve()))
                applied = pkg.register()
                self.assertEqual(
                    applied,
                    {"JITTOR_FLASH_ATTN_JITTOR_SRC": str(src.resolve())},
                )
                self.assertNotIn("JITTOR_FLASH_ATTN_JITTOR_REQUIRED", os.environ)

    def test_setup_rejects_incomplete_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = pathlib.Path(tmp) / "jt_home"
            empty = pathlib.Path(tmp) / "empty"
            empty.mkdir()
            with mock.patch.dict(os.environ, {"JITTOR_HOME": str(home)}, clear=True):
                rc = cli.main(["setup", "--source", str(empty)])
                self.assertEqual(rc, 2)

    def test_doctor_emits_structured_json_without_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = pathlib.Path(tmp) / "jt_home"
            src = _make_checkout(pathlib.Path(tmp) / "fa_src", with_cutlass=True)
            buf = io.StringIO()
            with mock.patch.dict(os.environ, {"JITTOR_HOME": str(home)}, clear=True), \
                    redirect_stdout(buf):
                cli.main(["doctor", "--source", str(src), "--no-runtime", "--json"])
            report = json.loads(buf.getvalue())
            self.assertTrue(report["source_ok"])
            self.assertTrue(report["cutlass_ok"])
            self.assertFalse(report["jittor_importable"])
            self.assertEqual(report["source_root"], str(src.resolve()))


if __name__ == "__main__":
    unittest.main()
