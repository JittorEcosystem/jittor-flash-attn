"""What this package may and may not pull in.

The host contracts run on a machine with no Jittor and no PyTorch. A module
level import of either would make the whole suite silently meaningless there,
so it is pinned rather than assumed. The "no runtime" case is simulated with an
import hook: this suite must give the same answer on a machine where a Jittor
happens to be importable as on one where it is not.
"""

import builtins
import subprocess
import sys
import unittest
from unittest import mock

from jittor_flash_attn import adapter


def _without_jittor(import_name):
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == import_name or name.startswith(import_name + "."):
            raise ImportError("simulated absence of %s" % import_name)
        return real_import(name, *args, **kwargs)

    return mock.patch.object(builtins, "__import__", guarded)


class TestBoundary(unittest.TestCase):
    def test_importing_the_package_pulls_no_runtime(self):
        source = (
            "import sys; import jittor_flash_attn; "
            "print('jittor' in sys.modules, 'torch' in sys.modules)"
        )
        completed = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), "False False")

    def test_resolving_without_jittor_says_so(self):
        with _without_jittor("jittor"):
            with self.assertRaises(ImportError) as caught:
                adapter.resolve()
        self.assertIn("jittor is not importable", str(caught.exception))

    def test_the_missing_bridge_message_names_both_causes(self):
        self.assertIn("pybind11", adapter.MISSING_BRIDGE)
        self.assertIn("JITTOR_FLASH_ATTN_JITTOR_SRC", adapter.MISSING_BRIDGE)

    def test_an_unusable_source_root_fails_before_the_bridge(self):
        with self.assertRaises(ValueError) as caught:
            adapter.resolve(source_root="/nonexistent/flash-attention")
        self.assertIn("not a directory", str(caught.exception))

    def test_passive_register_never_forces_required_or_dims(self):
        import os
        import tempfile
        import jittor_flash_attn

        with tempfile.TemporaryDirectory() as home:
            env = {
                "JITTOR_HOME": home,
            }
            with mock.patch.dict(os.environ, env, clear=True):
                applied = jittor_flash_attn.register()
                self.assertEqual(applied, {})
                self.assertNotIn("JITTOR_FLASH_ATTN_JITTOR_REQUIRED", os.environ)
                self.assertNotIn("JITTOR_FLASH_ATTN_HEAD_DIMS", os.environ)
                self.assertNotIn("JITTOR_FLASH_ATTN_DTYPES", os.environ)


if __name__ == "__main__":
    unittest.main()
