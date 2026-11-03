"""A checkout is accepted or rejected by what a build actually needs."""

import pathlib
import tempfile
import unittest

from jittor_flash_attn import check_source_root


def _checkout(root, files=("csrc/flash_attn/flash_api.cpp", "csrc/flash_attn/src/flash.h")):
    for relative in files:
        path = pathlib.Path(root) / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("// pinned\n", encoding="utf-8")
    return root


class TestSourceRoot(unittest.TestCase):
    def test_a_pinned_layout_is_accepted(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertIsNone(check_source_root(_checkout(root)))

    def test_a_missing_kernel_source_is_named(self):
        with tempfile.TemporaryDirectory() as root:
            _checkout(root, files=("csrc/flash_attn/flash_api.cpp",))
            message = check_source_root(root)
            self.assertIn("csrc/flash_attn/src/flash.h", message)
            self.assertIn(root, message)

    def test_a_directory_without_the_sources_is_not_a_checkout(self):
        with tempfile.TemporaryDirectory() as root:
            message = check_source_root(root)
            self.assertIn("csrc/flash_attn/flash_api.cpp", message)

    def test_a_missing_path_is_reported_as_such(self):
        message = check_source_root("/nonexistent/flash-attention")
        self.assertTrue(message.startswith("not a directory:"))


if __name__ == "__main__":
    unittest.main()
