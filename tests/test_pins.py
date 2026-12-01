"""The pin is one fact recorded in two places, and both have to agree."""

import re
import unittest

import jittor_flash_attn as pkg


class TestPins(unittest.TestCase):
    def test_compatibility_json_matches_the_constants(self):
        data = pkg.compatibility()
        self.assertEqual(data["package"], "jittor-flash-attn")
        self.assertEqual(data["module"], "jittor_flash_attn")
        self.assertEqual(data["framework_source"]["commit"], pkg.FRAMEWORK_COMMIT)
        self.assertEqual(data["framework_source"]["version"], pkg.FRAMEWORK_VERSION)
        self.assertEqual(data["upstream"]["default_version"], pkg.UPSTREAM_VERSION)
        self.assertEqual(data["upstream"]["commit"], pkg.UPSTREAM_COMMIT)
        self.assertEqual(tuple(data["upstream"]["admitted_versions"]), pkg.ADMITTED_UPSTREAM_VERSIONS)
        self.assertEqual(tuple(data["apis"]["public"]), pkg.PUBLIC_APIS)
        self.assertEqual(tuple(data["apis"]["training_probe"]), pkg.EXECUTABLE_APIS)

    def test_the_pinned_release_is_admitted(self):
        self.assertIn(pkg.UPSTREAM_VERSION, pkg.ADMITTED_UPSTREAM_VERSIONS)

    def test_versions_are_release_shaped(self):
        # A pin written "latest" or a branch name is not a pin.
        self.assertRegex(pkg.UPSTREAM_VERSION, r"^\d+\.\d+\.\d+")
        self.assertRegex(pkg.FRAMEWORK_VERSION, r"^\d+\.\d+\.\d+$")
        for commit in (pkg.UPSTREAM_COMMIT, pkg.FRAMEWORK_COMMIT):
            self.assertRegex(commit, r"^[0-9a-f]{40}$")

    def test_the_training_probe_is_a_prefix_of_the_public_api(self):
        # The probe drops `flash_attn_with_kvcache`, which decodes a cache and
        # has no training counterpart; anything else would be a silent gap.
        self.assertEqual(pkg.PUBLIC_APIS[:len(pkg.EXECUTABLE_APIS)], pkg.EXECUTABLE_APIS)
        self.assertEqual(set(pkg.PUBLIC_APIS) - set(pkg.EXECUTABLE_APIS), {"flash_attn_with_kvcache"})

    def test_describe_versions_names_both_sides(self):
        text = pkg.describe_versions()
        self.assertEqual(text["upstream"], pkg.UPSTREAM_VERSION)
        self.assertEqual(text["framework"], pkg.FRAMEWORK_VERSION)
        self.assertTrue(re.search("flash", pkg.UPSTREAM_REPOSITORY))

    def test_bundled_compatibility_matches_checkout_json(self):
        from jittor_flash_attn import pins
        self.assertEqual(pins._bundled_compatibility(), pkg.compatibility())


if __name__ == "__main__":
    unittest.main()
