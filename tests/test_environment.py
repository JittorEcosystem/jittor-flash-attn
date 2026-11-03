"""The bridge's variables are built here, so that is what is checked."""

import unittest

from jittor_flash_attn import VARIABLES, build_environment


class TestEnvironment(unittest.TestCase):
    def test_defaults_require_the_bridge(self):
        env = build_environment()
        self.assertEqual(env[VARIABLES["required"]], "1")
        self.assertEqual(env[VARIABLES["head_dims"]], "64,128")
        self.assertEqual(env[VARIABLES["dtypes"]], "bf16,fp16")
        self.assertNotIn(VARIABLES["source_root"], env)
        self.assertNotIn(VARIABLES["force_build"], env)

    def test_every_value_is_a_string(self):
        env = build_environment(source_root="/tmp/flash-attention", required=False,
                                cast_float32="bf16", force_build=True)
        self.assertEqual(env, {
            VARIABLES["source_root"]: "/tmp/flash-attention",
            VARIABLES["required"]: "0",
            VARIABLES["head_dims"]: "64,128",
            VARIABLES["dtypes"]: "bf16,fp16",
            VARIABLES["cast_float32"]: "bf16",
            VARIABLES["force_build"]: "1",
        })

    def test_a_float32_cast_policy_is_optional(self):
        self.assertNotIn(VARIABLES["cast_float32"], build_environment())


if __name__ == "__main__":
    unittest.main()
