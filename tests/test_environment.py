"""The bridge's variables are built here, so that is what is checked."""

import unittest

from jittor_flash_attn import VARIABLES, build_environment


class TestEnvironment(unittest.TestCase):
    def test_defaults_keep_lazy_capability_selection(self):
        env = build_environment()
        self.assertEqual(env[VARIABLES["required"]], "1")
        self.assertNotIn(VARIABLES["head_dims"], env)
        self.assertNotIn(VARIABLES["dtypes"], env)
        self.assertNotIn(VARIABLES["source_root"], env)
        self.assertNotIn(VARIABLES["force_build"], env)
        self.assertNotIn(VARIABLES["jobs"], env)

    def test_every_value_is_a_string(self):
        env = build_environment(
            source_root="/tmp/flash-attention",
            required=False,
            head_dims=(64, 128),
            dtypes=("bf16", "fp16"),
            cast_float32="bf16",
            force_build=True,
            jobs=8,
        )
        self.assertEqual(env, {
            VARIABLES["source_root"]: "/tmp/flash-attention",
            VARIABLES["required"]: "0",
            VARIABLES["head_dims"]: "64,128",
            VARIABLES["dtypes"]: "bf16,fp16",
            VARIABLES["cast_float32"]: "bf16",
            VARIABLES["force_build"]: "1",
            VARIABLES["jobs"]: "8",
        })

    def test_a_float32_cast_policy_is_optional(self):
        self.assertNotIn(VARIABLES["cast_float32"], build_environment())


if __name__ == "__main__":
    unittest.main()
