import unittest

from dietcode.contracts import KernelConfig
from dietcode.search_space import (
    H100_LIMITS, SpacePolicy, accumulators_per_thread, enumerate_configs,
    rejection_reason, shared_memory_bytes,
)


class SearchSpaceTests(unittest.TestCase):
    def test_default_space_size_and_validity(self):
        configs = enumerate_configs(H100_LIMITS)
        self.assertEqual(len(configs), 730)
        self.assertEqual(len(set(configs)), len(configs))
        policy = SpacePolicy()
        for config in configs:
            self.assertIsInstance(config, KernelConfig)
            self.assertLessEqual(shared_memory_bytes(config), H100_LIMITS["max_shared_mem"])
            self.assertLessEqual(32 * config.num_warps, H100_LIMITS["max_threads_per_block"])
            acc = accumulators_per_thread(config)
            self.assertTrue(policy.min_acc_per_thread <= acc <= policy.max_acc_per_thread)

    def test_deterministic_order(self):
        self.assertEqual(enumerate_configs(H100_LIMITS), enumerate_configs(dict(H100_LIMITS)))

    def test_smaller_shared_memory_shrinks_space(self):
        small = dict(H100_LIMITS, max_shared_mem=48 * 1024)
        configs = enumerate_configs(small)
        self.assertLess(len(configs), len(enumerate_configs(H100_LIMITS)))
        self.assertTrue(all(shared_memory_bytes(c) <= 48 * 1024 for c in configs))

    def test_hand_computed_cases(self):
        config = KernelConfig(128, 128, 64, 4, 3)
        self.assertEqual(shared_memory_bytes(config), (128 * 64 + 64 * 128) * 2 * 3)
        self.assertEqual(accumulators_per_thread(config), 128)
        self.assertIsNone(rejection_reason(config, H100_LIMITS))
        self.assertEqual(rejection_reason(KernelConfig(256, 256, 64, 8, 2), H100_LIMITS),
                         "too many accumulator registers per thread")
        self.assertEqual(rejection_reason(KernelConfig(16, 16, 32, 8, 2), H100_LIMITS),
                         "too little work per thread")
        self.assertIsNone(rejection_reason(KernelConfig(16, 16, 16, 2, 5), H100_LIMITS))
        self.assertEqual(rejection_reason(KernelConfig(256, 128, 128, 8, 5), H100_LIMITS),
                         "shared memory exceeds limit")
        self.assertEqual(rejection_reason(KernelConfig(24, 32, 32, 2, 2), H100_LIMITS),
                         "tile sizes must be multiples of 16")

    def test_custom_choices_and_bad_input(self):
        configs = enumerate_configs(H100_LIMITS, choices={"block_k": [32], "num_stages": [2]})
        self.assertTrue(configs)
        self.assertTrue(all(c.block_k == 32 and c.num_stages == 2 for c in configs))
        with self.assertRaises(ValueError):
            enumerate_configs({"max_shared_mem": 1})
        with self.assertRaises(ValueError):
            enumerate_configs(H100_LIMITS, choices={"group_m": [8]})


if __name__ == "__main__":
    unittest.main()
