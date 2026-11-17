import unittest

from run_mtp_ablation import execution_layout, read_processor_grid


class LayoutTests(unittest.TestCase):
    def test_allocation_relative_order_and_reserved_cores(self):
        available = [4, 6, 8, 10]
        self.assertEqual(execution_layout({}, available), (available, None))
        self.assertEqual(
            execution_layout({"cpu_indices": [3, 1], "processors": [1, 2, 1]}, available),
            ([10, 6], [1, 2, 1]),
        )
        self.assertEqual(available, [4, 6, 8, 10])

    def test_invalid_indices_grids_and_memory_policy_are_rejected(self):
        candidates = (
            [{"cpu_indices": value} for value in ([], [0, 0], [-1], [4], [True], [1.0], "0,1")]
            + [{"processors": value} for value in ([1, 1, 3], [0, 2, 2], [True, 2, 2], [2, 2])]
            + [{"numa_policy": "unknown"}]
        )
        for config in candidates:
            with self.subTest(config=config), self.assertRaises(ValueError):
                execution_layout(config, [4, 6, 8, 10])

    def test_observed_grid_uses_final_replicated_box(self):
        self.assertEqual(
            read_processor_grid(
                "  2 by 2 by 1 MPI processor grid\n  1 by 2 by 2 MPI processor grid\n"
            ),
            [1, 2, 2],
        )
        with self.assertRaises(ValueError):
            read_processor_grid("LAMMPS failed before creating the simulation box")


if __name__ == "__main__":
    unittest.main()
