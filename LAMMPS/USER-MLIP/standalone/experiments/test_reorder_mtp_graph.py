#!/usr/bin/env python3
"""Check that graph relabeling preserves operation order and adjoints."""

import unittest

from reorder_mtp_graph import graph_arrays, reorder

MODEL = """MTP
potential_tag = {"type":"MTP","model":"linear"}
alpha_moments_count = 8
alpha_index_basic_count = 2
alpha_index_times_count = 6
alpha_index_times = {{0, 0, 1, 2}, {0, 1, 2, 2}, {2, 0, 1, 3},
                     {1, 3, 1, 4}, {3, 3, 2, 5}, {4, 5, 1, 6}}
alpha_scalar_moments = 3
alpha_moment_mapping = {2, 4, 6}
"""


def evaluate(text):
    basic, moments, terms, mapping, _, _ = graph_arrays(text)
    values = [0.0] * moments
    values[:basic] = [0.7, -0.3]
    for left, right, coeff, out in terms:
        values[out] += coeff * values[left] * values[right]
    weights = [0.13, -0.29, 0.11]
    energy = sum(weights[i] * values[index] for i, index in enumerate(mapping))
    adjoint = [0.0] * moments
    for weight, index in zip(weights, mapping):
        adjoint[index] += weight
    for left, right, coeff, out in reversed(terms):
        adjoint[right] += adjoint[out] * coeff * values[left]
        adjoint[left] += adjoint[out] * coeff * values[right]
    return energy, values, adjoint


class ReorderTest(unittest.TestCase):
    def test_exact_graph_and_adjoint(self):
        energy, values, adjoint = evaluate(MODEL)
        for method in ("random", "frequency"):
            with self.subTest(method=method):
                result, permutation = reorder(MODEL, method, seed=42)
                new_energy, new_values, new_adjoint = evaluate(result)
                self.assertEqual(energy, new_energy)
                self.assertEqual(
                    [values[i] for i in range(len(values))],
                    [new_values[permutation[i]] for i in range(len(values))],
                )
                self.assertEqual(
                    [adjoint[i] for i in range(len(adjoint))],
                    [new_adjoint[permutation[i]] for i in range(len(adjoint))],
                )
                self.assertEqual(sorted(permutation), list(range(len(permutation))))
                self.assertEqual(permutation[:2], [0, 1])

    def test_rejects_invalid_graph_and_non_linear_head(self):
        with self.assertRaises(ValueError):
            reorder(MODEL.replace("{4, 5, 1, 6}", "{4, 9, 1, 6}"), "random")
        with self.assertRaises(ValueError):
            reorder(MODEL.replace('"model":"linear"', '"model":"nn"'), "frequency")


if __name__ == "__main__":
    unittest.main()
