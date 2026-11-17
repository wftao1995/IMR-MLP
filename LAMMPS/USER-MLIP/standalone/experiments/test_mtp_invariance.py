import unittest

from audit_mtp_invariance import audit


def model(z_coefficient=1, mapping=3):
    return f"""radial_funcs_count = 1
alpha_index_basic_count = 3
alpha_index_basic = {{ {{0,1,0,0}}, {{0,0,1,0}}, {{0,0,0,1}} }}
alpha_moments_count = 4
alpha_index_times_count = 3
alpha_index_times = {{ {{0,0,1,3}}, {{1,1,1,3}}, {{2,2,{z_coefficient},3}} }}
alpha_scalar_moments = 1
alpha_moment_mapping = {{{mapping}}}
moment_coeffs = {{0}}
"""


class InvarianceTests(unittest.TestCase):
    def test_squared_vector_norm_passes(self):
        result = audit(model(), environments=4, rotations=3)
        self.assertTrue(result["passed"])
        self.assertEqual(result["max_nu"], 1)
        self.assertEqual(result["failed_scalar_indices"], [])

    def test_broken_contraction_is_detected_despite_zero_fitted_weight(self):
        result = audit(model(z_coefficient=2), environments=4, rotations=3)
        self.assertFalse(result["passed"])
        self.assertEqual(result["failed_scalar_indices"], [0])

    def test_vector_component_cannot_be_mapped_as_scalar(self):
        self.assertFalse(audit(model(mapping=0), environments=4, rotations=3)["passed"])


if __name__ == "__main__":
    unittest.main()
