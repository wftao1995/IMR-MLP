import os

import numpy as np
import pytest
import imrmlp


def small_model(path):
    lines = [
        'MTP',
        'version = 1.1.0',
        'potential_name = MTP1m',
        'scaling = 1',
        'species_count = 2',
        'potential_tag =',
        'radial_basis_split = 1',
    ]
    for a in range(2):
        for b in range(2):
            lines += [
                f'pair {a} {b}',
                'radial_basis_type = ' + ('RBChebyCos' if a != b else 'RBChebyshev'),
                'min_dist = 0.5',
                f'max_dist = {5 if a != b else 4}',
                'radial_basis_size = 2',
            ]
    lines += ['radial_funcs_count = 1', 'radial_coeffs']
    for a in range(2):
        for b in range(2):
            lines += [f'{a}-{b}', '{' + format(0.7 - 0.15 * a - 0.1 * b, '.17g') + ', -0.20}']
    lines += [
        'alpha_moments_count = 5',
        'alpha_index_basic_count = 4',
        'alpha_index_basic = {{0,0,0,0},{0,1,0,0},{0,0,1,0},{0,0,0,1}}',
        'alpha_index_times_count = 3',
        'alpha_index_times = {{1,1,1,4},{2,2,1,4},{3,3,1,4}}',
        'alpha_scalar_moments = 2',
        'alpha_moment_mapping = {0,4}',
        'species_coeffs = {0.3,-0.1}',
        'moment_coeffs = {1.2,-0.4}',
    ]
    path.write_text('\n'.join(lines) + '\n')



def geometry(n):
    return imrmlp.Atoms(
        numbers=[13, 28, 13, 28], elements=["Al", "Ni"], pbc=False,
        cell=np.eye(3) * 20,
        positions=[[1.1, 1.3, 1.5], [3.2, 1.6, 1.8], [1.7, 3.8, 2.1], [3.7, 3.3, 3.5]],
    )

@pytest.mark.parametrize("kind", ["hvp", "hessian", "mixed"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_analytic_training_and_reload(tmp_path, kind, device):
    if device == "cuda" and os.environ.get("IMRMLP_GPU_TEST_DEVICE") != "cuda":
        pytest.skip("Set IMRMLP_GPU_TEST_DEVICE=cuda for device execution")
    path = tmp_path / "source.mtp"
    small_model(path)
    teacher = imrmlp.Potential(path)
    student = imrmlp.Potential(path)
    coefficients = teacher.coefficients
    coefficients[-2:] += [0.03, -0.01]
    teacher.coefficients = coefficients
    a = geometry(4)
    directions = np.sin(np.arange(24).reshape(12, 2) * 0.31)
    target = np.column_stack(
        [teacher.hessian_vector_product(a, directions[:, k], method="analytic") for k in range(2)]
    )
    if kind != "hessian":
        a.set_hvp(directions, target)
    if kind != "hvp":
        a.set_hessian(teacher.hessian(a, method="analytic"))
    if kind == "mixed":
        teacher.calculate(a)
    original = (a.positions.copy(), a.hvp_targets.copy(), a.hessian.copy())
    saved = tmp_path / "fitted.mtp"
    fit = imrmlp.NonlinearTrainer(
        curvature_method="analytic",
        device=device,
        energy_weight=0.2 if kind == "mixed" else 0,
        force_weight=0.1 if kind == "mixed" else 0,
        stress_weight=0,
        hvp_weight=0.7 if kind != "hessian" else 0,
        hessian_weight=0.4 if kind != "hvp" else 0,
        linear_refit="off",
        weight_L2=0,
        penalty_weight=0,
        skip_preinit=True,
        trainable_groups=["moment"],
        max_iterations=3,
        bfgs_grad_tol=1e-12,
        bfgs_conv_tol=0,
        bfgs_step_tol=0,
        gpu_hvp_memory_mib=64,
        gpu_hvp_host_memory_mib=16,
        save_to=saved,
    )
    result = fit.train(student, [a], [a])
    assert np.isfinite(result.loss)
    assert result.execution["curvature_method"] == "analytic"
    restored = imrmlp.Potential(saved)
    np.testing.assert_allclose(restored.coefficients, student.coefficients, atol=1e-12, rtol=1e-12)
    for actual, expected in zip((a.positions, a.hvp_targets, a.hessian), original):
        np.testing.assert_array_equal(actual, expected)
    if device == "cuda":
        counters = result.execution["runtime"]
        assert counters["analytic_curvature_gradient_calls"] > 0
        assert counters["hvp_pair_loss_calls"] == 0
        assert counters["training_force_download_bytes"] == 0



def test_gpu_budget_rejected_before_consuming_training_data(tmp_path):
    if os.environ.get("IMRMLP_GPU_TEST_DEVICE") != "cuda":
        pytest.skip("Set IMRMLP_GPU_TEST_DEVICE=cuda for device execution")
    path = tmp_path / "source.mtp"
    small_model(path)
    model = imrmlp.Potential(path)

    def unreadable_training_data():
        raise AssertionError("training data were consumed before budget validation")
        yield  # pragma: no cover

    output = tmp_path / "absent.mtp"
    fit = imrmlp.NonlinearTrainer(
        device="cuda", energy_weight=0, force_weight=0, stress_weight=0,
        hvp_weight=1, gpu_hvp_host_memory_mib=0, save_to=output,
    )
    with pytest.raises((RuntimeError, ValueError), match="memory budgets must be positive"):
        fit.train(model, unreadable_training_data())
    assert not output.exists()
