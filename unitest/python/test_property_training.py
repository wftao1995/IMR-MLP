"""Soft properties use the native joint objective and independent reload check."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("imrmlp._imrmlp")
from imrmlp import Atoms, Potential, PropertyProblem, evaluate_properties
from imrmlp.properties import quantity
from imrmlp.train import NonlinearTrainer

ROOT = Path(__file__).resolve().parents[2]


def fixture():
    model = Potential(str(ROOT / "unitest/test-data/portable-mtp/les.mtp"))
    atoms = Atoms(
        numbers=[13, 13],
        elements=["Al"],
        positions=[[2, 2, 2], [4.7, 2, 2]],
        cell=np.eye(3) * 12,
        pbc=False,
    )
    model.calculate(atoms)
    specification = {
        "schema_version": 1,
        "states": [{"id": "a"}],
        "observations": [
            {
                "id": "energy",
                "unit": "eV",
                "scale": 1,
                "target": [atoms.energy + 0.1],
                "components": [quantity("a", "energy")],
            }
        ],
        "options": {"solver": "convex", "groups": ["ignored_by_trainer"], "regularization": 100},
    }
    return model, atoms, PropertyProblem(specification, states={"a": atoms})


def test_python_joint_fit_preserves_frozen_parameters_and_reloads(tmp_path):
    model, atoms, problem = fixture()
    original = model.coefficients.copy()
    before = evaluate_properties(model, problem)["loss"]
    output = tmp_path / "joint.gpm"
    trainer = NonlinearTrainer(
        max_iterations=12,
        trainable_groups=["moment"],
        save_to=str(output),
        weight_L2=0,
        weight_L1=0,
        penalty_weight=0,
        property_weight=3,
        save_every=100,
    )
    result = trainer.train(model, [atoms], properties=problem)
    assert result.properties["verified"]
    assert result.properties["loss"] < before
    assert result.execution["property_evaluations"] > 0
    lo, hi = model.parameter_groups["radial"]
    np.testing.assert_array_equal(model.coefficients[lo:hi], original[lo:hi])
    assert (
        evaluate_properties(Potential(str(output)), problem)["observations"]
        == result.properties["observations"]
    )
    assert "feasible" not in result.properties


def test_python_regular_training_rejects_hard_limits_even_if_weight_zero(tmp_path):
    model, atoms, problem = fixture()
    problem.specification["observations"][0]["rmse_max"] = 0.1
    trainer = NonlinearTrainer(property_weight=0, save_to=str(tmp_path / "rejected.gpm"))
    with pytest.raises((ValueError, RuntimeError), match="fit_properties"):
        trainer.train(model, [atoms], properties=problem)
    assert not (tmp_path / "rejected.gpm").exists()


@pytest.mark.parametrize(
    "command,action",
    [(c, "--do-lbfgs") for c in ("trainmtp", "trainnlpot")]
    + [("trainmtp", "--linear-fit"), ("trainnlpot", "--linear-refit-only")],
)
def test_cli_joint_properties_share_native_loss_and_report(tmp_path, command, action):
    import os
    import shutil
    import subprocess

    from test_cli_error_paths import run_command

    import imrmlp

    model, atoms, problem = fixture()
    model.save(str(tmp_path / "input.gpm"))
    (tmp_path / "index.map").write_text("Al 0\nMg 1\n")
    frames = []
    for shift in (0.0, 0.02, -0.01, 0.01):
        frame = atoms.copy()
        positions = frame.positions.copy()
        positions[1, 0] += shift
        frame.positions = positions
        model.calculate(frame)
        frames.append(frame)
    imrmlp.write(tmp_path / "train.cfg", frames)
    specification = problem.specification.copy()
    specification["states"] = [{"id": "a", "file": "train.cfg"}]
    (tmp_path / "properties.json").write_text(json.dumps(specification))
    settings = {
        "pot:pottype": "auto",
        "pot:potfile": "input.gpm",
        "potfile": "input.gpm",
        "trainset": "train.cfg",
        "trainset-format": "mlpcfg",
        "output": "output.gpm",
        "fit:save_to": "fit.gpm",
        "fit:properties": "properties.json",
        "fit:property_weight": "3",
        "fit:property_report": "properties-report.json",
        "fit:weight_L2": "0.000001",
        "fit:penalty_weight": "0",
        "fit:bfgs_maxiteration": "8",
        "fit:save_every": "100",
    }
    if command == "trainmtp":
        settings.update({"fit:do_orthogonalization": "false", "fit:bfgs_rescale": "false"})
    if action == "--do-lbfgs":
        settings.update({"fit:scaled_step_max": "1e-5", "fit:skip_preinit": "true"})
    if action == "--linear-refit-only":
        settings["fit:linear_refit"] = "sr"
    (tmp_path / "settings.ini").write_text("".join(f"{k} {v}\n" for k, v in settings.items()))
    result = run_command(
        "imrmlp", [command, "settings.ini", action, "--num_threads", "1"], tmp_path
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((tmp_path / "properties-report.json").read_text())
    assert report["verified"]
    assert report["property_weight"] == 3
    assert (tmp_path / "output.gpm").is_file()
    assert (
        evaluate_properties(Potential(str(tmp_path / "output.gpm")), problem)["observations"]
        == report["observations"]
    )

    if action == "--do-lbfgs":
        displacement = Potential(str(tmp_path / "output.gpm")).coefficients - model.coefficients
        assert 0 < np.linalg.norm(displacement) <= 8e-5 + 1e-12

    mpi_cli = ROOT / "build" / "mpi" / "imrmlp-mpi"
    if mpi_cli.exists() and shutil.which("mpirun"):
        for ranks in (1, 2, 4):
            work = tmp_path / f"mpi-{ranks}"
            work.mkdir()
            for path in ("input.gpm", "index.map", "train.cfg", "properties.json", "settings.ini"):
                (work / path).symlink_to(tmp_path / path)
            env = dict(
                os.environ,
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                LD_LIBRARY_PATH=str(mpi_cli.parent) + ":" + os.getenv("LD_LIBRARY_PATH", ""),
            )
            result = subprocess.run(
                [
                    "mpirun",
                    "-np",
                    str(ranks),
                    str(mpi_cli),
                    command,
                    "settings.ini",
                    action,
                    "--num_threads",
                    "1",
                ],
                cwd=work,
                env=env,
                check=False,
                capture_output=True,
                text=True,
                timeout=90,
            )
            assert result.returncode == 0, result.stdout + result.stderr
            actual = json.loads((work / "properties-report.json").read_text())
            assert actual["verified"] and (work / "output.gpm").exists()
            np.testing.assert_allclose(
                actual["observations"][0]["prediction"],
                report["observations"][0]["prediction"],
                atol=2e-7,
            )


def test_property_training_never_overwrites_input_model(tmp_path):
    model, atoms, problem = fixture()
    source = tmp_path / "input.gpm"
    model.save(str(source))
    original = source.read_bytes()
    with pytest.raises((ValueError, RuntimeError), match="overwrite"):
        NonlinearTrainer(save_to=str(source)).train(
            Potential(str(source)), [atoms], properties=problem
        )
    assert source.read_bytes() == original


def test_failed_test_property_prevents_final_publication(tmp_path):
    model, atoms, problem = fixture()
    invalid = atoms.copy()
    invalid.cell = np.zeros((3, 3))
    problem.states["test"] = invalid
    problem.specification["states"].append({"id": "test"})
    problem.specification["observations"].append(
        {
            "id": "test-volume",
            "role": "test",
            "unit": "Angstrom^3",
            "scale": 1,
            "target": [1],
            "components": [quantity("test", "volume")],
        }
    )
    target = tmp_path / "final.gpm"
    with pytest.raises((ValueError, RuntimeError), match="volume"):
        NonlinearTrainer(max_iterations=1, save_to=str(target), save_every=100).train(
            model, [atoms], properties=problem
        )
    assert not target.exists()


@pytest.mark.parametrize("optimizer", ["cg", "sgd", "varpro"])
def test_python_optimizer_entry_uses_joint_objective(tmp_path, monkeypatch, optimizer):
    monkeypatch.chdir(tmp_path)
    model, atoms, problem = fixture()
    result = NonlinearTrainer(
        max_iterations=2,
        save_to=str(tmp_path / "joint.gpm"),
        save_every=100,
        epoch_limit=1,
        batch_size=1,
        learning_rate=1e-5,
        property_sampling="groups",
        weight_L2=1e-5,
        weight_L1=0,
        penalty_weight=0,
        varpro_report=str(tmp_path / "profile.jsonl"),
    ).train(model, [atoms], properties=problem, optimizer=optimizer)
    assert result.properties["verified"]
    assert result.properties["efs_reload"]["frames"] == 1
    if optimizer == "sgd":
        assert result.properties["property_sampled_updates"] == 1


def test_fixed_core_properties_publish_complete_model(tmp_path):
    model, atoms, problem = fixture()
    core = Potential(str(ROOT / "unitest/test-data/portable-mtp/les.mtp"))
    problem.specification["observations"][0]["target"][0] += atoms.energy
    result = NonlinearTrainer(
        max_iterations=1,
        save_to=str(tmp_path / "full.gpm"),
        save_every=100,
        weight_L2=0,
        weight_L1=0,
        penalty_weight=0,
    ).train(model, [atoms], properties=problem, fixed_core=core)
    loaded = Potential(str(tmp_path / "full.gpm"))
    assert evaluate_properties(loaded, problem)["observations"] == result.properties["observations"]
    assert result.properties["efs_reload"]["verified"]
