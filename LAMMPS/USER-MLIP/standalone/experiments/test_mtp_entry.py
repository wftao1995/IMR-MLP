#!/usr/bin/env python3
"""Capability routing, frozen RSS policy and actual deployment-reader regression."""

import argparse
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_mtp_suite
from mtp_cpu import main
from mtp_model_inspect import inspect_model, mapping_indices, model_candidates, rss_limit
from mtp_tuner_candidates import candidate, validate_markers
from run_mtp_ablation import (
    force_timing_flags,
    performance_mode,
    performance_task,
    scheduled_energy_requests,
    snapshot_terminal_energy,
)
from test_batch_lammps import write_model
from test_mtp_confirmation import report
from tune_mtp_suite import read_spec, shortlist
from verify_mtp_confirmation import verify

PROBE = None


def info(head="linear"):
    return {
        "head": head,
        "format": "gpm",
        "optimization_supported": True,
        "fallback_reasons": [],
        "elements": ["In", "Se"],
        "species_count": 2,
    }


def nonlinear_markers(head="n1"):
    return " ".join(
        "MTP_OPT_LAB_" + s
        for s in (
            "BASIC=generated",
            "BATCH_WIDTH=8",
            "DIRECT_CONTRACTION=1",
            "GEOMETRY_CACHE=1",
            "GRAPH_RUNTIME=packed",
            "GRAPH_VECTOR=1",
            "DIRECT_SEPARABLE=generated",
            "NEIGHBOR_WIDTH=8",
            "NEIGHBOR_PRECISION=fp64",
            "FORWARD_NEIGHBOR_WIDTH=4",
            "FORWARD=generated",
            "SHARED_CACHE=1",
            head.upper() + "=batched",
        )
    )


class EntryTests(unittest.TestCase):
    def test_terminal_energy_default_and_matched_fp64_pairs(self):
        for head in ("linear", "li", "q2", "fs", "n1", "n2"):
            model = info(head)
            usual = model_candidates(model, {})
            self.assertEqual(usual, model_candidates(model, {"terminal_energy": "on"}))
            off = model_candidates(model, {"terminal_energy": "off"})
            self.assertEqual([c["name"] for c in off], [c["name"] for c in usual])
            self.assertFalse(any(c["fold_terminal_energy"] for c in off))
            pairs = model_candidates(model, {"terminal_energy": "compare"})
            expected = []
            for c in usual:
                eligible = head == "linear" and c["precision"] == "fp64"
                self.assertEqual(c["fold_terminal_energy"], eligible)
                if eligible:
                    expected += [
                        dict(c, fold_terminal_energy=False, comparison_role="baseline"),
                        dict(c, name=c["name"] + "_fold_on", comparison_role="candidate"),
                    ]
                else:
                    expected.append(c)
            self.assertEqual(pairs, expected)
        model = dict(info(), optimization_supported=False)
        scalar = model_candidates(model, {"terminal_energy": "compare"})
        self.assertEqual(
            [(c["width"], c["fold_terminal_energy"]) for c in scalar], [(0, False), (0, True)]
        )
        with self.assertRaisesRegex(ValueError, "terminal_energy"):
            model_candidates(model, {"terminal_energy": "false"})

    def test_terminal_energy_snapshot_evidence(self):
        ready = "MTP_FOLD_TERMINAL_ENERGY=ready active=8\n"
        fallback = "MTP_FOLD_TERMINAL_ENERGY=fallback active=0\n"
        self.assertEqual(snapshot_terminal_energy(True, ready * 2, 2), "ready")
        self.assertEqual(snapshot_terminal_energy(True, fallback * 2, 2), "fallback")
        self.assertEqual(snapshot_terminal_energy(True, "", 2), "inactive")
        self.assertEqual(snapshot_terminal_energy(False, "", 2), "off")
        for enabled, text in ((False, ready * 2), (True, ready), (True, ready + fallback)):
            with self.assertRaises(ValueError):
                snapshot_terminal_energy(enabled, text, 2)

    def test_energy_frequency_modes_keep_nve_and_thermo_fixed(self):
        for every in (0, 1, 20, 1000):
            mode = performance_mode(f"energy-{every}")
            lines = performance_task(mode, 200, 2000).splitlines()
            self.assertNotIn("unfix mtptune_integrator", lines)
            self.assertIn("thermo_style custom step atoms", lines)
            self.assertIn("variable mtptune_after equal step+2001", lines)
            self.assertIn("thermo v_mtptune_after", lines)
            self.assertIn("uncompute thermo_pe", lines)
            self.assertIn("uncompute thermo_press", lines)
            self.assertEqual(lines[-2:], ["run 200 post no", "run 2000"])
            self.assertEqual("compute mtptune_pe all pe" in lines, bool(every))
            self.assertEqual(
                [line for line in lines if line.startswith("fix ")],
                [f"fix sample_energy all ave/time {every} 1 {every} c_mtptune_pe"] if every else [],
            )
        self.assertEqual(scheduled_energy_requests("energy-20", 19, 22), 2)
        self.assertEqual(scheduled_energy_requests("energy-1000", 200, 24), 0)
        self.assertEqual(scheduled_energy_requests("energy-0", 0, 2000), 0)
        self.assertIsNone(scheduled_energy_requests("md", 0, 2000))
        for bad in ("energy--1", "energy-01", "energy-1.5", "energy-2147483648", "unrecognized"):
            with self.assertRaises(argparse.ArgumentTypeError):
                performance_mode(bad)
        self.assertIn(
            "fix sample_energy all ave/time 1 1 1 c_thermo_pe", performance_task("energy", 2, 8)
        )

    def test_fp64_reverse_pairs_and_coverage(self):
        spec = {"portfolio": "fp64-reverse"}
        for head in ("n1", "n2", "linear", "li"):
            model = info(head)
            control, trial = model_candidates(model, spec)
            self.assertEqual((control["reverse_plan"], trial["reverse_plan"]), (1, 3))
            self.assertTrue(all(c["precision"] == "fp64" for c in (control, trial)))
            ignore = {"name", "reverse_plan", "comparison_role"}
            self.assertEqual(
                {k: v for k, v in control.items() if k not in ignore},
                {k: v for k, v in trial.items() if k not in ignore},
            )
            coverage = {"packed": True, "full_rules": 0, "nonterminal_rules": 0}
            model["fp64_reverse_blocks"] = coverage
            self.assertEqual(model_candidates(model, spec), [control])
            coverage["full_rules"] = 3
            self.assertEqual(len(model_candidates(model, spec)), 2 if head in ("n1", "n2") else 1)
        trial = model_candidates(info("n1"), spec)[1]
        markers = (
            nonlinear_markers()
            + " "
            + " ".join(
                "MTP_OPT_LAB_" + v
                for v in (
                    "GRAPH_REVERSE_PLAN=3",
                    "GRAPH_REVERSE_BLOCK=16",
                    "REVERSE_SCHEDULE=packed",
                    "RADIAL_KERNEL=2",
                    "RADIAL_PATH=packed",
                    "FORWARD_ACCUMULATION=1",
                    "FORWARD_ACCUMULATOR=generated",
                )
            )
        )
        for count in ("0", "missing", "-3"):
            with self.assertRaisesRegex(RuntimeError, "inactive"):
                validate_markers(trial, markers + " MTP_OPT_LAB_FIXED_FULL_RULES=" + count)
        validate_markers(trial, markers + " MTP_OPT_LAB_FIXED_FULL_RULES=3")

    def test_shared_columns_require_compact_fp64_and_runtime_coverage(self):
        trial = dict(
            model_candidates(info("linear"), {"portfolio": "fp64-reverse"})[0], reverse_plan=6
        )
        for head, variant in [
            ("n1", trial),
            ("linear", dict(trial, full_graph=True)),
            ("linear", dict(trial, precision="fp32")),
        ]:
            with self.assertRaisesRegex(ValueError, "compact FP64"):
                model_candidates(info(head), {"variants": [variant]})
        marks = nonlinear_markers().replace("MTP_OPT_LAB_N1=batched", "")
        additional = (
            "GRAPH_LEAF_SKIP=1",
            "GRAPH_LEAF_COMPACT=packed",
            "GRAPH_REVERSE_PLAN=6",
            "GRAPH_REVERSE_BLOCK=16",
            "REVERSE_SCHEDULE=packed",
            "RADIAL_KERNEL=2",
            "RADIAL_PATH=packed",
            "FORWARD_ACCUMULATION=1",
            "FORWARD_ACCUMULATOR=generated",
        )
        marks += "".join(" MTP_OPT_LAB_" + m for m in additional)
        for bad in ("", " MTP_OPT_LAB_COLUMN_FORCE_RULES=0"):
            with self.assertRaisesRegex(RuntimeError, "inactive"):
                validate_markers(trial, marks + bad)
        validate_markers(trial, marks + " MTP_OPT_LAB_COLUMN_FORCE_RULES=6")

    def test_nonlinear_auto_has_no_mixed_or_pruned_candidates(self):
        for head in ("q2", "fs", "n1", "n2"):
            configs = model_candidates(info(head), {})
            self.assertEqual(configs[0]["basic"], "generic")
            for c in configs[1:]:
                self.assertEqual(c["precision"], "fp64")
                self.assertTrue(c["forward_width"])
                self.assertTrue(c["full_graph"])
                self.assertEqual(c["expected_head"], head)
            with self.assertRaisesRegex(ValueError, "FP64"):
                model_candidates(info(head), {"precisions": ["fp64", "fp32"]})
            with self.assertRaisesRegex(ValueError, "forward blocks"):
                model_candidates(info(head), {"variants": [candidate("fp64", 8)]})
        for c in model_candidates(info("n1"), {"neighbor_widths": [2, 4]}):
            if c["width"]:
                self.assertEqual(c["comparison_role"], "candidate")
        with self.assertRaisesRegex(ValueError, "nonempty"):
            model_candidates(info(), {"variants": []})

    def test_explicit_nonlinear_forward_precision_and_runtime_identity(self):
        c = candidate("fp32", 8, 8, forward=4, shared=True)
        c.update(forward_graph_fp32=True, reverse_plan=1, reverse_block=16)
        spec = {"precisions": ["fp64", "fp32"], "variants": [c], "include_generic": False}
        routed = model_candidates(info("n1"), spec)[0]
        self.assertTrue(routed["full_graph"])
        markers = (
            nonlinear_markers()
            + " "
            + " ".join(
                "MTP_OPT_LAB_" + s
                for s in (
                    "FORWARD_GRAPH_FP32=1",
                    "GRAPH_PRECISION=fp32",
                    "ADJOINT_PRECISION=fp64",
                    "GRAPH_REVERSE_PLAN=1",
                    "GRAPH_REVERSE_BLOCK=16",
                    "REVERSE_SCHEDULE=packed",
                )
            )
        )
        validate_markers(routed, markers)
        for missing in ("FORWARD_GRAPH_FP32=1", "ADJOINT_PRECISION=fp64"):
            with self.assertRaises(RuntimeError):
                validate_markers(routed, markers.replace("MTP_OPT_LAB_" + missing, ""))
        for key, marker in (
            ("terminal_projection", "TERMINAL_PROJECTION"),
            ("forward_graph_promote", "FORWARD_GRAPH_PROMOTE"),
        ):
            enabled = dict(routed, **{key: True})
            with self.assertRaises(RuntimeError):
                validate_markers(enabled, markers)
            validate_markers(enabled, markers + " MTP_OPT_LAB_" + marker + "=1")
            with self.assertRaises(RuntimeError):
                validate_markers(routed, markers + " MTP_OPT_LAB_" + marker + "=1")
        for bad in (dict(c, forward_graph_fp32=False), dict(c, reverse_plan=0)):
            with self.assertRaises(ValueError):
                model_candidates(info("n1"), dict(spec, variants=[bad]))

    def test_classical_auto_preserves_mixed_parent_order(self):
        seen = set()
        configs = model_candidates(info(), {})
        self.assertEqual({c["precision"] for c in configs}, {"fp64", "fp32"})
        for c in configs:
            if c.get("parent"):
                self.assertIn(c["parent"], seen)
            seen.add(c["name"])
            self.assertFalse(c.get("full_graph"))
        with self.assertRaisesRegex(ValueError, "conflict"):
            model_candidates(info(), {"precisions": ["fp64"], "variants": [candidate("fp32", 8)]})

    def test_unsupported_model_is_explicit_generic_only(self):
        model = info("li")
        model.update(optimization_supported=False, fallback_reasons=["unsupported radial"])
        configs = model_candidates(model, {})
        self.assertEqual(len(configs), 1)
        self.assertEqual(configs[0]["width"], 0)
        with self.assertRaisesRegex(ValueError, "capability"):
            model_candidates(model, {"variants": [candidate("fp64", 8)]})

    def test_mapping_is_validated_against_actual_species(self):
        self.assertEqual(mapping_indices(["Se", "0"], info()), [1, 0])
        for bad in ([True], [2], [-1], ["Unknown"], []):
            with self.assertRaises(ValueError):
                mapping_indices(bad, info())
        with self.assertRaises(ValueError):
            mapping_indices(["In"], dict(info(), elements=["In", "In"]))

    def test_full_graph_runtime_requires_correct_head_and_no_pruning(self):
        c = candidate("fp64", 8, 8, forward=4, shared=True)
        c.update(full_graph=True, expected_head="n1")
        validate_markers(c, nonlinear_markers())
        for text in (
            nonlinear_markers("n2"),
            nonlinear_markers().replace("MTP_OPT_LAB_N1=batched", ""),
            nonlinear_markers() + " MTP_OPT_LAB_GRAPH_LEAF_SKIP=1",
        ):
            with self.assertRaises(RuntimeError):
                validate_markers(c, text)
        with self.assertRaises(RuntimeError):
            validate_markers(dict(c, expected_head=None, full_graph=False), nonlinear_markers())

    def test_rss_policy_validation_and_historical_default(self):
        self.assertEqual(rss_limit({}), 0.05)
        for value in (-1, float("nan"), float("inf"), True, "0.1"):
            with self.assertRaises(ValueError):
                rss_limit({"max_rss_growth": value})
        self.assertEqual(rss_limit({"max_rss_growth": 0.10}), 0.10)

    def test_new_specs_default_to_ten_percent_and_preserve_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model").write_text("model")
            path = root / "spec.json"
            spec = {
                "cases": [{"name": "test", "model": "model", "data": "model", "mapping": ["In"]}]
            }
            path.write_text(json.dumps(spec))
            self.assertEqual(read_spec(path)["max_rss_growth"], 0.10)
            spec["max_rss_growth"] = 0.2
            path.write_text(json.dumps(spec))
            self.assertEqual(read_spec(path)["max_rss_growth"], 0.2)

    def test_independent_confirmations_use_same_frozen_rss_gate(self):
        reports = [report("a"), report("b")]
        for d in reports:
            d["matrix"]["max_rss_growth"] = 0.10
            for s in d["cases"]["frame"]["new"]["samples"]:
                s.update(seconds_per_step=0.8, peak_rss_median_MiB=64.8)
        self.assertTrue(verify(reports)["accepted"]["frame"]["new"])
        for d in reports:
            for s in d["cases"]["frame"]["new"]["samples"]:
                s.update(peak_rss_median_MiB=66.0)
        self.assertTrue(verify(reports)["accepted"]["frame"]["new"])
        for d in reports:
            d["matrix"]["max_rss_growth"] = 0.05
        self.assertFalse(verify(reports)["accepted"]["frame"]["new"])
        reports[0]["matrix"]["max_rss_growth"] = 0.10
        with self.assertRaisesRegex(ValueError, "settings"):
            verify(reports)

    def test_screening_uses_same_rss_gate(self):
        data = test_mtp_suite.SuiteTests().fixture()
        c = next(
            c
            for c in data["matrix"]["configs"]
            if c["precision"] == "fp64" and c["comparison_role"] == "candidate"
        )
        rows = data["cases"]["small"]
        for row in rows.values():
            for s in row["samples"]:
                s.update(seconds_per_step=1.0, peak_rss_median_MiB=100.0)
        for s in rows[c["name"]]["samples"]:
            s.update(seconds_per_step=0.8, peak_rss_median_MiB=108.0)
        self.assertIn("exceeds 5%", shortlist(data)[0]["small"]["best_fp64_confirmation"])
        data["matrix"]["max_rss_growth"] = 0.10
        self.assertEqual(
            shortlist(data)[0]["small"]["best_fp64_confirmation"],
            "pending independent confirmation",
        )

    def test_force_flags_require_every_rank_and_zero_virial(self):
        text = (
            "MTP_OPT_STEP rank=0 step=1 eflag=0 vflag=0\nMTP_OPT_STEP rank=1 step=1 eflag=0 vflag=0"
        )
        self.assertEqual(force_timing_flags(text, 2), "eflag0-vflag0-v1")
        for bad in (
            text.replace("vflag=0", "vflag=1"),
            text.splitlines()[0],
            text + "\n" + text,
            text + " folded_energy=1",
            text + "\nMTP_FOLD_TERMINAL_ENERGY=ready active=8",
        ):
            with self.assertRaises(ValueError):
                force_timing_flags(bad, 2)
        self.assertIn("uncompute thermo_press", performance_task("force", 200, 2000))
        self.assertIn("thermo 20", performance_task("md", 200, 2000))

    def test_confirm_defaults_and_explicit_overrides(self):
        with patch("mtp_cpu.subprocess.run") as run:
            run.return_value.returncode = 0
            main(["confirm", "--matrix", "matrix.json", "--steps=3000"])
            args = run.call_args.args[0]
            self.assertIn("--steps=3000", args)
            self.assertNotIn("2000", args)
            self.assertEqual(args[-4:], ["--warmup", "200", "--repeats", "5"])

    def test_probe_hash_is_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x.gpm"
            path.write_bytes(b"original")
            with patch("mtp_model_inspect.subprocess.run") as run:
                run.return_value = subprocess.CompletedProcess(
                    [], 0, '{"schema":1,"sha256":"wrong"}', ''
                )
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    inspect_model(path, "probe")

    def test_empty_confirmation_is_rejected_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "empty.json"
            path.write_text('{"cases":[],"configs":[]}')
            run = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("mtp_cpu.py")),
                    "confirm",
                    "--matrix",
                    str(path),
                    "--output",
                    str(root / "output"),
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("no cases/candidates", run.stderr)
            self.assertFalse((root / "output").exists())

    def test_cpu_and_gpu_inspect_cli_contract(self):
        if PROBE is None:
            self.skipTest("provide --probe to exercise both deployment entries")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model.mtp"
            write_model(model, False, 8)
            models = []
            for entry in ("mtp_cpu.py", "mtp_gpu.py"):
                out = root / entry
                command = [
                    sys.executable,
                    Path(__file__).with_name(entry),
                    "inspect",
                    "--precision",
                    "fp64",
                    "--model",
                    model,
                    "--model-probe",
                    PROBE,
                    "--output",
                    out,
                ]
                result = subprocess.run(command, capture_output=True, text=True, check=True)
                info = json.loads((out / "model-info.json").read_text())
                self.assertEqual(json.loads(result.stdout)["sha256"], info["sha256"])
                models.append(info)
                candidates = json.loads((out / "candidates.json").read_text())
                self.assertTrue(candidates)
                if entry == "mtp_cpu.py":
                    self.assertEqual({c["precision"] for c in candidates}, {"fp64"})
            for key in (
                "head",
                "format",
                "path",
                "sha256",
                "moments",
                "products",
                "scalars",
                "basic_indices",
                "basic_count",
                "nu_max",
            ):
                self.assertEqual(models[0][key], models[1][key], key)
            dest = root / "plan"
            subprocess.run(
                [
                    sys.executable,
                    Path(__file__).with_name("mtp_gpu.py"),
                    "tune",
                    "--plan-only",
                    "--model",
                    model,
                    "--model-probe",
                    PROBE,
                    "--output",
                    dest,
                ],
                capture_output=True,
                check=True,
            )
            self.assertEqual(
                json.loads((root / "mtp_gpu.py/candidates.json").read_text()),
                json.loads((dest / "plan.json").read_text())["configs"],
            )

    def test_independent_radial_and_graph_capabilities(self):
        base = dict(info(), radial_size=24, forward_radial_supported=True)
        kernels = [c.get("radial_kernel") for c in model_candidates(base, {})]
        self.assertIn(1, kernels)
        self.assertNotIn(2, kernels)
        base["forward_radial_supported"] = False
        for portfolio in ("full", "compact"):
            planned = model_candidates(base, {"portfolio": portfolio})
            self.assertTrue(any(c["basic"] == "generated" for c in planned))
            self.assertFalse(any(c.get("forward_width") for c in planned))

    def test_actual_reader_and_rejected_gpm(self):
        if PROBE is None:
            self.skipTest("provide --probe to exercise the C++ deployment reader")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
        from fixtures import HEADS, write_models

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_models(root / "heads")
            for head in HEADS:
                result = inspect_model(root / "heads" / (head + ".mtp"), PROBE)
                self.assertEqual(result["head"], head)
                self.assertEqual(result["elements"], ["Al", "Ni"])
                self.assertEqual(result["optimization_supported"], not result["scalar_gather"])
            path = root / "model.gpm"  # Deliberately wrong suffix: route by bytes.
            write_model(path, False, 8)
            result = inspect_model(path, PROBE)
            self.assertEqual((result["format"], result["head"]), ("mtp", "linear"))
            self.assertTrue(result["optimization_supported"])
            coverage = result["fp64_reverse_blocks"]
            self.assertEqual((coverage["full_rules"], coverage["nonterminal_rules"]), (3, 3))
            self.assertEqual(len(model_candidates(result, {"portfolio": "fp64-reverse"})), 2)
            path.write_text(path.read_text().replace("{1, 1, 1, 6}", "{1, 1, 2, 6}"))
            result = inspect_model(path, PROBE)
            self.assertEqual(result["fp64_reverse_blocks"]["full_rules"], 0)
            self.assertTrue(result["optimization_supported"])
            self.assertEqual(
                [
                    c["reverse_plan"]
                    for c in model_candidates(result, {"portfolio": "fp64-reverse"})
                ],
                [1],
            )
            for size in (1, 2, 6, 7, 8, 12):
                write_model(path, False, size)
                info = inspect_model(path, PROBE)
                self.assertEqual(info["radial_size"], size)
                self.assertTrue(info["forward_radial_supported"])
                self.assertTrue(any(c.get("forward_width") for c in model_candidates(info, {})))
            path.write_text(path.read_text().replace("RBChebyshev", "RBChebyCos"))
            info = inspect_model(path, PROBE)
            self.assertFalse(info["forward_radial_supported"])
            self.assertTrue(info["optimization_supported"])
            self.assertTrue(all(not c.get("forward_width") for c in model_candidates(info, {})))
            path.write_bytes(b"GPMLMODL" + b"\x00" * 64)
            with self.assertRaisesRegex(ValueError, "inspection failed"):
                inspect_model(path, PROBE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path)
    args, rest = parser.parse_known_args()
    PROBE = str(args.probe.resolve()) if args.probe else None
    unittest.main(argv=[sys.argv[0], *rest])
