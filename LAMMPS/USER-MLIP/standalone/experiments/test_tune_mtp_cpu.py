#!/usr/bin/env python3
"""Focused checks for the CPU tuner; full LAMMPS smoke is run separately."""

import argparse
import math
import tempfile
import unittest
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import mtp_tuner_candidates as plans
import tune_mtp_cpu as tuner


class TunerTests(unittest.TestCase):
    def test_independent_plugin_builds_overlap(self):
        barrier = Barrier(2, timeout=5)

        def compile_plugin(command, cwd, env, log, timeout):
            del cwd, env, log, timeout
            if '--build' in command:
                directory = Path(command[command.index('--build') + 1])
                self.assertEqual(command[-2:], ['--parallel', '8'])
                barrier.wait()
                directory.mkdir(parents=True)
                (directory / 'mtp_standalone_plugin.so').write_bytes(directory.name.encode())

        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(
                build_identity={},
                arch_flags='',
                build_cache=None,
                lammps_src=Path(directory),
                lammps_definitions='LAMMPS_SMALLBIG',
                compiler=None,
                build_timeout=30,
                build_jobs=8,
                variant_jobs=2,
            )
            configs = [
                {'name': name, 'precision': 'fp64', 'width': 0, 'basic': 'generic', 'v512': False}
                for name in ('first', 'second')
            ]
            with patch.object(tuner, 'run_command', side_effect=compile_plugin):
                tuner.build_plugins(args, configs, Path(directory), {}, {})
            for config in configs:
                self.assertEqual(Path(config['plugin']).read_bytes(), config['name'].encode())

    def test_final_selection_cannot_resurrect_earlier_fast_sample(self):
        def rows(names):
            return {
                name: {
                    "valid": True,
                    "eligible": True,
                    "timings": [{"seconds_per_step": seconds}] * 3,
                }
                for name, seconds in names.items()
            }

        result = {
            "configs": [{"name": n, "precision": "fp64"} for n in ("old", "parent", "new")],
            "data": [{"case": "frame"}],
            "ranks": [96],
            "repeats": 3,
            "records": {"96": {"frame": rows({"old": 0.1, "parent": 1, "new": 0.9})}},
            "search_stages": [
                {
                    "stage": "forward",
                    "candidates": ["parent", "new"],
                    "records": {"96": {"frame": rows({"parent": 1, "new": 0.9})}},
                }
            ],
        }
        selection = tuner.last_stage_selection(result)["96"]
        self.assertEqual(selection["recommended"], "new")
        self.assertNotIn("old", [r["name"] for r in selection["ranked"]])
        result["selection"] = {"96": selection}
        self.assertTrue(tuner.search_complete(result))
        result["search_stages"][0]["records"]["96"]["frame"]["parent"]["timings"].pop()
        self.assertFalse(tuner.search_complete(result))

    def test_staged_search_uses_complete_results_and_retains_controls(self):
        configs = plans.center_candidates([2, 4, 8], ["fp64", "fp32"], [0, 2, 4, 8])
        self.assertEqual(len(configs), 6)
        records = {"96": {"frame": {}}}
        for c in configs:
            records["96"]["frame"][c["name"]] = {
                "valid": True,
                "timings": [{"seconds_per_step": 1 / c["width"]}] * 3,
            }
        records["96"]["frame"][configs[-1]["name"]]["timings"] = []
        chosen = plans.best_per_precision(configs, records, ["frame"], 3)
        self.assertEqual({c["width"] for c in chosen if c["precision"] == "fp64"}, {4, 8})
        self.assertEqual({c["width"] for c in chosen if c["precision"] == "fp32"}, {2, 4})
        controls = plans.neighbor_candidates(chosen, [4, 8])
        self.assertTrue(
            any(c["contraction"] == "grouped" and c["neighbor_width"] == 0 for c in controls)
        )
        self.assertTrue(
            any(c["contraction"] == "separable" and c["neighbor_width"] == 0 for c in controls)
        )
        forward = plans.forward_candidates(chosen[:1], [2, 4, 8])
        self.assertEqual(len(forward), 6)
        self.assertEqual({c["shared_cache"] for c in forward}, {True, False})

    def test_runtime_fallback_and_wrong_width_are_rejected(self):
        c = plans.candidate("fp64", 8, 4)
        text = "\n".join(  # noqa: FLY002 - fixture is a list of independent log records
            [
                "MTP_OPT_LAB_BASIC=generated",
                "MTP_OPT_LAB_BATCH_WIDTH=8",
                "MTP_OPT_LAB_DIRECT_CONTRACTION=1",
                "MTP_OPT_LAB_GEOMETRY_CACHE=1",
                "MTP_OPT_LAB_GRAPH_RUNTIME=packed",
                "MTP_OPT_LAB_GRAPH_VECTOR=1",
                "MTP_OPT_LAB_GRAPH_LEAF_SKIP=1 terminal_rules=5",
                "MTP_OPT_LAB_GRAPH_LEAF_COMPACT=packed active=5 total=10",
                "MTP_OPT_LAB_DIRECT_SEPARABLE=generated",
                "MTP_OPT_LAB_NEIGHBOR_WIDTH=4",
                "MTP_OPT_LAB_NEIGHBOR_PRECISION=fp64",
            ]
        )
        plans.validate_markers(c, text)
        for field, extra in (
            ("radial_kernel", "MTP_OPT_LAB_RADIAL_KERNEL=1 MTP_OPT_LAB_RADIAL_PATH=packed"),
            (
                "forward_accumulation",
                "MTP_OPT_LAB_FORWARD_ACCUMULATION=1 MTP_OPT_LAB_FORWARD_ACCUMULATOR=generated",
            ),
        ):
            planned = dict(c, **{field: 1})
            plans.validate_markers(planned, text + "\n" + extra)
            for wrong in (
                "",
                extra.replace("=packed", "=fallback").replace("=generated", "=fallback"),
            ):
                with self.assertRaises(RuntimeError):
                    plans.validate_markers(planned, text + "\n" + wrong)
            with self.assertRaises(RuntimeError):
                plans.validate_markers(c, text + "\n" + extra)
        with self.assertRaises(RuntimeError):
            plans.validate_markers(c, text + "\nMTP_OPT_LAB_GRAPH_REVERSE_PLAN=1")
        angular = dict(c, angular_mode=2)
        angular_markers = "\nMTP_OPT_LAB_ANGULAR_CONTRACTION=2 MTP_OPT_LAB_ANGULAR=generated"
        plans.validate_markers(angular, text + angular_markers)
        for wrong in [
            angular_markers.replace("generated", "fallback"),
            angular_markers.replace("CONTRACTION=2", "CONTRACTION=1"),
        ]:
            with self.assertRaises(RuntimeError):
                plans.validate_markers(angular, text + wrong)
        with self.assertRaises(RuntimeError):
            plans.validate_markers(c, text + angular_markers)
        terminal = dict(c, terminal_weights=2)
        terminal_markers = (
            "\nMTP_OPT_LAB_GRAPH_TERMINAL_WEIGHTS=2 MTP_OPT_LAB_TERMINAL_WEIGHTS=prepared"
        )
        plans.validate_markers(terminal, text + terminal_markers)
        for wrong in [
            terminal_markers.replace("prepared", "fallback"),
            terminal_markers.replace("WEIGHTS=2", "WEIGHTS=1"),
            "",
        ]:
            with self.assertRaises(RuntimeError):
                plans.validate_markers(terminal, text + wrong)
        with self.assertRaises(RuntimeError):
            plans.validate_markers(c, text + terminal_markers)
        planned = dict(c, reverse_plan=2, reverse_block=16)
        extra = "\nMTP_OPT_LAB_GRAPH_REVERSE_PLAN=2 MTP_OPT_LAB_GRAPH_REVERSE_BLOCK=16 MTP_OPT_LAB_REVERSE_SCHEDULE=packed"
        plans.validate_markers(planned, text + extra)
        with self.assertRaises(RuntimeError):
            plans.validate_markers(
                planned, text + extra.replace("SCHEDULE=packed", "SCHEDULE=fallback")
            )
        with self.assertRaises(RuntimeError):
            plans.validate_markers(c, text.replace("RUNTIME=packed", "RUNTIME=fallback"))
        with self.assertRaises(RuntimeError):
            plans.validate_markers(c, text.replace("WIDTH=4", "WIDTH=40"))
        with self.assertRaises(RuntimeError):
            plans.validate_markers(c, text + "\nMTP_OPT_LAB_GRAPH_PRECISION=fp32")
        with self.assertRaises(RuntimeError):
            plans.validate_markers(c, text + "\nMTP_OPT_LAB_NEIGHBOR_WIDTH=8")
        scalar = dict(c, neighbor_width=0)
        with self.assertRaises(RuntimeError):
            plans.validate_markers(scalar, text)
        with self.assertRaises(RuntimeError):
            plans.validate_markers(c, text + "\nMTP_OPT_LAB_FORWARD=generated")

    def test_force_snapshot_observables_are_separate_and_strict(self):
        text = "MTP_TUNER_OBS 1 2 3 4 5 6 7\nMTP_TUNER_FORCE_OBS 0 8 9 10 11 12 13\n"
        self.assertEqual(tuner.read_observables(text), [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(
            tuner.read_observables(text, "MTP_TUNER_FORCE_OBS"), [0, 8, 9, 10, 11, 12, 13]
        )
        for invalid in [
            "MTP_TUNER_OBS 0 0 0 0 0 0 0",
            text + text,
            "MTP_TUNER_FORCE_OBS 0 0 0 0 0 0 1e999",
        ]:
            with self.assertRaises(ValueError):
                tuner.read_observables(invalid, "MTP_TUNER_FORCE_OBS")

    def test_workload_requires_each_rank(self):
        text = 'MTP_TUNER_WORK {"rank":0,"effective_neighbors":17}\n'
        self.assertEqual(plans.read_work(text, 1)[0]["effective_neighbors"], 17)
        with self.assertRaises(ValueError):
            plans.read_work(text, 2)
        with self.assertRaises(ValueError):
            plans.read_work(text + text, 1)

    def test_config_search_contains_reference_and_both_precisions(self):
        configs = tuner.make_configs([2, 8], ["generic", "generated"], ["fp64", "fp32"], True)
        names = {c["name"] for c in configs}
        self.assertIn("fp64_0_generic", names)
        self.assertIn("fp64_0_generated", names)
        self.assertIn("fp32_8_generated_v512", names)
        self.assertNotIn("fp32_0_generated", names)
        self.assertEqual(len(names), len(configs))

    def test_cpu_list_checks_duplicates_and_order(self):
        self.assertEqual(tuner.cpu_list("2-3,8,0"), [2, 3, 8, 0])
        with self.assertRaises(argparse.ArgumentTypeError):
            tuner.cpu_list("0-3,3")
        with self.assertRaises(argparse.ArgumentTypeError):
            tuner.cpu_list("8-2")

    def test_rank_affinity_records_must_cover_all_ranks(self):
        text = (
            'MTP_TUNER_AFFINITY {"rank":1,"host":"node","cpus":[4]}\n'
            'MTP_TUNER_AFFINITY {"rank":0,"host":"node","cpus":[3]}\n'
        )
        rows = tuner.read_rank_affinity(text, 2)
        self.assertEqual([row["cpus"] for row in rows], [[3], [4]])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            tuner.read_rank_affinity(text, 3)

    def test_template_requires_metal_and_last_task(self):
        template = tuner.default_template([1, 1, 1], 300.0, 0.001, 2.0)
        tuner.check_template(template)
        with self.assertRaisesRegex(ValueError, "last command"):
            tuner.check_template(template + "write_data unsafe.data\n")
        with self.assertRaisesRegex(ValueError, "units metal"):
            tuner.check_template(template.replace("units metal", "units real"))
        with self.assertRaisesRegex(ValueError, "initialization prefix"):
            tuner.check_template(template.replace("@MTP_TASK@", "run 100\n@MTP_TASK@"))
        with self.assertRaisesRegex(ValueError, "documented LAMMPS commands"):
            tuner.check_template(template.replace("pair_style mlip/opt", "# pair_style mlip/opt"))
        with self.assertRaisesRegex(ValueError, "exactly one pair_style"):
            tuner.check_template(template.replace("@MTP_TASK@", "pair_style zero 5\n@MTP_TASK@"))

    def test_force_energy_and_pressure_units(self):
        ref = (
            [(1, 1, 0.0, 1.0, 2.0), (2, 1, 3.0, 4.0, 5.0)],
            [-4.0, 100.0, 0, 0, 0, 0, 0],
        )
        got = (
            [(1, 1, 0.2, 1.0, 2.0), (2, 1, 3.0, 4.0, 5.0)],
            [-3.998, 120.0, 0, 0, 0, 0, 0],
        )
        errors = tuner.compare_snapshots(ref, got)
        self.assertAlmostEqual(errors["force_max_eV_A"], 0.2)
        self.assertAlmostEqual(errors["force_rms_eV_A"], 0.2 / math.sqrt(6))
        self.assertAlmostEqual(errors["energy_per_atom_eV"], 0.001)
        self.assertAlmostEqual(errors["pressure_max_GPa"], 0.002)
        self.assertTrue(tuner.within_limits(errors, dict(zip(tuner.FIELDS, [0.21, 0.002, 0.003]))))
        self.assertFalse(tuner.within_limits(errors, dict(zip(tuner.FIELDS, [0.19, 0.002, 0.003]))))
        with self.assertRaisesRegex(ValueError, "atom IDs or types"):
            tuner.compare_snapshots(ref, ([(9, 1, 0.0, 1.0, 2.0), got[0][1]], got[1]))

    def test_fp32_needs_eligibility_on_every_structure(self):
        configs = [
            {"name": "fp64", "precision": "fp64"},
            {"name": "fp32", "precision": "fp32"},
        ]

        def row(seconds, eligible):
            return {
                "valid": True,
                "eligible": eligible,
                "timings": [{"seconds_per_step": seconds}] * 3,
            }

        records = {
            "a": {"fp64": row(2.0, True), "fp32": row(1.0, True)},
            "b": {"fp64": row(4.0, True), "fp32": row(2.0, False)},
        }
        result = tuner.choose(records, configs, ["a", "b"], 3)
        self.assertEqual(result["best_fp32_measured"], "fp32")
        self.assertEqual(result["recommended"], "fp64")
        records["b"]["fp32"]["eligible"] = True
        self.assertEqual(tuner.choose(records, configs, ["a", "b"], 3)["recommended"], "fp32")
        records["a"]["fp32"]["timings"].pop()
        self.assertEqual(tuner.choose(records, configs, ["a", "b"], 3)["recommended"], "fp64")
        self.assertFalse(
            tuner.choose(records, configs, ["a", "b"], 3)["requires_independent_confirmation"]
        )
        configs[0]["reverse_plan"] = 1
        self.assertTrue(
            tuner.choose(records, configs, ["a", "b"], 3)["requires_independent_confirmation"]
        )

    def test_lammps_timing_parsing_and_repeat_variation(self):
        output = """Loop time of 0.1 on 2 procs for 1 steps with 96 atoms
Loop time of 4.0 on 2 procs for 200 steps with 96 atoms
99.5% CPU use with 2 MPI tasks x 1 OpenMP threads
Pair    | 1 | 2 | 3 | 4 | 70.50
Comm    | 1 | 2 | 3 | 4 | 20.25
Ave neighs/atom = 126.5
Neighbor list builds = 2
"""
        measured = tuner.parse_timing(output, 200)
        self.assertAlmostEqual(measured["seconds_per_step"], 0.02)
        self.assertEqual(measured["neighbor_rebuilds"], 2)
        self.assertEqual(measured["pair_percent"], 70.5)
        self.assertEqual(measured["pair_seconds"], 2)
        self.assertEqual(measured["comm_seconds"], 2)
        self.assertEqual(measured["loop_seconds"], 4)
        self.assertEqual(measured["neighbors_per_atom"], 126.5)
        with self.assertRaises(ValueError):
            tuner.parse_timing(output, 300)

    def test_dump_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "forces.dump"
            path.write_text("""ITEM: TIMESTEP
0
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS pp pp pp
0 1
0 1
0 1
ITEM: ATOMS id type fx fy fz
1 1 0 0 0
1 1 1 2 3
""")
            with self.assertRaisesRegex(ValueError, "duplicate IDs"):
                tuner.read_forces(path)


if __name__ == "__main__":
    unittest.main()
