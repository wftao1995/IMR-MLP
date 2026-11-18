#!/usr/bin/env python3
"""Host checks for GPU sweep validation, precision gates and ranking."""

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from compare_mtp_gpu import compare_precision_outputs, literal_path, pair_options
from generate_mtp_gpu_aot import analyze_graph, angular_code, generate, test_fixture
from test_generate_mtp_gpu_aot import deep_fixture
from tune_mtp_gpu import (
    assess,
    cmake_arch_flag,
    configurations,
    device_probe_source,
    generator_options,
    layer_config,
    layer_policies,
    measured_layer_scores,
    refine_layers,
    require_strategies,
    select_layers,
    validate_config,
)


class GpuTunerTests(unittest.TestCase):
    def test_reuse_and_radial_transpose_grid(self):
        config = validate_config(
            {"reverse_reuse_level": 3, "force_radial_transpose": True}, level_count=4
        )
        flags = generator_options(config)
        self.assertEqual(flags[flags.index("--reverse-reuse-level") + 1], "3")
        self.assertIn("--force-radial-transpose", flags)
        for invalid in (
            {"reverse_reuse_level": 3},
            {"reverse_reuse_level": False},
            {"force_radial_transpose": 1},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_config(invalid, level_count=2)

    def test_readonly_parameter_backend_guard(self):
        config = validate_config({"parameter_mode": "grid-constant"})
        self.assertIn("grid-constant", generator_options(config))
        with self.assertRaises(ValueError):
            validate_config({"parameter_mode": "grid-constant"}, backend="HIP")
        with self.assertRaises(ValueError):
            validate_config({"parameter_mode": "const", "basic": True, "basic_radial": "shared"})
        self.assertEqual(
            validate_config({"parameter_mode": "const"}, backend="HIP")["parameter_mode"], "const"
        )

    def test_model_schedule_options_and_validation(self):
        config = validate_config(
            {
                "basic": True,
                "angular": True,
                "basic_warps": 8,
                "basic_balance": True,
                "angular_grouped": True,
                "reverse_row_order": "length",
            }
        )
        flags = generator_options(config)
        self.assertEqual(flags[flags.index("--basic-warps") + 1], "8")
        self.assertIn("--angular-grouped", flags)
        for override in (
            {"basic_warps": 8},
            {"basic": True, "basic_warps": True},
            {"basic_balance": True},
            {"angular_grouped": True},
            {"reverse_row_order": "typo"},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                validate_config(override)

    def test_profile_selection_requires_model_and_complete_times(self):
        analysis = analyze_graph(*deep_fixture())
        analysis["source_sha256"] = "a" * 64
        profile = {
            "source_sha256": "a" * 64,
            "backend": "CUDA",
            "layer_time_us": {str(i): (100.0 if i == 1 else 1.0) for i in range(1, 7)},
        }
        measured = measured_layer_scores(analysis, profile, "CUDA")
        self.assertEqual(select_layers(analysis, measured=measured)["levels"], [1])
        self.assertEqual(select_layers(analysis, measured=measured)["selection"], "measured_time")
        for bad in (
            dict(profile, source_sha256="b" * 64),
            dict(profile, backend="HIP"),
            dict(profile, layer_time_us={"1": 100}),
            dict(profile, layer_time_us={str(i): float("nan") for i in range(1, 7)}),
        ):
            with self.assertRaises(ValueError):
                measured_layer_scores(analysis, bad, "CUDA")

    def test_beam_search_can_escape_single_sweep_local_choice(self):
        seed = {
            "name": "seed",
            "config": configurations([{}])[0],
            "status": "passed",
            "score_ratio": 1.0,
        }
        trials = []

        def evaluate(config, *args):
            shape = tuple(
                config["reverse_levels"].get(str(i), {}).get("threads", 128) for i in (1, 2, 3)
            )
            score = {(64, 64, 64): 0.9, (256, 256, 256): 0.91, (256, 64, 256): 0.7}.get(shape, 0.99)
            item = {
                "name": f"trial-{len(trials)}",
                "config": config,
                "status": "passed",
                "score_ratio": score,
            }
            trials.append(item)
            return item

        policies = [{"threads": 64}, {"threads": 256}]
        greedy, _ = refine_layers(seed, [1, 2, 3], policies, evaluate, budget=20)
        beam, search = refine_layers(
            seed, [1, 2, 3], policies, evaluate, budget=20, beam_width=2, rounds=2
        )
        self.assertEqual(greedy["score_ratio"], 0.9)
        self.assertEqual(beam["score_ratio"], 0.7)
        self.assertLessEqual(search["evaluated"], 20)
        self.assertLessEqual(len(search["final_beam"]), 2)
        _, capped = refine_layers(
            seed, [1, 2, 3], policies, evaluate, budget=2, beam_width=2, rounds=2
        )
        self.assertEqual(capped["evaluated"], 2)
        self.assertTrue(capped["budget_exhausted"])

    def test_layout_and_per_level_grid(self):
        for grid, precision in (
            ([{"mixed_overlay": True}], "fp64"),
            ([{"basic_transpose": True}], "mixed"),
            ([{"reverse_level2": {"threads": 32}}], "mixed"),
        ):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                configurations(grid, precision=precision)
        config = configurations(
            [
                {
                    "basic": True,
                    "basic_transpose": True,
                    "mixed_overlay": True,
                    "reverse_level2": {"threads": 64},
                }
            ],
            precision="mixed",
        )[0]
        self.assertIn("--basic-transpose", generator_options(config))
        self.assertEqual(config["reverse_levels"]["2"]["threads"], 64)
        log = "; AOT launches: graph 2, angular 2, warp 0, basic 2, transposed 2, overlay 2"
        require_strategies(log, config)
        for label in ("transposed", "overlay"):
            with self.assertRaises(ValueError):
                require_strategies(log.replace(f"{label} 2", f"{label} 0"), config)

    def test_arbitrary_level_grid_is_canonical_and_model_checked(self):
        configs = configurations(
            [
                {"reverse_level2": {"threads": 64}},
                {"reverse_levels": {"2": {"threads": 64}}},
            ],
            level_count=6,
        )
        self.assertEqual(len(configs), 1)
        self.assertNotIn("reverse_level2", configs[0])
        grid = configurations(
            {"reverse_levels": [{}, {"5": {"chunk": 32}}, {"6": {"threads": 256}}]}, level_count=6
        )
        self.assertEqual(len(grid), 3)
        options = generator_options(grid[2])
        self.assertEqual(
            json.loads(options[options.index("--reverse-levels") + 1])["6"]["threads"], 256
        )
        for grid in (
            [{"reverse_levels": {"7": {}}}],
            [{"reverse_levels": {"2": {"threads": 64}}, "reverse_level2": {"threads": 256}}],
        ):
            with self.assertRaises(ValueError):
                configurations(grid, level_count=6)

    def test_static_shortlist_follows_graph_not_fixed_depths(self):
        analysis = analyze_graph(*deep_fixture())
        result = select_layers(analysis)
        self.assertEqual(result["levels"], [5, 6])
        self.assertTrue(result["coverage_reached"])
        result = select_layers(analysis, top_k=1, coverage=1)
        self.assertEqual(result["levels"], [5])
        self.assertFalse(result["coverage_reached"])
        self.assertEqual(select_layers(analysis, explicit=[6, 1])["levels"], [6, 1])
        self.assertEqual(select_layers(analyze_graph(1, 1, [], [0]))["levels"], [])
        for explicit in ([0], [7], [5, 5], [True]):
            with self.assertRaises(ValueError):
                select_layers(analysis, explicit=explicit)
        for coverage in (0, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                select_layers(analysis, coverage=coverage)

    def test_layer_search_combines_winners_and_rejects_failed_candidates(self):
        config = configurations([{"reverse_accumulators": 4}], level_count=6)[0]
        seed = {"name": "seed", "config": config, "status": "passed", "score_ratio": 1.0}
        saved = copy.deepcopy(config)
        trials = []

        def evaluate(candidate, stage, levels, parent):
            threads = tuple(
                candidate["reverse_levels"].get(str(i), {}).get("threads", 128) for i in (5, 6)
            )
            score = {(64, 64): 0.9, (256, 256): 0.1, (256, 64): 0.8}[threads]
            item = {
                "name": f"trial-{len(trials)}",
                "config": candidate,
                "score_ratio": score,
                "status": "rejected" if threads == (256, 256) else "passed",
            }
            trials.append(item)
            return item

        best, search = refine_layers(seed, [5, 6], [{"threads": 64}, {"threads": 256}], evaluate)
        self.assertEqual(best["score_ratio"], 0.8)
        self.assertEqual(search["evaluated"], 3)
        self.assertTrue(any(t["reused"] for t in search["trace"]))
        self.assertEqual(config, saved)
        self.assertEqual(best["config"]["reverse_levels"]["5"]["accumulators"], 4)
        self.assertEqual(best["config"]["reverse_levels"]["6"]["threads"], 64)

    def test_layer_budget_cache_and_empty_graph(self):
        seed = {
            "name": "seed",
            "config": configurations([{}])[0],
            "status": "passed",
            "score_ratio": 1.0,
        }
        trials = []

        def evaluate(config, *args):
            item = {
                "name": str(len(trials)),
                "config": config,
                "status": "passed",
                "score_ratio": 0.9,
            }
            trials.append(item)
            return item

        policies = layer_policies()
        best, search = refine_layers(seed, [5, 6], policies, evaluate, budget=1)
        self.assertEqual(len(trials), 1)
        self.assertEqual(search["evaluated"], 1)
        self.assertTrue(search["budget_exhausted"])
        self.assertEqual(best["score_ratio"], 0.9)
        _, search = refine_layers(seed, [5, 6], policies, evaluate, budget=0)
        self.assertEqual(search["evaluated"], 0)
        best, search = refine_layers(seed, [], policies, evaluate)
        self.assertEqual(best, seed)
        self.assertEqual(search["trace"], [])
        config = layer_config(seed["config"], [5], {"threads": 128})
        self.assertEqual(config, seed["config"])
        for invalid in ([], {}, [None], [{}], [{"threads": True}], [{"typo": 1}]):
            with self.assertRaises(ValueError):
                layer_policies(invalid)

    def test_plan_only_reads_deep_model_without_device_or_build_inputs(self):
        basic, moments, rules, mapping = deep_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "deep.mtp"
            model.write_text(
                f"alpha_index_basic_count = {basic}\nalpha_moments_count = {moments}\n"
                f"alpha_index_times_count = {len(rules)}\nalpha_scalar_moments = {len(mapping)}\n"
                "alpha_index_times = {"
                + ','.join('{' + ','.join(map(str, row)) + '}' for row in rules)
                + "}\n"
                "alpha_moment_mapping = {" + ','.join(map(str, mapping)) + "}\n"
            )
            command = [
                sys.executable,
                str(Path(__file__).with_name("mtp_gpu.py")),
                "tune",
                "--plan-only",
                "--model",
                str(model),
                "--elements",
                "Nb",
                "--masses",
                "92.906",
                "--output",
                str(root / "plan"),
            ]
            for name in ("lammps", "lammps-source", "baseline", "data", "validation-data"):
                command.extend(["--" + name, str(root / "absent")])
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads((root / "plan/plan.json").read_text())
            graph = json.loads((root / "plan/graph-analysis.json").read_text())
            self.assertEqual(graph["level_count"], 6)
            self.assertEqual(plan["layer_search"]["selection"]["levels"], [5, 6])
            self.assertEqual(plan["layer_search"]["max_additional_candidates"], 12)
            self.assertFalse((root / "plan/device-probe.json").exists())
            profile = root / "profile.json"
            profile.write_text(
                json.dumps(
                    {
                        "source_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
                        "backend": "CUDA",
                        "layer_time_us": {str(i): 100 if i == 1 else 1 for i in range(1, 7)},
                    }
                )
            )
            command[command.index("--output") + 1] = str(root / "profile-plan")
            command += [
                "--layer-profile",
                str(profile),
                "--layer-beam-width",
                "2",
                "--layer-rounds",
                "2",
            ]
            measured = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(measured.returncode, 0, measured.stderr)
            plan = json.loads((root / "profile-plan/plan.json").read_text())
            self.assertEqual(plan["layer_search"]["selection"]["levels"], [1])
            self.assertEqual(plan["layer_search"]["beam_width"], 2)
            self.assertEqual(plan["layer_search"]["rounds"], 2)
            self.assertIsNotNone(plan["layer_search"]["profile"]["sha256"])

    def test_strict_baseline_is_an_additional_gate(self):
        report = self.report()
        report["strict_validation"] = {"nve": copy.deepcopy(report["validation"])}
        assess(report, 0)
        report["strict_validation"]["nve"]["passed"] = False
        with self.assertRaises(ValueError):
            assess(report, 0)

    def test_default_ablation_and_cartesian_grid(self):
        configs = configurations()
        self.assertEqual(len(configs), 16)
        self.assertTrue(any(c["angular"] and c["warp_reduction"] for c in configs))
        grid = configurations({"tile_terms": [128, 256], "threads": [64, 128, 256]})
        self.assertEqual(len(grid), 6)
        self.assertEqual(len(configurations([{}, {}, {"angular": True}])), 2)
        for grid in (
            {"threads": [32]},
            {"angular": [1]},
            {"basic": [1]},
            {"reverse_accumulators": [3]},
            {"basic_radial": ["invalid"]},
            {"basic_radial": ["shared"]},
            {"typo": [1]},
            [{"warp_reduction": True, "neighbor_lanes": 32}],
            [{"radial_cache": True}],
            [],
            {"threads": []},
        ):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                configurations(grid)
        with self.assertRaises(ValueError):
            configurations({"threads": [64, 128, 256]}, maximum=2)

    def test_platform_grid_and_device_architecture(self):
        configs = configurations(backend="HIP")
        self.assertEqual(len(configs), 14)
        self.assertTrue(any(c["basic"] for c in configs))
        self.assertEqual({c["neighbor_lanes"] for c in configs if c["basic"]}, {8, 16, 32})
        self.assertFalse(any(c["warp_reduction"] for c in configs))
        with self.assertRaises(ValueError):
            configurations([{"warp_reduction": True}], backend="HIP")
        self.assertEqual(cmake_arch_flag("HIP", "gfx906"), "-DCMAKE_HIP_ARCHITECTURES=gfx906")
        self.assertEqual(cmake_arch_flag("CUDA", "90"), "-DCMAKE_CUDA_ARCHITECTURES=90")
        for backend, architecture in (("HIP", "90"), ("CUDA", "gfx906"), ("CUDA", "90;80")):
            with self.assertRaises(ValueError):
                cmake_arch_flag(backend, architecture)
        self.assertIn("hipGetDeviceProperties(&p, 2)", device_probe_source("HIP", 2))
        self.assertIn("cudaGetDeviceProperties(&p, 1)", device_probe_source("CUDA", 1))
        mixed = configurations(precision="mixed")
        self.assertEqual(len(mixed), 14)
        self.assertFalse(any(c["warp_reduction"] for c in mixed))
        with self.assertRaises(ValueError):
            configurations([{"warp_reduction": True}], precision="mixed")

    def test_pair_options_restrict_commands(self):
        self.assertEqual(
            pair_options("neighbor_lanes 32 basic_lanes 4"), "neighbor_lanes 32 basic_lanes 4"
        )
        for text in (
            "gpu_id 2",
            "basic_lanes 0",
            "basic_lanes 4 basic_lanes 8",
            "force_kernel invalid",
            "basic_lanes 4\nrun 100",
            "basic_lanes",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                pair_options(text)

    def test_lammps_literal_paths(self):
        self.assertIn("space in path", literal_path(Path("space in path/model.mtp")))
        for path in ('file"name', 'file\nname', 'file\\name'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                literal_path(Path(path))

    def test_dispatch_gate_handles_multiple_chunks(self):
        config = {"angular": True, "warp_reduction": True}
        require_strategies("; AOT launches: graph 24, angular 24, warp 24", config)
        for log in (
            "AOT graph matched yes",
            "; AOT launches: graph 0, angular 1, warp 1",
            "; AOT launches: graph 1, angular 0, warp 1",
            "; AOT launches: graph 1, angular 1, warp 0",
        ):
            with self.subTest(log=log), self.assertRaises(ValueError):
                require_strategies(log, config)
        config["basic"] = True
        require_strategies("; AOT launches: graph 2, angular 2, warp 2, basic 2", config)
        for suffix in ("", ", basic 0"):
            with self.assertRaises(ValueError):
                require_strategies("; AOT launches: graph 2, angular 2, warp 2" + suffix, config)

    def report(self):
        check = {
            "passed": True,
            "frames": 101,
            "max_absolute_errors": {"force": 1.0e-12},
            "limits": {"force": 1.0e-8},
        }
        return {
            "validation": copy.deepcopy(check),
            "mixed_validation": copy.deepcopy(check),
            "tracked_device_bytes": {"baseline": 100, "candidate": 100},
            "timings_ms_per_step": {
                "1000": {"baseline": [1.0, 1.1, 0.9], "candidate": [0.7, 0.8, 0.9]},
                "1": {"baseline": [2.0, 1.9, 2.1], "candidate": [1.6, 1.7, 1.8]},
            },
        }

    def test_score_and_memory_gate(self):
        report = self.report()
        score = assess(report, 0)
        self.assertAlmostEqual(score["score_ratio"], (0.8 * 0.85) ** 0.5)
        report["tracked_device_bytes"]["candidate"] = 101
        with self.assertRaises(ValueError):
            assess(report, 0)
        self.assertAlmostEqual(assess(report, 1)["tracked_memory_growth_percent"], 1)

    def test_precision_and_nonfinite_rejections(self):
        for key in ("validation", "mixed_validation"):
            for value in (float("nan"), float("inf"), 1.0e-6, -1.0):
                report = self.report()
                report[key]["max_absolute_errors"]["force"] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    assess(report, 0)
        for value in (float("nan"), 0.0, -1.0):
            report = self.report()
            report["timings_ms_per_step"]["1"]["candidate"][1] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                assess(report, 0)

    def test_mixed_requires_independent_fp64_reference(self):
        report = self.report()
        report["precision"] = "mixed"
        with self.assertRaises(KeyError):
            assess(report, 0)
        report["fp64_validation"] = {
            key: copy.deepcopy(report["validation"]) for key in ("nve_candidate", "mixed_candidate")
        }
        assess(report, 0)
        report["fp64_validation"]["mixed_candidate"]["passed"] = False
        with self.assertRaises(ValueError):
            assess(report, 0)

    def test_mixed_policy_units_and_independent_global_virial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def write(label, force_error=0.0, pressure_scale=1.0, site_energy=2.0):
                virial = [3.0, 4.0, 5.0, 0.1, 0.2, 0.3]
                atom = [1, 1, 0, 0, 0, 1 + force_error, 2, 3, site_energy]
                atom += [-v * 1.6021765e6 for v in virial]
                dump, log = root / f"{label}.dump", root / f"{label}.log"
                dump.write_text(
                    "".join(
                        f"ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n1\n"
                        "ITEM: BOX BOUNDS pp pp pp\n0 10\n0 10\n0 10\nITEM: ATOMS\n"
                        + " ".join(map(str, atom))
                        + "\n"
                        for step in range(101)
                    )
                )
                pressure = [v * 1.6021765e6 / 1000 * pressure_scale for v in virial]
                log.write_text(
                    "Step PotEng TotEng Pxx Pyy Pzz Pxy Pxz Pyz\n"
                    + "".join(
                        " ".join(map(str, [step, 2, 2, *pressure])) + "\n"
                        for step in range(0, 101, 10)
                    )
                    + "Loop time\n"
                )
                return dump, log

            reference, reference_log = write("reference")
            for options, expected in (
                ({"force_error": 2e-5}, True),
                ({"force_error": 2e-3}, False),
                ({"pressure_scale": 1.2}, False),
                ({"site_energy": 2.01}, False),
            ):
                with self.subTest(options=options):
                    actual, actual_log = write("actual", **options)
                    result = compare_precision_outputs(reference, actual, reference_log, actual_log)
                    self.assertEqual(result["passed"], expected)
                    self.assertEqual(result["global_virial_records"], 11)
            reference, reference_log = write("force_only_reference", site_energy=0.0)
            actual, actual_log = write("force_only", site_energy=0.0)
            result = compare_precision_outputs(
                reference, actual, reference_log, actual_log, site_energy=False
            )
            self.assertTrue(result["passed"])
            self.assertNotIn("site_energy_sum", result["checks"])
            self.assertIn("site_virial", result["checks"])
            self.assertIn("site_virial_sum", result["checks"])

    def test_angular_metadata_and_graph_threads(self):
        rows = [(0, 1, 1, 0), (1, 1, 1, 0), (0, 0, 0, 2)]
        code, count = angular_code(rows)
        self.assertEqual(count, 2)
        self.assertIn("view.nu_arr_list[i] != degree", "\n".join(code))
        for threads in (64, 128, 256):
            header, report = generate(
                *test_fixture(), "fixture", angular_rows=rows, threads=threads
            )
            self.assertEqual(report["angular_groups"], 2)
            self.assertEqual(report["threads"], threads)
            self.assertIn(f"dim3((n + {threads - 1}) / {threads}", header)
        with self.assertRaises(ValueError):
            generate(*test_fixture(), "fixture", angular_rows=rows[:2])


if __name__ == "__main__":
    unittest.main()
