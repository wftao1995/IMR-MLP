#!/usr/bin/env python3
"""Host checks for GPU sweep validation, precision gates and ranking."""

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import mtp_gpu
from compare_mtp_gpu import (
    compare_precision_outputs,
    drift_observation,
    head_evidence,
    implementation_verdict,
    literal_path,
    measured_head_counts,
    pair_options,
    pair_order,
    timing_sample,
)
from generate_mtp_gpu_aot import analyze_graph, angular_code, generate, test_fixture
from precision_policy import METAL_PRESSURE, cell_volume, metrics
from test_generate_mtp_gpu_aot import deep_fixture
from tune_mtp_gpu import (
    assess,
    cmake_arch_flag,
    configurations,
    device_probe_source,
    generator_options,
    head_configurations,
    layer_config,
    layer_policies,
    load_baselines,
    measured_layer_scores,
    refine_layers,
    require_strategies,
    select_layers,
    stage_parser,
    validate_config,
)


class GpuTunerTests(unittest.TestCase):
    def test_head_counters_bind_each_process_to_precision_and_strategy(self):
        def log(strategy="fused", specialized=2, calls=2, executor="reduced", precision="mixed"):
            return (
                f"mlip/gpudirect precision={precision} geometry=fp64\n"
                f"MTP-M head li executor {executor} graph 2 projection {calls} "
                f"head_calls {calls} specialized {specialized} strategy {strategy}\n"
            )

        self.assertEqual(head_evidence(log(), "li", "mixed", "fused")["graph"], 2)
        self.assertEqual(head_evidence(log(calls=0), "li", "mixed", "fused", True)["head_calls"], 0)
        self.assertEqual(
            head_evidence(log("li_aot", executor="classic_mixed"), "li", "mixed", "li_aot")[
                "specialized"
            ],
            2,
        )
        for actual in (
            log("generic", 0),
            log(specialized=1),
            log(calls=0),
            log(executor="fp64"),
            log(precision="fp32"),
            "",
        ):
            with self.assertRaises(ValueError):
                head_evidence(actual, "li", "mixed", "fused")

    def test_stability_preserves_dangerous_builds_and_rejects_partial_thermo(self):
        log = (
            "Step Time PotEng KinEng TotEng\n0 0 1 2 3\n100 10 1 2 3.5\n"
            "Loop time of 1 on 1 procs for 100 steps with 5 atoms\nDangerous builds = 2\n"
        )
        self.assertEqual(drift_observation(log, 100), (0.1, 2))
        instrumented = log.replace(
            "100 10",
            "MTP-M run-end step 100 graph 101 projection 101 head_calls 101 specialized 101\n100 10",
        )
        self.assertEqual(drift_observation(instrumented, 100), (0.1, 2))
        for bad in (log.replace("100 10", "99 10"), log.replace("3.5", "nan"), ""):
            with self.assertRaises(ValueError):
                drift_observation(bad, 100)

    def test_run_end_counters_detect_partial_fallback_after_warmup(self):
        warm = "MTP-M run-end step 80 graph 81 projection 1 head_calls 1 specialized 81\n"

        def measured(count):
            return (
                warm
                + f"MTP-M run-end step 400 graph 482 projection 3 head_calls 3 specialized {count}\n"
            )

        self.assertEqual(
            measured_head_counts(measured(482), 80, 400, "li", "li_compact")["specialized"], 401
        )
        with self.assertRaises(ValueError):
            measured_head_counts(measured(481), 80, 400, "li", "li_compact")
        with self.assertRaises(ValueError):
            measured_head_counts(measured(482), 80, 400, "n1", "network_fused")

    def test_head_grid_encodes_only_active_runtime_and_build_controls(self):
        strategies = ["generic", "materialized", "fused"]
        configs = head_configurations(None, 64, "HIP", "mixed", 4, strategies)
        self.assertEqual({c["head_strategy"] for c in configs}, set(strategies))
        self.assertGreater(len({c["propagate_threads"] for c in configs}), 1)
        for invalid in (
            [{"warp_reduction": True}],
            [{"head_strategy": "li_aot"}],
            [{"centers_per_chunk": -1}],
        ):
            with self.assertRaises(ValueError):
                head_configurations(invalid, 64, "HIP", "mixed", 4, strategies)

    def test_measured_neighbor_evidence_and_pair_order(self):
        log = """1 by 1 by 1 MPI processor grid
pair build: full/bin/atomonly/omp
runtime; AOT launches: graph 1
Loop time of 0.8 on 4 procs for 80 steps with 17280 atoms
Neigh | 0 | 0 | 0 |
Neighbor list builds = 0
Dangerous builds = 1
Loop time of 1.6 on 4 procs for 400 steps with 17280 atoms
Pair | 1.3 | 1.3 | 1.3 |
Neigh | 0.2 | 0.2 | 0.2 |
Neighbor list builds = 17
Dangerous builds = 0
"""

        def sample(text):
            return timing_sample(text, 80, 400, 4, True, True)

        result = sample(log)
        self.assertEqual(result["ms_per_step"], 4)
        self.assertEqual(result["section_ms_per_step"]["Neigh"], 0.5)
        self.assertAlmostEqual(result["ms_per_neighbor_build"], 200 / 17)
        self.assertEqual(pair_order(0, "candidate"), ("candidate", "baseline"))
        self.assertEqual(pair_order(1, "candidate"), ("baseline", "candidate"))
        for original, invalid in [
            ("graph 1", "graph 0"),
            ("atomonly/omp", "atomonly"),
            ("on 4 procs", "on 1 procs"),
            ("400 steps", "300 steps"),
            ("= 17", "= 0"),
            ("Dangerous builds = 0", "Dangerous builds = 1"),
            ("1.6 on", "nan on"),
            ("Pair |", "Misc |"),
        ]:
            with self.subTest(original=original), self.assertRaises(ValueError):
                sample(log.replace(original, invalid))
        static = timing_sample(log.replace("= 17", "= 0"), 80, 400, 4, False, True)
        self.assertIsNone(static["ms_per_neighbor_build"])

    def test_manifest_verifies_runtime_and_frequency(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            manifest = p / "summary.json"
            (p / "binary").write_bytes(b"frozen")
            digest = hashlib.sha256(b"frozen").hexdigest()
            identity = {
                "device": "GPU A",
                "backend": "HIP",
                "precision": "mixed",
                "model_sha256": "m",
                "data_sha256": "d",
            }
            row = dict(
                identity,
                atoms=4056,
                lammps="binary",
                plugin="binary",
                lammps_sha256=digest,
                plugin_sha256=digest,
                pair_options="",
                neighbor_threads=1,
                thermo=1000,
            )
            fast = dict(row, neighbor_threads=4, thermo=1)
            manifest.write_text(json.dumps({"baselines": [row, fast, dict(row, device="GPU B")]}))
            matched = load_baselines(manifest, identity, ("1000", "1"))
            self.assertEqual(matched["1"]["neighbor_threads"], 4)
            self.assertEqual(matched["1000"]["lammps"], str(p / "binary"))
            for rows in (
                [fast],
                [row, row],
                [dict(row, plugin_sha256="changed")],
                [dict(row, atoms=0)],
                [dict(row, data_sha256="other")],
            ):
                manifest.write_text(json.dumps({"baselines": rows}))
                with self.assertRaises(ValueError):
                    load_baselines(manifest, identity, ("1000",))
        self.assertEqual(configurations([{}], neighbor_threads=4)[0]["neighbor_threads"], 4)
        self.assertEqual(
            configurations([{"neighbor_threads": 1}], neighbor_threads=4)[0]["neighbor_threads"], 1
        )
        for n in (True, 0, 2, 8):
            with self.assertRaises(ValueError):
                validate_config({"neighbor_threads": n})

    def test_reverse_split_threshold_reaches_generator_only_when_selected(self):
        self.assertNotIn("--reverse-split-row-terms", generator_options(validate_config({})))
        options = generator_options(validate_config({"reverse_split_row_terms": 32}))
        self.assertEqual(options[options.index("--reverse-split-row-terms") + 1], "32")
        selected = validate_config({"reverse_split_row_terms": 32, "reverse_split_levels": [3]})
        self.assertEqual(generator_options(selected)[-2:], ["--reverse-split-levels", "3"])
        for levels in ([], [1], [3, 3], [True]):
            with self.assertRaises(ValueError):
                validate_config({"reverse_split_row_terms": 32, "reverse_split_levels": levels})
        for invalid in (-1, True, 2.5):
            with self.assertRaises(ValueError):
                validate_config({"reverse_split_row_terms": invalid})

    def test_site_pressure_is_replication_invariant_and_detects_a_single_outlier(self):
        def check(copies, atomic_volume, pressure, total_bar=0.0, cancel=True):
            n = 2 * copies
            zero = [0.0] * 7
            reference = [[i + 1, *([0.0] * 10)] for i in range(n)]
            actual = copy.deepcopy(reference)
            for i, row in enumerate(actual):
                row[5] = (
                    (pressure if not cancel or i == 0 else -pressure if i == 1 else 0.0)
                    * atomic_volume
                    / METAL_PRESSURE
                )
            global_actual = zero.copy()
            global_actual[1] = total_bar * n * atomic_volume / METAL_PRESSURE
            return metrics(
                zero, global_actual, reference, actual, "mixed", volume=n * atomic_volume
            )

        for copies in (1, 64):
            exact = check(copies, METAL_PRESSURE, 1.0)
            self.assertTrue(exact["passed"])
            failed = check(copies, 16.0, 1.01)
            self.assertFalse(failed["checks"]["site_virial"])
            self.assertTrue(failed["checks"]["site_virial_sum"])
            self.assertEqual(failed["worst_site_pressure"]["atom_id"], 1)
            self.assertAlmostEqual(failed["worst_site_pressure"]["absolute_error"], 1.01)
            self.assertEqual(failed["worst_site_pressure"]["unit"], "bar")
            inconsistent = check(copies, 16.0, 0.75, total_bar=-0.5, cancel=False)
            self.assertTrue(inconsistent["checks"]["site_virial"])
            self.assertFalse(inconsistent["checks"]["site_virial_sum"])
            self.assertAlmostEqual(inconsistent["worst_sum_pressure"]["absolute_error"], 1.25)

    def test_md_absolute_and_relative_limits(self):
        zero = [0.0] * 7
        atoms = [[i, 0.0, 0.0, 0.0] for i in range(200)]

        def check(force=0.0, pressure=0.0, volume=1000.0):
            actual = [[r[0], force, force, force] for r in atoms]
            w = [pressure * volume / METAL_PRESSURE] * 6
            return metrics(zero, [0.0, *w], atoms, actual, "mixed", global_only=True, volume=volume)

        for volume in (1000.0, 2000.0):
            self.assertTrue(check(1e-4, 1.0, volume)["passed"])
            self.assertFalse(check(1.00001e-4, 0.0, volume)["passed"])
            self.assertFalse(check(0.0, 1.00001, volume)["passed"])
        actual = copy.deepcopy(atoms)
        actual[-1][2] = 1.01e-3
        result = metrics(zero, zero, atoms, actual, "mixed", global_only=True)
        self.assertTrue(result["checks"]["force_rms_ratio"])
        self.assertFalse(result["checks"]["force_max_absolute"])
        self.assertEqual(result["worst_force"]["atom_id"], 199)
        self.assertEqual(result["worst_force"]["component"], "y")
        ref = [0, *([10000.0] * 6)]
        self.assertTrue(
            metrics(
                ref,
                [0, *([10001.0] * 6)],
                atoms,
                atoms,
                "mixed",
                global_only=True,
                volume=METAL_PRESSURE,
            )["passed"]
        )
        self.assertEqual(
            cell_volume("ITEM: BOX BOUNDS xy xz yz", [[0, 13, 2], [0, 11, -1], [0, 10, 1]]), 1000.0
        )
        self.assertEqual(
            cell_volume("ITEM: BOX BOUNDS abc origin", [[2, 0, 0, 9], [1, 3, 0, 7], [1, 2, 4, 5]]),
            24.0,
        )
        with self.assertRaisesRegex(AssertionError, "atom ID"):
            metrics(zero, zero, atoms, [atoms[0]] * len(atoms), "mixed", global_only=True)

    def test_shared_and_introduced_errors_are_classified_by_frame(self):
        case = {
            "baseline": {"failure_frames": {"site_virial": [10]}},
            "candidate": {"failure_frames": {"site_virial": [10, 20]}},
        }
        verdict = implementation_verdict({"snapshot_site": case})
        self.assertFalse(verdict["eligible"])
        self.assertEqual([r["step"] for r in verdict["shared"]], [10])
        self.assertEqual([r["step"] for r in verdict["introduced"]], [20])

    def test_wave64_requires_matching_layout_and_execution(self):
        c = {"force_wave64": True, "neighbor_lanes": 32, "basic_lanes": 4}
        config = validate_config(c, backend="HIP", precision="mixed")
        self.assertIn("--force-wave64", generator_options(config))
        for backend, layout in (("CUDA", c), ("HIP", dict(c, basic_lanes=8))):
            with self.assertRaises(ValueError):
                validate_config(layout, backend)
        with self.assertRaises(ValueError):
            require_strategies("; AOT launches: graph 2, angular 1, warp 0", config)

    def test_replay_uses_each_frames_cell_reference_and_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for label, deltas in (("reference", (0.0, 0.0)), ("candidate", (90.0, 1.02))):
                dumps, thermo = [], ["Step PotEng TotEng Pxx Pyy Pzz Pxy Pxz Pyz"]
                for step, (length, pressure, delta) in enumerate(zip((10, 20), (1e6, 0.0), deltas)):
                    dumps.append(
                        f"ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n2\n"
                        f"ITEM: BOX BOUNDS pp pp pp\n0 {length}\n0 10\n0 10\nITEM: ATOMS id type x y z fx fy fz pe s1 s2 s3 s4 s5 s6"
                    )
                    for atom in (1, 2) if label == "reference" else (2, 1):
                        dumps.append(f"{atom} 1 {atom} " + " ".join(["0"] * 12))
                    thermo.append(f"{step} 0 0 " + " ".join([str(pressure + delta)] * 6))
                dump, log = root / (label + ".dump"), root / (label + ".log")
                dump.write_text("\n".join(dumps) + "\n")
                log.write_text("\n".join(thermo) + "\nLoop time\n")
                paths.append((dump, log))
            reference, actual = paths

            def compare():
                return compare_precision_outputs(
                    reference[0],
                    actual[0],
                    reference[1],
                    actual[1],
                    steps=[0, 1],
                    thermo_steps=[0, 1],
                    output="global",
                )

            report = compare()
            self.assertEqual(report["failure_frames"], {"pressure_rms_ratio": [1]})
            self.assertEqual(report["worst"]["pressure"]["step"], 1)
            self.assertEqual([r["volume_angstrom3"] for r in report["frame_metrics"]], [1000, 2000])
            actual[0].write_text(actual[0].read_text().replace("0 10\n0 10\n", "0 5\n0 20\n", 1))
            with self.assertRaisesRegex(ValueError, "Different simulation cells"):
                compare()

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

    def test_offline_build_records_shared_plugins_and_propagates_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            (source / "manifest.json").write_text('{"files":[]}')
            model = root / "model.mtp"
            model.write_text("reader fixture")
            basic, moments, rules, mapping = test_fixture()
            info = {
                "head": "linear",
                "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
                "basic_indices": [[0, 1, 0, 0]] * basic,
                "moments": moments,
                "rules": rules,
                "mapping": mapping,
            }
            grid = root / "grid.json"
            grid.write_text('[{}, {"neighbor_lanes": 16, "basic_lanes": 8}]')
            for fail in (False, True):
                out = root / ("failed" if fail else "built")

                def tool(command, *, fail_build=fail, **_):
                    if "--output" in command:
                        header = Path(command[command.index("--output") + 1])
                        header.with_suffix(".json").write_text("{}")
                    if "--build" in command:
                        if fail_build:
                            raise subprocess.CalledProcessError(1, command)
                        build = Path(command[command.index("--build") + 1])
                        build.mkdir()
                        (build / "mtp_standalone_plugin.so").write_bytes(b"plugin")

                args = [
                    "--model",
                    str(model),
                    "--output",
                    str(out),
                    "--gpu-arch",
                    "90",
                    "--source",
                    str(source),
                    "--lammps-src",
                    str(root),
                    "--grid",
                    str(grid),
                ]
                with (
                    patch("tune_mtp_gpu.inspect_gpu_model", return_value=info),
                    patch("tune_mtp_gpu.subprocess.run", side_effect=tool) as run,
                    redirect_stdout(StringIO()),
                    redirect_stderr(StringIO()),
                ):
                    if fail:
                        with self.assertRaises(SystemExit):
                            mtp_gpu.main(["build", *args])
                    else:
                        mtp_gpu.main(["build", *args])
                self.assertEqual(sum("--build" in call.args[0] for call in run.call_args_list), 1)
                self.assertFalse((out / "device-probe.cpp").exists())
                self.assertFalse((out / "summary.json").exists())
                matrix = json.loads((out / "build/matrix.json").read_text())
                self.assertEqual(matrix["architecture"], "90")
                rows = matrix["configs"]
                self.assertEqual(len(rows), 2)
                self.assertTrue(
                    all(row["status"] == ("failed" if fail else "built") for row in rows)
                )
                if not fail:
                    self.assertEqual(rows[0]["plugin_sha256"], rows[1]["plugin_sha256"])
                    self.assertNotEqual(rows[0]["pair_options"], rows[1]["pair_options"])

    def test_tune_accepts_cpu_and_legacy_gpu_flag_names(self):
        parser = stage_parser("tune", "mtp_gpu.py tune")
        flags = ["--model", "potential.gpm", "--output", "results"]
        common = "--lmp lmp --lammps-src src --mapping 0 1 --build-jobs 2 --timestep .001"
        legacy = "--lammps lmp --lammps-source src --elements 0 1 --jobs 2 --md-timestep .001"
        self.assertEqual(
            parser.parse_args(flags + common.split()), parser.parse_args(flags + legacy.split())
        )

    def test_timing_requires_inputs_before_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "tuning"
            run = subprocess.run(
                [
                    sys.executable,
                    Path(__file__).with_name("mtp_gpu.py"),
                    "tune",
                    "--model",
                    "model.mtp",
                    "--output",
                    out,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(run.returncode, 2)
            for field in (
                "--baseline",
                "--lmp",
                "--lammps-src",
                "--data",
                "--validation-data",
                "--mapping",
                "--masses",
            ):
                self.assertIn(field, run.stderr.split("error:")[-1])
            self.assertFalse(out.exists())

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
                "--output",
                str(root / "plan"),
            ]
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
            for name in ("lammps", "lammps-source", "baseline", "data", "validation-data"):
                command.extend(["--" + name, str(root / "absent")])
            command += ["--elements", "Nb", "--masses", "92.906"]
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

    def test_memory_regression_is_scoped_to_frequency_and_checks_static_and_moving(self):
        report = self.report()

        def runs(size):
            return {
                "runs": [
                    {"label": "baseline", "tracked_device_bytes": 100},
                    {"label": "candidate", "tracked_device_bytes": size},
                ]
            }

        report["workloads"] = {
            "moving": {"1000": runs(100), "1": runs(100)},
            "static": {"1000": runs(101), "1": runs(100)},
        }
        checked = assess(report, 0, reject_memory=False)
        self.assertEqual(checked["memory_eligible_by_thermo"], {"1000": False, "1": True})
        self.assertTrue(assess(report, 0, ("1",))["accuracy_eligible"])
        with self.assertRaisesRegex(ValueError, "memory growth"):
            assess(report, 0, ("1000",))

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
        report.update(policy_version=3, frozen_validation={})
        with self.assertRaisesRegex(ValueError, "full-system trajectory"):
            assess(report, 0)
        report.update(snapshot_data_sha256="data", atoms=12)
        report["frozen_validation"] = {"full_site": {"candidate": {"policy_version": 2}}}
        with self.assertRaisesRegex(ValueError, "version 3 pressure evidence"):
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
