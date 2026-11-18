#!/usr/bin/env python3
"""Suite selection guards: cases, precision, complete evidence and parent chains."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mtp_rank_launch import collect_rank_logs
from mtp_tuner_candidates import latest_candidates, read_work
from tune_mtp_cpu import FIELDS, RANK_EXEC, check_accuracy, read_rank_affinity, validate_binding
from tune_mtp_suite import LIMITS, check_plugin_command, rank_rows, shortlist, timing_quality


class SuiteTests(unittest.TestCase):
    def test_rank_files_preserve_fragmented_concurrent_records(self):
        # MPI stderr forwarding can splice even one write from each rank. Each
        # producer deliberately splits its record while the other ranks run.
        child = (
            "import os,json,time; rank=int(os.environ['OMPI_COMM_WORLD_RANK']); "
            "s=('MTP_TUNER_WORK '+json.dumps({'rank':rank,'centers':rank+1})+'\\n').encode(); "
            "os.write(2,s[:25]); time.sleep(.02); os.write(2,s[25:])"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            logs, rss = root / "logs", root / "rss"
            logs.mkdir()
            rss.mkdir()
            processes = []
            for rank in range(4):
                env = dict(
                    os.environ,
                    OMPI_COMM_WORLD_RANK=str(rank),
                    MTP_TUNER_RANK_LOG_DIR=str(logs),
                    MTP_TUNER_RSS_DIR=str(rss),
                )
                env.pop("MTP_LAB_CPU_LIST", None)
                processes.append(
                    subprocess.Popen(
                        [sys.executable, str(RANK_EXEC), sys.executable, "-c", child],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        env=env,
                    )
                )
            for process in processes:
                output, _ = process.communicate(timeout=10)
                self.assertEqual(process.returncode, 0, output)
                self.assertEqual(output, b"")
            text, error = collect_rank_logs(logs, 4)
            self.assertIsNone(error)
            self.assertEqual([r["rank"] for r in read_rank_affinity(text, 4)], list(range(4)))
            self.assertEqual([r["centers"] for r in read_work(text, 4)], [1, 2, 3, 4])
            self.assertEqual(len(list(rss.glob("*.json"))), 4)
            self.assertTrue(
                all(json.loads(p.read_text())["maxrss_KiB"] > 0 for p in rss.glob("*.json"))
            )

    def test_missing_or_unexpected_rank_files_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "rank-0.log").write_text("partial output\n")
            text, error = collect_rank_logs(root, 2)
            self.assertIn("partial output", text)
            self.assertIn("rank-1.log", error)
            (root / "rank-1.log").write_text("")
            (root / "rank-2.log").write_text("")
            self.assertIn("unexpected=['rank-2.log']", collect_rank_logs(root, 2)[1])

    def test_vector_preference_keeps_complete_mixed_parent_chain(self):
        configs = latest_candidates([4, 8], ["fp64", "fp32"], [8], [4], [2], v512=True)
        seen = set()
        for config in configs:
            if config.get("parent"):
                self.assertIn(config["parent"], seen)
            if config["v512"]:
                self.assertEqual(config["width"], 8)
                self.assertEqual(config["comparison_role"], "candidate")
                if config["precision"] == "fp32":
                    self.assertIn("parent", config)
            seen.add(config["name"])

    def fixture(self):
        configs = latest_candidates({"fp64": [8], "fp32": [16]}, ["fp64", "fp32"], [8], [4], [2])
        rows = {}
        for i, c in enumerate(configs):
            rows[c["name"]] = {
                "valid": True,
                "errors": dict.fromkeys(FIELDS, 0),
                "force_errors": dict.fromkeys(FIELDS, 0),
                "force_probe": "no-energy-compute-v1",
                "samples": [
                    {"repeat": j, "seconds_per_step": 10 - i, "peak_rss_median_MiB": 40}
                    for j in range(3)
                ],
            }
        return {
            "matrix": {"configs": configs, "cases": [{"name": "small"}, {"name": "large"}]},
            "args": {"repeats": 3},
            "cases": {"small": rows, "large": copy.deepcopy(rows)},
        }

    def test_latest_portfolio_has_independent_widths_and_ordered_parents(self):
        configs = latest_candidates([4, 8], ["fp64", "fp32"], [2, 8], [2, 4, 8], [0, 2])
        seen = set()
        for c in configs:
            self.assertNotIn(c["name"], seen)
            if "parent" in c:
                self.assertIn(c["parent"], seen)
            seen.add(c["name"])
        self.assertTrue(
            any(
                c["width"] == 4 and c["neighbor_width"] == 2 and c["forward_width"] == 8
                for c in configs
            )
        )
        self.assertTrue(
            any(c.get("angular_mode") == 2 and c.get("radial_kernel") == 2 for c in configs)
        )

    def test_force_only_failure_cannot_pass_energy_snapshot(self):
        row = {"valid": False, "errors": dict.fromkeys(FIELDS, 0), "force_errors": dict(LIMITS)}
        row["force_errors"][FIELDS[0]] *= 2
        with self.assertRaises(ValueError):
            check_accuracy({"precision": "fp64"}, row, {}, LIMITS, None)
        self.assertFalse(row["valid"])
        row["force_errors"] = dict.fromkeys(FIELDS, 0)
        check_accuracy({"precision": "fp32"}, row, {}, LIMITS, None)
        self.assertTrue(row["valid"])
        self.assertFalse(row["eligible"])

    def test_mixed_force_parent_envelope_is_separate(self):
        parent = {
            "valid": True,
            "errors": dict.fromkeys(FIELDS, 1e-5),
            "force_errors": dict.fromkeys(FIELDS, 1e-6),
        }
        row = {
            "valid": False,
            "errors": dict.fromkeys(FIELDS, 1e-5),
            "force_errors": dict.fromkeys(FIELDS, 1.2e-6),
        }
        with self.assertRaises(ValueError):
            check_accuracy({"precision": "fp32", "parent": "base"}, row, parent, LIMITS, None)

    def test_binding_must_match_requested_single_node(self):
        validate_binding([{"rank": 0, "host": "node", "cpus": [5]}], [5])
        with self.assertRaises(ValueError):
            validate_binding([{"rank": 0, "host": "node", "cpus": [6]}], [5])
        with self.assertRaises(ValueError):
            validate_binding(
                [{"rank": 0, "host": "a", "cpus": [0]}, {"rank": 1, "host": "b", "cpus": [1]}], None
            )

    def test_plugin_preflight_rejects_only_explicitly_missing_command(self):
        from unittest.mock import patch

        with patch("tune_mtp_suite.subprocess.run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = "* Command styles:\n\ninfo plugin minimize\n"
            self.assertEqual(check_plugin_command("/example/lmp")["status"], "available")
            run.return_value.stdout = (
                "plugin found in unrelated section\n* Command styles\n\ninfo minimize\n"
            )
            with self.assertRaisesRegex(ValueError, "PKG_PLUGIN"):
                check_plugin_command("/example/lmp")
            run.return_value.stdout = "MPI launcher required"
            self.assertEqual(check_plugin_command("/example/lmp")["status"], "unknown")
            run.side_effect = OSError("launcher unavailable")
            self.assertEqual(check_plugin_command("/example/lmp")["status"], "unknown")

    def test_size_specific_selection_and_parent_chain(self):
        report = self.fixture()
        first = report["matrix"]["configs"][0]["name"]
        report["cases"]["large"][first]["samples"] = [
            dict(s, seconds_per_step=0.1) for s in report["cases"]["large"][first]["samples"]
        ]
        choices, matrix = shortlist(report)
        self.assertNotEqual(choices["small"]["best_fp64"], choices["large"]["best_fp64"])
        self.assertEqual(choices["large"]["best_fp64"], first)
        self.assertEqual(choices["small"]["recommended"], choices["small"]["best_fp64"])
        mixed = choices["small"]["best_fp32_measured"]
        by_name = {c["name"]: c for c in matrix["configs"]}
        self.assertIn(by_name[mixed]["parent"], by_name)
        self.assertIn(by_name[by_name[mixed]["parent"]]["parent"], by_name)

    def test_fastest_over_budget_does_not_hide_qualifying_runner_up(self):
        data = self.fixture()
        data["matrix"]["max_rss_growth"] = 0.10
        configs = data["matrix"]["configs"]
        base = next(
            c for c in configs if c["precision"] == "fp64" and c["comparison_role"] == "baseline"
        )
        second = "within-budget"
        configs.append(dict(base, name=second, comparison_role="candidate"))
        for rows in data["cases"].values():
            rows[second] = copy.deepcopy(rows[base["name"]])
            for cfg in configs:
                for sample in rows[cfg["name"]]["samples"]:
                    sample.update(seconds_per_step=100.0, peak_rss_median_MiB=100.0)
            fastest = next(
                c["name"]
                for c in configs
                if c["precision"] == "fp64" and c["comparison_role"] == "candidate"
            )
            for sample in rows[fastest]["samples"]:
                sample.update(seconds_per_step=90.0, peak_rss_median_MiB=111.0)
            for sample in rows[second]["samples"]:
                sample.update(seconds_per_step=97.0, peak_rss_median_MiB=110.0)
        choices, matrix = shortlist(data)
        selection = choices["small"]
        self.assertEqual(selection["best_fp64"], fastest)
        self.assertEqual(selection["best_fp64_finalist"], second)
        self.assertEqual(selection["recommended"], second)
        self.assertEqual({c["name"] for c in matrix["configs"]}, {base["name"], second})
        for sample in data["cases"]["small"][second]["samples"]:
            sample["seconds_per_step"] = 99.0
        selection = shortlist(data)[0]["small"]
        self.assertIsNone(selection["best_fp64_finalist"])
        self.assertEqual(selection["recommended"], base["name"])

    def test_bad_evidence_never_enters_ranking(self):
        for change in (
            lambda r: r.update(report_only=True),
            lambda r: r["samples"].pop(),
            lambda r: r["samples"][0].update(repeat=1),
            lambda r: r["samples"][0].update(seconds_per_step=float("nan")),
            lambda r: r.pop("force_probe"),
            lambda r: r["force_errors"].pop(FIELDS[0]),
        ):
            report = self.fixture()
            name = report["matrix"]["configs"][0]["name"]
            change(report["cases"]["small"][name])
            ranked, excluded = rank_rows(report, "small")
            self.assertNotIn(name, [r["name"] for r in ranked])
            self.assertIn(name, excluded)

    def test_slow_round_is_retained_and_flags_entire_precision_ranking(self):
        report = self.fixture()
        name = next(c["name"] for c in report["matrix"]["configs"] if c["precision"] == "fp64")
        report["cases"]["small"][name]["samples"][2]["seconds_per_step"] *= 12
        original = copy.deepcopy(report)
        choices, frozen = shortlist(report)
        quality = timing_quality(report, choices)
        small = quality["cases"]["small"]
        self.assertEqual(small["precisions"]["fp64"]["status"], "needs_review")
        self.assertEqual(small["precisions"]["fp64"]["configs"][name]["relative_mad"], 0)
        self.assertEqual(small["precisions"]["fp64"]["configs"][name]["max_min_ratio"], 12)
        self.assertIsNone(small["screening_recommendation_without_timing_warning"])
        self.assertEqual(quality["cases"]["large"]["precisions"]["fp64"]["status"], "not_flagged")
        self.assertEqual(report, original)
        self.assertEqual(shortlist(report), (choices, frozen))

    def test_mixed_noise_does_not_hide_unflagged_fp64_screening_choice(self):
        report = self.fixture()
        name = next(c["name"] for c in report["matrix"]["configs"] if c["precision"] == "fp32")
        report["cases"]["small"][name]["samples"][0]["seconds_per_step"] *= 2
        choices, _ = shortlist(report)
        quality = timing_quality(report, choices)["cases"]["small"]
        self.assertEqual(quality["precisions"]["fp32"]["status"], "needs_review")
        self.assertEqual(quality["precisions"]["fp64"]["status"], "not_flagged")
        self.assertEqual(
            quality["screening_recommendation_without_timing_warning"],
            choices["small"]["recommended"],
        )

    def test_one_repeat_is_not_evidence_of_low_noise(self):
        report = self.fixture()
        report["args"]["repeats"] = 1
        for rows in report["cases"].values():
            for row in rows.values():
                row["samples"] = row["samples"][:1]
        choices, _ = shortlist(report)
        quality = timing_quality(report, choices)["cases"]["small"]
        self.assertEqual(quality["precisions"]["fp64"]["status"], "needs_review")
        self.assertTrue(
            all(
                row["warning"] == "insufficient_repeats"
                for row in quality["precisions"]["fp64"]["configs"].values()
            )
        )

    def test_noise_audit_does_not_rescue_failed_candidates(self):
        report = self.fixture()
        name = report["matrix"]["configs"][0]["name"]
        report["cases"]["small"][name]["samples"][0]["seconds_per_step"] = float("nan")
        choices, _ = shortlist(report)
        quality = timing_quality(report, choices)
        self.assertIn(name, choices["small"]["excluded"])
        self.assertNotIn(name, quality["cases"]["small"]["precisions"]["fp64"]["configs"])
        json.dumps(quality, allow_nan=False)

    def test_noise_threshold_is_finite_and_greater_than_one(self):
        for value in (0, 1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                timing_quality({}, {}, value)

    def test_audit_cli_preserves_source_and_rejects_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "results.json", root / "quality.json"
            source.write_text(json.dumps(self.fixture()))
            original = source.read_bytes()
            command = [
                sys.executable,
                str(Path(__file__).with_name("tune_mtp_suite.py")),
                "audit",
                "--results",
                str(source),
                "--output",
                str(output),
            ]
            subprocess.run(command, check=True, capture_output=True)
            saved = output.read_bytes()
            self.assertFalse(json.loads(saved)["outlier_filtering"])
            self.assertNotEqual(
                subprocess.run(command, capture_output=True, check=False).returncode, 0
            )
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(output.read_bytes(), saved)


if __name__ == "__main__":
    unittest.main()
