import copy
import unittest

from tune_mtp_cpu import FIELDS
from verify_mtp_confirmation import verify


def report(allocation):
    def row(time, rss=60):
        return {
            "valid": True,
            "errors": dict.fromkeys(FIELDS, 0),
            "samples": [
                {"repeat": r, "seconds_per_step": time, "peak_rss_median_MiB": rss}
                for r in range(5)
            ],
        }

    return {
        "allocation": allocation,
        "status": "complete",
        "args": {"steps": 2000, "warmup": 200, "repeats": 5, "mode": "standard"},
        "inputs": {"frame": {"model": "hash", "data": "hash"}},
        "ranks": 96,
        "plugin_hashes": {"old_w8": "a", "old_w4": "b", "new": "c"},
        "lammps_sha256": "lammps-hash",
        "machine": {"cpu_model": "cpu", "architecture": "x86_64"},
        "matrix": {
            "cases": [{"name": "frame", "mapping": [0], "replicate": [1, 1, 1], "timestep": 0.001}],
            "configs": [
                {"name": "old_w8", "precision": "fp64", "forward_width": 0},
                {"name": "old_w4", "precision": "fp64", "forward_width": 0},
                {"name": "new", "precision": "fp64", "forward_width": 8},
            ],
        },
        "cases": {"frame": {"old_w8": row(1), "old_w4": row(0.95), "new": row(0.94)}},
    }


class ConfirmationTests(unittest.TestCase):
    def test_terminal_folding_and_energy_cadence_are_part_of_confirmation(self):
        a, b = report("a"), report("b")
        for d in (a, b):
            d["args"]["mode"] = "energy-20"
            d["matrix"]["configs"][-1]["fold_terminal_energy"] = True
        with self.assertRaisesRegex(ValueError, "force-only probe"):
            verify([a, b])
        for d in (a, b):
            row = d["cases"]["frame"]["new"]
            row.update(force_probe="no-energy-compute-v1", force_errors=dict.fromkeys(FIELDS, 0))
        verify([a, b])
        b["args"]["mode"] = "energy-1"
        with self.assertRaisesRegex(ValueError, "modes"):
            verify([a, b])
        b["args"]["mode"] = a["args"]["mode"]
        b["matrix"]["configs"][-1]["fold_terminal_energy"] = False
        with self.assertRaisesRegex(ValueError, "settings"):
            verify([a, b])

    def test_forward_mixed_study_and_cross_precision_gate(self):
        a, b = report("a"), report("b")
        for d in (a, b):
            c = d["matrix"]["configs"][-1]
            c.update(
                precision="fp32",
                forward_graph_fp32=True,
                comparison_precision="fp64",
                study_limits=dict(zip(FIELDS, (1e-4, 1e-6, 1e-4))),
            )
            row = d["cases"]["frame"]["new"]
            row.update(force_probe="no-energy-compute-v1", force_errors=dict.fromkeys(FIELDS, 1e-7))
            row["errors"] = dict.fromkeys(FIELDS, 1e-7)
            for sample in row["samples"]:
                sample["seconds_per_step"] = 0.8
        self.assertTrue(verify([a, b])["accepted"]["frame"]["new"])
        for d in (a, b):
            d["matrix"]["configs"][-1]["parent"] = "old_mixed"
            d["matrix"]["configs"].insert(-1, {"name": "old_mixed", "precision": "fp32"})
            d["plugin_hashes"]["old_mixed"] = "mixed-hash"
            parent = copy.deepcopy(d["cases"]["frame"]["old_w8"])
            d["cases"]["frame"]["old_mixed"] = parent
            parent["force_errors"] = dict.fromkeys(FIELDS, 1e-7)
            parent["errors"] = dict.fromkeys(FIELDS, 1e-7)
        self.assertTrue(verify([a, b])["accepted"]["frame"]["new"])
        b["cases"]["frame"]["new"]["errors"][FIELDS[0]] = 2e-7
        with self.assertRaisesRegex(ValueError, "parent envelope"):
            verify([a, b])
        b["cases"]["frame"]["new"]["errors"][FIELDS[0]] = 1e-7
        b["cases"]["frame"]["new"]["errors"][FIELDS[0]] = 1.0
        with self.assertRaisesRegex(ValueError, "study"):
            verify([a, b])
        b = copy.deepcopy(a)
        b["allocation"] = "b"
        b["matrix"]["configs"][-1]["study_limits"][FIELDS[0]] *= 2
        with self.assertRaisesRegex(ValueError, "settings"):
            verify([a, b])

    def test_shared_columns_always_require_a_force_only_snapshot(self):
        a, b = report("a"), report("b")
        for d in (a, b):
            d["matrix"]["configs"][-1]["reverse_plan"] = 6
        with self.assertRaisesRegex(ValueError, "force-only probe"):
            verify([a, b])

    def test_rank_output_protocol_must_match(self):
        a, b = report("a"), report("b")
        b["rank_output_protocol"] = "rank-files-v1"
        with self.assertRaisesRegex(ValueError, "rank output protocol"):
            verify([a, b])
        a["rank_output_protocol"] = "rank-files-v1"
        verify([a, b])

    def test_stage_profiles_cannot_pass_even_with_complete_fast_evidence(self):
        a, b = report("a"), report("b")
        for d in (a, b):
            d["args"]["mode"] = "profile"
            for sample in d["cases"]["frame"]["new"]["samples"]:
                sample["seconds_per_step"] = 0.8
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            verify([a, b])

    def test_instrumentation_and_changed_launch_policy_are_rejected(self):
        for mutate in (
            lambda d: d["args"].update(mpi_profile="profile.so"),
            lambda d: d["matrix"]["configs"][-1].update(cpu_indices=[1, 0]),
            lambda d: d["matrix"]["configs"][-1].update(processors=[1, 2, 3]),
            lambda d: d["matrix"]["configs"][-1].update(numa_policy="local"),
            lambda d: d["cases"]["frame"]["new"]["samples"][1].update(ranks=84),
            lambda d: d["cases"]["frame"]["new"]["samples"][1].update(processor_grid=[1, 2, 3]),
            lambda d: d["args"].update(launcher="mpirun --different"),
            lambda d: d["matrix"]["configs"][-1].update(mpi_yield_when_idle=0),
            lambda d: d["matrix"]["configs"][-1].update(launcher="mpirun --different"),
            lambda d: d["cases"]["frame"]["new"]["samples"][1].update(mpi_yield_when_idle="0"),
        ):
            a, b = report("a"), report("b")
            mutate(b)
            with self.assertRaises(ValueError):
                verify([a, b])

    def test_uses_fastest_existing_and_both_allocations(self):
        a, b = report("a"), report("b")
        self.assertFalse(verify([a, b])["accepted"]["frame"]["new"])
        for s in a["cases"]["frame"]["new"]["samples"]:
            s["seconds_per_step"] = 0.9
        self.assertFalse(verify([a, b])["accepted"]["frame"]["new"])
        b = copy.deepcopy(a)
        b["allocation"] = "b"
        self.assertTrue(verify([a, b])["accepted"]["frame"]["new"])
        b["cases"]["frame"]["new"]["samples"][0]["seconds_per_step"] = 2
        b["cases"]["frame"]["new"]["samples"][1]["seconds_per_step"] = 2
        self.assertFalse(verify([a, b])["accepted"]["frame"]["new"])

    def test_missing_failed_fallback_or_nonindependent_evidence_is_rejected(self):
        for mutation in (
            lambda b: b.update(allocation="a"),
            lambda b: b.update(status="running"),
            lambda b: b["cases"]["frame"]["new"].update(report_only=True),
            lambda b: b["cases"]["frame"]["new"]["samples"].pop(),
            lambda b: b["cases"]["frame"].pop("new"),
            lambda b: b["inputs"]["frame"].update(data="other"),
            lambda b: b["matrix"]["cases"][0].update(timestep=0.0001),
            lambda b: b["plugin_hashes"].update(new="other"),
        ):
            a, b = report("a"), report("b")
            mutation(b)
            with self.assertRaises(ValueError):
                verify([a, b])

    def test_memory_growth_can_reject_a_fast_candidate(self):
        a, b = report("a"), report("b")
        for d in (a, b):
            for s in d["cases"]["frame"]["new"]["samples"]:
                s.update(seconds_per_step=0.8, peak_rss_median_MiB=64)
        self.assertFalse(verify([a, b])["accepted"]["frame"]["new"])

    def test_forward_options_cannot_change_between_allocations(self):
        for field in ("radial_kernel", "forward_accumulation"):
            a, b = report("a"), report("b")
            a["matrix"]["configs"][-1][field] = 1
            with self.assertRaises(ValueError):
                verify([a, b])

    def test_explicit_prior_accepted_baseline_and_new_angular_candidate(self):
        a, b = report("a"), report("b")
        for d in (a, b):
            for c in d["matrix"]["configs"]:
                c.update(reverse_plan=1, comparison_role="baseline")
            d["matrix"]["configs"][-1].update(angular_mode=2, comparison_role="candidate")
            for s in d["cases"]["frame"]["new"]["samples"]:
                s["seconds_per_step"] = 0.9
        self.assertTrue(verify([a, b])["accepted"]["frame"]["new"])
        b["matrix"]["configs"][-1]["angular_mode"] = 1
        with self.assertRaises(ValueError):
            verify([a, b])
        for d in (a, b):
            d["matrix"]["configs"][-1].update(angular_mode=2, comparison_role="typo")
        with self.assertRaises(ValueError):
            verify([a, b])

    def test_terminal_weights_need_force_only_evidence(self):
        a, b = report("a"), report("b")
        for d in (a, b):
            d["matrix"]["configs"][-1].update(terminal_weights=2)
        with self.assertRaisesRegex(ValueError, "force-only"):
            verify([a, b])
        for d in (a, b):
            d["cases"]["frame"]["new"].update(
                force_errors=dict.fromkeys(FIELDS, 0), force_probe="no-energy-compute-v1"
            )
        verify([a, b])
        b["matrix"]["configs"][-1]["terminal_weights"] = 1
        with self.assertRaises(ValueError):
            verify([a, b])

    def test_forward_experiments_need_force_only_evidence(self):
        for field in ("radial_kernel", "forward_accumulation"):
            a, b = report("a"), report("b")
            for d in (a, b):
                d["matrix"]["configs"][-1][field] = 1
            with self.assertRaisesRegex(ValueError, "force-only"):
                verify([a, b])
            for d in (a, b):
                d["cases"]["frame"]["new"].update(
                    force_errors=dict.fromkeys(FIELDS, 0), force_probe="no-energy-compute-v1"
                )
            verify([a, b])

    def test_reverse_plan_is_an_experiment_not_a_baseline(self):
        a, b = report("a"), report("b")
        for d in (a, b):
            d["matrix"]["configs"][-1].update(forward_width=0, reverse_plan=2, reverse_block=8)
            for s in d["cases"]["frame"]["new"]["samples"]:
                s["seconds_per_step"] = 0.9
        self.assertTrue(verify([a, b])["accepted"]["frame"]["new"])
        b["matrix"]["configs"][-1]["reverse_block"] = 4
        with self.assertRaises(ValueError):
            verify([a, b])


if __name__ == "__main__":
    unittest.main()
