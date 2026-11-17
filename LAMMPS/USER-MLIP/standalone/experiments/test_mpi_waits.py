import json
import tempfile
import unittest
from pathlib import Path

from analyze_mpi_waits import analyze


class RegionTests(unittest.TestCase):
    def test_candidate_rank_count_and_gaps_use_the_timed_region(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profiles = self.fixture(root)
            report = json.loads((root / "results.json").read_text())
            report["ranks"] = 4
            report["cases"]["frame"]["candidate"]["samples"][0]["ranks"] = 2
            (root / "results.json").write_text(json.dumps(report))
            path = profiles / "rank-0.json"
            data = json.loads(path.read_text())
            data.update(pid=123, gap_overflow=2, gaps=[{"region": 0}, {"region": 1}])
            data["regions"][-1].update(scheduled_cpu=1.5, runqueue_wait=0.4)
            path.write_text(json.dumps(data))
            sample = analyze(root)["samples"][0]
            self.assertEqual(len(sample["ranks"]), 2)
            self.assertEqual(sample["ranks"][0]["pid"], 123)
            self.assertEqual(sample["ranks"][0]["gaps"], [{"region": 1}])
            self.assertEqual(sample["ranks"][0]["gap_overflow"], 2)
            self.assertEqual(sample["summary"]["scheduler_records_available"], 1)

    def fixture(self, root):
        sample = {
            "repeat": 0,
            "loop_seconds": 2,
            "pair_seconds": 1.5,
            "comm_seconds": 0.1,
        }
        report = {
            "args": {"steps": 2000, "mpi_profile": "probe.so"},
            "ranks": 2,
            "cases": {"frame": {"candidate": {"samples": [sample]}}},
        }
        (root / "results.json").write_text(json.dumps(report))
        directory = root / "frame/candidate-time0/mpi-profile"
        directory.mkdir(parents=True)
        (directory.parent / "output.log").write_text(
            "Loop time of 0.2 on 2 procs for 200 steps\n"
            "Pair | 0.10 | 0.12 | 0.14 | 0 | 60\n"
            "Other | | 0.07 | | | 35\n"
            "Loop time of 2 on 2 procs for 2000 steps\n"
            "Pair | 1.4 | 1.5 | 1.6 | 0 | 75\n"
            "Comm | 0.05 | 0.1 | 0.15 | 0 | 5\n"
            "Other | | 0.4 | | | 20\n"
        )
        region = {
            "wall": 2,
            "cpu": 1.9,
            "yields": 0,
            "voluntary": 0,
            "involuntary": 1,
            "minor_faults": 0,
            "major_faults": 0,
            "mpi": {"allreduce": {"calls": 2006, "seconds": 0.05}},
        }
        for rank in range(2):
            (directory / f"rank-{rank}.json").write_text(
                json.dumps(
                    {
                        "rank": rank,
                        "overflow": 0,
                        "actual_yield_when_idle": 0,
                        "regions": [
                            dict(
                                region,
                                mpi={"allreduce": {"calls": 206, "seconds": 0.01}},
                            ),
                            region,
                        ],
                    }
                )
            )
        return directory

    def test_matches_timed_region_across_all_ranks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            sample = analyze(root)["samples"][0]
            self.assertEqual(len(sample["ranks"]), 2)
            self.assertEqual(sample["summary"]["mpi_seconds"]["allreduce"]["median"], 0.05)
            self.assertEqual(sample["lammps_sections_seconds"]["Pair"]["max"], 1.6)
            self.assertEqual(sample["lammps_sections_seconds"]["Other"]["avg"], 0.4)
            self.assertIsNone(sample["lammps_sections_seconds"]["Other"]["max"])

    def test_missing_timing_section_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profiles = self.fixture(root)
            path = profiles.parent / "output.log"
            path.write_text(path.read_text().replace("Other | | 0.4 | | | 20\n", ""))
            with self.assertRaisesRegex(ValueError, "timing section: Other"):
                analyze(root)

    def test_ambiguous_or_truncated_regions_and_wrong_loop_are_rejected(self):
        for mutation in (
            lambda d: d["regions"].append(d["regions"][-1]),
            lambda d: d.update(overflow=1),
            lambda d: d["regions"][-1].update(wall=3),
        ):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path = self.fixture(root) / "rank-1.json"
                data = json.loads(path.read_text())
                mutation(data)
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    analyze(root)

    def test_user_and_system_cpu_remain_separate_when_available(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profiles = self.fixture(root)
            self.assertNotIn("user_cpu", analyze(root)["samples"][0]["summary"])
            for path in profiles.glob("rank-*.json"):
                data = json.loads(path.read_text())
                data["regions"][-1].update(user_cpu=1.3, system_cpu=0.6)
                path.write_text(json.dumps(data))
            summary = analyze(root)["samples"][0]["summary"]
            self.assertEqual(summary["user_cpu"]["median"], 1.3)
            self.assertEqual(summary["system_cpu"]["median"], 0.6)
            self.assertEqual(summary["cpu"]["median"], 1.9)


if __name__ == "__main__":
    unittest.main()
