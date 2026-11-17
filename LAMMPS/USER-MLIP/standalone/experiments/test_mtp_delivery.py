"""Deployment gates, structure reuse and durable single-allocation checkpoints."""

import json
import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analyze_mtp_profile import analyze
from mtp_cpu_deploy import check_bundle, choose, export_bundle
from mtp_model_inspect import cached_probe, model_candidates
from mtp_tuner_storage import (
    load_checkpoint,
    open_session,
    rank_storage,
    save_checkpoint,
)
from test_mtp_confirmation import report
from test_mtp_entry import info
from tune_mtp_cpu import FIELDS, sha256
from tune_mtp_suite import build_order
from verify_mtp_confirmation import verify


def reports():
    data = [report("allocation-a"), report("allocation-b")]
    for d in data:
        for row in d["cases"]["frame"].values():
            row.update(
                force_errors=dict.fromkeys(FIELDS, 0),
                force_probe="no-energy-compute-v1",
            )
    return data


class DeliveryTests(unittest.TestCase):
    def test_build_workers_start_different_shapes_before_duplicates(self):
        groups = dict.fromkeys(("q2", "fs", "n1", "n2"), "model")
        models = {
            head: {"head": head, "basic_indices": [[0, 0, 0, int(head.startswith('n'))]]}
            for head in groups
        }
        self.assertEqual(
            [name for name, _ in build_order(groups, models)], ["q2", "n1", "fs", "n2"]
        )
        self.assertEqual(list(groups), ["q2", "fs", "n1", "n2"])

    def test_inspector_cache_reuses_binary_and_rejects_changed_identity_or_content(self):
        def fake_build(work, *_args):
            work.mkdir()
            binary = work / "mtp_model_probe"
            binary.write_bytes(b"test executable")
            return binary

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            with patch("mtp_model_inspect.build_probe", side_effect=fake_build) as builder:
                _, cold = cached_probe(root / "cold", cache, {"source": "a"})
                _, warm = cached_probe(root / "warm", cache, {"source": "a"})
                self.assertFalse(cold["cache_hit"])
                self.assertTrue(warm["cache_hit"])
                self.assertEqual(builder.call_count, 1)
                _, changed = cached_probe(root / "changed", cache, {"source": "b"})
                self.assertFalse(changed["cache_hit"])
                _, compressed = cached_probe(root / "compressed", cache, {"source": "a"}, zstd=True)
                self.assertFalse(compressed["cache_hit"])
                (cache / ("inspector-" + cold["key"]) / "mtp_model_probe").write_bytes(b"corrupted")
                _, repaired = cached_probe(root / "repaired", cache, {"source": "a"})
                self.assertFalse(repaired["cache_hit"])
                self.assertEqual(builder.call_count, 4)
                (cache / ("inspector-" + cold["key"]) / "record.json").write_text("[]")
                _, malformed = cached_probe(root / "malformed", cache, {"source": "a"})
                self.assertFalse(malformed["cache_hit"])
                self.assertEqual(builder.call_count, 5)

    def test_profile_separates_head_from_inclusive_graph(self):
        lines = []
        for rank in (0, 24):
            for call, factor in ((200, 1), (1200, 2)):
                for tag, fields in (
                    (
                        "MTP_STAGE",
                        {
                            "batches": 10,
                            "neighbors": 100,
                            "forward_ns": 20,
                            "graph_forward_ns": 50,
                            "graph_reverse_ns": 20,
                            "reverse_ns": 10,
                        },
                    ),
                    ("MTP_HEAD", {"projection_ns": 10, "head_ns": 5, "seed_ns": 5}),
                    ("MTP_FORWARD", {"filter_ns": 2, "basic_ns": 10}),
                ):
                    lines.append(
                        f"{tag} rank={rank} calls={call} "
                        + " ".join(f"{k}={v * factor}" for k, v in fields.items())
                    )
        text = "\n".join(lines)
        result = analyze(text, 200, 1200)
        for row in result["ranks"].values():
            self.assertEqual(row["exclusive_ns"]["moment_graph_forward"], 30)
            self.assertAlmostEqual(sum(row["stage_fraction"].values()), 1)
        with self.assertRaisesRegex(ValueError, "missing"):
            analyze(text, 100, 1200)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            analyze(text + "\nMTP_HEAD rank=0 calls=1200 projection_ns=99", 200, 1200)

    def test_export_selects_baseline_until_both_allocations_pass(self):
        data = reports()
        self.assertEqual(choose(data, "frame")[0]["name"], "old_w4")
        with self.assertRaises(ValueError):
            choose(data, "frame", "new")
        for d in data:
            for s in d["cases"]["frame"]["new"]["samples"]:
                s["seconds_per_step"] = 0.8
        self.assertEqual(choose(data, "frame")[0]["name"], "new")
        data[1]["cases"]["frame"]["new"]["errors"][FIELDS[0]] = 1e-5
        with self.assertRaisesRegex(ValueError, "limits"):
            choose(data, "frame")

    def test_mixed_export_requires_explicit_error_limits(self):
        data = reports()
        for d in data:
            for c in d["matrix"]["configs"]:
                c["precision"] = "fp32"
        with self.assertRaisesRegex(ValueError, "precision"):
            choose(data, "frame")
        self.assertEqual(
            choose(data, "frame", mixed_limits=dict.fromkeys(FIELDS, 1e-4))[0]["name"],
            "old_w4",
        )
        for value in (float("nan"), -1, float("inf")):
            with self.assertRaises(ValueError):
                choose(data, "frame", mixed_limits=dict.fromkeys(FIELDS, value))

    def test_bundle_hash_cpu_binary_checks_and_relocation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("model.gpm", "plugin.so", "lmp"):
                (root / name).write_bytes(name.encode())
            data = reports()
            paths = []
            for index, d in enumerate(data):
                d["matrix"]["cases"][0]["model"] = str(root / "model.gpm")
                d["inputs"]["frame"]["model"] = sha256(root / "model.gpm")
                d["lammps_sha256"] = sha256(root / "lmp")
                for c in d["matrix"]["configs"]:
                    c["plugin"] = str(root / "plugin.so")
                    d["plugin_hashes"][c["name"]] = sha256(root / "plugin.so")
                path = root / f"report-{index}.json"
                path.write_text(json.dumps(d))
                paths.append(path)
            output = root / "export"
            manifest = export_bundle(paths, "frame", output)
            self.assertEqual(manifest["scope"], "validated_existing_baseline")
            self.assertEqual((output / "model").read_bytes(), b"model.gpm")
            with self.assertRaisesRegex(ValueError, "new"):
                export_bundle(paths, "frame", output)
            moved = root / "moved with spaces"
            shutil.move(output, moved)
            with patch("mtp_cpu_deploy.machine_info", return_value=data[0]["machine"]):
                check_bundle(moved, root / "lmp", True)
                self.assertIn(str(moved), (moved / "pair_style.in").read_text())
                (root / "lmp").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "LAMMPS"):
                    check_bundle(moved, root / "lmp")
                (root / "lmp").write_bytes(b"lmp")
                (moved / "plugin.so").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "changed"):
                    check_bundle(moved, root / "lmp")
            (moved / "plugin.so").write_bytes(b"plugin.so")
            with (
                patch(
                    "mtp_cpu_deploy.machine_info",
                    return_value=dict(data[0]["machine"], cpu_model="other"),
                ),
                self.assertRaisesRegex(ValueError, "CPU"),
            ):
                check_bundle(moved, root / "lmp")
            (root / "model.gpm").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "model changed"):
                export_bundle(paths, "frame", root / "other")

    def test_local_records_survive_failed_run_and_archive_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work, scratch = root / "work", root / "scratch"
            work.mkdir()
            scratch.mkdir()
            with (
                self.assertRaisesRegex(RuntimeError, "simulation failed"),
                rank_storage(work, scratch) as (_rss, logs),
            ):
                (logs / "rank-0.log").write_text("partial evidence")
                raise RuntimeError("simulation failed")
            self.assertFalse(list(scratch.iterdir()))
            with tarfile.open(work / "rank-records.tar.gz") as archive:
                self.assertEqual(
                    archive.extractfile("rank-logs/rank-0.log").read(),
                    b"partial evidence",
                )
            with (
                patch(
                    "mtp_tuner_storage.tarfile.open",
                    side_effect=OSError("archive failed"),
                ),
                self.assertRaises(OSError),
                rank_storage(work, scratch) as (_rss, logs),
            ):
                (logs / "rank-0.log").write_text("preserve me")
            self.assertTrue(list(scratch.glob("*/rank-logs/rank-0.log")))

    def test_resume_rejects_allocation_changes_and_changed_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            identity = {"allocation": "a", "inputs": {"model": "hash"}}
            lock = open_session(root, identity)
            with self.assertRaises(BlockingIOError):
                open_session(root, identity, True)
            lock.close()
            with self.assertRaisesRegex(ValueError, "identity"):
                open_session(root, dict(identity, allocation="b"), True)
            lock = open_session(root, identity, True)
            work = root / "sample"
            work.mkdir()
            (work / "output.log").write_text("runtime markers")
            snapshot = root / "forces.dump"
            snapshot.write_text("forces")
            save_checkpoint(work, {"peak_rss_median_MiB": 50}, [snapshot])
            self.assertEqual(load_checkpoint(work)[0], "runtime markers")
            snapshot.write_text("changed")
            with self.assertRaisesRegex(ValueError, "evidence"):
                load_checkpoint(work)
            lock.close()

    def test_compact_preserves_baselines_and_explicit_user_widths(self):
        for head in ("linear", "n1"):
            meta = dict(info(head), moments=800, nu_max=2)
            full = model_candidates(meta, {})
            compact = model_candidates(meta, {"portfolio": "compact"})
            self.assertLess(len(compact), len(full))
            self.assertTrue(any(c["comparison_role"] == "baseline" and c["width"] for c in compact))
            for c in model_candidates(
                meta, {"portfolio": "compact", "widths": {"fp64": [4], "fp32": [8]}}
            ):
                if c["width"]:
                    self.assertIn(c["width"], (4, 8))

    def test_bad_measurements_cannot_pass_confirmation(self):
        for field, value in [
            ("seconds_per_step", 0),
            ("peak_rss_median_MiB", float("nan")),
        ]:
            data = reports()
            data[1]["cases"]["frame"]["new"]["samples"][0][field] = value
            with self.assertRaisesRegex(ValueError, "nonpositive"):
                verify(data)


if __name__ == "__main__":
    unittest.main()
