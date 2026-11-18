#!/usr/bin/env python3
import argparse
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from analyze_reverse_access import analyze
from test_batch_lammps import write_model


def example(rules, blocks):
    return {
        "model_sha256": "test",
        "graph": "full",
        "active": 4,
        "width": 8,
        "original_ids": [0, 1, 2, 3],
        "rules": rules,
        "blocks": blocks,
    }


class AccessTests(unittest.TestCase):
    def test_gap_and_update_order(self):
        graph = example([[0, 1, 2], [1, 1, 2], [2, 0, 3]], [[2, 3, 0, 0], [0, 2, 1, 0]])
        row = analyze(graph)
        self.assertEqual(row["per_original_id_read_and_update_count"], {0: 2, 1: 3, 2: 1})
        for key in ("input_reads", "adjoint_updates"):
            hist = row[key]["gap_histogram"]
            self.assertEqual((hist["0"], hist["1"], hist["2-4"]), (1, 1, 1))
            self.assertEqual(row[key]["repeat_references"], 3)
            self.assertEqual(row[key]["repeat_in_same_plan_block"], 2)
        self.assertEqual(row["input_reads"]["lru_hits_by_row_budget"][1], 1)
        self.assertEqual(row["adjoint_updates"]["lru_hits_by_row_budget"][1], 2)
        self.assertEqual(row["logical_seed_row_reads"], 3)

    def test_alias_exposes_dirty_seed(self):
        graph = example([[0, 1, 1], [0, 1, 1]], [[0, 2, 0, 0]])
        row = analyze(graph)
        self.assertEqual(row["logical_seed_row_reads"], 4)
        self.assertEqual(row["input_reads"]["lru_hits_by_row_budget"][2], 2)
        self.assertEqual(row["adjoint_updates"]["lru_hits_by_row_budget"][2], 1)
        with self.assertRaises(ValueError):
            analyze(graph, dict(graph, rows=[[0, 2, 2, 2, 2]]))
        with self.assertRaises(ValueError):
            analyze(dict(graph, blocks=[]))
        self.assertEqual(analyze(example([], []))["input_reads"]["references"], 0)

    def test_compact_terminal_remap(self):
        graph = dict(
            example([[0, 1, 2], [1, 1, 2]], [[0, 2, 1, 1]]),
            active=2,
            graph="force",
            original_ids=[1, 3, 0, 2],
        )
        row = analyze(graph, dict(graph, rows=[[3, 3, 3, 3, 3], [1, 1, 1, 1, 1]]))
        self.assertEqual(row["per_original_id_read_and_update_count"], {1: 1, 3: 3})
        self.assertEqual(
            (row["logical_seed_row_reads"], row["logical_terminal_scalar_reads"]), (0, 1)
        )
        self.assertEqual(row["hardware"]["lane4_store"]["repeat_touches"], 2)

    def test_deployment_reader_and_native_kernel(self):
        if not PROBE:
            self.skipTest("requires the compiled reverse access probe")
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "tiny.mtp"
            write_model(model, False, 8)

            def run(path, mode):
                return json.loads(subprocess.check_output([PROBE, model, path, mode]))

            for path in ("full", "force"):
                row = analyze(run(path, "graph"))
                self.assertEqual(row["input_reads"]["references"], 14)
                self.assertEqual(row["adjoint_updates"]["references"], 14)
                self.assertEqual(len(run(path, "time")["ns_per_batch"]), 7)


PROBE = None
if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--probe")
    args, extra = parser.parse_known_args()
    PROBE = args.probe
    unittest.main(argv=[__file__, *extra])
