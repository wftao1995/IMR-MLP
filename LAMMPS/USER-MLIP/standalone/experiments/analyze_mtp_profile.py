#!/usr/bin/env python3
"""Separate cumulative diagnostic stages, including nonlinear projection and seed costs."""

import argparse
import json
import re
from pathlib import Path


def analyze(text, start, stop):
    records = {name: {} for name in ("MTP_STAGE", "MTP_HEAD", "MTP_FORWARD")}
    for line in text.splitlines():
        tag = line.split(" ", 1)[0]
        if tag not in records:
            continue
        row = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
        if "rank" not in row or "calls" not in row:
            raise ValueError("incomplete profile counters")
        previous = records[tag].setdefault(row["rank"], {}).setdefault(row["calls"], row)
        if previous != row:
            raise ValueError("conflicting profile counters")
    if not records["MTP_STAGE"] or stop <= start:
        raise ValueError("missing stages or invalid counter window")
    result = {}
    for rank in records["MTP_STAGE"]:

        def delta(tag, rank=rank):
            samples = records[tag].get(rank, {})
            if start not in samples or stop not in samples:
                raise ValueError(f"missing {tag} counter window for rank {rank}")
            values = {
                k: samples[stop][k] - v
                for k, v in samples[start].items()
                if k not in ("rank", "calls")
            }
            if any(v < 0 for v in values.values()):
                raise ValueError("profile counter regressed")
            return values

        stages, heads, forward = (
            delta("MTP_STAGE"),
            delta("MTP_HEAD"),
            delta("MTP_FORWARD"),
        )
        graph = stages["graph_forward_ns"] - sum(
            heads[k] for k in ("projection_ns", "head_ns", "seed_ns")
        )
        if graph < 0:
            raise ValueError("head counters exceed inclusive graph stage")
        exclusive = {
            "neighbor_forward": stages["forward_ns"],
            "moment_graph_forward": graph,
            "projection": heads["projection_ns"],
            "nonlinear_head": heads["head_ns"],
            "adjoint_seed": heads["seed_ns"],
            "moment_graph_reverse": stages["graph_reverse_ns"],
            "neighbor_reverse": stages["reverse_ns"],
        }
        total = sum(exclusive.values())
        if total <= 0:
            raise ValueError("empty diagnostic window")
        result[str(rank)] = {
            "calls": stop - start,
            "batches": stages["batches"],
            "neighbors": stages["neighbors"],
            "sampled_compute_ms_per_call": total / (stop - start) / 1e6,
            "stage_fraction": {k: v / total for k, v in exclusive.items()},
            "exclusive_ns": exclusive,
            "forward_detail_ns": forward,
            "raw_stage_delta": stages,
            "raw_head_delta": heads,
        }
    return {
        "scope": "diagnostic_only_not_pair_or_loop_speed",
        "counter_window": [start, stop],
        "ranks": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--start", type=int, default=200)
    parser.add_argument("--stop", type=int, default=1200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.log.read_text(), args.start, args.stop)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
