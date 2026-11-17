#!/usr/bin/env python3
"""Match diagnostic PMPI barrier regions to LAMMPS timed loops on every rank.

This is a diagnostic report, not a performance ranking or an outlier filter.
Inputs are the untouched run_mtp_ablation output directory (including logs and
mpi-profile/rank-*.json). MPI call times include waiting, not just communication.
"""

import argparse
import hashlib
import json
import statistics
from pathlib import Path


def summarize(values):
    return {
        "min": min(values),
        "median": statistics.median(values),
        "mean": statistics.mean(values),
        "max": max(values),
    }


def timing_sections(text):
    """Read the final LAMMPS table, preserving rank extrema and unclassified time."""
    tail = text[text.rindex("Loop time of") :]
    sections = {}
    for name in ("Pair", "Comm", "Other"):
        lines = [line for line in tail.splitlines() if line.startswith(name + " ")]
        if len(lines) != 1:
            raise ValueError(f"missing or ambiguous LAMMPS timing section: {name}")
        cells = lines[0].split("|")[1:4]
        if len(cells) != 3 or not cells[1].strip():
            raise ValueError(f"invalid LAMMPS timing section: {name}")
        sections[name] = {
            key: float(value) if value.strip() else None
            for key, value in zip(("min", "avg", "max"), cells)
        }
    return sections


def analyze(root):
    report_path = root / "results.json"
    report = json.loads(report_path.read_text())
    if not report["args"].get("mpi_profile"):
        raise ValueError("report was not MPI-instrumented")
    steps = report["args"]["steps"]
    output = {
        "source_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        "samples": [],
    }
    for case, configs in report["cases"].items():
        for config, row in configs.items():
            for sample in row["samples"]:
                work = root / case / f"{config}-time{sample['repeat']}"
                log = (work / "output.log").read_bytes()
                sections = timing_sections(log.decode())
                ranks, hashes = [], {}
                for rank in range(sample.get("ranks", report["ranks"])):
                    path = work / "mpi-profile" / f"rank-{rank}.json"
                    data = path.read_bytes()
                    raw = json.loads(data)
                    if raw["rank"] != rank or raw["overflow"]:
                        raise ValueError(f"invalid rank record: {path}")
                    regions = [
                        r
                        for r in raw["regions"]
                        if steps <= r["mpi"]["allreduce"]["calls"] <= steps + 64
                    ]
                    if len(regions) != 1:
                        raise ValueError(f"timed region is not uniquely identifiable: {path}")
                    ranks.append(
                        dict(
                            regions[0],
                            rank=rank,
                            pid=raw.get("pid"),
                            actual_yield_when_idle=raw["actual_yield_when_idle"],
                            gaps=[
                                g
                                for g in raw.get("gaps", [])
                                if g["region"] == raw["regions"].index(regions[0])
                            ],
                            gap_overflow=raw.get("gap_overflow", 0),
                        )
                    )
                    hashes[str(rank)] = hashlib.sha256(data).hexdigest()
                # End-barrier wait is excluded from the profile region; compare its
                # maximum with the average LAMMPS loop time, allowing timing-table rounding.
                maximum = max(r["wall"] for r in ranks)
                if abs(maximum - sample["loop_seconds"]) > 0.05 * sample["loop_seconds"]:
                    raise ValueError(f"MPI region does not match LAMMPS loop: {work}")
                stats = {
                    key: summarize([r[key] for r in ranks])
                    for key in (
                        "wall",
                        "cpu",
                        "yields",
                        "voluntary",
                        "involuntary",
                        "minor_faults",
                        "major_faults",
                    )
                }
                stats["mpi_seconds"] = {
                    key: summarize([r["mpi"][key]["seconds"] for r in ranks])
                    for key in ranks[0]["mpi"]
                }
                stats["scheduler_records_available"] = sum(
                    r.get("scheduled_cpu", -1) >= 0 and r.get("runqueue_wait", -1) >= 0
                    for r in ranks
                )
                for key in (
                    "user_cpu",
                    "system_cpu",
                    "thread_cpu",
                    "scheduled_cpu",
                    "runqueue_wait",
                    "timeslices",
                ):
                    if all(key in r for r in ranks):
                        stats[key] = summarize([r[key] for r in ranks])
                output["samples"].append(
                    {
                        "case": case,
                        "config": config,
                        "repeat": sample["repeat"],
                        "loop_seconds": sample["loop_seconds"],
                        "pair_seconds": sample["pair_seconds"],
                        "comm_seconds": sample["comm_seconds"],
                        "lammps_sections_seconds": sections,
                        "log_sha256": hashlib.sha256(log).hexdigest(),
                        "ranks": ranks,
                        "profile_sha256": hashes,
                        "summary": stats,
                    }
                )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.directory)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Matched {len(result['samples'])} timed samples across all ranks")


if __name__ == "__main__":
    main()
