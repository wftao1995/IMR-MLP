#!/usr/bin/env python3
"""Check independent ablation runs against the fastest measured existing path.

Consumes run_mtp_ablation.py results. A successful command means the evidence was
complete; inspect accepted to see whether any experimental candidate passed the gate.
"""

import argparse
import json
import math
import statistics
from pathlib import Path

from mtp_model_inspect import rss_limit
from mtp_tuner_candidates import is_experimental
from tune_mtp_cpu import FIELDS, within_limits


def verify(reports):
    if len(reports) < 2:
        raise ValueError("at least two independent allocations are required")
    allocations = [d.get("allocation") for d in reports]
    if not all(allocations) or len(set(allocations)) != len(allocations):
        raise ValueError("allocation identifiers must be present and independent")
    first = reports[0]

    def settings(d):
        # Paths and build timings may differ; numerical and execution settings may not.
        return {
            "max_rss_growth": rss_limit(d["matrix"]),
            "cases": [
                {
                    k: c.get(k)
                    for k in (
                        "name",
                        "mapping",
                        "replicate",
                        "timestep",
                        "frozen_prefix",
                        "no_virial",
                    )
                }
                for c in d["matrix"]["cases"]
            ],
            "configs": [
                {
                    k: c.get(k)
                    for k in (
                        "name",
                        "case",
                        "precision",
                        "expected_head",
                        "full_graph",
                        "profile_stages",
                        "width",
                        "pipeline",
                        "contraction",
                        "neighbor_width",
                        "forward_width",
                        "shared_cache",
                        "radial_kernel",
                        "forward_accumulation",
                        "terminal_weights",
                        "fold_terminal_energy",
                        "reverse_plan",
                        "reverse_block",
                        "angular_mode",
                        "comparison_role",
                        "parent",
                        "forward_graph_fp32",
                        "forward_graph_promote",
                        "terminal_projection",
                        "study_limits",
                        "comparison_precision",
                        "launcher",
                        "mpi_yield_when_idle",
                        "cpu_indices",
                        "processors",
                        "numa_policy",
                    )
                }
                for c in d["matrix"]["configs"]
            ],
            "cpu": {k: d["machine"][k] for k in ("cpu_model", "architecture")},
        }

    for d in reports:
        args = d["args"]
        if d.get("status") != "complete":
            raise ValueError("confirmation run is incomplete or has failures")
        if (
            d.get("diagnostic")
            or any(c.get("profile_stages") for c in d["matrix"]["configs"])
            or args.get("mode") == "profile"
        ):
            raise ValueError("diagnostic stage profiles cannot enter performance ranking")
        if args.get("mpi_profile"):
            raise ValueError("MPI diagnostic instrumentation cannot enter performance ranking")
        if args.get("launcher") != first["args"].get("launcher"):
            raise ValueError("global launcher must agree across allocations")
        if d.get("rank_output_protocol", "merged-v0") != first.get(
            "rank_output_protocol", "merged-v0"
        ):
            raise ValueError("rank output protocol must agree across allocations")
        if args["steps"] < 2000 or args["warmup"] < 200 or args["repeats"] != 5:
            raise ValueError("confirmation requires 200 warmup, 2000 steps and five rounds")
        if d["inputs"] != first["inputs"] or d["ranks"] != first["ranks"]:
            raise ValueError("input hashes and rank counts must agree")
        if (
            d["plugin_hashes"] != first["plugin_hashes"]
            or d["lammps_sha256"] != first["lammps_sha256"]
        ):
            raise ValueError("plugin and LAMMPS binary identities must agree")
        if settings(d) != settings(first):
            raise ValueError(
                "CPU, timestep, replication, mapping and candidate settings must agree"
            )
        if args["mode"] != first["args"]["mode"]:
            raise ValueError("task modes must agree")
        if set(d["cases"]) != set(first["cases"]):
            raise ValueError("case coverage must agree")

    max_rss_growth = rss_limit(first["matrix"])
    result = {"allocations": {}, "accepted": {}, "max_rss_growth": max_rss_growth}
    for d in reports:
        by_case = result["allocations"][d["allocation"]] = {}
        for case, rows in d["cases"].items():
            if set(rows) != set(first["cases"][case]):
                raise ValueError("candidate coverage must agree across allocations")
            configs = {c["name"]: c for c in d["matrix"]["configs"] if c.get("case", case) == case}
            clean = {}
            for name, row in rows.items():
                if (
                    d["args"].get("mode") in ("force", "energy-0")
                    and row.get("force_timing_flags") != "eflag0-vflag0-v1"
                ):
                    raise ValueError("force-only timing flags are not verified")
                samples = row.get("samples", [])
                reference_samples = first["cases"][case][name].get("samples", [])
                if reference_samples:
                    for field in (
                        "launcher",
                        "mpi_yield_when_idle",
                        "ranks",
                        "cpus",
                        "processors",
                        "processor_grid",
                        "numa_policy",
                    ):
                        expected = reference_samples[0].get(field)
                        if any(s.get(field) != expected for s in samples):
                            raise ValueError("recorded launch policy must agree for each candidate")
                if (
                    not row["valid"]
                    or row.get("report_only")
                    or row.get("failures")
                    or len(samples) != 5
                    or sorted(s["repeat"] for s in samples) != list(range(5))
                ):
                    raise ValueError(f"incomplete, failed or fallback candidate: {case}/{name}")
                if any(
                    not math.isfinite(s.get(k, float("nan"))) or s[k] <= 0
                    for s in samples
                    for k in ("seconds_per_step", "peak_rss_median_MiB")
                ):
                    raise ValueError("nonfinite or nonpositive timing/memory measurement")
                errors = row.get("errors", {})
                if any(
                    k not in errors or not math.isfinite(errors[k]) or errors[k] < 0 for k in FIELDS
                ):
                    raise ValueError("missing or invalid energy/force/pressure errors")
                if configs[name]["precision"] == "fp64" and not within_limits(
                    errors, dict(zip(FIELDS, (1e-8, 1e-10, 1e-8)))
                ):
                    raise ValueError("FP64 energy/force/pressure limits exceeded")
                if configs[name].get("reverse_plan", 0) >= 4 or any(
                    configs[name].get(k)
                    for k in (
                        "terminal_weights",
                        "fold_terminal_energy",
                        "radial_kernel",
                        "forward_accumulation",
                        "terminal_projection",
                        "forward_graph_fp32",
                    )
                ):
                    if row.get("force_probe") != "no-energy-compute-v1":
                        raise ValueError(
                            "optimized paths require a force-only probe without energy computes"
                        )
                    force_errors = row.get("force_errors", {})
                    if any(
                        k not in force_errors or not math.isfinite(force_errors[k]) for k in FIELDS
                    ):
                        raise ValueError(
                            "optimized paths require an actual force-only numerical check"
                        )
                    limits = dict(zip(FIELDS, (1e-8, 1e-10, 1e-8)))
                    if configs[name].get("forward_graph_fp32"):
                        limits = configs[name].get("study_limits", {})
                        if set(limits) != set(FIELDS) or not all(
                            math.isfinite(v) and v > 0 for v in limits.values()
                        ):
                            raise ValueError("invalid mixed study limits")
                        if not within_limits(errors, limits):
                            raise ValueError("mixed study energy/force/pressure limits exceeded")
                        if configs[name].get("parent"):
                            parent = rows.get(configs[name]["parent"], {})
                            floor = dict(zip(FIELDS, (1e-8, 1e-10, 1e-8)))
                            for field in ("errors", "force_errors"):
                                previous = parent.get(field, {})
                                if any(
                                    k not in previous
                                    or not math.isfinite(previous[k])
                                    or previous[k] < 0
                                    for k in FIELDS
                                ):
                                    raise ValueError("missing mixed parent numerical evidence")
                                envelope = {k: 1.1 * max(previous[k], floor[k]) for k in FIELDS}
                                if not within_limits(row.get(field, {}), envelope):
                                    raise ValueError("mixed study exceeds parent envelope")
                    elif configs[name]["precision"] == "fp32":
                        parent = rows.get(configs[name].get("parent"), {}).get("force_errors", {})
                        if any(k not in parent or not math.isfinite(parent[k]) for k in FIELDS):
                            raise ValueError(
                                "mixed optimized paths require force-only parent errors"
                            )
                        limits = {k: 1.1 * max(parent[k], limits[k]) for k in FIELDS}
                    if not within_limits(force_errors, limits):
                        raise ValueError("optimized path force-only numerical limits exceeded")
                clean[name] = {
                    "times": {s["repeat"]: s["seconds_per_step"] for s in samples},
                    "median": statistics.median(s["seconds_per_step"] for s in samples),
                    "rss": statistics.median(s["peak_rss_median_MiB"] for s in samples),
                }
            output = by_case[case] = {}
            for name, c in configs.items():
                if not is_experimental(c):
                    continue
                bases = [
                    n
                    for n, b in configs.items()
                    if b["precision"] == c.get("comparison_precision", c["precision"])
                    and not is_experimental(b)
                ]
                if not bases:
                    raise ValueError("no existing baseline of the same precision")
                base_name = min(bases, key=lambda n: clean[n]["median"])
                base, candidate = clean[base_name], clean[name]
                reduction = (base["median"] - candidate["median"]) / base["median"]
                rss_growth = (candidate["rss"] - base["rss"]) / base["rss"]
                wins = sum(candidate["times"][r] < base["times"][r] for r in range(5))
                output[name] = {
                    "baseline": base_name,
                    "baseline_ms": base["median"] * 1000,
                    "candidate_ms": candidate["median"] * 1000,
                    "all_ms": [candidate["times"][r] * 1000 for r in range(5)],
                    "reduction": reduction,
                    "wins": wins,
                    "rss_growth": rss_growth,
                    "passed": reduction >= 0.03 and wins >= 4 and rss_growth <= max_rss_growth,
                }
    for case in first["cases"]:
        names = result["allocations"][allocations[0]][case]
        result["accepted"][case] = {
            name: all(result["allocations"][a][case][name]["passed"] for a in allocations)
            for name in names
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify([json.loads(p.read_text()) for p in args.reports])
    result["sources"] = [str(p.resolve()) for p in args.reports]
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
