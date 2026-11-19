#!/usr/bin/env python3
"""Build, validate and benchmark GPU AOT strategies on one allocated CUDA/HIP GPU.

Run inside a scheduler allocation on clusters. Timings are sequential paired
runs against a fixed plugin; each candidate must pass E/F/virial checks first.
No strategy is installed automatically. A fresh confirmation run decides
whether to recommend the scan winner or retain the baseline.
"""

import argparse
import itertools
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

from compare_mtp_gpu import add_run_options, implementation_verdict, pair_options, sha256
from generate_mtp_gpu_aot import (
    analyze_graph,
    normalize_reverse_levels,
    normalize_reverse_split_levels,
    reverse_policy,
)
from mtp_gpu_head import (
    HEAD_STRATEGIES,
    device_probe_source,
    generate_head,
    graph_of,
    inspect_gpu_model,
)
from precision_policy import drift_limit
from reorder_mtp_graph import graph_arrays

DEFAULT = {
    "tile_terms": 256,
    "threads": 128,
    "reverse_accumulators": 1,
    "reverse_chunk": 0,
    "reverse_levels": {},
    "mixed_overlay": False,
    "basic_transpose": False,
    "radial_direct": True,
    "radial_cache": False,
    "angular": False,
    "basic": False,
    "basic_radial": "inherit",
    "parameter_mode": "value",
    "force_radial_transpose": False,
    "reverse_reuse_level": 0,
    "reverse_adjoint_cache": 0,
    "reverse_split_row_terms": 0,
    "reverse_split_levels": [2, 3],
    "force_wave64": False,
    "fuse_terminal_energy": False,
    "basic_warps": 4,
    "basic_balance": False,
    "angular_grouped": False,
    "reverse_row_order": "original",
    "warp_reduction": False,
    "neighbor_lanes": 8,
    "basic_lanes": 16,
    "basic_tile": 128,
    "force_kernel": "auto",
    "neighbor_threads": 1,
}
STRATEGY_KEYS = ("radial_direct", "radial_cache", "angular", "basic", "warp_reduction")
BUILD_KEYS = (
    "tile_terms",
    "threads",
    "reverse_accumulators",
    "reverse_chunk",
    "basic_radial",
    "parameter_mode",
    "force_radial_transpose",
    "reverse_reuse_level",
    "reverse_adjoint_cache",
    "reverse_split_row_terms",
    "reverse_split_levels",
    "force_wave64",
    "fuse_terminal_energy",
    "basic_warps",
    "basic_balance",
    "angular_grouped",
    "reverse_row_order",
    "reverse_levels",
    "mixed_overlay",
    "basic_transpose",
    *STRATEGY_KEYS,
)
RUNTIME_KEYS = ("neighbor_lanes", "basic_lanes", "basic_tile", "force_kernel")
LEGACY_LEVEL_KEYS = ("reverse_level2", "reverse_level3")
# Keep arithmetic unchanged by inheriting the seed's accumulator count.
LAYER_POLICIES = [
    {"tile_terms": 128, "threads": 64, "chunk": 32},
    {"tile_terms": 128, "threads": 128, "chunk": 64},
    {"tile_terms": 256, "threads": 256, "chunk": 128},
]


def validate_config(config, backend="CUDA", precision="fp64", level_count=None):
    if not isinstance(config, dict):
        raise TypeError("Each strategy must be a JSON object")
    unknown = set(config) - set(DEFAULT) - set(LEGACY_LEVEL_KEYS)
    if unknown:
        raise ValueError(f"Unknown grid keys: {sorted(unknown)}")
    config = dict(DEFAULT, **config)
    if type(config["neighbor_threads"]) is not int or config["neighbor_threads"] not in (1, 4):
        raise ValueError("neighbor_threads must be 1 or 4 CPU threads per MPI rank")
    for key in (
        *STRATEGY_KEYS,
        "mixed_overlay",
        "basic_transpose",
        "basic_balance",
        "angular_grouped",
        "force_radial_transpose",
        "force_wave64",
        "fuse_terminal_energy",
    ):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    for key in (
        "tile_terms",
        "threads",
        "reverse_accumulators",
        "reverse_chunk",
        "neighbor_lanes",
        "basic_lanes",
        "basic_tile",
        "basic_warps",
        "reverse_reuse_level",
        "reverse_adjoint_cache",
        "reverse_split_row_terms",
    ):
        if type(config[key]) is not int:
            raise ValueError(f"{key} must be an integer")
    if not 16 <= config["tile_terms"] <= 2048 or config["threads"] not in (64, 128, 256):
        raise ValueError("Invalid graph tile_terms or threads")
    if config["reverse_accumulators"] not in (1, 2, 4, 8):
        raise ValueError("Invalid reverse_accumulators")
    if config["reverse_chunk"] not in (0, 32, 64, 128):
        raise ValueError("Invalid reverse_chunk")
    config["reverse_split_levels"] = normalize_reverse_split_levels(config["reverse_split_levels"])
    if config["reverse_split_levels"] != [2, 3] and not config["reverse_split_row_terms"]:
        raise ValueError("Selecting reverse split levels requires a positive threshold")
    if config["reverse_split_row_terms"] < 0:
        raise ValueError("Reverse row split threshold must be nonnegative")
    if config["reverse_adjoint_cache"] not in (0, 2, 4) or (
        config["reverse_adjoint_cache"] and level_count is not None and level_count < 2
    ):
        raise ValueError("Adjoint caching requires reverse level 2 and a cache size of 2 or 4")
    if config["force_wave64"] and (
        backend != "HIP" or (config["neighbor_lanes"], config["basic_lanes"]) != (32, 4)
    ):
        raise ValueError("Wave64 force reduction requires HIP and 32x4 lanes")
    if config["reverse_reuse_level"] < 0 or (
        level_count is not None and config["reverse_reuse_level"] > level_count
    ):
        raise ValueError("Invalid reverse reuse level")
    if config["parameter_mode"] not in ("value", "const", "grid-constant"):
        raise ValueError("Invalid parameter_mode")
    if config["parameter_mode"] == "grid-constant" and backend != "CUDA":
        raise ValueError("grid-constant parameters require CUDA 12+ and SM70+")
    if config["parameter_mode"] != "value" and config["basic_radial"] == "shared":
        raise ValueError("Read-only parameters require basic_radial=inherit")
    if config["basic_warps"] not in (2, 4, 8):
        raise ValueError("Invalid basic_warps")
    if (config["basic_warps"] != 4 or config["basic_balance"]) and not config["basic"]:
        raise ValueError("Basic scheduling requires basic=true")
    if config["angular_grouped"] and not config["angular"]:
        raise ValueError("Angular grouped requires angular=true")
    if config["reverse_row_order"] not in ("original", "length"):
        raise ValueError("Invalid reverse_row_order")
    if config["basic_radial"] not in ("inherit", "shared"):
        raise ValueError("Invalid basic_radial")
    if config["basic_radial"] == "shared" and not config["basic"]:
        raise ValueError("Shared basic radial basis requires basic=true")
    if not (
        1 <= config["neighbor_lanes"] <= 32
        and 1 <= config["basic_lanes"] <= 32
        and config["neighbor_lanes"] * config["basic_lanes"] <= 1024
        and 1 <= config["basic_tile"] <= 4096
    ):
        raise ValueError("Invalid pair thread layout or basic tile")
    if config["radial_direct"] and config["radial_cache"]:
        raise ValueError("radial_direct and radial_cache are mutually exclusive")
    if config["warp_reduction"] and (config["neighbor_lanes"], config["basic_lanes"]) != (8, 16):
        raise ValueError("Warp reduction requires neighbor_lanes=8, basic_lanes=16")
    if backend == "HIP" and config["warp_reduction"]:
        raise ValueError("warp_reduction is not validated for HIP; use false")
    if precision != "fp64" and config["warp_reduction"]:
        raise ValueError("warp_reduction requires fp64 precision")
    if config["mixed_overlay"] and precision != "mixed":
        raise ValueError("mixed_overlay requires mixed precision")
    if config["basic_transpose"] and not config["basic"]:
        raise ValueError("basic_transpose requires basic=true")
    config["reverse_levels"] = normalize_reverse_levels(
        config["reverse_levels"],
        default_reverse_policy(config),
        level_count,
        **{key: config.pop(key, None) for key in LEGACY_LEVEL_KEYS},
    )
    pair_options(runtime_options(config))
    return config


def runtime_options(config):
    keys = (*RUNTIME_KEYS, "propagate_threads", "centers_per_chunk")
    return " ".join(f"{key} {config[key]}" for key in keys if config.get(key))


def default_reverse_policy(config):
    return {
        "tile_terms": config["tile_terms"],
        "threads": config["threads"],
        "accumulators": config["reverse_accumulators"],
        "chunk": config["reverse_chunk"],
    }


def configurations(
    grid=None, maximum=64, backend="CUDA", precision="fp64", level_count=None, neighbor_threads=1
):
    if grid is None:
        # A compact ablation plus neighbor/thread layouts. Larger compile-time
        # sweeps are explicit because graph compilation can take several minutes.
        overrides = [
            {},
            {"warp_reduction": True},
            {"angular": True},
            {"angular": True, "warp_reduction": True},
            {"angular": True, "neighbor_lanes": 16, "basic_lanes": 8},
            {"angular": True, "neighbor_lanes": 32, "basic_lanes": 4},
            {
                "angular": True,
                "neighbor_lanes": 32,
                "basic_lanes": 4,
                "force_kernel": "center-neighbors",
            },
            {"angular": True, "force_kernel": "center-neighbors"},
            {"neighbor_lanes": 16, "basic_lanes": 8},
            {"neighbor_lanes": 32, "basic_lanes": 4},
        ]
        pair = {"angular": True, "basic": True, "neighbor_lanes": 32, "basic_lanes": 4}
        overrides += [
            pair,
            dict(pair, neighbor_lanes=16, basic_lanes=8),
            dict(pair, neighbor_lanes=8, basic_lanes=16),
            dict(pair, basic_radial="shared"),
            dict(pair, reverse_chunk=32),
            dict(pair, reverse_accumulators=4),
        ]
        if backend == "HIP" or precision != "fp64":
            overrides = [c for c in overrides if not c.get("warp_reduction")]
    elif isinstance(grid, list):
        overrides = grid
    elif isinstance(grid, dict):
        if any(not isinstance(v, list) or not v for v in grid.values()):
            raise ValueError("Each Cartesian grid value must be a nonempty list")
        count = math.prod(len(v) for v in grid.values())
        if count > maximum:
            raise ValueError(f"Grid has {count} candidates; limit is {maximum}")
        overrides = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
    else:
        raise ValueError("Grid must be an object of value lists or a list of strategy objects")
    if not overrides or len(overrides) > maximum:
        raise ValueError("Empty grid or too many candidates")
    unique = {}
    for override in overrides:
        if not isinstance(override, dict):
            raise TypeError("Each strategy must be a JSON object")
        config = validate_config(
            {"neighbor_threads": neighbor_threads, **override}, backend, precision, level_count
        )
        unique[json.dumps(config, sort_keys=True)] = config
    return list(unique.values())


def head_configurations(grid, maximum, backend, precision, neighbor_threads, strategies):
    layouts = [
        {},
        {"neighbor_lanes": 32, "basic_lanes": 4, "propagate_threads": 128},
        {"neighbor_lanes": 16, "basic_lanes": 8, "propagate_threads": 128},
        {"neighbor_lanes": 32, "basic_lanes": 4, "force_kernel": "basic-tile"},
        {
            "neighbor_lanes": 16,
            "basic_lanes": 8,
            "centers_per_chunk": 1024,
            "force_kernel": "center-neighbors",
        },
    ]
    if grid is None:
        rows = [dict(layout, head_strategy=s) for s in strategies for layout in layouts]
    elif isinstance(grid, dict):
        if (
            any(not isinstance(v, list) or not v for v in grid.values())
            or math.prod(map(len, grid.values())) > maximum
        ):
            raise ValueError("Invalid or oversized MTP-M Cartesian grid")
        rows = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    else:
        rows = grid
    if not isinstance(rows, list) or not 0 < len(rows) <= maximum:
        raise ValueError("Empty or oversized MTP-M grid")
    unique = {}
    for row in rows:
        config = dict(
            head_strategy="generic",
            propagate_threads=256,
            centers_per_chunk=0,
            neighbor_threads=neighbor_threads,
            **{k: DEFAULT[k] for k in RUNTIME_KEYS},
        )
        if not isinstance(row, dict) or row.keys() - config.keys():
            raise ValueError(f"Invalid MTP-M runtime or build option: {row}")
        config.update(row)
        if config["head_strategy"] not in strategies:
            raise ValueError(f"Unavailable MTP-M strategy: {config['head_strategy']}")
        if type(config["propagate_threads"]) != int or config["propagate_threads"] not in (
            32,
            64,
            128,
            256,
            512,
            1024,
        ):
            raise ValueError("Invalid propagate_threads")
        if (
            type(config["centers_per_chunk"]) != int
            or not 0 <= config["centers_per_chunk"] <= 1048576
        ):
            raise ValueError("Invalid centers_per_chunk")
        validate_config(
            {k: config[k] for k in (*RUNTIME_KEYS, "neighbor_threads")}, backend, precision
        )
        pair_options(runtime_options(config))
        unique[json.dumps(config, sort_keys=True)] = config
    return list(unique.values())


def measured_layer_scores(analysis, profile, backend):
    """Validate externally measured total layer times for this exact model."""
    if not isinstance(profile, dict):
        raise TypeError("Layer profile must be an object")
    if (
        profile.get("source_sha256") != analysis.get("source_sha256")
        or profile.get("backend") != backend
    ):
        raise ValueError("Layer profile model hash or backend mismatch")
    times = profile.get("layer_time_us")
    expected = {str(row["level"]) for row in analysis["layers"]}
    if not isinstance(times, dict) or set(times) != expected:
        raise ValueError("Layer profile must cover every model level exactly once")
    if any(
        type(value) not in (int, float) or not math.isfinite(value) or value < 0
        for value in times.values()
    ):
        raise ValueError("Layer profile times must be finite nonnegative numbers")
    if expected and (sum(times.values()) <= 0 or not math.isfinite(sum(times.values()))):
        raise ValueError("Layer profile has no measured work")
    return {int(key): value for key, value in times.items()}


def select_layers(analysis, top_k=3, coverage=0.8, explicit=None, measured=None):
    """Shortlist expensive reverse levels without requiring a GPU profiler."""
    if top_k < 1 or not 0 < coverage <= 1:
        raise ValueError("Layer top-k must be positive and coverage in (0, 1]")
    rows = [
        dict(row, priority_score=measured[row["level"]]) if measured is not None else row
        for row in analysis["layers"]
    ]
    ranked = sorted(rows, key=lambda row: (-row["priority_score"], row["level"]))
    total = sum(row["priority_score"] for row in ranked)
    if explicit is not None:
        if (
            not explicit
            or len(set(explicit)) != len(explicit)
            or any(
                type(level) is not int or not 1 <= level <= analysis["level_count"]
                for level in explicit
            )
        ):
            raise ValueError("Focus levels must be distinct existing positive level IDs")
        selected = list(explicit)
    else:
        selected, covered = [], 0
        for row in ranked:
            if not row["priority_score"]:
                continue
            selected.append(row["level"])
            covered += row["priority_score"]
            if len(selected) >= top_k or covered >= coverage * total:
                break
    score = sum(row["priority_score"] for row in ranked if row["level"] in selected)
    return {
        "levels": selected,
        "ranked_levels": [row["level"] for row in ranked],
        "selection": "explicit"
        if explicit is not None
        else "measured_time"
        if measured is not None
        else "static_priority",
        "top_k": top_k,
        "requested_coverage": coverage,
        "achieved_coverage": score / total if total else 0.0,
        "coverage_reached": bool(total) and score >= coverage * total,
    }


def layer_policies(raw=None):
    policies = LAYER_POLICIES if raw is None else raw
    if not isinstance(policies, list) or not policies:
        raise ValueError("Layer policies must be a nonempty list of policy objects")
    unique = {}
    for policy in policies:
        if not isinstance(policy, dict) or not policy:
            raise ValueError("Each layer policy must be a nonempty object")
        reverse_policy(policy, default_reverse_policy(DEFAULT))
        unique[json.dumps(policy, sort_keys=True)] = dict(policy)
    return list(unique.values())


def layer_config(config, levels, policy):
    result = dict(config, reverse_levels=dict(config["reverse_levels"]))
    default = default_reverse_policy(config)
    for level in levels:
        key = str(level)
        resolved = reverse_policy(policy, result["reverse_levels"].get(key, default))
        if resolved == default:
            result["reverse_levels"].pop(key, None)
        else:
            result["reverse_levels"][key] = resolved
    return result


def refine_layers(seed, levels, policies, evaluate, known=(), budget=12, beam_width=1, rounds=1):
    """Bounded joint probes followed by measured coordinate beam sweeps.

    evaluate must return a passed/rejected candidate after the usual precision
    and memory gates. The same frozen baseline is used throughout the search.
    """
    if budget < 0 or seed["status"] != "passed" or beam_width < 1 or rounds < 1:
        raise ValueError("Layer search needs a passed seed and a nonnegative budget")
    cache = {json.dumps(item["config"], sort_keys=True): item for item in (*known, seed)}
    search = {"seed": seed["name"], "levels": levels, "budget": budget, "evaluated": 0, "trace": []}
    beam = [seed]
    search.update(beam_width=beam_width, rounds=rounds, completed_rounds=0)

    def probe(parent, targets, policy, stage):
        config = layer_config(parent["config"], targets, policy)
        key = json.dumps(config, sort_keys=True)
        reused = key in cache
        if not reused:
            if search["evaluated"] >= budget:
                search["budget_exhausted"] = True
                return None
            cache[key] = evaluate(config, stage, targets, parent["name"])
            search["evaluated"] += 1
        item = cache[key]
        search["trace"].append(
            {
                "stage": stage,
                "levels": targets,
                "parent": parent["name"],
                "candidate": item["name"],
                "reused": reused,
                "status": item["status"],
            }
        )
        return item if item["status"] == "passed" else None

    def round_(targets, stage):
        nonlocal beam
        candidates = {json.dumps(item["config"], sort_keys=True): item for item in beam}
        for parent in beam:
            for policy in policies:
                candidate = probe(parent, targets, policy, stage)
                if candidate is not None:
                    candidates[json.dumps(candidate["config"], sort_keys=True)] = candidate
        beam = sorted(candidates.values(), key=lambda item: item["score_ratio"])[:beam_width]

    if levels:
        round_(levels, "layer_joint")
        for cycle in range(rounds):
            previous = [item["name"] for item in beam]
            for level in levels:
                round_(
                    [level], "layer_coordinate" if cycle == 0 else f"layer_coordinate_{cycle + 1}"
                )
            search["completed_rounds"] += 1
            if previous == [item["name"] for item in beam]:
                break
    best = beam[0]
    search["winner"] = best["name"]
    search["final_beam"] = [item["name"] for item in beam]
    search.setdefault("budget_exhausted", False)
    return best, search


def assess(report, max_memory_growth, frequencies=("1000", "1"), *, reject_memory=True):
    checks = {key: report[key] for key in ("validation", "mixed_validation")}
    checks.update(report.get("strict_validation", {}))
    sizes = {"full_site": 1, "snapshot_force": 11, "snapshot_global": 11, "snapshot_site": 11}
    eligible = True
    if report.get("head") and report.get("policy_version") != 3:
        raise ValueError("MTP-M assessment requires version 3 full-system validation")
    if report.get("policy_version") in (2, 3):
        frozen = report["frozen_validation"]
        if report["policy_version"] == 3 and (
            not report.get("snapshot_data_sha256")
            or not report.get("atoms")
            or any(
                check.get("policy_version") != 3
                for case in frozen.values()
                for check in case.values()
            )
        ):
            raise ValueError("Missing full-system trajectory or version 3 pressure evidence")
        if "snapshot_data_sha256" in report and (
            report["snapshot_data_sha256"] != report["sha256"]["data"]
            or any(
                check.get("atom_counts") != [report["atoms"]]
                for case in frozen.values()
                for check in case.values()
            )
        ):
            raise ValueError("Frozen trajectory does not cover the benchmark system")
        if set(frozen) != set(sizes) or not sizes.keys() <= report["strict_validation"].keys():
            raise ValueError("Incomplete frozen validation")
        verdict = implementation_verdict(frozen)
        if verdict != report["accuracy"] or verdict["introduced"]:
            raise ValueError("New FP64 reference failure or inconsistent verdict")
        eligible = verdict["eligible"]
        if report.get("head") and report["precision"] == "mixed":
            strict = report.get("original_mixed_strict", {})
            if (
                report["sha256"].get("original_mixed") != report["sha256"].get("reference")
                or set(strict) != {"nve", "mixed", *sizes}
                or any(set(labels) != {"baseline", "candidate"} for labels in strict.values())
            ):
                raise ValueError("Missing independent frozen mixed regression evidence")
            for case, labels in strict.items():
                for label, value in labels.items():
                    checks[f"{case}/{label}/original_mixed"] = value
        if report.get("head") and report["precision"] == "fp64":
            strict = report.get("fp64_reference_strict", {})
            if set(strict) != set(sizes) or any(
                set(labels) != {"baseline", "candidate"} for labels in strict.values()
            ):
                raise ValueError("Missing strict FP64 checks on frozen coordinates")
            for case, labels in strict.items():
                for label, value in labels.items():
                    checks[f"{case}/{label}/fp64"] = value
        if "drift" in report or "stability_data" in report.get("sha256", {}):
            if set(report.get("drift", {})) != {"drift_10000", "drift_20000"}:
                raise ValueError("Incomplete 10 ps drift measurements")
            for row in report["drift"].values():
                if row.get("failures"):
                    if not report.get("head") or row["passed"]:
                        raise ValueError("Incomplete trajectory marked eligible")
                    eligible = False
                    continue
                if (
                    not all(
                        math.isfinite(row[k]) and row[k] >= 0 for k in ("reference", "candidate")
                    )
                    or row["limit"] != drift_limit(row["reference"])
                    or row["passed"]
                    != (
                        row["candidate"] <= row["limit"]
                        and not any(row.get("dangerous_builds", {}).values())
                        and (not report.get("head") or row["reference"] <= 1e-4)
                    )
                ):
                    raise ValueError("Inconsistent drift measurement")
                eligible = eligible and row["passed"]
        for key in sizes:
            for label in ("baseline", "candidate"):
                check = frozen[key][label]
                if check["frames"] != sizes[key] or check["passed"] != (
                    not check["failure_frames"]
                ):
                    raise ValueError(f"Inconsistent frozen validation for {key}/{label}")
                if check["passed"]:
                    checks[f"{key}/{label}"] = check
    elif report.get("precision", "fp64") == "mixed":
        checks.update(
            {key: report["fp64_validation"][key] for key in ("nve_candidate", "mixed_candidate")}
        )
    for key, check in checks.items():
        errors = check.get("max_metrics", check["max_absolute_errors"])
        limits = check["limits"]
        if (
            check["frames"] != sizes.get(key.split("/")[0], 101)
            or not check["passed"]
            or not all(math.isfinite(errors[k]) and 0 <= errors[k] <= limits[k] for k in limits)
        ):
            raise ValueError(f"Failed {key}")
    ratios = []
    medians = {}
    growth_by_load = {}
    memory_ok = {}
    for frequency in frequencies:
        # Keep the legacy total as a fallback for reports without per-run allocations.
        comparisons = []
        for workload in ("static", "moving"):
            runs = report.get("workloads", {}).get(workload, {}).get(frequency, {}).get("runs", [])
            if runs and all("tracked_device_bytes" in row for row in runs):
                comparisons.append(
                    {
                        label: max(
                            row["tracked_device_bytes"] for row in runs if row["label"] == label
                        )
                        for label in ("baseline", "candidate")
                    }
                )
        growths = []
        increases = []
        for memory in comparisons or [report["tracked_device_bytes"]]:
            if memory["baseline"] <= 0 or memory["candidate"] <= 0:
                raise ValueError("Missing or invalid memory measurements")
            delta = memory["candidate"] - memory["baseline"]
            increases.append(delta)
            growths.append(100 * delta / memory["baseline"])
        growth_by_load[frequency] = max(growths)
        memory_ok[frequency] = (
            max(increases) <= 0
            if max_memory_growth == 0
            else max(growths) <= max_memory_growth + 1.0e-9
        )
        if reject_memory and not memory_ok[frequency]:
            raise ValueError(f"Tracked GPU memory growth {max(growths):.4f}% exceeds limit")
        samples = report["timings_ms_per_step"][frequency]
        if (
            not samples["baseline"]
            or len(samples["baseline"]) != len(samples["candidate"])
            or any(not math.isfinite(x) or x <= 0 for v in samples.values() for x in v)
        ):
            raise ValueError("Invalid timing samples")
        medians[frequency] = {label: statistics.median(values) for label, values in samples.items()}
        ratios.append(medians[frequency]["candidate"] / medians[frequency]["baseline"])
    return {
        "score_ratio": math.prod(ratios) ** (1 / len(ratios)),
        "accuracy_eligible": eligible,
        "workload_ratios": dict(zip(frequencies, ratios)),
        "ratios": ratios,
        "medians_ms": medians,
        "tracked_memory_growth_percent": max(growth_by_load.values()),
        "memory_eligible_by_thermo": memory_ok,
        "tracked_growth_percent_by_thermo": growth_by_load,
    }


def record(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_baselines(path, identity, frequencies):
    """Select unambiguous incumbents on this device and verify the actual binaries."""
    rows = json.loads(path.read_text())["baselines"]
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError("Expected a list of baseline records")
    result = {}
    for freq in frequencies:
        matches = [
            r
            for r in rows
            if r.get("thermo") == int(freq) and all(r.get(k) == v for k, v in identity.items())
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one matching baseline for thermo {freq}, found {len(matches)}"
            )
        row = dict(matches[0])
        if type(row.get("atoms")) is not int or row["atoms"] <= 0:
            raise ValueError(f"Invalid atom count for thermo {freq}")
        if type(row.get("require_aot", False)) is not bool:
            raise ValueError("Baseline require_aot must be boolean")
        for key in ("lammps", "plugin"):
            binary = (path.parent / row[key]).resolve(strict=True)
            if sha256(binary) != row[key + "_sha256"]:
                raise ValueError(f"Baseline {key} SHA-256 differs for thermo {freq}: {binary}")
            row[key] = str(binary)
        if type(row["neighbor_threads"]) is not int or row["neighbor_threads"] not in (1, 4):
            raise ValueError("Invalid baseline neighbor_threads")
        if not isinstance(row["pair_options"], str):
            raise ValueError("Baseline pair_options must be a string")
        row["pair_options"] = pair_options(row["pair_options"])
        result[freq] = row
    return result


def cmake_arch_flag(backend, architecture):
    pattern = r"[0-9]+(?:[af])?" if backend == "CUDA" else r"gfx[0-9a-f]+"
    if not re.fullmatch(pattern, architecture):
        raise ValueError(f"Invalid {backend} architecture: {architecture}")
    return f"-DCMAKE_{backend}_ARCHITECTURES={architecture}"


def require_strategies(log, config):
    counts = re.search(r"; AOT launches: graph (\d+), angular (\d+), warp (\d+)", log)
    if not counts or int(counts[1]) == 0:
        raise ValueError("Requested AOT graph did not execute")
    for name, enabled, count in (
        ("angular", config["angular"], counts[2]),
        ("warp", config["warp_reduction"] or config.get("force_wave64"), counts[3]),
    ):
        if enabled and int(count) == 0:
            raise ValueError(f"Requested {name} strategy did not execute")
    if config.get("basic"):
        basic = re.search(r"; AOT launches: graph \d+, angular \d+, warp \d+, basic (\d+)", log)
        if not basic or int(basic[1]) == 0:
            raise ValueError("Requested basic strategy did not execute")

    for key, label in (("basic_transpose", "transposed"), ("mixed_overlay", "overlay")):
        if config.get(key):
            count = re.search(rf", {label} (\d+)", log)
            if not count or int(count[1]) == 0:
                raise ValueError(f"Requested {key} strategy did not execute")


def generator_options(config):
    result = []
    for key in (
        "mixed_overlay",
        "basic_transpose",
        "basic_balance",
        "angular_grouped",
        "force_wave64",
        "fuse_terminal_energy",
    ):
        if config[key]:
            result.append("--" + key.replace("_", "-"))
    result.extend(
        [
            "--basic-warps",
            str(config["basic_warps"]),
            "--reverse-row-order",
            config["reverse_row_order"],
        ]
    )
    result.extend(["--parameter-mode", config["parameter_mode"]])
    if config["force_radial_transpose"]:
        result.append("--force-radial-transpose")
    if config["reverse_reuse_level"]:
        result.extend(["--reverse-reuse-level", str(config["reverse_reuse_level"])])
    if config["reverse_adjoint_cache"]:
        result.extend(["--reverse-adjoint-cache", str(config["reverse_adjoint_cache"])])
    if config["reverse_split_row_terms"]:
        result.extend(["--reverse-split-row-terms", str(config["reverse_split_row_terms"])])
        if config["reverse_split_levels"] != [2, 3]:
            result.extend(["--reverse-split-levels", *map(str, config["reverse_split_levels"])])
    if config["reverse_levels"]:
        result.extend(["--reverse-levels", json.dumps(config["reverse_levels"], sort_keys=True)])
    return result


def stage_parser(stage, prog):
    parser = argparse.ArgumentParser(
        prog=prog,
        description={
            "tune": __doc__,
            "inspect": "Inspect a deployment model and list GPU candidates without requiring a GPU or LAMMPS.",
            "build": "Compile the initial GPU candidate plugins without running LAMMPS.",
        }[stage],
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--model-probe", type=Path, help="Standalone deployment inspector")
    parser.add_argument("--backend", type=str.upper, choices=("CUDA", "HIP"), default="CUDA")
    parser.add_argument("--precision", choices=("fp64", "mixed"), default="fp64")
    parser.add_argument("--build-jobs", "--jobs", dest="jobs", type=int, default=4)
    parser.add_argument(
        "--grid", type=Path, help="JSON Cartesian grid or explicit list of strategies"
    )
    parser.add_argument("--max-candidates", type=int, default=64, help="Initial grid size limit")
    parser.add_argument(
        "--layer-search",
        choices=("auto", "off"),
        default="auto",
        help="Refine graph-selected reverse levels after the initial grid (default: auto)",
    )
    parser.add_argument(
        "--layer-top-k", type=int, default=3, help="Maximum automatically selected levels"
    )
    parser.add_argument(
        "--layer-coverage", type=float, default=0.8, help="Target static work fraction in (0, 1]"
    )
    parser.add_argument(
        "--focus-levels", type=int, nargs="+", help="Override the automatic shortlist"
    )
    parser.add_argument(
        "--layer-profile",
        type=Path,
        help="Measured total reverse-layer times (JSON), with model SHA-256 and backend",
    )
    parser.add_argument(
        "--layer-beam-width",
        type=int,
        default=1,
        help="Passed configurations retained during each search step",
    )
    parser.add_argument(
        "--layer-rounds",
        type=int,
        default=1,
        help="Maximum coordinate sweeps within the same candidate budget",
    )
    parser.add_argument("--layer-policies", type=Path, help="JSON list of per-level policy probes")
    parser.add_argument(
        "--max-layer-candidates",
        type=int,
        default=12,
        help="Additional unique evaluations after the initial grid",
    )
    if stage in ("tune", "build"):
        parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent.parent)
        parser.add_argument(
            "--lammps-src",
            "--lammps-source",
            dest="lammps_source",
            type=Path,
            required=stage == "build",
        )
        parser.add_argument("--gpu-id", type=int, default=0)
        parser.add_argument(
            "--gpu-arch",
            "--cuda-arch",
            "--hip-arch",
            dest="gpu_arch",
            default="auto",
            help="CMake architecture or auto (selected device); --cuda-arch is an alias",
        )
        parser.add_argument("--cmake", default="cmake")
        parser.add_argument("--cmake-arg", action="append", default=[])
    if stage == "tune":
        add_run_options(parser, required=False)
        baseline_group = parser.add_mutually_exclusive_group()
        baseline_group.add_argument("--baseline", type=Path, help="Common incumbent plugin")
        baseline_group.add_argument(
            "--baseline-manifest",
            type=Path,
            help="Previous summary or JSON with per-workload baselines",
        )
        parser.add_argument("--baseline-options", type=pair_options, default="")
        parser.add_argument(
            "--baseline-head-path",
            choices=HEAD_STRATEGIES,
            help="Expected execution path of the common MTP-M incumbent (default: generic)",
        )
        parser.add_argument(
            "--reference", type=Path, help="Frozen FP64 plugin for mixed, defaults to baseline"
        )
        parser.add_argument(
            "--reference-options", type=pair_options, help="Defaults to baseline options"
        )
        parser.add_argument("--repeats", type=int, default=5)
        parser.add_argument("--confirmation-repeats", type=int, default=7)
        parser.add_argument("--md-skin", type=float, default=0.5)
        parser.add_argument(
            "--stability-data",
            type=Path,
            help="Same-model stable structure for the confirmation run",
        )
        parser.add_argument(
            "--max-memory-growth-percent",
            type=float,
            default=0.0,
            help="Tracked arrays only; driver/context memory is excluded",
        )
        parser.add_argument("--minimum-gain-percent", type=float, default=1.0)
        parser.add_argument("--data", type=Path)
        parser.add_argument("--validation-data", type=Path)
        parser.add_argument("--strict-baseline", action="store_true")
        parser.add_argument("--mpi-launcher", type=Path)
        parser.add_argument(
            "--plan-only", action="store_true", help="write the plan without build or timing inputs"
        )
        parser.set_defaults(timing_mode=None)
        parser.epilog = (
            "For timing, provide --lmp, --lammps-src, --baseline or --baseline-manifest, "
            "--data, --validation-data, --mapping and --masses. "
            "For planning, --model and --output are sufficient."
        )
    else:
        parser.add_argument("--candidate-neighbor-threads", type=int, choices=(1, 4), default=1)
    return parser


def main(argv=None, *, stage="tune", prog=None):
    parser = stage_parser(stage, prog)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"output directory must be new: {args.output}")
    if (
        args.jobs < 1
        or args.max_candidates < 1
        or args.max_layer_candidates < 0
        or not 1 <= args.layer_beam_width <= 16
        or not 1 <= args.layer_rounds <= 16
    ):
        parser.error("Invalid build parallelism or candidate search bounds")
    if stage != "inspect" and args.gpu_id < 0:
        parser.error("--gpu-id must be nonnegative")
    if stage == "tune":
        frequencies = (str(args.thermo),) if args.thermo else ("1000", "1")
        if not args.plan_only:
            required = {
                "--lmp": args.lammps,
                "--lammps-src": args.lammps_source,
                "--baseline or --baseline-manifest": args.baseline or args.baseline_manifest,
                "--data": args.data,
                "--validation-data": args.validation_data,
                "--mapping": args.elements,
                "--masses": args.masses,
            }
            missing = [flag for flag, value in required.items() if value is None]
            if missing:
                parser.error("tune requires " + ", ".join(missing))
        if args.baseline_manifest and args.precision == "mixed" and not args.reference:
            parser.error("--baseline-manifest with mixed requires an independent --reference")
        if args.baseline_manifest and (
            args.baseline_lammps
            or args.baseline_options
            or args.baseline_head_path
            or args.require_baseline_aot
            or args.baseline_neighbor_threads != 1
        ):
            parser.error("Set baseline executable, threads and pair options in the manifest")
        if (
            min(args.repeats, args.confirmation_repeats) < 1
            or len(args.elements or []) != len(args.masses or [])
            or any(not math.isfinite(m) or m <= 0 for m in args.masses or [])
            or not math.isfinite(args.md_timestep)
            or args.md_timestep <= 0
            or not math.isfinite(args.md_skin)
            or args.md_skin <= 0
            or not 0 <= args.minimum_gain_percent < 100
            or not math.isfinite(args.max_memory_growth_percent)
            or args.max_memory_growth_percent < 0
        ):
            parser.error("Invalid counts, masses, timestep, skin, gain threshold or memory bound")
    if args.layer_search == "off" and (
        args.focus_levels
        or args.layer_policies
        or args.layer_profile
        or args.layer_beam_width != 1
        or args.layer_rounds != 1
    ):
        parser.error("Focus levels and layer policies require --layer-search auto")
    try:
        # Older graph-analysis fixtures contain just index arrays, without deployable parameters.
        fragment = (
            stage == "tune"
            and args.plan_only
            and args.model.read_bytes().lstrip().startswith(b"alpha_index_basic_count")
        )
        info = None if fragment else inspect_gpu_model(args.model, args.model_probe, jobs=args.jobs)
        head = info["head"] if info and info["head"] != "linear" else None
        if stage == "tune":
            if args.baseline_manifest and head and not args.reference:
                raise ValueError(
                    "MTP-M per-load incumbents require an independent frozen --reference"
                )
            if (
                not head
                and args.precision == "fp64"
                and (args.reference or args.reference_options is not None)
            ):
                raise ValueError("An independent reference applies to mixed or MTP-M")
            args.timing_mode = args.timing_mode or ("formal" if head else "quick")
        graph = (
            graph_of(info) if info else graph_arrays(args.model.read_text(encoding="latin-1"))[:4]
        )
        analysis = analyze_graph(*graph)
        skipped = {}
        strategies = ["generic"]
        if head:
            if args.layer_profile or args.focus_levels or args.layer_policies:
                raise ValueError("Classic per-layer overrides do not apply to MTP-M propagation")
            args.layer_search = "off"
            for strategy in HEAD_STRATEGIES[1:]:
                if strategy == "li_compact" and args.precision != "fp64":
                    skipped[strategy] = "Compact fused workspace applies to FP64"
                    continue
                try:
                    generate_head(info, strategy)
                    strategies.append(strategy)
                except ValueError as error:
                    skipped[strategy] = str(error)
            skipped["classic_reverse_layers"] = (
                "Classic linear AOT uses a separate propagation graph"
            )

        if (
            stage == "tune"
            and args.baseline_head_path
            and (not head or args.baseline_head_path not in strategies)
        ):
            raise ValueError("Baseline head strategy is incompatible with the model or precision")

        analysis["source_sha256"] = sha256(args.model)
        measured = (
            measured_layer_scores(
                analysis, json.loads(args.layer_profile.read_text()), args.backend
            )
            if args.layer_profile
            else None
        )
        selection = select_layers(
            analysis, args.layer_top_k, args.layer_coverage, args.focus_levels, measured
        )
        policies = layer_policies(
            json.loads(args.layer_policies.read_text()) if args.layer_policies else None
        )
        grid = json.loads(args.grid.read_text()) if args.grid else None
        configs = (
            head_configurations(
                grid,
                args.max_candidates,
                args.backend,
                args.precision,
                args.candidate_neighbor_threads,
                strategies,
            )
            if head
            else configurations(
                grid,
                args.max_candidates,
                args.backend,
                args.precision,
                analysis["level_count"],
                args.candidate_neighbor_threads,
            )
        )
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    plan = {
        "configs": configs,
        "model": {
            k: v for k, v in (info or {}).items() if k not in ("rules", "mapping", "basic_indices")
        },
        "skipped": skipped,
        "argv": sys.argv,
        "backend": args.backend,
        "precision": args.precision,
        "initial_candidate_count": len(configs),
        "layer_search": {
            "mode": args.layer_search,
            "selection": selection,
            "policies": policies,
            "max_additional_candidates": args.max_layer_candidates,
            "method": "joint probes, then bounded coordinate beam sweeps",
            "beam_width": args.layer_beam_width,
            "rounds": args.layer_rounds,
            "profile": {
                "path": str(args.layer_profile.resolve()),
                "sha256": sha256(args.layer_profile),
                "layer_time_us": measured,
            }
            if args.layer_profile
            else None,
            "adaptive_configs": [],
        },
    }
    if info:
        rows = info["basic_indices"]
        model_info = dict(
            plan["model"],
            path=str(args.model.resolve()),
            basic_count=len(rows),
            nu_max=max(sum(row[1:]) for row in rows),
        )
        record(out / "model-info.json", dict(model_info, basic_indices=rows))
    record(out / "candidates.json", configs)
    if stage != "inspect":
        plan["architecture"] = args.gpu_arch
    if stage == "tune":
        plan.update(
            {
                "objective": "Select and independently confirm moving NVE median step time for each thermo frequency",
                "strict_baseline": True,
                "max_memory_growth_percent": args.max_memory_growth_percent,
                "minimum_gain_percent": args.minimum_gain_percent,
                "repeats": args.repeats,
                "frequencies": frequencies,
                "timing_mode": args.timing_mode,
                "baseline_manifest": str(args.baseline_manifest.resolve())
                if args.baseline_manifest
                else None,
                "confirmation_repeats": args.confirmation_repeats,
            }
        )
    record(out / "graph-analysis.json", analysis)
    record(out / "plan.json", plan)
    if stage == "inspect":
        print(json.dumps(model_info, indent=2))
        return
    plan_only = stage == "tune" and args.plan_only
    if plan_only and head:
        print(f"MTP-M {head.upper()}, {args.backend}/{args.precision}: {len(configs)} candidates")
        for strategy in dict.fromkeys(config["head_strategy"] for config in configs):
            count = sum(config["head_strategy"] == strategy for config in configs)
            print(f"  {strategy}: {count} runtime layouts")
        for strategy, reason in skipped.items():
            print(f"  Skipping {strategy}: {reason}")
        print(out / "plan.json")
        return
    if plan_only:
        print(f"Graph has {analysis['level_count']} levels; focus levels: {selection['levels']}")
        print(
            f"Wrote {len(configs)} initial candidates and {args.layer_search} layer search to {out / 'plan.json'}"
        )
        return
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    commands = []

    def run(command, log, timeout=1800):
        command = [str(x) for x in command]
        commands.append({"argv": command, "log": str(log), "started_unix": time.time()})
        record(out / "commands.json", commands)
        with log.open("w") as stream:
            subprocess.run(
                command,
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=env,
                check=True,
                timeout=timeout,
            )

    metadata = {
        "backend": args.backend,
        "precision": args.precision,
        "graph_analysis_sha256": sha256(out / "graph-analysis.json"),
        "host": platform.node(),
        "python": sys.version,
        "environment": {
            k: os.environ.get(k)
            for k in (
                "CUDA_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
                "SLURM_JOB_ID",
                "SLURM_JOB_GPUS",
                "SLURM_STEP_GPUS",
            )
        },
        "sha256": {
            k: sha256(getattr(args, k))
            for k in ("lammps", "baseline", "baseline_manifest", "model", "data", "validation_data")
            if getattr(args, k, None) is not None
        },
    }
    if stage == "tune" and (
        args.reference or args.precision == "mixed" or (head and args.baseline)
    ):
        metadata["sha256"]["reference"] = sha256(args.reference or args.baseline)
    source = args.source.resolve()
    manifest = json.loads((source / "manifest.json").read_text())
    bundled = (source / "vendor/mtp_metadata.h").is_file()
    source_root = source.parent if bundled else source.parents[2]
    metadata["source_sha256"] = {
        item["destination"]: sha256(source_root / item["destination" if bundled else "source"])
        for item in manifest["files"]
    }
    record(out / "metadata.json", metadata)
    compiler = "nvcc" if args.backend == "CUDA" else "hipcc"
    if stage == "tune" or args.gpu_arch == "auto":
        probe_source = out / "device-probe.cpp"
        probe_source.write_text(device_probe_source(args.backend, args.gpu_id))
        run(
            [compiler, "-std=c++17", probe_source, "-o", out / "device-probe"],
            out / "device-probe-build.log",
        )
        run([out / "device-probe"], out / "device-probe.json")
        metadata["device"] = json.loads((out / "device-probe.json").read_text())
    architecture = metadata["device"]["architecture"] if args.gpu_arch == "auto" else args.gpu_arch
    architecture_flag = cmake_arch_flag(args.backend, architecture)
    metadata["architecture"] = architecture
    record(out / "metadata.json", metadata)
    for name, command in (
        ("compiler", [compiler, "--version"]),
        ("cmake", [args.cmake, "--version"]),
    ):
        run(command, out / (name + ".txt"))
    builds = {}
    matrix_path = out / "build/matrix.json"
    matrix_path.parent.mkdir()
    matrix = {
        "backend": args.backend,
        "precision": args.precision,
        "architecture": architecture,
        "model_sha256": info["sha256"],
        "configs": [],
    }

    def build_candidate(config):
        key = (
            config["head_strategy"]
            if head
            else tuple(json.dumps(config[k], sort_keys=True) for k in BUILD_KEYS)
        )
        row = dict(
            config,
            name=f"candidate-{len(matrix['configs']):03d}",
            pair_options=runtime_options(config),
        )
        matrix["configs"].append(row)
        try:
            if key not in builds:
                build = out / f"build-{len(builds):03d}"
                builds[key] = {"path": build, "ok": False}
                header = build.with_suffix(".h")
                if head:
                    if key != "generic":
                        code, generated = generate_head(info, key)
                        header.write_text(code)
                        record(header.with_suffix(".json"), generated)
                else:
                    run(
                        [
                            sys.executable,
                            source / "experiments/generate_mtp_gpu_aot.py",
                            "--model",
                            args.model.resolve(),
                            *(
                                ["--model-probe", args.model_probe.resolve()]
                                if args.model_probe
                                else []
                            ),
                            "--output",
                            header,
                            "--tile-terms",
                            config["tile_terms"],
                            "--threads",
                            config["threads"],
                            "--reverse-accumulators",
                            config["reverse_accumulators"],
                            "--reverse-chunk",
                            config["reverse_chunk"],
                            "--basic-radial",
                            config["basic_radial"],
                            *generator_options(config),
                        ],
                        build.with_suffix(".generate.log"),
                    )
                cmake = [
                    args.cmake,
                    "-S",
                    source,
                    "-B",
                    build,
                    *args.cmake_arg,
                    f"-DMTP_BACKEND={args.backend}",
                    f"-DMTP_GPU_AOT_MIXED={'ON' if args.precision == 'mixed' else 'OFF'}",
                    architecture_flag,
                    "-DCMAKE_BUILD_TYPE=Release",
                    f"-DLAMMPS_SOURCE_DIR={args.lammps_source.resolve()}",
                    "-DMTP_BUILD_ADAPTERS=ON",
                    "-DMTP_BUILD_TESTS=OFF",
                    "-DMTP_BUILD_GPU_TESTS=OFF",
                    "-DMTP_BUILD_MPI_TESTS=OFF",
                    f"-DMTP_GPU_AOT_HEADER={header}",
                ]
                if head and key.startswith("li_"):
                    cmake += ["-DMTP_GPU_AOT_BASIC=ON", "-DMTP_GPU_AOT_ANGULAR=ON"]
                elif head:
                    cmake[-1] = "-DMTP_GPU_AOT_HEADER="
                    cmake.append(f"-DMTP_GPU_HEAD_AOT_HEADER={header if key != 'generic' else ''}")
                else:
                    generated = json.loads(header.with_suffix(".json").read_text())
                    for option, count in (
                        ("reverse_adjoint_cache", "reused_adjoint_count"),
                        ("fuse_terminal_energy", "fused_terminal_tiles"),
                        ("reverse_split_row_terms", "reverse_split_tiles"),
                    ):
                        if config[option] and not generated[count]:
                            raise ValueError(f"{option} has no applicable rows in this model")
                    cmake += [
                        f"-DMTP_GPU_AOT_{k.upper()}={'ON' if config[k] else 'OFF'}"
                        for k in STRATEGY_KEYS
                    ]
                if info.get("requires_zstd"):
                    cmake.append("-DMTP_ZSTD=ON")
                run(cmake, build.with_suffix(".configure.log"))
                run(
                    [
                        args.cmake,
                        "--build",
                        build,
                        "--target",
                        "mtp_standalone_plugin",
                        "-j",
                        args.jobs,
                    ],
                    build.with_suffix(".build.log"),
                )
                builds[key]["ok"] = True
            if not builds[key]["ok"]:
                raise ValueError("Compile strategy failed earlier; see build logs")
            plugin = builds[key]["path"] / "mtp_standalone_plugin.so"
            row.update(status="built", plugin=str(plugin), plugin_sha256=sha256(plugin))
            return row
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            row.update(status="failed", error=str(error))
            raise
        finally:
            record(matrix_path, matrix)

    if stage == "build":
        for config in configs:
            try:
                build_candidate(config)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                print(f"Build failed: {error}", file=sys.stderr, flush=True)
        if any(row["status"] == "failed" for row in matrix["configs"]):
            raise SystemExit(f"Some candidates failed to build; see {matrix_path}")
        print(
            f"Built {len(builds)} plugins for {len(configs)} configurations. Matrix: {matrix_path}"
        )
        return
    identity = {
        "device": metadata["device"]["name"],
        "backend": args.backend,
        "precision": args.precision,
        "model_sha256": metadata["sha256"]["model"],
        "data_sha256": metadata["sha256"]["data"],
    }
    if head:
        identity.update(architecture=metadata["device"]["architecture"], head=head)
    if args.baseline_manifest:
        try:
            incumbents = load_baselines(args.baseline_manifest, identity, frequencies)
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.error(str(error))
    else:
        lmp = (args.baseline_lammps or args.lammps).resolve()
        common = dict(
            identity,
            lammps=str(lmp),
            lammps_sha256=sha256(lmp),
            plugin=str(args.baseline.resolve()),
            plugin_sha256=metadata["sha256"]["baseline"],
            neighbor_threads=args.baseline_neighbor_threads,
            pair_options=args.baseline_options,
            require_aot=args.require_baseline_aot,
        )
        if head:
            common["head_strategy"] = args.baseline_head_path or "generic"
        incumbents = {freq: dict(common, thermo=int(freq)) for freq in frequencies}
    metadata.update(strict_baseline=True, incumbents=incumbents)
    record(out / "metadata.json", metadata)
    records = []
    summary = {
        "candidates": records,
        "recommendation": "baseline",
        "confirmed": False,
        "backend": args.backend,
        "precision": args.precision,
        "strict_baseline": True,
        "architecture": architecture,
        "device": metadata["device"],
        "graph_level_count": analysis["level_count"],
        "layer_selection": selection,
    }

    def measure(
        plugin, config, destination, repeats, loads, incumbent, check_stability, confirmation
    ):
        command = [sys.executable, source / "experiments/compare_mtp_gpu.py"]
        for key, value in {
            "lammps": args.lammps.resolve(),
            "baseline": incumbent["plugin"],
            "baseline_lammps": incumbent["lammps"],
            "baseline_neighbor_threads": incumbent["neighbor_threads"],
            "candidate_neighbor_threads": config["neighbor_threads"],
            "timing_mode": args.timing_mode,
            "first_in_pair": "candidate" if confirmation else "baseline",
            "candidate": plugin,
            "model": args.model.resolve(),
            "data": args.data.resolve(),
            "validation_data": args.validation_data.resolve(),
            "output": destination,
            "repeats": repeats,
            "gpu_id": args.gpu_id,
            "backend": args.backend,
            "precision": args.precision,
            "baseline_options": incumbent["pair_options"],
            "md_timestep": args.md_timestep,
            "md_skin": args.md_skin,
            "candidate_options": runtime_options(config),
        }.items():
            command += ["--" + key.replace("_", "-"), str(value)]
        if args.model_probe:
            command += ["--model-probe", str(args.model_probe.resolve())]
        if len(loads) == 1:
            command += ["--thermo", loads[0]]
        if incumbent.get("require_aot"):
            command.append("--require-baseline-aot")
        if head:
            command += [
                "--head",
                head,
                "--candidate-head-path",
                config["head_strategy"],
                "--device-probe",
                str(out / "device-probe"),
                "--baseline-head-path",
                incumbent.get("head_strategy", "generic"),
            ]
        else:
            command.append("--require-aot")
        command += [
            "--memory-sample",
            "--elements",
            *args.elements,
            "--masses",
            *(str(v) for v in args.masses),
        ]
        if args.strict_baseline:
            command.append("--strict-baseline")
        if args.reference:
            command += ["--reference", str(args.reference.resolve())]
        if args.reference_lammps:
            command += ["--reference-lammps", str(args.reference_lammps.resolve())]
        if args.precision == "mixed" or head:
            command += [
                "--reference-options",
                args.baseline_options if args.reference_options is None else args.reference_options,
            ]
        if check_stability and (head or args.precision == "mixed"):
            command += [
                "--stability-data",
                str((args.stability_data or args.validation_data).resolve()),
            ]
        if args.mpi_launcher:
            command += ["--mpi-launcher", str(args.mpi_launcher.resolve())]
        run(command, destination.with_suffix(".log"), timeout=3600)
        report = json.loads((destination / "result.json").read_text())
        if any(incumbents[f].get("atoms", report["atoms"]) != report["atoms"] for f in loads):
            raise ValueError("Baseline atom count differs from the full benchmark system")
        identity["atoms"] = report["atoms"]
        # Detect a silent fallback independently of numerical agreement.
        if not head:
            require_strategies((destination / "nve-candidate.log").read_text(), config)
            for freq in loads:
                for sample in report["workloads"]["moving"][freq]["runs"]:
                    if sample["label"] == "candidate":
                        require_strategies((destination / sample["log"]).read_text(), config)
        result = assess(report, args.max_memory_growth_percent, loads, reject_memory=False)
        result["baseline_eligible"] = all(
            case["baseline"]["passed"] for case in report.get("frozen_validation", {}).values()
        )
        return result

    def compare(
        plugin, config, destination, repeats, loads, check_stability=False, confirmation=False
    ):
        groups = {}
        for freq in loads:
            row = incumbents[freq]
            key = (
                row["plugin"],
                row["pair_options"],
                row["lammps"],
                row["neighbor_threads"],
                row.get("require_aot", False),
                row.get("head_strategy"),
            )
            groups.setdefault(key, []).append(freq)
        ratios, eligible, base_ok, evidence, accuracy = {}, {}, {}, {}, {}
        for group in groups.values():
            path = destination if len(groups) == 1 else destination / ("thermo-" + group[0])
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                result = measure(
                    plugin,
                    config,
                    path,
                    repeats,
                    group,
                    incumbents[group[0]],
                    check_stability,
                    confirmation,
                )
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                if len(groups) == 1:
                    raise
                for freq in group:
                    evidence[freq] = {"error": str(error)}
                continue
            for freq in group:
                ratios[freq] = result["workload_ratios"][freq]
                accuracy[freq] = result["accuracy_eligible"]
                eligible[freq] = accuracy[freq] and result["memory_eligible_by_thermo"][freq]
                base_ok[freq] = result["baseline_eligible"]
                evidence[freq] = {"directory": str(path), "assessment": result}
        if not ratios:
            raise ValueError(f"All workload comparisons failed: {evidence}")
        scores = [v for f, v in ratios.items() if eligible[f]] or list(ratios.values())
        combined = dict(result) if len(groups) == 1 else {}
        combined.update(
            score_ratio=math.prod(scores) ** (1 / len(scores)),
            workload_ratios=ratios,
            accuracy_eligible=any(accuracy.values()),
            eligible_by_thermo=eligible,
            baseline_eligible_by_thermo=base_ok,
            evidence_by_thermo=evidence,
        )
        return combined

    def evaluate(config, stage="initial", levels=None, parent=None):
        name = f"candidate-{len(records):03d}"
        item = {"name": name, "config": config, "status": "running", "stage": stage}
        if stage != "initial":
            item.update(levels=levels, parent=parent)
            plan["layer_search"]["adaptive_configs"].append(
                {"name": name, "config": config, "stage": stage, "levels": levels, "parent": parent}
            )
            record(out / "plan.json", plan)
        records.append(item)
        record(out / "summary.json", summary)
        try:
            row = build_candidate(config)
            plugin = Path(row["plugin"])
            item.update(plugin=row["plugin"], plugin_sha256=row["plugin_sha256"])
            item.update(compare(plugin, config, out / name, args.repeats, frequencies))
            if any(item["eligible_by_thermo"].values()):
                item["status"] = "passed"
            elif item["accuracy_eligible"]:
                item.update(status="rejected", error="Tracked GPU memory exceeds the limit")
            else:
                item["status"] = "diagnostic"
            print(f"{name}: ratio={item['score_ratio']:.5f} (lower is faster)", flush=True)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            item.update(status="rejected", error=str(error))
            for result_file in (out / name).rglob("result.json"):
                failures = json.loads(result_file.read_text()).get("path_failures", [])
                if failures:
                    item.update(status="fallback", path_failures=failures)
            print(f"{name}: {item['status']}: {error}", flush=True)
        record(out / "summary.json", summary)
        return item

    for config in configs:
        evaluate(config)
    valid = [item for item in records if item["status"] == "passed"]
    if not any(row.get("baseline_eligible_by_thermo") for row in records):
        summary.update(recommendation=None, baselines=[])
        record(out / "summary.json", summary)
        raise SystemExit("No completed comparison; inspect summary.json and logs")
    best = min(valid, key=lambda item: item["score_ratio"], default=None)
    summary["initial_scan_winner"] = best["name"] if best else None
    if best and args.layer_search == "auto":
        best, summary["layer_search"] = refine_layers(
            best,
            selection["levels"],
            policies,
            evaluate,
            records,
            args.max_layer_candidates,
            args.layer_beam_width,
            args.layer_rounds,
        )
    else:
        summary["layer_search"] = {"mode": "off"}
    summary["scan_winner"] = best["name"] if best else None
    formal_head = not head or (
        args.timing_mode == "formal"
        and args.repeats >= 5
        and args.confirmation_repeats >= 7
        and args.max_memory_growth_percent == 0
    )
    if head:
        summary["formal_replacement_eligible"] = formal_head
    threshold = (
        1 - (max(1.0, args.minimum_gain_percent) if head else args.minimum_gain_percent) / 100
    )
    valid = [row for row in records if row["status"] == "passed"]
    confirmed = {}
    per_load = summary["recommendations_by_thermo"] = {}
    winners = {}
    summary["baselines"] = []
    for freq in frequencies:
        eligible = [row for row in valid if row["eligible_by_thermo"].get(freq)]
        if eligible:
            winners[freq] = min(eligible, key=lambda row: row["workload_ratios"][freq])
        else:
            observed = [
                row["baseline_eligible_by_thermo"][freq]
                for row in records
                if freq in row.get("baseline_eligible_by_thermo", {})
            ]
            outcome = per_load[freq] = {
                "recommendation": None,
                "error": "No eligible candidate for this workload",
            }
            if observed and all(observed):
                retained = dict(incumbents[freq], atoms=identity["atoms"])
                summary["baselines"].append(retained)
                outcome.update(
                    recommendation="baseline",
                    **{
                        k: retained[k]
                        for k in ("plugin", "lammps", "pair_options", "neighbor_threads")
                    },
                )
    for frequency, winner in winners.items():
        name = winner["name"]
        retained = winner["baseline_eligible_by_thermo"][frequency]
        outcome = per_load[frequency] = {
            "initial_winner": name,
            "recommendation": "baseline" if retained else None,
            "initial_ratio": winner["workload_ratios"][frequency],
        }
        if name not in confirmed:
            loads = [f for f, row in winners.items() if row["name"] == name]
            needs_drift = any(winner["workload_ratios"][f] <= threshold for f in loads)
            try:
                confirmed[name] = compare(
                    winner["plugin"],
                    winner["config"],
                    out / ("confirmation-" + name),
                    args.confirmation_repeats,
                    loads,
                    check_stability=needs_drift,
                    confirmation=True,
                )
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                confirmed[name] = {"error": str(error)}
        result = confirmed[name]
        selected = incumbents[frequency] if retained else None
        if "error" in result:
            outcome["error"] = result["error"]
        elif frequency not in result["workload_ratios"]:
            outcome["error"] = result["evidence_by_thermo"][frequency]["error"]
        else:
            outcome["confirmation_ratio"] = result["workload_ratios"][frequency]
            if not result["baseline_eligible_by_thermo"][frequency]:
                outcome["recommendation"], selected = None, None
            if (
                formal_head
                and result["eligible_by_thermo"][frequency]
                and max(outcome["initial_ratio"], outcome["confirmation_ratio"]) <= threshold
            ):
                selected = dict(
                    identity,
                    thermo=int(frequency),
                    plugin=winner["plugin"],
                    plugin_sha256=winner["plugin_sha256"],
                    lammps=str(args.lammps.resolve()),
                    lammps_sha256=metadata["sha256"]["lammps"],
                    neighbor_threads=winner["config"]["neighbor_threads"],
                    pair_options=runtime_options(winner["config"]),
                    require_aot=not head,
                    head_strategy=winner["config"].get("head_strategy"),
                )
                outcome["recommendation"] = name
        if selected:
            summary["baselines"].append(dict(selected, atoms=identity["atoms"]))
            outcome.update(
                {k: selected[k] for k in ("plugin", "lammps", "pair_options", "neighbor_threads")}
            )
    if head and formal_head:
        # A separate opt-in deployment choice for substantial memory savings with <=1% slowdown.
        savings = summary["memory_saving_by_thermo"] = {}

        def growth(row, frequency):
            return row["evidence_by_thermo"][frequency]["assessment"][
                "tracked_growth_percent_by_thermo"
            ][frequency]

        for freq in frequencies:
            choices = [
                row
                for row in valid
                if row["eligible_by_thermo"].get(freq)
                and growth(row, freq) <= -5.0
                and 0.99 <= row["workload_ratios"][freq] <= 1.01
            ]
            if not choices:
                continue
            candidate = min(choices, key=lambda row: growth(row, freq))
            try:
                checked = compare(
                    candidate["plugin"],
                    candidate["config"],
                    out / f"memory-confirmation-{freq}-{candidate['name']}",
                    args.confirmation_repeats,
                    [freq],
                    check_stability=True,
                    confirmation=True,
                )
                if (
                    checked["eligible_by_thermo"][freq]
                    and growth(checked, freq) <= -5.0
                    and checked["workload_ratios"][freq] <= 1.01
                ):
                    savings[freq] = dict(
                        plugin=candidate["plugin"],
                        plugin_sha256=candidate["plugin_sha256"],
                        pair_options=runtime_options(candidate["config"]),
                        neighbor_threads=candidate["config"]["neighbor_threads"],
                        initial_ratio=candidate["workload_ratios"][freq],
                        confirmation_ratio=checked["workload_ratios"][freq],
                        tracked_growth_percent=growth(checked, freq),
                        evidence=checked["evidence_by_thermo"][freq]["directory"],
                    )
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                summary.setdefault("memory_confirmation_errors", {})[freq] = str(error)
    summary["confirmations"] = confirmed
    names = {o["recommendation"] for o in per_load.values()}
    if len(names) == 1:
        selected = next(iter(per_load.values()))
        summary["recommendation"] = selected["recommendation"]
        if selected["recommendation"] not in (None, "baseline"):
            summary.update(
                confirmed=True,
                recommended_plugin=selected["plugin"],
                recommended_pair_options=selected["pair_options"],
                recommended_neighbor_threads=selected["neighbor_threads"],
                recommended_lammps=selected["lammps"],
            )
    else:
        summary.update(recommendation="by_workload", confirmed=all(names))
    record(out / "summary.json", summary)
    print(f"Recommendation: {summary['recommendation']}; report: {out / 'summary.json'}")


if __name__ == "__main__":
    main()
