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

from compare_mtp_gpu import pair_options, sha256
from generate_mtp_gpu_aot import analyze_graph, normalize_reverse_levels, reverse_policy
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
    "basic_warps": 4,
    "basic_balance": False,
    "angular_grouped": False,
    "reverse_row_order": "original",
    "warp_reduction": False,
    "neighbor_lanes": 8,
    "basic_lanes": 16,
    "basic_tile": 128,
    "force_kernel": "auto",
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
    for key in (
        *STRATEGY_KEYS,
        "mixed_overlay",
        "basic_transpose",
        "basic_balance",
        "angular_grouped",
        "force_radial_transpose",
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
    ):
        if type(config[key]) is not int:
            raise ValueError(f"{key} must be an integer")
    if not 16 <= config["tile_terms"] <= 2048 or config["threads"] not in (64, 128, 256):
        raise ValueError("Invalid graph tile_terms or threads")
    if config["reverse_accumulators"] not in (1, 2, 4, 8):
        raise ValueError("Invalid reverse_accumulators")
    if config["reverse_chunk"] not in (0, 32, 64, 128):
        raise ValueError("Invalid reverse_chunk")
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
    return " ".join(f"{key} {config[key]}" for key in RUNTIME_KEYS)


def default_reverse_policy(config):
    return {
        "tile_terms": config["tile_terms"],
        "threads": config["threads"],
        "accumulators": config["reverse_accumulators"],
        "chunk": config["reverse_chunk"],
    }


def configurations(grid=None, maximum=64, backend="CUDA", precision="fp64", level_count=None):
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
        config = validate_config(override, backend, precision, level_count)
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


def assess(report, max_memory_growth):
    checks = {key: report[key] for key in ("validation", "mixed_validation")}
    checks.update(report.get("strict_validation", {}))
    if report.get("precision", "fp64") == "mixed":
        checks.update(
            {key: report["fp64_validation"][key] for key in ("nve_candidate", "mixed_candidate")}
        )
    for key, check in checks.items():
        errors = check.get("max_metrics", check["max_absolute_errors"])
        limits = check["limits"]
        if (
            check["frames"] != 101
            or not check["passed"]
            or not all(math.isfinite(errors[k]) and 0 <= errors[k] <= limits[k] for k in limits)
        ):
            raise ValueError(f"Failed {key}")
    memory = report["tracked_device_bytes"]
    if memory["baseline"] <= 0 or memory["candidate"] <= 0:
        raise ValueError("Missing or invalid memory measurements")
    growth = 100 * (memory["candidate"] / memory["baseline"] - 1)
    if growth > max_memory_growth + 1.0e-9:
        raise ValueError(f"Tracked GPU memory growth {growth:.4f}% exceeds limit")
    ratios = []
    medians = {}
    for frequency in ("1000", "1"):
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
        "score_ratio": math.sqrt(math.prod(ratios)),
        "ratios": ratios,
        "medians_ms": medians,
        "tracked_memory_growth_percent": growth,
    }


def record(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def device_probe_source(backend, gpu_id):
    """Query the process-visible ordinal, respecting scheduler visibility masks."""
    api = "cuda" if backend == "CUDA" else "hip"
    property_type = "cudaDeviceProp" if backend == "CUDA" else "hipDeviceProp_t"
    include = "cuda_runtime.h" if backend == "CUDA" else "hip/hip_runtime.h"
    arch = (
        'std::to_string(p.major) + std::to_string(p.minor)'
        if backend == "CUDA"
        else 'std::string(p.gcnArchName).substr(0, std::string(p.gcnArchName).find(\':\'))'
    )
    return f'''#include <{include}>
#include <iostream>
#include <iomanip>
#include <string>
int main() {{
    {property_type} p{{}};
    auto error = {api}GetDeviceProperties(&p, {gpu_id});
    if (error != {api}Success) {{ std::cerr << {api}GetErrorString(error); return 1; }}
    std::cout << "{{\\\"name\\\":" << std::quoted(p.name)
              << ",\\\"architecture\\\":" << std::quoted({arch})
              << ",\\\"warp_size\\\":" << p.warpSize
              << ",\\\"multiprocessors\\\":" << p.multiProcessorCount
              << ",\\\"total_memory_bytes\\\":" << p.totalGlobalMem << "}}\\n";
}}
'''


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
        ("warp", config["warp_reduction"], counts[3]),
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
    for key in ("mixed_overlay", "basic_transpose", "basic_balance", "angular_grouped"):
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
    if config["reverse_levels"]:
        result.extend(["--reverse-levels", json.dumps(config["reverse_levels"], sort_keys=True)])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lammps",
        "baseline",
        "model",
        "data",
        "validation-data",
        "output",
        "lammps-source",
    ):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--elements", nargs="+", required=True)
    parser.add_argument("--masses", nargs="+", type=float, required=True)
    parser.add_argument("--backend", type=str.upper, choices=("CUDA", "HIP"), default="CUDA")
    parser.add_argument("--precision", choices=("fp64", "mixed"), default="fp64")
    parser.add_argument("--strict-baseline", action="store_true")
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
    parser.add_argument("--mpi-launcher", type=Path)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--baseline-options", type=pair_options, default="")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--confirmation-repeats", type=int, default=5)
    parser.add_argument(
        "--max-memory-growth-percent",
        type=float,
        default=0.0,
        help="Tracked arrays only; driver/context memory is excluded",
    )
    parser.add_argument("--minimum-gain-percent", type=float, default=1.0)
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
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if (
        min(args.jobs, args.repeats, args.confirmation_repeats, args.max_candidates) < 1
        or len(args.elements) != len(args.masses)
        or any(not math.isfinite(m) or m <= 0 for m in args.masses)
        or args.gpu_id < 0
        or not 0 <= args.minimum_gain_percent < 100
        or not math.isfinite(args.max_memory_growth_percent)
        or args.max_memory_growth_percent < 0
        or args.max_layer_candidates < 0
        or not 1 <= args.layer_beam_width <= 16
        or not 1 <= args.layer_rounds <= 16
    ):
        parser.error("Invalid counts, gain threshold, GPU id or memory bound")
    if args.layer_search == "off" and (
        args.focus_levels
        or args.layer_policies
        or args.layer_profile
        or args.layer_beam_width != 1
        or args.layer_rounds != 1
    ):
        parser.error("Focus levels and layer policies require --layer-search auto")
    try:
        analysis = analyze_graph(*graph_arrays(args.model.read_text(encoding="latin-1"))[:4])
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
        configs = configurations(
            json.loads(args.grid.read_text()) if args.grid else None,
            args.max_candidates,
            args.backend,
            args.precision,
            analysis["level_count"],
        )
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    plan = {
        "objective": "geometric mean of candidate/baseline median step times at thermo=1000,1",
        "configs": configs,
        "max_memory_growth_percent": args.max_memory_growth_percent,
        "minimum_gain_percent": args.minimum_gain_percent,
        "repeats": args.repeats,
        "confirmation_repeats": args.confirmation_repeats,
        "argv": sys.argv,
        "backend": args.backend,
        "precision": args.precision,
        "strict_baseline": args.strict_baseline,
        "architecture": args.gpu_arch,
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
    record(out / "graph-analysis.json", analysis)
    record(out / "plan.json", plan)
    if args.plan_only:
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
        "strict_baseline": args.strict_baseline,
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
            for k in ("lammps", "baseline", "model", "data", "validation_data")
        },
    }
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
    records = []
    summary = {
        "candidates": records,
        "recommendation": "baseline",
        "confirmed": False,
        "backend": args.backend,
        "precision": args.precision,
        "strict_baseline": args.strict_baseline,
        "architecture": architecture,
        "device": metadata["device"],
        "graph_level_count": analysis["level_count"],
        "layer_selection": selection,
    }

    def compare(plugin, config, destination, repeats):
        command = [sys.executable, source / "experiments/compare_mtp_gpu.py"]
        for key, value in {
            "lammps": args.lammps.resolve(),
            "baseline": args.baseline.resolve(),
            "candidate": plugin,
            "model": args.model.resolve(),
            "data": args.data.resolve(),
            "validation_data": args.validation_data.resolve(),
            "output": destination,
            "repeats": repeats,
            "gpu_id": args.gpu_id,
            "backend": args.backend,
            "precision": args.precision,
            "baseline_options": args.baseline_options,
            "candidate_options": runtime_options(config),
        }.items():
            command += ["--" + key.replace("_", "-"), str(value)]
        command += [
            "--require-aot",
            "--elements",
            *args.elements,
            "--masses",
            *(str(v) for v in args.masses),
        ]
        if args.strict_baseline:
            command.append("--strict-baseline")
        if args.mpi_launcher:
            command += ["--mpi-launcher", str(args.mpi_launcher.resolve())]
        run(command, destination.with_suffix(".log"), timeout=3600)
        report = json.loads((destination / "result.json").read_text())
        # Detect a silent fallback independently of numerical agreement.
        log = (destination / "nve-candidate.log").read_text()
        require_strategies(log, config)
        return assess(report, args.max_memory_growth_percent)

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
        key = tuple(json.dumps(config[k], sort_keys=True) for k in BUILD_KEYS)
        try:
            if key not in builds:
                build = out / f"build-{len(builds):03d}"
                builds[key] = {"path": build, "ok": False}
                header = build.with_suffix(".h")
                run(
                    [
                        sys.executable,
                        source / "experiments/generate_mtp_gpu_aot.py",
                        "--model",
                        args.model.resolve(),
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
                cmake += [
                    f"-DMTP_GPU_AOT_{k.upper()}={'ON' if config[k] else 'OFF'}"
                    for k in STRATEGY_KEYS
                ]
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
            item.update(plugin=str(plugin), plugin_sha256=sha256(plugin))
            item.update(compare(plugin, config, out / name, args.repeats))
            item["status"] = "passed"
            print(f"{name}: ratio={item['score_ratio']:.5f} (lower is faster)", flush=True)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            item.update(status="rejected", error=str(error))
            print(f"{name}: rejected: {error}", flush=True)
        record(out / "summary.json", summary)
        return item

    for config in configs:
        evaluate(config)
    valid = [item for item in records if item["status"] == "passed"]
    if not valid:
        raise SystemExit("No candidate passed; inspect summary.json and logs")
    best = min(valid, key=lambda item: item["score_ratio"])
    summary["initial_scan_winner"] = best["name"]
    if args.layer_search == "auto":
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
    summary["scan_winner"] = best["name"]
    threshold = 1 - args.minimum_gain_percent / 100
    if best["score_ratio"] < threshold:
        try:
            confirmation = compare(
                best["plugin"], best["config"], out / "confirmation", args.confirmation_repeats
            )
            summary["confirmation"] = confirmation
            if confirmation["score_ratio"] < threshold:
                summary.update(
                    recommendation=best["name"],
                    confirmed=True,
                    recommended_plugin=best["plugin"],
                    recommended_pair_options=runtime_options(best["config"]),
                )
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            summary["confirmation_error"] = str(error)
    record(out / "summary.json", summary)
    print(f"Recommendation: {summary['recommendation']}; report: {out / 'summary.json'}")


if __name__ == "__main__":
    main()
