#!/usr/bin/env python3
"""Build a reusable CPU portfolio and screen multiple models/sizes on one machine.

Run build on the target CPU, screen inside its allocation, and run the exported
confirmation matrix in two new allocations with run_mtp_ablation.py. No historic
performance measurements are reused. A suite is a list of independent cases,
not an average across unrelated models or system sizes.
"""

import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from generate_mtp_basic import generate
from mtp_model_inspect import (
    cached_probe,
    inspect_model,
    mapping_indices,
    model_candidates,
    rss_limit,
)
from run_mtp_ablation import MODE_HELP, allocated_cores, performance_mode, scheduled_energy_requests
from tune_mtp_cpu import (
    FIELDS,
    build_identity,
    build_plugins,
    positive_int,
    sha256,
    within_limits,
)

HERE = Path(__file__).resolve().parent
LIMITS = dict(zip(FIELDS, (1e-8, 1e-10, 1e-8)))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_spec(path, overrides=None):
    spec = json.loads(path.read_text())
    spec.update(overrides or {})
    base = path.resolve().parent

    def resolved(value):
        return str((base / value).resolve(strict=True))

    for key in ("lmp", "lammps_src", "reference_plugin", "model_probe"):
        if spec.get(key):
            spec[key] = resolved(spec[key])
    names = set()
    if not spec.get("cases"):
        raise ValueError("suite requires at least one case")
    for case in spec["cases"]:
        name = case["name"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name in names:
            raise ValueError("case names must be unique safe directory names")
        names.add(name)
        for key in ("model", "data"):
            case[key] = resolved(case[key])
            digest = sha256(Path(case[key]))
            if case.get(key + "_sha256", digest) != digest:
                raise ValueError(f"{name}: {key} hash does not match the spec")
            case[key + "_sha256"] = digest
        if not case.get("mapping"):
            raise ValueError("each case requires a species mapping")
    spec.setdefault("max_rss_growth", 0.10)
    rss_limit(spec)
    return spec


def build_order(groups, models):
    """Start distinct kernels first so duplicate cache locks do not occupy every worker."""
    seen, first, duplicates = set(), [], []
    for digest, path in groups.items():
        model = models[digest]
        signature = (
            tuple(tuple(row) for row in model["basic_indices"]),
            model["head"] not in ("linear", "li"),
        )
        (duplicates if signature in seen else first).append((digest, path))
        seen.add(signature)
    return first + duplicates


def check_plugin_command(lmp):
    """Reject a known incompatible binary before spending time compiling plugins."""
    try:
        result = subprocess.run(
            [str(lmp), "-h"], capture_output=True, text=True, timeout=15, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"status": "unknown", "reason": str(exc)}
    section = re.search(r"(?ims)^\* Command styles:?[ \t]*\n(.*?)(?=^\* |\Z)", result.stdout)
    if result.returncode or section is None or not section[1].split():
        return {"status": "unknown", "reason": "LAMMPS did not list its commands on the build host"}
    if "plugin" not in section[1].split():
        raise ValueError(
            f"{lmp} does not list the plugin command; select a LAMMPS build with PKG_PLUGIN=ON"
        )
    return {"status": "available"}


def build(spec, out, jobs, cache, model_jobs=1, variant_jobs=1):
    out.mkdir(parents=True, exist_ok=False)
    args = SimpleNamespace(
        lmp=Path(spec["lmp"]),
        lammps_src=Path(spec["lammps_src"]),
        compiler=spec.get("compiler", "mpicxx"),
        lammps_definitions=spec.get("lammps_definitions", "LAMMPS_SMALLBIG"),
        arch_flags=spec.get("arch_flags", "-march=native"),
        build_cache=cache.resolve() if cache else out / "build-cache",
        build_timeout=spec.get("build_timeout", 2400),
        build_jobs=jobs,
        variant_jobs=variant_jobs,
        zstd=spec.get("zstd", False),
    )
    if "fast-math" in args.arch_flags or "-Ofast" in args.arch_flags:
        raise ValueError("fast-math is not supported")
    plugin_check = check_plugin_command(args.lmp)
    args.build_identity = build_identity(args)
    write_json(out / "build-environment.json", args.build_identity)
    spec.setdefault("max_rss_growth", 0.10)
    if spec.get("model_probe"):
        probe, probe_cache = Path(spec["model_probe"]), {"external": True}
    else:
        probe, probe_cache = cached_probe(
            out / "inspector",
            args.build_cache,
            args.build_identity,
            jobs,
            args.compiler,
            args.zstd,
        )
    write_json(out / "inspector-cache.json", probe_cache)
    groups = {c["model_sha256"]: c["model"] for c in spec["cases"]}
    models = {digest: inspect_model(model, probe) for digest, model in groups.items()}
    if any(info["sha256"] != digest for digest, info in models.items()):
        raise ValueError("model changed since the suite specification was read")
    for case in spec["cases"]:
        case["mapping"] = mapping_indices(case["mapping"], models[case["model_sha256"]])
    write_json(out / "resolved-spec.json", spec)
    configs = []
    matrix = {
        "lmp": spec["lmp"],
        "lammps_plugin_command": plugin_check,
        "reference_plugin": spec.get("reference_plugin"),
        "cases": spec["cases"],
        "configs": configs,
        "build_identity_sha256": sha256(out / "build-environment.json"),
        "max_rss_growth": rss_limit(spec),
        "terminal_energy": spec.get("terminal_energy", "on"),
        "model_info": models,
        "model_probe_sha256": sha256(probe),
        "model_probe_cache": probe_cache,
    }

    def build_group(item):
        digest, _model = item
        work = out / digest[:16]
        work.mkdir()
        info = models[digest]
        rows = info["basic_indices"]
        structure = hashlib.sha256(
            json.dumps(
                {"schema": 2, "basic_indices": rows, "radial_size": info["radial_size"]},
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        write_json(work / "model-info.json", info)
        planned = model_candidates(info, spec)
        modes = {c.get("contraction", "legacy") for c in planned if c["basic"] == "generated"}
        if not modes <= {"legacy", "grouped", "separable"}:
            raise ValueError("unknown generated contraction mode")
        headers = {}
        for mode in sorted(modes):
            header = work / (mode + ".h")
            header.write_text(
                generate(
                    rows,
                    structure,
                    radial_size=info["radial_size"],
                    share_radial=True,
                    direct_grouped=mode != "legacy",
                    direct_separable=mode == "separable",
                )
            )
            headers[mode] = header
        for config in planned:
            config["kernel_structure_sha256"] = structure
        names = [c["name"] for c in planned]
        if len(set(names)) != len(names) or any(
            not re.fullmatch(r"[a-zA-Z0-9_-]+", n) for n in names
        ):
            raise ValueError("variant names must be unique safe directory names")
        build_plugins(args, planned, work, headers, dict(os.environ))
        write_json(work / "configs.json", planned)
        if any("plugin" not in c for c in planned):
            raise RuntimeError(f"build failed in {work}; inspect configs.json and logs")
        return digest, planned

    if matrix["reference_plugin"] is None:
        work = out / "reference"
        work.mkdir()
        reference = {
            "name": "reference",
            "precision": "fp64",
            "width": 0,
            "basic": "generic",
            "v512": False,
            "fold_terminal_energy": False,
        }
        build_plugins(
            args,
            [reference],
            work,
            {},
            dict(os.environ),
        )
        if "plugin" not in reference:
            raise RuntimeError("generic FP64 reference build failed")
        matrix["reference_plugin"] = reference["plugin"]
    matrix["reference_plugin_sha256"] = sha256(Path(matrix["reference_plugin"]))
    scheduled = build_order(groups, models)
    matrix["build_schedule"] = [digest for digest, _ in scheduled]
    with concurrent.futures.ThreadPoolExecutor(max_workers=model_jobs) as pool:
        built = dict(pool.map(build_group, scheduled))
    for digest in groups:
        planned = built[digest]
        for case in spec["cases"]:
            if case["model_sha256"] != digest:
                continue
            baselines = case.get("baseline_variants")
            if baselines is not None and (
                not baselines or not set(baselines) <= {c["name"] for c in planned}
            ):
                raise ValueError(f"{case['name']}: baseline_variants must name existing variants")
            for c in planned:
                config = dict(c, case=case["name"])
                if baselines is not None:
                    config["comparison_role"] = (
                        "baseline" if c["name"] in baselines else "candidate"
                    )
                config["variant"] = c["name"]
                config["name"] = digest[:16] + "-" + c["name"]
                if config.get("parent"):
                    config["parent"] = digest[:16] + "-" + config["parent"]
                configs.append(config)
        write_json(out / "matrix.json", matrix)
    return matrix


def rank_rows(report, case, mixed_limits=None):
    """Strictly exclude incomplete, fallback and numerically invalid measurements."""
    configs = {c["name"]: c for c in report["matrix"]["configs"] if c.get("case", case) == case}
    scored, excluded = [], {}
    for name, row in report["cases"].get(case, {}).items():
        config = configs[name]
        samples = row.get("samples", [])
        count = report["args"]["repeats"]
        reason = None
        if report.get("diagnostic") or config.get("profile_stages"):
            reason = "diagnostic profile cannot enter performance ranking"
        elif not row.get("valid") or row.get("failures") or row.get("report_only"):
            reason = row.get("error", "invalid, failed or fallback candidate")
        elif len(samples) != count or sorted(s.get("repeat", -1) for s in samples) != list(
            range(count)
        ):
            reason = "missing or duplicate timing rounds"
        elif row.get("force_probe") != "no-energy-compute-v1":
            reason = "force-only numerical probe is absent"
        elif (
            report["args"].get("mode") in ("force", "energy-0")
            and row.get("force_timing_flags") != "eflag0-vflag0-v1"
        ):
            reason = "force-only timing flags are not verified"
        elif any(
            not math.isfinite(s.get(k, float("nan"))) or s[k] <= 0
            for s in samples
            for k in ("seconds_per_step", "peak_rss_median_MiB")
        ):
            reason = "nonfinite or nonpositive timing/memory measurement"
        else:
            limits = LIMITS if config["precision"] == "fp64" else None
            if limits and not all(
                within_limits(row.get(f, {}), limits) for f in ("errors", "force_errors")
            ):
                reason = "FP64 numerical limits exceeded"
            if config.get("parent"):
                parent = report["cases"][case].get(config["parent"], {})
                if not parent.get("valid") or any(
                    f not in parent for f in ("errors", "force_errors")
                ):
                    reason = "mixed parent unavailable"
                else:
                    for f in ("errors", "force_errors"):
                        envelope = {k: 1.1 * max(parent[f][k], LIMITS[k]) for k in FIELDS}
                        if not within_limits(row.get(f, {}), envelope):
                            reason = "mixed energy/force-only engineering limits exceeded"
        if reason:
            excluded[name] = reason
            continue
        bounds = LIMITS if config["precision"] == "fp64" else mixed_limits
        eligible = bounds is not None and all(
            within_limits(row[f], bounds) for f in ("errors", "force_errors")
        )
        scored.append(
            {
                "name": name,
                "precision": config["precision"],
                "eligible": eligible,
                "median_seconds_per_step": statistics.median(
                    s["seconds_per_step"] for s in samples
                ),
                "median_rank_rss_MiB": statistics.median(s["peak_rss_median_MiB"] for s in samples),
                "comparison_role": config.get("comparison_role", "candidate"),
                "terminal_energy": row.get("terminal_energy"),
                "errors": row["errors"],
                "force_errors": row["force_errors"],
            }
        )
    scored.sort(key=lambda r: (r["median_seconds_per_step"], r["name"]))
    return scored, excluded


def shortlist(report, mixed_limits=None):
    matrix = report["matrix"]
    max_rss_growth = rss_limit(matrix)
    selected, configs = {}, []
    for case in matrix["cases"]:
        name = case["name"]
        if name not in report["cases"]:
            selected[name] = {
                "error": "case was not measured; inspect runner log",
                "scope": "incomplete",
            }
            continue
        ranked, excluded = rank_rows(report, name, mixed_limits)
        by_name = {c["name"]: c for c in matrix["configs"] if c.get("case", name) == name}
        wanted = set()
        recommendable = set()
        entry = {"ranked": ranked, "excluded": excluded, "scope": "screening", "recommended": None}
        for precision, field in (("fp64", "best_fp64"), ("fp32", "best_fp32_measured")):
            group = [r for r in ranked if r["precision"] == precision]
            base = [r for r in group if r["comparison_role"] == "baseline"]
            entry[field] = group[0]["name"] if group else None
            entry[field + "_baseline"] = base[0]["name"] if base else None
            entry[field + "_finalist"] = None
            reason = "missing valid candidate or existing baseline"
            if base:
                control = base[0]
                recommendable.update(r["name"] for r in base if r["eligible"])
                reason = "existing baseline is already fastest"
                for row in group:
                    gain = (
                        control["median_seconds_per_step"] - row["median_seconds_per_step"]
                    ) / control["median_seconds_per_step"]
                    growth = (
                        row["median_rank_rss_MiB"] - control["median_rank_rss_MiB"]
                    ) / control["median_rank_rss_MiB"]
                    if row is group[0]:
                        entry[field + "_screening_gain"] = gain
                        entry[field + "_screening_rss_growth"] = growth
                    if row["comparison_role"] != "candidate":
                        continue
                    if gain < 0.03:
                        rejection = "screening gain is below 3%"
                    elif growth > max_rss_growth:
                        rejection = f"screening RSS growth exceeds {max_rss_growth:.0%}"
                    elif mixed_limits is not None and not row["eligible"]:
                        rejection = "screening errors exceed user limits"
                    else:
                        entry[field + "_finalist"] = row["name"]
                        entry[field + "_finalist_gain"] = gain
                        entry[field + "_finalist_rss_growth"] = growth
                        reason = "pending independent confirmation"
                        wanted.update((control["name"], row["name"]))
                        if row["eligible"]:
                            recommendable.add(row["name"])
                        break
                    if row is group[0]:
                        reason = rejection
            entry[field + "_confirmation"] = reason
        entry["recommended"] = next((r["name"] for r in ranked if r["name"] in recommendable), None)
        selected[name] = entry
        # Preserve the original order of parent snapshots and retain the entire
        # parent chain even when a calibrator was slower than all finalists.
        pending = list(wanted)
        while pending:
            parent = by_name[pending.pop()].get("parent")
            if parent and parent not in wanted:
                wanted.add(parent)
                pending.append(parent)
        configs.extend(copy.deepcopy(c) for c in by_name.values() if c["name"] in wanted)
    measured_cases = [
        c for c in matrix["cases"] if any(x.get("case", c["name"]) == c["name"] for x in configs)
    ]
    return selected, dict(matrix, configs=configs, cases=measured_cases)


def timing_quality(report, selections, spread_threshold=2.0):
    """Diagnose unstable rankings without filtering samples or changing a shortlist."""
    if not math.isfinite(spread_threshold) or spread_threshold <= 1:
        raise ValueError("timing spread threshold must be finite and greater than one")
    cases = {}
    for case, selection in selections.items():
        by_precision = {}
        for precision in ("fp64", "fp32"):
            configs = {}
            for row in selection.get("ranked", []):
                if row["precision"] != precision:
                    continue
                samples = report["cases"][case][row["name"]]["samples"]
                times = [s["seconds_per_step"] for s in samples]
                median = statistics.median(times)
                ratio = max(times) / min(times)
                configs[row["name"]] = {
                    "count": len(times),
                    "min_seconds_per_step": min(times),
                    "median_seconds_per_step": median,
                    "max_seconds_per_step": max(times),
                    "max_min_ratio": ratio,
                    "relative_mad": statistics.median(abs(t - median) for t in times) / median,
                    "warning": (
                        "insufficient_repeats"
                        if len(times) < 3
                        else "wide_spread"
                        if ratio >= spread_threshold
                        else None
                    ),
                }
            warned = [name for name, row in configs.items() if row["warning"]]
            by_precision[precision] = {
                "status": "needs_review" if warned else "not_flagged" if configs else "no_data",
                "warned_configs": warned,
                "configs": configs,
            }
        recommended = selection.get("recommended")
        precision = next(
            (r["precision"] for r in selection.get("ranked", []) if r["name"] == recommended),
            None,
        )
        cases[case] = {
            "precisions": by_precision,
            "screening_recommendation_without_timing_warning": (
                recommended
                if precision and by_precision[precision]["status"] == "not_flagged"
                else None
            ),
        }
    return {
        "schema": 1,
        "diagnostic_only": True,
        "spread_threshold": spread_threshold,
        "minimum_repeats": 3,
        "outlier_filtering": False,
        "ranking_or_confirmation_changed": False,
        "note": "No warning is not proof of stable performance. Independent confirmation remains required.",
        "cases": cases,
    }


def suite_report(summary):
    workload = f"Measured workload `{summary.get('mode', 'standard')}`."
    if summary.get("scheduled_energy_requests") is not None:
        workload += (
            f" The sampler requests PE on {summary['scheduled_energy_requests']}"
            f" of the {summary['steps']} timed NVE steps."
        )
    lines = [
        "# MTP CPU suite screening",
        "",
        workload,
        "Fresh measurements of this portfolio only. Independent confirmation is required for adoption.",
        "Mixed precision without explicit error limits is measured, not recommended for production.",
        f"Frozen RSS growth gate: {rss_limit(summary):.1%}; whole-step gain gate: 3%.",
        "",
        "Timing warnings retain all samples and do not alter the frozen confirmation matrix.",
        "| Ranks | Case | Precision | Fastest measured | Terminal fold (energy snapshot) | ms/step | RSS MiB/rank | Confirmation finalist | Timing quality |",
        "|---|---|---|---|---|---:|---:|---|---|",
    ]
    for ranks, result in summary["selections"].items():
        for case, selection in result.get("cases", {}).items():
            for key in ("best_fp64", "best_fp32_measured"):
                name = selection.get(key)
                if not name:
                    continue
                row = next(r for r in selection["ranked"] if r["name"] == name)
                quality = (
                    result.get("timing_quality", {})
                    .get("cases", {})
                    .get(case, {})
                    .get("precisions", {})
                    .get(row["precision"], {})
                    .get("status", "not assessed")
                )
                lines.append(
                    f"| {ranks} | {case} | {row['precision']} | {name} | {row.get('terminal_energy') or '—'} | {1000 * row['median_seconds_per_step']:.6f} | {row['median_rank_rss_MiB']:.3f} | {selection.get(key + '_finalist') or '—'} | {quality} |"
                )
    lines += [
        "",
        f"Status: {summary['status']}. Exclusions, all samples, rank RSS and errors are in summary.json and rN/results.json.",
        "",
    ]
    return "\n".join(lines)


def screen(
    matrix_path,
    out,
    ranks,
    launcher,
    steps,
    warmup,
    repeats,
    mixed_limits,
    mode="standard",
    scratch_root=None,
):
    out.mkdir(parents=True, exist_ok=False)
    cpus = allocated_cores()
    ranks = ranks or [len(cpus)]
    if len(set(ranks)) != len(ranks) or max(ranks) > len(cpus):
        raise ValueError("rank counts must be unique and fit allocated physical cores")
    source = json.loads(matrix_path.read_text())
    summary = {
        "schema": 1,
        "matrix_sha256": sha256(matrix_path),
        "selections": {},
        "status": "running",
        "mode": mode,
        "steps": steps,
        "scheduled_energy_requests": scheduled_energy_requests(mode, warmup, steps),
        "max_rss_growth": rss_limit(source),
    }
    for n in ranks:
        matrix = copy.deepcopy(source)
        for c in matrix["configs"]:
            c["cpu_indices"] = list(range(n))
            c["launcher"] = launcher
        path = out / f"matrix-r{n}.json"
        write_json(path, matrix)
        command = [
            sys.executable,
            str(HERE / "run_mtp_ablation.py"),
            "--matrix",
            str(path),
            "--output",
            str(out / f"r{n}"),
            "--launcher",
            launcher,
            "--ranks",
            str(n),
            "--steps",
            str(steps),
            "--warmup",
            str(warmup),
            "--repeats",
            str(repeats),
            "--mode",
            mode,
        ]
        if scratch_root:
            command += ["--scratch-root", str(scratch_root)]
        with (out / f"r{n}.log").open("w") as log:
            ret = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, check=False
            ).returncode
        result_path = out / f"r{n}" / "results.json"
        if not result_path.exists():
            summary["selections"][str(n)] = {"error": f"runner exited {ret} without results"}
        else:
            report = json.loads(result_path.read_text())
            selections, confirmation = shortlist(report, mixed_limits)
            confirmation["screen_mode"] = mode
            write_json(out / f"confirmation-r{n}.json", confirmation)
            summary["selections"][str(n)] = {
                "cases": selections,
                "timing_quality": timing_quality(report, selections),
                "status": report["status"] if ret == 0 else "runner_failed",
                "runner_returncode": ret,
                "result_sha256": sha256(result_path),
                "command": command,
            }
        write_json(out / "summary.json", summary)
    summary["status"] = (
        "complete"
        if all(v.get("status") == "complete" for v in summary["selections"].values())
        else "partial"
    )
    write_json(out / "summary.json", summary)
    (out / "report.md").write_text(suite_report(summary))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("build", help="compile once per model, reuse for all sizes and rank counts")
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--build-cache", type=Path)
    p.add_argument("--build-jobs", type=positive_int, default=8)
    p.add_argument(
        "--model-jobs",
        type=positive_int,
        default=1,
        help="independent model builds in parallel; reserve jobs × model-jobs CPUs",
    )
    p = sub.add_parser("screen", help="fresh interleaved numerical, timing and RSS measurements")
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ranks", type=positive_int, nargs="+")
    p.add_argument("--launcher", default="mpirun --nooversubscribe --bind-to none")
    p.add_argument("--steps", type=positive_int, default=1000)
    p.add_argument("--warmup", type=positive_int, default=200)
    p.add_argument("--scratch-root", type=Path)
    p.add_argument("--repeats", type=positive_int, default=3)
    p.add_argument("--mode", type=performance_mode, default="standard", help=MODE_HELP)
    p.add_argument(
        "--mixed-limits",
        type=Path,
        help="JSON containing all three explicit production error limits",
    )
    p = sub.add_parser("audit", help="diagnose timing spread in an existing ablation report")
    p.add_argument("--results", type=Path, required=True)
    p.add_argument(
        "--output", type=Path, required=True, help="new JSON file; raw results stay unchanged"
    )
    args = parser.parse_args()
    if args.command == "build":
        build(
            read_spec(args.spec),
            args.output.resolve(),
            args.build_jobs,
            args.build_cache,
            args.model_jobs,
        )
    elif args.command == "audit":
        if args.output.exists():
            parser.error("audit output must not already exist")
        report = json.loads(args.results.read_text())
        selections, _ = shortlist(report)
        result = timing_quality(report, selections)
        result["source_results_sha256"] = sha256(args.results)
        result["source_results"] = str(args.results.resolve())
        write_json(args.output, result)
    else:
        limits = json.loads(args.mixed_limits.read_text()) if args.mixed_limits else None
        if limits is not None and (
            set(limits) != set(FIELDS) or not within_limits(dict.fromkeys(FIELDS, 0), limits)
        ):
            parser.error("mixed limits must contain three finite nonnegative bounds")
        result = screen(
            args.matrix.resolve(),
            args.output.resolve(),
            args.ranks,
            args.launcher,
            args.steps,
            args.warmup,
            args.repeats,
            limits,
            args.mode,
            args.scratch_root,
        )
        if result["status"] != "complete":
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
