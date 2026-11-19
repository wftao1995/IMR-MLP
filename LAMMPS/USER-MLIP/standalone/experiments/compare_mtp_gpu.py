#!/usr/bin/env python3
"""Paired LAMMPS timings and full E/F/virial output comparison for two plugins."""

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from itertools import zip_longest
from pathlib import Path

from mtp_gpu_head import HEAD_STRATEGIES, device_probe_source, inspect_gpu_model

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from family_dynamics import energies  # noqa: E402
from precision_policy import (  # noqa: E402
    METAL_PRESSURE,
    MIXED_POLICY_VERSION,
    cell_volume,
    drift_limit,
    metrics,
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_options(text):
    """Accept only the runtime tuning controls, never arbitrary LAMMPS commands."""
    tokens = shlex.split(text)
    if len(tokens) % 2:
        raise ValueError("Pair options must be key/value pairs")
    seen = set()
    for key, value in zip(tokens[::2], tokens[1::2]):
        if key in seen:
            raise ValueError(f"Repeated pair option: {key}")
        seen.add(key)
        if key == "force_kernel":
            valid = value in ("auto", "basic-tile", "center-neighbors")
        elif key in (
            "neighbor_lanes",
            "basic_lanes",
            "basic_tile",
            "propagate_threads",
            "centers_per_chunk",
        ):
            valid = value.isdigit() and 0 < int(value) <= 1048576
        else:
            valid = False
        if not valid:
            raise ValueError(f"Unsupported pair option: {key} {value}")
    return " ".join(tokens)


def allocated_bytes(path):
    values = re.findall(r"allocated GPU bytes: total (\d+)", path.read_text())
    if not values:
        raise ValueError(f"Missing GPU allocation statistics: {path}")
    return max(map(int, values))


def literal_path(path):
    # LAMMPS does not perform its normal variable substitution inside quoted
    # arguments. Write literal quoted paths into each input instead. Keep
    # unsupported quote/control characters out of its command language.
    value = str(path.resolve())
    if any(c in value for c in ('"', "\n", "\r", "\\")):
        raise ValueError(f"Unsupported character in LAMMPS path: {value!r}")
    return value


def dump_frames(path):
    with path.open() as stream:
        while header := stream.readline():
            if header.strip() != "ITEM: TIMESTEP":
                raise ValueError("Invalid timestep header")
            step = int(stream.readline())
            if not stream.readline().startswith("ITEM: NUMBER"):
                raise ValueError("Invalid dump header")
            count = int(stream.readline())
            bounds = stream.readline()
            if not bounds.startswith("ITEM: BOX BOUNDS"):
                raise ValueError("Missing dump cell")
            box = [list(map(float, stream.readline().split())) for _ in range(3)]
            if not stream.readline().startswith("ITEM: ATOMS"):
                raise ValueError("Missing atom columns")
            rows = []
            for _ in range(count):
                atom, species, *values = stream.readline().split()
                rows.append([int(atom), int(species), *map(float, values)])
            rows.sort(key=lambda row: row[0])
            if not rows or any(a[0] == b[0] for a, b in zip(rows, rows[1:])):
                raise ValueError("Empty frame or duplicate atom ID")
            yield step, (bounds.strip(), box), rows


def frames(path):
    for step, _, rows in dump_frames(path):
        yield step, rows


def thermos(path):
    result, enabled = [], False
    for line in path.read_text().splitlines():
        if line.strip().startswith("Step") and ("PotEng" in line or "v_zero" in line):
            enabled = True
        elif line.startswith("Loop time"):
            enabled = False
        elif enabled:
            fields = line.split()
            if len(fields) == 9 and fields[0].isdigit():
                result.append([float(x) for x in fields])
    return result


def compare_outputs(
    first, second, first_log, second_log, steps=range(101), thermo_steps=range(0, 101, 10)
):
    errors = {
        "position": 0.0,
        "force": 0.0,
        "site_energy": 0.0,
        "site_stress": 0.0,
        "energy": 0.0,
        "pressure": 0.0,
    }
    worst = {}
    count = 0
    for expected, a_frame, b_frame in zip_longest(steps, frames(first), frames(second)):
        if (
            expected is None
            or a_frame is None
            or b_frame is None
            or a_frame[0] != expected
            or b_frame[0] != expected
        ):
            raise ValueError("Missing, repeated or unexpected dump step")
        left, right = a_frame[1], b_frame[1]
        if len(left) != len(right):
            raise ValueError("Frame mismatch")
        count += 1
        for a, b in zip(left, right):
            if len(a) != 15 or len(b) != 15 or a[:2] != b[:2]:
                raise ValueError("Atom or output-column mismatch")
            if not all(math.isfinite(x) for x in a + b):
                raise ValueError("Nonfinite atom output")
            for label, indices in (
                ("position", range(2, 5)),
                ("force", range(5, 8)),
                ("site_energy", [8]),
                ("site_stress", range(9, 15)),
            ):
                for component, i in enumerate(indices):
                    delta = abs(a[i] - b[i])
                    if delta > errors[label]:
                        errors[label] = delta
                        worst[label] = dict(
                            step=expected,
                            atom_id=int(a[0]),
                            component=component,
                            reference=a[i],
                            absolute_error=delta,
                        )
    left_thermo, right_thermo = thermos(first_log), thermos(second_log)
    if any(
        [r[0] for r in records] != list(thermo_steps) for records in (left_thermo, right_thermo)
    ):
        raise ValueError("Missing, repeated or unexpected thermo step")
    for a, b in zip(left_thermo, right_thermo):
        if a[0] != b[0] or not all(math.isfinite(x) for x in a + b):
            raise ValueError("Invalid thermo output")
        for label, indices in (("energy", (1, 2)), ("pressure", range(3, 9))):
            for component, i in enumerate(indices):
                delta = abs(a[i] - b[i])
                if delta > errors[label]:
                    errors[label] = delta
                    worst[label] = dict(
                        step=int(a[0]), component=component, reference=a[i], absolute_error=delta
                    )
    limits = {
        "position": 1.0e-10,
        "force": 1.0e-8,
        "site_energy": 1.0e-8,
        "site_stress": 1.0e-5,
        "energy": 1.0e-8,
        "pressure": 1.0e-5,
    }
    return {
        "frames": count,
        "worst": worst,
        "max_absolute_errors": errors,
        "limits": limits,
        "passed": all(errors[k] <= limits[k] for k in errors),
    }


def compare_precision_outputs(
    first,
    second,
    first_log,
    second_log,
    site_energy=True,
    steps=range(101),
    thermo_steps=range(0, 101, 10),
    output="site",
):
    """Compare identical frames and retain the error and allowance of the same worst frame."""
    raw = compare_outputs(first, second, first_log, second_log, steps, thermo_steps)
    thermodynamics = [{r[0]: r for r in thermos(path)} for path in (first_log, second_log)]
    maxima, worst, failures, limits, checks = {}, {}, {}, {}, {}
    frame_metrics = []
    atom_counts = set()
    for (step, box, left), (_, other_box, right) in zip(dump_frames(first), dump_frames(second)):
        if box != other_box:
            raise ValueError(f"Different simulation cells at step {step}")
        volume = cell_volume(*box)
        atom_counts.add(len(left))
        atoms = [
            [[r[0], *r[5:9], *(-v / METAL_PRESSURE for v in r[9:15])] for r in rows]
            for rows in (left, right)
        ]
        globals_ = []
        for rows, thermo in zip(atoms, thermodynamics):
            if step in thermo:
                globals_.append(
                    [thermo[step][1], *(v * volume / METAL_PRESSURE for v in thermo[step][3:9])]
                )
            else:
                globals_.append([sum(r[k] for r in rows) for k in range(4, 11)])
        result = metrics(*globals_, *atoms, "mixed", global_only=output != "site", volume=volume)
        if not site_energy:
            for key in ("site_energy", "site_energy_sum"):
                result["checks"].pop(key, None)
        if output == "force":
            for key in ("energy_per_atom", "pressure_rms_ratio"):
                result["checks"].pop(key)
                result["limits"].pop(key)
        limits = result["limits"]
        frame = dict(
            step=step, volume_angstrom3=volume, force_max_absolute=result["force_max_absolute"]
        )
        frame_metrics.append(frame)
        if "energy_per_atom" in limits:
            frame["energy_per_atom"] = result["energy_per_atom"]
        if "energy_per_atom" in limits and (
            "energy" not in worst or result["energy_per_atom"] > worst["energy"]["error"]
        ):
            worst["energy"] = dict(
                step=step,
                error=result["energy_per_atom"],
                reference=globals_[0][0] / len(left),
                allowed=limits["energy_per_atom"],
            )
        for key in (*limits, "force_relative_l2", "virial_relative_l2"):
            maxima[key] = max(maxima.get(key, 0.0), result[key])
        for label in ("force", "pressure"):
            if label == "pressure" and output == "force":
                continue
            ratio = result[label + "_rms_ratio"]
            frame[label] = {
                k: result[label + "_rms_" + k] for k in ("error", "allowed", "reference", "ratio")
            }
            if label not in worst or ratio > worst[label]["ratio"]:
                worst[label] = dict(step=step, volume_angstrom3=volume, **frame[label])
        if output == "site":
            frame["mean_atomic_volume_angstrom3"] = result["mean_atomic_volume_angstrom3"]
            frame["legacy_site_virial_checks"] = result["legacy_site_virial_checks"]
            frame["worst_site_pressure"] = result["worst_site_pressure"]
            frame["worst_sum_pressure"] = result["worst_sum_pressure"]
        for name in ("force", "site_energy", "site_pressure", "sum_pressure"):
            k = "worst_" + name
            if k in result and (
                k not in worst
                or result[k].get("ratio", result[k]["absolute_error"])
                > worst[k].get("ratio", worst[k]["absolute_error"])
            ):
                worst[k] = dict(step=step, **result[k])
        for key, passed in result["checks"].items():
            checks[key] = checks.get(key, True) and passed
            if not passed:
                failures.setdefault(key, []).append(step)
    checks["position"] = raw["max_absolute_errors"]["position"] <= 1e-10
    if not checks["position"]:
        raise ValueError("Precision comparisons require identical input coordinates")
    return dict(
        frames=len(steps),
        atom_counts=sorted(atom_counts),
        frame_metrics=frame_metrics,
        precision="mixed",
        policy_version=MIXED_POLICY_VERSION,
        output=output,
        max_absolute_errors=raw["max_absolute_errors"],
        max_metrics=maxima,
        limits=limits,
        checks=checks,
        passed=all(checks.values()),
        worst=worst,
        failure_frames=failures,
        site_energy_checked=site_energy and output == "site",
        global_energy_records=len(thermo_steps) if output != "force" else 0,
        global_virial_records=len(thermo_steps) if output != "force" else 0,
    )


def implementation_verdict(references):
    shared, introduced = [], []
    for case, results in references.items():
        baseline = results["baseline"]["failure_frames"]
        for check, steps in results["candidate"]["failure_frames"].items():
            for step in steps:
                target = shared if step in baseline.get(check, ()) else introduced
                target.append(dict(case=case, check=check, step=step))
    return dict(eligible=not (shared or introduced), shared=shared, introduced=introduced)


def process_peak(command, env, backend):
    """Sample separately from paired timings, including a rank started by an MPI launcher."""
    samples = []
    with subprocess.Popen(command, env=env) as proc:
        start = time.monotonic()
        while proc.poll() is None:
            if time.monotonic() - start > 1800:
                proc.kill()
                raise TimeoutError("Process memory measurement timed out")
            pids, queue = set(), [proc.pid]
            while queue:
                pid = queue.pop()
                if pid in pids:
                    continue
                pids.add(pid)
                try:
                    queue.extend(
                        map(int, Path(f"/proc/{pid}/task/{pid}/children").read_text().split())
                    )
                except FileNotFoundError:
                    pass
            if backend == "CUDA":
                stats = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-compute-apps=pid,used_memory",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                )
                sizes = [
                    int(mem) * 1048576
                    for pid, mem in (line.split(",") for line in stats.splitlines() if "," in line)
                    if pid.strip().isdigit() and int(pid) in pids and mem.strip().isdigit()
                ]
            else:
                sizes = []
                for pid in pids:
                    try:
                        sizes.extend(
                            int(p.read_text())
                            for p in Path(f"/sys/class/kfd/kfd/proc/{pid}").glob("vram_*")
                        )
                    except FileNotFoundError:
                        pass
            if sum(sizes):
                samples.append(sum(sizes))
            time.sleep(0.1)
        if proc.returncode or not samples:
            raise RuntimeError(
                f"Missing process VRAM samples or failed run (exit {proc.returncode})"
            )
    return dict(peak_bytes=max(samples), samples=len(samples))


def add_run_options(parser, *, required=True):
    parser.add_argument("--lmp", "--lammps", dest="lammps", type=Path, required=required)
    parser.add_argument(
        "--mapping",
        "--elements",
        dest="elements",
        nargs="+",
        required=required,
        help="one model index or element symbol per LAMMPS atom type",
    )
    parser.add_argument("--masses", nargs="+", type=float, required=required)
    parser.add_argument(
        "--timestep",
        "--md-timestep",
        dest="md_timestep",
        type=float,
        default=0.0005,
        help="Moving benchmark timestep in ps",
    )
    parser.add_argument(
        "--require-baseline-aot",
        action="store_true",
        help="Check the baseline's AOT graph in timed runs as well",
    )
    parser.add_argument(
        "--baseline-lammps", type=Path, help="Baseline executable (default: --lammps)"
    )
    parser.add_argument(
        "--reference-lammps", type=Path, help="Frozen FP64 executable (default: --lammps)"
    )
    for label in ("baseline", "candidate"):
        parser.add_argument(f"--{label}-neighbor-threads", type=int, choices=(1, 4), default=1)
    parser.add_argument(
        "--timing-mode",
        choices=("quick", "formal"),
        default="quick",
        help="Formal moving NVE uses 80 warmup and 400 measured steps",
    )
    parser.add_argument(
        "--thermo",
        type=int,
        choices=(1000, 1),
        help="Measure only this output frequency (default: both)",
    )


def pair_order(repeat, first):
    other = "candidate" if first == "baseline" else "baseline"
    return (first, other) if repeat % 2 == 0 else (other, first)


def drift_observation(log, count):
    try:
        # The last force evaluation logs dispatch before LAMMPS prints its final thermo row.
        records = energies(
            "\n".join(
                line for line in log.splitlines() if not line.startswith("MTP-M run-end step ")
            )
        )
    except AssertionError as error:
        raise ValueError(str(error)) from error
    loop = re.search(r"Loop time of .*? for (\d+) steps with (\d+) atoms", log)
    dangerous = re.findall(r"^Dangerous builds = (\d+)$", log, re.MULTILINE)
    if (
        not loop
        or int(loop[1]) != count
        or int(loop[2]) <= 0
        or not all(math.isfinite(v) for record in records for v in record)
        or [r[0] for r in records] != list(range(0, count + 1, 100))
        or abs(records[-1][1] - 10) > 1e-8
        or len(dangerous) != 1
    ):
        raise ValueError("Incomplete 10 ps trajectory")
    return max(abs(r[4] - records[0][4]) for r in records) / int(loop[2]), int(dangerous[0])


def head_evidence(logtext, expected_head, precision, strategy, force_only=False):
    matches = re.findall(
        r"^MTP-M head (\w+) executor (\w+) graph (\d+) projection (\d+) "
        r"head_calls (\d+) specialized (\d+) strategy (\w+)$",
        logtext,
        re.M,
    )
    reported = re.findall(r"^mlip/gpudirect precision=(\S+)", logtext, re.M)
    if not matches or not reported or any(value != precision for value in reported):
        raise ValueError("Missing MTP-M execution counters or unexpected precision")
    if any(row != matches[0] for row in matches):
        raise ValueError("Conflicting MTP-M dispatch records in this process")
    head, executor, graph, projection, calls, specialized, actual = matches[-1]
    graph, projection, calls, specialized = map(int, (graph, projection, calls, specialized))
    expected_executor = (
        "fp64"
        if precision == "fp64"
        else ("classic_mixed" if strategy.startswith("li_") else "reduced")
    )
    if (
        actual != strategy
        or head != expected_head
        or executor != expected_executor
        or not graph
        or specialized != (0 if strategy == "generic" else graph)
        or not 0 <= projection == calls <= graph
        or (not (force_only and head == "li") and calls != graph)
    ):
        raise ValueError(
            f"MTP-M fallback or inconsistent launches: expected {expected_head}/{precision}/{strategy}, observed {matches[-1]}"
        )
    return dict(
        head=head,
        executor=executor,
        graph=graph,
        projection=projection,
        head_calls=calls,
        specialized=specialized,
        strategy=actual,
    )


def process_device(logtext):
    matches = re.findall(r"^MTP-M device (\S+) identity (\S+) name (.+)$", logtext, re.MULTILINE)
    if not matches:
        return None
    if any(row != matches[0] for row in matches):
        raise ValueError("Device changed within a LAMMPS process")
    arch, identity, name = matches[0]
    return {
        "architecture": arch.removeprefix("sm_").split(":")[0],
        "name": name,
        "identity": identity,
    }


def measured_head_counts(logtext, warmup, steps, head, strategy):
    endings = re.findall(
        r"^MTP-M run-end step (\d+) graph (\d+) projection (\d+) "
        r"head_calls (\d+) specialized (\d+)$",
        logtext,
        re.M,
    )
    if not endings:
        return None  # Earlier instrumented plugins report the first dispatch in each process.
    if len(endings) != 2 or [int(row[0]) for row in endings] != [warmup, steps]:
        raise ValueError("Missing warmup or measured MTP-M end counters")
    graph, projection, calls, specialized = [
        int(after) - int(before) for before, after in zip(endings[0][1:], endings[1][1:])
    ]
    if (
        graph < steps
        or projection != calls
        or not 0 <= calls <= graph
        or (head != "li" and calls != graph)
        or specialized != (0 if strategy == "generic" else graph)
    ):
        raise ValueError("Partial MTP-M fallback in the timed interval")
    return dict(graph=graph, projection=projection, head_calls=calls, specialized=specialized)


def timing_sample(logtext, warmup, steps, threads, moving, require_aot):
    loops = re.findall(
        r"^Loop time of (\S+) on (\d+) procs for (\d+) steps with (\d+) atoms",
        logtext,
        re.MULTILINE,
    )
    if (
        len(loops) != 2
        or [int(x[2]) for x in loops] != [warmup, steps]
        or loops[0][3] != loops[1][3]
        or int(loops[1][3]) < 1
    ):
        raise ValueError("Unexpected warmup or measured Loop timing")
    measured = logtext.rsplit("Loop time of", 1)[1]
    if int(loops[1][1]) != threads or "1 by 1 by 1 MPI processor grid" not in logtext:
        raise ValueError("Unexpected MPI rank or thread count in timing log")
    styles = re.findall(r"^\s*pair build:\s+(\S+)", logtext, re.MULTILINE)
    if not styles or any(
        not s.startswith("full/") or s.endswith("/omp") != (threads == 4) for s in styles
    ):
        raise ValueError(f"Unexpected neighbor builder for {threads} threads: {styles}")
    aot = max((int(v) for v in re.findall(r"; AOT launches: graph (\d+)", logtext)), default=0)
    if require_aot and not aot:
        raise ValueError("Timed run did not execute the requested AOT graph")
    counts = {}
    for name in ("Neighbor list builds", "Dangerous builds"):
        match = re.search(rf"^{name}\s*=\s*(\d+)\s*$", measured, re.MULTILINE)
        if not match:
            raise ValueError(f"Missing {name} in measured Loop timing")
        counts[name] = int(match[1])
    builds = counts["Neighbor list builds"]
    if moving and (not builds or counts["Dangerous builds"]):
        raise ValueError("Moving sample requires a rebuild and zero dangerous builds")
    # LAMMPS reports min, average and max in seconds over the measured loop.
    sections = {
        k: float(v)
        for k, v in re.findall(r"^(Pair|Neigh)\s*\|[^|]+\|\s*([^|\s]+)", measured, re.MULTILINE)
    }
    loop_ms = float(loops[1][0]) * 1000 / steps
    if (
        sections.keys() != {"Pair", "Neigh"}
        or not math.isfinite(loop_ms)
        or loop_ms <= 0
        or any(not math.isfinite(v) or v < 0 for v in sections.values())
    ):
        raise ValueError("Invalid Loop, Pair or Neigh timing")
    return {
        "atoms": int(loops[1][3]),
        "ms_per_step": loop_ms,
        "neighbor_builds": builds,
        "dangerous_builds": counts["Dangerous builds"],
        "neighbor_builder": styles[-1],
        "threads": threads,
        "aot_launches": aot,
        "section_ms_per_step": {k: v * 1000 / steps for k, v in sections.items()},
        "ms_per_neighbor_build": sections["Neigh"] * 1000 / builds if builds else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_options(parser)
    parser.add_argument("--first-in-pair", choices=("baseline", "candidate"), default="baseline")
    for name in ("baseline", "candidate", "model", "data", "validation-data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--reference", type=Path, help="Frozen FP64 plugin for mixed, defaults to baseline"
    )
    parser.add_argument(
        "--reference-options", type=pair_options, help="Defaults to baseline options"
    )
    parser.add_argument("--mpi-launcher", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--baseline-options", type=pair_options, default="")
    parser.add_argument("--candidate-options", type=pair_options, default="")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--backend", type=str.upper, choices=("CUDA", "HIP"), default="CUDA")
    parser.add_argument("--precision", choices=("fp64", "mixed"), default="fp64")
    parser.add_argument(
        "--strict-baseline",
        action="store_true",
        help="Compatibility flag. Strict same-precision checks always run.",
    )
    parser.add_argument(
        "--require-aot", action="store_true", help="Require a matching candidate AOT graph"
    )
    parser.add_argument(
        "--md-skin", type=float, default=0.5, help="Moving neighbor skin in angstroms"
    )
    parser.add_argument(
        "--memory-sample", action="store_true", help="Sample process VRAM in a separate run"
    )
    parser.add_argument(
        "--stability-data", type=Path, help="Stable data for this model, for 10 ps drift validation"
    )
    parser.add_argument(
        "--head",
        choices=("li", "q2", "fs", "n1", "n2"),
        help="Verify the head and executor for every process",
    )
    for label in ("baseline", "candidate"):
        parser.add_argument(
            f"--{label}-head-path",
            choices=HEAD_STRATEGIES,
            default="generic",
        )
    parser.add_argument("--model-probe", type=Path)
    parser.add_argument("--device-probe", type=Path, help="Allocation device probe built by tune")
    args = parser.parse_args()

    info = inspect_gpu_model(args.model, args.model_probe)
    if args.head and args.head != info["head"]:
        parser.error(f"Requested head differs from deployment reader: {info['head']}")
    args.head = info["head"] if info["head"] != "linear" else None
    frozen = args.precision == "mixed" or bool(args.head)
    if (args.reference or args.reference_options is not None) and not frozen:
        parser.error("An independent FP64 reference requires mixed precision or an MTP-M head")
    args.reference = args.reference or args.baseline
    if args.reference_options is None:
        args.reference_options = args.baseline_options
    if (
        len(args.elements) != len(args.masses)
        or args.repeats < 1
        or not math.isfinite(args.md_timestep)
        or args.md_timestep <= 0
        or not math.isfinite(args.md_skin)
        or args.md_skin <= 0
        or args.gpu_id < 0
        or any(not math.isfinite(m) or m <= 0 for m in args.masses)
    ):
        parser.error(
            "Require matching elements/positive masses, positive repeats and nonnegative GPU id"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    threads = {
        "baseline": args.baseline_neighbor_threads,
        "candidate": args.candidate_neighbor_threads,
        "reference": 1,
    }
    executables = {
        "baseline": args.baseline_lammps or args.lammps,
        "candidate": args.lammps,
        "reference": args.reference_lammps or args.lammps,
    }
    original_mixed = bool(args.head and args.precision == "mixed")
    if original_mixed:
        args.original_mixed = args.reference
        args.original_mixed_options = args.reference_options
        executables["original_mixed"] = executables["reference"]
        threads["original_mixed"] = threads["reference"]
    formal = args.timing_mode == "formal"
    md_warmup = 80 if formal else 5
    common = [
        'plugin load "${plugin}"',
        "units metal",
        "atom_style atomic",
        "newton on",
        'read_data "${data}"',
    ]
    common += [f"mass {i} {mass:.17g}" for i, mass in enumerate(args.masses, 1)]
    common += [
        f"pair_style mlip/gpudirect device {args.backend.lower()} precision PRECISION gpu_id {args.gpu_id} model_specialization yes OPTIONS",
        'pair_coeff * * "${model}" ' + " ".join(args.elements),
        "neighbor 1.0 bin",
        "neigh_modify every 1 delay 0 check yes",
    ]
    static = common + [
        "thermo ${frequency}",
        "thermo_style custom step pe pxx pyy pzz",
        "run 5",
        "reset_timestep 0",
        "run ${steps}",
    ]
    nve = common + [
        "velocity all create 50 927451 mom yes rot no dist gaussian",
        "timestep 0.000001",
        "fix 1 all nve",
        "thermo 10",
        "thermo_style custom step pe etotal pxx pyy pzz pxy pxz pyz",
        "thermo_modify format float %.17g",
        "compute e all pe/atom",
        "compute v all stress/atom NULL pair",
        'dump d all custom 1 "${dump}" id type x y z fx fy fz c_e c_v[1] c_v[2] c_v[3] c_v[4] c_v[5] c_v[6]',
        "dump_modify d sort id format float %.17g",
        "run 100",
    ]
    if frozen:
        # Compare pair pressure with the independently summed per-atom virial.
        # The kinetic contribution is outside both reductions.
        nve.insert(len(common), "compute pvir all pressure NULL pair")
        nve = [
            line.replace("pxx pyy pzz pxy pxz pyz", " ".join(f"c_pvir[{i}]" for i in range(1, 7)))
            for line in nve
        ]
    mixed = [
        line.replace("compute e all pe/atom", "variable e atom 0.0").replace("c_e ", "v_e ")
        for line in nve
    ]
    motion = [
        "velocity all create 300 927451 mom yes rot no dist gaussian",
        f"timestep {args.md_timestep:.17g}",
        "fix integrate all nve",
    ]
    moving = (
        common
        + motion
        + [
            f"neighbor {args.md_skin:.17g} bin",
            "thermo ${frequency}",
            "thermo_style custom step pe pxx pyy pzz",
            f"run {md_warmup}",
            "reset_timestep 0",
            "run ${steps}",
        ]
    )
    decks = {"static": static, "moving": moving, "nve": nve, "mixed": mixed}
    if args.stability_data:
        if not frozen:
            parser.error("--stability-data requires mixed precision or an MTP-M head")
        for steps in (10000, 20000):
            decks[f"drift_{steps}"] = common + [
                "velocity all create 300 781239 mom yes rot no dist gaussian",
                f"timestep {10 / steps:.17g}",
                "fix integrate all nve",
                "thermo 100",
                "thermo_style custom step time pe ke etotal",
                "thermo_modify format float %.17g",
                f"run {steps}",
            ]
    if frozen:
        snapshots = literal_path(args.output / "coordinates.dump")
        decks["coordinates"] = (
            common
            + motion
            + [
                f"neighbor {args.md_skin:.17g} bin",
                f'dump coord all custom 10 "{snapshots}" id x y z',
                "dump_modify coord sort id format float %.17g",
                "run 100",
            ]
        )
        fields = " ".join(f"c_pvir[{i}]" for i in range(1, 7))
        sites = "c_e " + " ".join(f"c_v[{i}]" for i in range(1, 7))
        for case in ("full_site", "snapshot_force", "snapshot_global", "snapshot_site"):
            site = case.endswith("_site")
            force_only = case.endswith("_force")
            rows = common + ["thermo 1", "variable zero equal 0", "variable unused atom 0"]
            if site:
                rows += ["compute e all pe/atom", "compute v all stress/atom NULL pair"]
            if not force_only:
                rows += ["compute pvir all pressure NULL pair"]
            thermo = " ".join(["v_zero"] * 8) if force_only else "pe etotal " + fields
            rows += [
                "thermo_style custom step " + thermo,
                "thermo_modify format float %.17g",
                'dump d all custom 1 "${dump}" id type x y z fx fy fz '
                + (sites if site else " ".join(["v_unused"] * 7)),
                "dump_modify d sort id format float %.17g",
                "run 0" if case == "full_site" else f'rerun "{snapshots}" dump x y z box yes',
            ]
            decks[case] = rows
    labels = ["baseline", "candidate"] + (["reference"] if frozen else [])
    if original_mixed:
        labels.append("original_mixed")
    for label in labels:
        for name, lines in decks.items():
            if threads[label] == 4:
                lines = [lines[0], "package omp 4 neigh yes", "suffix omp", *lines[1:]]
            text = "\n".join(lines).replace("OPTIONS", getattr(args, label + "_options"))
            text = text.replace("PRECISION", "fp64" if label == "reference" else args.precision)
            paths = {
                "plugin": getattr(args, label),
                "model": args.model,
                "data": args.validation_data if name in ("nve", "mixed") else args.data,
                "dump": args.output / f"{name}-{label}.dump",
            }
            for key, path in paths.items():
                if key == "data" and name.startswith("drift_"):
                    path = args.stability_data
                text = text.replace("${" + key + "}", literal_path(path))
            (args.output / f"in.{name}-{label}").write_text(text + "\n")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    plugins = {"baseline": args.baseline.resolve(), "candidate": args.candidate.resolve()}
    commands = []

    def run(label, name, logfile, variables, sample_memory=False):
        command = [str(args.mpi_launcher), "-np", "1"] if args.mpi_launcher else []
        command += [
            str(executables[label].resolve()),
            "-in",
            str(args.output.resolve() / f"in.{name}-{label}"),
            "-screen",
            "none",
            "-log",
            str(logfile.resolve()),
        ]
        for key, value in variables.items():
            command += ["-var", key, str(value)]
        commands.append(command)
        (args.output / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
        run_env = dict(env, OMP_NUM_THREADS=str(threads[label]))
        if threads[label] > 1:
            run_env.setdefault("OMP_PLACES", "cores")
            run_env.setdefault("OMP_PROC_BIND", "spread")
        if sample_memory:
            return process_peak(command, run_env, args.backend)
        if formal and name in ("static", "moving"):
            with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR") or None) as tmp:
                local_log = Path(tmp) / "timing.log"
                timed = command.copy()
                timed[timed.index("-log") + 1] = str(local_log)
                try:
                    subprocess.run(timed, env=run_env, check=True, timeout=1800)
                finally:
                    if local_log.exists():
                        shutil.copyfile(local_log, logfile)
        else:
            subprocess.run(command, env=run_env, check=True, timeout=1800)

    report = {
        "sha256": {
            name: sha256(getattr(args, name))
            for name in ("lammps", "baseline", "candidate", "model", "data", "validation_data")
        },
        "timings_ms_per_step": {},
        "time_reduction_percent": {},
        "pair_options": {label: getattr(args, label + "_options") for label in plugins},
        "gpu_id": args.gpu_id,
        "timing_mode": args.timing_mode,
        "runtime": {
            label: {
                "lammps": str(executables[label].resolve()),
                "lammps_sha256": sha256(executables[label]),
                "neighbor_threads": n,
            }
            for label, n in threads.items()
            if label in plugins or frozen
        },
        "backend": args.backend,
        "precision": args.precision,
        "head": args.head,
        "moving": {
            "timestep_ps": args.md_timestep,
            "neighbor_skin_angstrom": args.md_skin,
            "temperature_K": 300,
        },
        "tracked_device_bytes": {},
    }

    def save():
        (args.output / "result.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )

    def bind_device(logtext, require=False):
        device = process_device(logtext)
        current = report.get("device")
        if require and not current and not device and args.device_probe:
            device = json.loads(
                subprocess.check_output([args.device_probe.resolve()], text=True, timeout=30)
            )
            device["source"] = "allocation probe"
        if require and not current and not device:
            # Earlier instrumented plugins recorded dispatch without device properties.
            # Query the same process-visible ordinal once in this scheduler allocation.
            with tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "device.cpp"
                binary = Path(tmp) / "device"
                source.write_text(device_probe_source(args.backend, args.gpu_id))
                compiler = "nvcc" if args.backend == "CUDA" else "hipcc"
                subprocess.run(
                    [compiler, "-std=c++17", source, "-o", binary], check=True, timeout=120
                )
                device = json.loads(subprocess.check_output([binary], text=True, timeout=30))
                device["source"] = "allocation probe"
        if not device:
            return current
        if current and any(current[k] != device[k] for k in ("architecture", "name")):
            raise ValueError("Different devices used for one comparison")
        if (
            "identity" in device
            and current
            and current.get("identity", device["identity"]) != device["identity"]
        ):
            raise ValueError("Physical GPU changed between compared processes")
        if "identity" in device:
            device["source"] = "LAMMPS process"
        report["device"] = {**(current or {}), **device}
        return report["device"]

    def paths(case, left, right):
        return tuple(
            args.output / f"{case}-{label}.{suffix}"
            for suffix in ("dump", "log")
            for label in (left, right)
        )

    def execute(case, labels):
        for label in labels:
            log = args.output / f"{case}-{label}.log"
            run(label, case, log, {})
            if args.head and label in plugins:
                try:
                    logtext = log.read_text()
                    bind_device(logtext)
                    hit = head_evidence(
                        logtext,
                        args.head,
                        args.precision,
                        getattr(args, label + "_head_path"),
                        case == "snapshot_force",
                    )
                except ValueError as error:
                    report.setdefault("path_failures", []).append(
                        dict(case=case, label=label, reason=str(error))
                    )
                    save()
                    raise
                report.setdefault("head_execution", {}).setdefault(case, {})[label] = hit
            if args.require_aot and label == "candidate":
                launches = re.findall(r"; AOT launches: graph (\d+)", log.read_text())
                if not any(int(value) > 0 for value in launches):
                    raise ValueError(f"{case}: candidate did not execute the AOT graph")

    def check_original_mixed(case, *steps):
        execute(case, ["original_mixed"])
        for label in plugins:
            check = compare_outputs(*paths(case, "original_mixed", label), *steps)
            report.setdefault("original_mixed_strict", {}).setdefault(case, {})[label] = check
            save()
            if not check["passed"]:
                raise SystemExit(f"{case}/{label}: strict frozen mixed regression")

    if original_mixed:
        report["sha256"]["original_mixed"] = sha256(args.original_mixed)
        report["pair_options"]["original_mixed"] = args.original_mixed_options

    for name in ("nve", "mixed"):
        execute(name, plugins)
        strict = compare_outputs(*paths(name, "baseline", "candidate"))
        report.setdefault("strict_validation", {})[name] = strict
        report["validation" if name == "nve" else "mixed_validation"] = strict
        save()
        if not strict["passed"]:
            raise SystemExit(f"{name}: new same-precision regression")
        if original_mixed:
            check_original_mixed(name)

    if args.head:
        bind_device("", require=True)
    if frozen:
        report["sha256"]["reference"] = sha256(args.reference)
        report["pair_options"]["reference"] = args.reference_options
        execute("coordinates", ["reference"])
        report["snapshot_data_sha256"] = report["sha256"]["data"]
        report["sha256"]["coordinates"] = sha256(args.output / "coordinates.dump")
        references = report["frozen_validation"] = {}
        for case in ("full_site", "snapshot_force", "snapshot_global", "snapshot_site"):
            steps = [0] if case == "full_site" else range(0, 101, 10)
            execute(case, ["baseline", "candidate", "reference"])
            strict = compare_outputs(*paths(case, "baseline", "candidate"), steps, steps)
            report["strict_validation"][case] = strict
            save()
            if not strict["passed"]:
                raise SystemExit(f"{case}: new same-precision regression")
            if original_mixed:
                check_original_mixed(case, steps, steps)
            if args.precision == "fp64":
                for label in plugins:
                    reference_strict = compare_outputs(
                        *paths(case, "reference", label), steps, steps
                    )
                    report.setdefault("fp64_reference_strict", {}).setdefault(case, {})[label] = (
                        reference_strict
                    )
                    save()
                    if not reference_strict["passed"]:
                        raise SystemExit(f"{case}/{label}: strict frozen FP64 regression")
            coverage = case.split("_")[-1]
            references[case] = {
                label: compare_precision_outputs(
                    *paths(case, "reference", label),
                    steps=steps,
                    thermo_steps=steps,
                    output=coverage,
                )
                for label in plugins
            }
        report["atoms"] = references["full_site"]["baseline"]["atom_counts"][0]
        if any(
            check["atom_counts"] != [report["atoms"]]
            for path_results in references.values()
            for check in path_results.values()
        ):
            raise ValueError("Frozen trajectory atom count differs from the full-system run 0")
        report["policy_version"] = MIXED_POLICY_VERSION
        report["accuracy"] = implementation_verdict(references)
        save()
        if report["accuracy"]["introduced"]:
            raise SystemExit("Candidate introduces a new FP64-reference failure")
    if args.stability_data:
        report["sha256"]["stability_data"] = sha256(args.stability_data)
        report["drift"] = {}
        for count in (10000, 20000):
            name = f"drift_{count}"
            row = {"failures": {}, "dangerous_builds": {}}
            for label in ("reference", "candidate"):
                try:
                    execute(name, (label,))
                    log = (args.output / f"{name}-{label}.log").read_text()
                    row[label], row["dangerous_builds"][label] = drift_observation(log, count)
                    if row["dangerous_builds"][label] and not args.head:
                        raise ValueError(f"Dangerous builds in {name}/{label}")
                except (ValueError, OSError, subprocess.SubprocessError) as error:
                    if not args.head or report.get("path_failures"):
                        raise
                    row[label] = None
                    log_file = args.output / f"{name}-{label}.log"
                    messages = (
                        re.findall(r"^ERROR: .+$", log_file.read_text(), re.MULTILINE)
                        if log_file.is_file()
                        else []
                    )
                    row["failures"][label] = messages[-1] if messages else str(error)
            reference = row["reference"]
            row["limit"] = drift_limit(reference) if reference is not None else None
            row["reference_stable"] = (
                reference is not None
                and reference <= 1e-4
                and row["dangerous_builds"].get("reference") == 0
            )
            row["passed"] = (
                not row["failures"]
                and not any(row["dangerous_builds"].values())
                and row["candidate"] <= row["limit"]
                and (not args.head or row["reference_stable"])
            )
            report["drift"][name] = row
            save()
        report["stability_passed"] = all(row["passed"] for row in report["drift"].values())
        save()
    if not args.validate_only:
        for workload in ("static", "moving"):
            results = report.setdefault("workloads", {}).setdefault(workload, {})
            for frequency in (args.thermo,) if args.thermo else (1000, 1):
                steps = 300 if frequency == 1000 else 150
                warmup = 5
                if workload == "moving":
                    warmup = md_warmup
                    if formal:
                        steps = 400
                samples = {label: [] for label in plugins}
                rebuilds = {label: [] for label in plugins}
                runs = []
                for repeat in range(args.repeats):
                    order = pair_order(repeat, args.first_in_pair)
                    for label in order:
                        log = args.output / f"{workload}-{frequency}-{repeat}-{label}.log"
                        run(label, workload, log, {"frequency": frequency, "steps": steps})
                        logtext = log.read_text()
                        require_aot = (
                            args.require_aot if label == "candidate" else args.require_baseline_aot
                        )
                        sample = timing_sample(
                            logtext,
                            warmup,
                            steps,
                            threads[label],
                            workload == "moving",
                            require_aot,
                        )
                        if args.head:
                            try:
                                sample["device"] = bind_device(logtext)
                                sample["head_execution"] = head_evidence(
                                    logtext,
                                    args.head,
                                    args.precision,
                                    getattr(args, label + "_head_path"),
                                )
                                counts = measured_head_counts(
                                    logtext,
                                    warmup,
                                    steps,
                                    args.head,
                                    getattr(args, label + "_head_path"),
                                )
                                if counts is not None:
                                    sample["measured_head_calls"] = counts
                            except ValueError as error:
                                report.setdefault("path_failures", []).append(
                                    dict(log=log.name, label=label, reason=str(error))
                                )
                                save()
                                raise
                        if report.setdefault("atoms", sample["atoms"]) != sample["atoms"]:
                            raise ValueError("Timing and validation atom counts differ")
                        if workload == "moving":
                            rebuilds[label].append(sample["neighbor_builds"])
                        samples[label].append(sample["ms_per_step"])
                        sample["tracked_device_bytes"] = allocated_bytes(log)
                        runs.append(dict(sample, pair=repeat + 1, label=label, log=log.name))
                        report["tracked_device_bytes"][label] = max(
                            report["tracked_device_bytes"].get(label, 0),
                            sample["tracked_device_bytes"],
                        )
                result = {
                    "samples": samples,
                    "first_in_pair": [
                        pair_order(i, args.first_in_pair)[0] for i in range(args.repeats)
                    ],
                    "warmup": warmup,
                    "steps": steps,
                    "runs": runs,
                    "paired_reduction_percent": [
                        100 * (1 - b / a) for a, b in zip(samples["baseline"], samples["candidate"])
                    ],
                    "neighbor_builds": rebuilds,
                    "reduction_percent": 100
                    * (
                        1
                        - statistics.median(samples["candidate"])
                        / statistics.median(samples["baseline"])
                    ),
                }
                results[str(frequency)] = result
                if workload == "moving":
                    report["timings_ms_per_step"][str(frequency)] = samples
                    report["time_reduction_percent"][str(frequency)] = result["reduction_percent"]
                save()
        if args.memory_sample:
            peak_by_thermo = report["process_memory_by_thermo"] = {}
            peak_loads = (1000, 1) if formal and not args.thermo else (args.thermo or 1,)
            for frequency in peak_loads:
                peaks = peak_by_thermo[str(frequency)] = {}
                for label in plugins:
                    filename = (
                        f"peak-{label}.log"
                        if frequency == (args.thermo or 1)
                        else f"peak-{frequency}-{label}.log"
                    )
                    peaks[label] = run(
                        label,
                        "moving",
                        args.output / filename,
                        {"steps": 400 if formal else 750, "frequency": frequency},
                        sample_memory=True,
                    )
                report["process_memory"] = peaks
                save()
    save()
    print(json.dumps(report.get("accuracy", report["validation"]), indent=2))


if __name__ == "__main__":
    main()
