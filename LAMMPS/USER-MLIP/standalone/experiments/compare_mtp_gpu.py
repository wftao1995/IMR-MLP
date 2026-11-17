#!/usr/bin/env python3
"""Paired LAMMPS timings and full E/F/virial output comparison for two plugins."""

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
from pathlib import Path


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


def frames(path):
    with path.open() as stream:
        while stream.readline():
            step = int(stream.readline())
            if not stream.readline().startswith("ITEM: NUMBER"):
                raise ValueError("Invalid dump header")
            count = int(stream.readline())
            for _ in range(5):
                stream.readline()
            rows = [[float(x) for x in stream.readline().split()] for _ in range(count)]
            yield step, rows


def thermos(path):
    result, enabled = [], False
    for line in path.read_text().splitlines():
        if line.strip().startswith("Step") and "PotEng" in line:
            enabled = True
        elif line.startswith("Loop time"):
            enabled = False
        elif enabled:
            fields = line.split()
            if len(fields) == 9 and fields[0].isdigit():
                result.append([float(x) for x in fields])
    return result


def compare_outputs(first, second, first_log, second_log):
    errors = {
        "position": 0.0,
        "force": 0.0,
        "site_energy": 0.0,
        "site_stress": 0.0,
        "energy": 0.0,
        "pressure": 0.0,
    }
    count = 0
    left_frames, right_frames = list(frames(first)), list(frames(second))
    if len(left_frames) != 101 or len(right_frames) != 101:
        raise ValueError("Expected all 101 NVE frames")
    for (ta, left), (tb, right) in zip(left_frames, right_frames):
        if ta != tb or len(left) != len(right):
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
                errors[label] = max(errors[label], *(abs(a[i] - b[i]) for i in indices))
    left_thermo, right_thermo = thermos(first_log), thermos(second_log)
    if len(left_thermo) != 11 or len(right_thermo) != 11:
        raise ValueError("Expected 11 thermo records")
    for a, b in zip(left_thermo, right_thermo):
        if a[0] != b[0] or not all(math.isfinite(x) for x in a + b):
            raise ValueError("Invalid thermo output")
        errors["energy"] = max(errors["energy"], *(abs(a[i] - b[i]) for i in (1, 2)))
        errors["pressure"] = max(errors["pressure"], *(abs(a[i] - b[i]) for i in range(3, 9)))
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
        "max_absolute_errors": errors,
        "limits": limits,
        "passed": all(errors[k] <= limits[k] for k in errors),
    }


def compare_precision_outputs(first, second, first_log, second_log, site_energy=True):
    """Check all frames with the existing unit-aware mixed-precision policy."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
    from precision_policy import dump_volume, metrics

    raw = compare_outputs(first, second, first_log, second_log)
    volume = dump_volume(first)
    left_thermo = {r[0]: r for r in thermos(first_log)}
    right_thermo = {r[0]: r for r in thermos(second_log)}
    maxima, checks, limits = {}, {}, {}
    for (step, left), (_, right) in zip(frames(first), frames(second)):
        # stress/atom is -virial * nktv2p in metal units. The frozen policy
        # expects forces in eV/A and virials in eV, including per-atom checks.
        atoms = [
            [[row[0], *row[5:9], *(-v / 1.6021765e6 for v in row[9:15])] for row in rows]
            for rows in (left, right)
        ]
        globals_ = [
            [
                thermo[step][1] if step in thermo else sum(r[4] for r in rows),
                *(
                    [v * volume / 1.6021765e6 for v in thermo[step][3:9]]
                    if step in thermo
                    else [sum(r[5 + k] for r in rows) for k in range(6)]
                ),
            ]
            for rows, thermo in zip(atoms, (left_thermo, right_thermo))
        ]
        result = metrics(*globals_, *atoms, "mixed", volume=volume)
        if not site_energy:
            # Force-only frames still have per-atom virials. Disable only the
            # unavailable site energy checks, not the per-atom virial gates.
            for key in ("site_energy", "site_energy_sum"):
                result["checks"].pop(key)
        limits = result["limits"]
        for key in limits:
            maxima[key] = max(maxima.get(key, 0.0), result[key])
        for key, passed in result["checks"].items():
            checks[key] = checks.get(key, True) and passed
    checks["position"] = raw["max_absolute_errors"]["position"] <= 1.0e-10
    return {
        "frames": raw["frames"],
        "precision": "mixed",
        "max_absolute_errors": raw["max_absolute_errors"],
        "max_metrics": maxima,
        "limits": limits,
        "checks": checks,
        "passed": all(checks.values()),
        "site_energy_checked": site_energy,
        "global_energy_records": len(left_thermo),
        "global_virial_records": len(left_thermo),
        "scope": "Short-trajectory implementation checks; not long-time dynamics certification",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lammps", "baseline", "candidate", "model", "data", "validation-data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--elements", nargs="+", required=True)
    parser.add_argument("--masses", nargs="+", type=float, required=True)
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
        help="Also require the unchanged FP64 absolute tolerances against the baseline in the same precision",
    )
    parser.add_argument(
        "--require-aot", action="store_true", help="Require a matching candidate AOT graph"
    )
    args = parser.parse_args()
    if (
        len(args.elements) != len(args.masses)
        or args.repeats < 1
        or args.gpu_id < 0
        or any(not math.isfinite(m) or m <= 0 for m in args.masses)
    ):
        parser.error(
            "Require matching elements/positive masses, positive repeats and nonnegative GPU id"
        )
    args.output.mkdir(parents=True, exist_ok=False)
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
    if args.precision == "mixed":
        # The policy compares pair virials in eV. Exclude the kinetic pressure
        # and check the independent global reduction against per-atom sums.
        nve.insert(len(common), "compute pvir all pressure NULL pair")
        nve = [
            line.replace("pxx pyy pzz pxy pxz pyz", " ".join(f"c_pvir[{i}]" for i in range(1, 7)))
            for line in nve
        ]
    mixed = [
        line.replace("compute e all pe/atom", "variable e atom 0.0").replace("c_e ", "v_e ")
        for line in nve
    ]
    for label in ("baseline", "candidate") + (("reference",) if args.precision == "mixed" else ()):
        for name, lines in (("static", static), ("nve", nve), ("mixed", mixed)):
            plugin_label = "baseline" if label == "reference" else label
            text = "\n".join(lines).replace("OPTIONS", getattr(args, plugin_label + "_options"))
            text = text.replace("PRECISION", "fp64" if label == "reference" else args.precision)
            paths = {
                "plugin": getattr(args, plugin_label),
                "model": args.model,
                "data": args.data if name == "static" else args.validation_data,
                "dump": args.output / f"{name}-{label}.dump",
            }
            for key, path in paths.items():
                text = text.replace("${" + key + "}", literal_path(path))
            (args.output / f"in.{name}-{label}").write_text(text + "\n")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    plugins = {"baseline": args.baseline.resolve(), "candidate": args.candidate.resolve()}
    commands = []

    def run(label, name, logfile, variables):
        command = [str(args.mpi_launcher), "-np", "1"] if args.mpi_launcher else []
        command += [
            str(args.lammps.resolve()),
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
        subprocess.run(command, env=env, check=True, timeout=600)

    report = {
        "sha256": {
            name: sha256(getattr(args, name))
            for name in ("lammps", "baseline", "candidate", "model", "data", "validation_data")
        },
        "timings_ms_per_step": {},
        "time_reduction_percent": {},
        "pair_options": {label: getattr(args, label + "_options") for label in plugins},
        "gpu_id": args.gpu_id,
        "backend": args.backend,
        "precision": args.precision,
        "tracked_device_bytes": {},
    }
    # Gate timings on full-energy and mixed-frequency trajectory checks. The
    # latter executes force-only pruning between energy steps; site stress is
    # still requested on every step. It intentionally has no site-energy check.
    for name in ("nve", "mixed"):
        for label in plugins:
            logfile = args.output / f"{name}-{label}.log"
            run(
                label,
                name,
                logfile,
                {},
            )
            if (
                args.require_aot
                and label == "candidate"
                and "AOT graph matched yes" not in logfile.read_text()
            ):
                raise ValueError(f"{label}: AOT header does not match the model")

        def compare(left, right, name=name):
            paths = (
                args.output / f"{name}-{left}.dump",
                args.output / f"{name}-{right}.dump",
                args.output / f"{name}-{left}.log",
                args.output / f"{name}-{right}.log",
            )
            if args.precision == "mixed":
                return compare_precision_outputs(*paths, site_energy=name == "nve")
            return compare_outputs(*paths)

        result = compare("baseline", "candidate")
        if args.strict_baseline:
            strict = compare_outputs(
                args.output / f"{name}-baseline.dump",
                args.output / f"{name}-candidate.dump",
                args.output / f"{name}-baseline.log",
                args.output / f"{name}-candidate.log",
            )
            report.setdefault("strict_validation", {})[name] = strict
        if args.precision == "mixed":
            run("reference", name, args.output / f"{name}-reference.log", {})
            references = report.setdefault("fp64_validation", {})
            for label in plugins:
                references[f"{name}_{label}"] = compare("reference", label)
        if name == "mixed":
            result["site_energy_checked"] = False
        report["validation" if name == "nve" else "mixed_validation"] = result
        (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        if args.strict_baseline and not strict["passed"]:
            raise SystemExit("Output differences exceed strict same-precision baseline limits")
        if not result["passed"]:
            raise SystemExit("Output differences exceed validation limits")
        if args.precision == "mixed" and not references[f"{name}_candidate"]["passed"]:
            raise SystemExit("Candidate mixed precision exceeds the frozen FP64-reference limits")
    if not args.validate_only:
        for frequency, steps in ((1000, 300), (1, 150)):
            samples = {"baseline": [], "candidate": []}
            for repeat in range(args.repeats):
                order = ("baseline", "candidate") if repeat % 2 == 0 else ("candidate", "baseline")
                for label in order:
                    logfile = args.output / f"{frequency}-{repeat}-{label}.log"
                    run(
                        label,
                        "static",
                        logfile,
                        {"frequency": frequency, "steps": steps},
                    )
                    loops = re.findall(
                        r"Loop time of ([0-9.eE+-]+) on .*? for (\d+) steps", logfile.read_text()
                    )
                    if len(loops) != 2 or int(loops[-1][1]) != steps:
                        raise ValueError("Unexpected timing log")
                    value = float(loops[-1][0]) * 1000 / steps
                    if not math.isfinite(value) or value <= 0:
                        raise ValueError("Nonpositive or nonfinite timing")
                    report["tracked_device_bytes"][label] = max(
                        report["tracked_device_bytes"].get(label, 0), allocated_bytes(logfile)
                    )
                    samples[label].append(value)
                    print(
                        f"frequency={frequency} repeat={repeat} {label} {value:.6f} ms/step",
                        flush=True,
                    )
            report["timings_ms_per_step"][str(frequency)] = samples
            baseline, candidate = (
                statistics.median(samples[label]) for label in ("baseline", "candidate")
            )
            report["time_reduction_percent"][str(frequency)] = (1 - candidate / baseline) * 100
            print(f"frequency={frequency} medians {baseline:.6f} -> {candidate:.6f}", flush=True)
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["validation"], indent=2), flush=True)
    if not report["validation"]["passed"]:
        raise SystemExit("Output differences exceed validation limits")


if __name__ == "__main__":
    main()
