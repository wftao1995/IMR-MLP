#!/usr/bin/env python3
"""Compare two classic-MTP plugins on the same short, reproducible NVE run.

Set MPI rank binding with the launcher passed to --mpiexec. Timings include the
LAMMPS integrator and communication, but exclude initial configuration loading.
"""

import argparse
import json
import math
import os
import re
import shlex
import statistics
import subprocess
from pathlib import Path

from run_cpu_benchmark import command_input, differences, quoted, read_dump, read_global


def read_trajectory(path):
    lines = path.read_text().splitlines()
    frames = []
    for index, line in enumerate(lines):
        if line.startswith("ITEM: ATOMS "):
            count = int(lines[index - 5])
            rows = [[float(x) for x in row.split()] for row in lines[index + 1 : index + 1 + count]]
            if len(rows) != count or any(
                len(row) != 15 or not all(map(math.isfinite, row)) for row in rows
            ):
                raise ValueError(f"Invalid trajectory frame in {path}")
            frames.append(rows)
    if len(frames) != 2:
        raise ValueError(f"Expected initial and final trajectory frames in {path}")
    return frames


def compare_frame(reference, candidate, *, atol=1e-8, rtol=1e-10):
    if len(reference) != len(candidate):
        raise ValueError("Trajectory atom counts differ")
    if any(a[:2] != b[:2] for a, b in zip(reference, candidate)):
        raise ValueError("Trajectory atom IDs/types differ")
    xyz = [(a[i], b[i]) for a, b in zip(reference, candidate) for i in range(2, 5)]
    maximum = max(abs(a - b) for a, b in xyz)
    norm = math.sqrt(sum(a * a for a, _ in xyz))
    relative = math.sqrt(sum((a - b) ** 2 for a, b in xyz)) / max(norm, 1e-300)
    if maximum > max(1e-7, atol) and relative > rtol:
        raise ValueError(f"Position mismatch: max={maximum}, rel_l2={relative}")
    # The shared comparator expects id, type, force, energy and six virials.
    rest = differences(
        [row[:2] + row[5:] for row in reference],
        [row[:2] + row[5:] for row in candidate],
        atol=atol,
        rtol=rtol,
    )
    return {"position": {"max_abs": maximum, "relative_l2": relative}, **rest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lmp", "baseline", "candidate", "model", "data", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--elements", nargs="+", required=True, help="labels in LAMMPS atom-type order"
    )
    parser.add_argument(
        "--mapping", type=int, nargs="+", help="model species indices in LAMMPS type order"
    )
    parser.add_argument("--ranks", type=int, default=16)
    parser.add_argument("--mpiexec", default="mpirun")
    parser.add_argument("--replicate", type=int, nargs=3, default=[1, 1, 1])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--validation-steps", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timestep", type=float, default=0.0001, help="ps with metal units")
    parser.add_argument("--expect-batch", type=int, choices=(2, 4, 8, 16))
    parser.add_argument("--expect-generated", action="store_true")
    parser.add_argument("--expect-fp32-graph", action="store_true")
    parser.add_argument(
        "--atol", type=float, default=1e-8, help="absolute tolerance in native units"
    )
    parser.add_argument("--rtol", type=float, default=1e-10, help="relative L2 tolerance")
    args = parser.parse_args()
    if args.mapping is not None and (
        len(args.mapping) != len(args.elements) or min(args.mapping) < 0
    ):
        parser.error("Mapping must contain one nonnegative species index per LAMMPS atom type")
    if (
        min(
            args.ranks,
            args.warmup,
            args.steps,
            args.validation_steps,
            args.repeats,
            *args.replicate,
        )
        < 1
        or not math.isfinite(args.timestep)
        or args.timestep <= 0
    ):
        parser.error("Ranks, step counts, replication and timestep must be positive")
    if not all(math.isfinite(x) and x >= 0 for x in (args.atol, args.rtol)):
        parser.error("Tolerances must be finite and nonnegative")
    for name in ("lmp", "baseline", "candidate", "model", "data"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MTP_OPT_LAB_TRACE="1"
    )
    launch = shlex.split(args.mpiexec) + ["-n", str(args.ranks)]
    replicate = "replicate " + " ".join(map(str, args.replicate)) + "\n"

    def execute(text, stem, candidate=False):
        inp = args.output / f"{stem}.in"
        inp.write_text(text)
        command = [*launch, str(args.lmp), "-log", "none", "-in", str(inp)]
        run = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=args.output,
            env=env,
            check=False,
        )
        (args.output / f"{stem}.log").write_text(run.stdout)
        if run.returncode:
            raise RuntimeError(f"{stem} failed ({run.returncode}); see its log")
        if "Loading plugin" not in run.stdout:
            raise RuntimeError(f"{stem} did not load its plugin")
        if candidate and args.expect_batch:
            marker = f"MTP_OPT_LAB_BATCH_WIDTH={args.expect_batch}"
            if marker not in run.stdout:
                raise RuntimeError(f"{stem} did not report {marker}")
        if candidate and args.expect_generated and "MTP_OPT_LAB_BASIC=generated" not in run.stdout:
            raise RuntimeError(f"{stem} did not use the generated basic kernel")
        if (
            candidate
            and args.expect_fp32_graph
            and "MTP_OPT_LAB_GRAPH_PRECISION=fp32" not in run.stdout
        ):
            raise RuntimeError(f"{stem} did not use the FP32 graph")
        return run.stdout

    def input_for(plugin, dump=None):
        text = command_input(
            plugin, args.model, args.data, args.elements, dump=dump, steps=1, mapping=args.mapping
        )
        read_line = f"read_data {quoted(args.data)}\n"
        return text.replace(read_line, read_line + replicate, 1)

    def common(plugin):
        return (
            input_for(plugin).split("\nthermo_style ", 1)[0]
            + "\n"
            + "\n".join(
                [
                    "velocity all create 300.0 4928459 mom yes rot yes dist gaussian loop geom",
                    "fix integrator all nve",
                    f"timestep {args.timestep:.17g}",
                    "",
                ]
            )
        )

    snapshots, trajectories = {}, {}
    for label, plugin in (("baseline", args.baseline), ("candidate", args.candidate)):
        dump = args.output / f"{label}-snapshot.dump"
        output = execute(input_for(plugin, dump), f"{label}-snapshot", label == "candidate")
        snapshots[label] = read_dump(dump), read_global(output)
        dump = args.output / f"{label}-trajectory.dump"
        trajectory = common(plugin) + "\n".join(
            [
                "compute se all pe/atom",
                "compute sw all stress/atom NULL virial",
                f"thermo {args.validation_steps}",
                "thermo_style custom step etotal pe",
                "thermo_modify format float %.17g",
                f"dump out all custom {args.validation_steps} {quoted(dump)} id type xu yu zu "
                "fx fy fz c_se " + " ".join(f"c_sw[{k}]" for k in range(1, 7)),
                "dump_modify out sort id format float %.17g",
                f"run {args.validation_steps}",
                "",
            ]
        )
        execute(trajectory, f"{label}-trajectory", label == "candidate")
        trajectories[label] = read_trajectory(dump)
    checks = differences(
        snapshots["baseline"][0], snapshots["candidate"][0], atol=args.atol, rtol=args.rtol
    )
    glob_a, glob_b = snapshots["baseline"][1], snapshots["candidate"][1]
    global_error = max(abs(a - b) for a, b in zip(glob_a, glob_b))
    energy_error = abs(glob_a[0] - glob_b[0])
    pressure_error = max(abs(a - b) for a, b in zip(glob_a[1:], glob_b[1:]))
    if energy_error > args.atol and energy_error / max(1.0, abs(glob_a[0])) > args.rtol:
        raise ValueError(f"Global energy mismatch: {energy_error}")
    if (
        pressure_error > args.atol
        and pressure_error / max(1.0, *(abs(x) for x in glob_a[1:])) > args.rtol
    ):
        raise ValueError(f"Global pressure mismatch: {pressure_error}")
    checks["global_max_abs"] = global_error
    checks["global_energy_abs"] = energy_error
    checks["global_pressure_max_abs"] = pressure_error
    checks["trajectory_initial"] = compare_frame(
        trajectories["baseline"][0], trajectories["candidate"][0], atol=args.atol, rtol=args.rtol
    )
    checks["trajectory_final"] = compare_frame(
        trajectories["baseline"][1], trajectories["candidate"][1], atol=args.atol, rtol=args.rtol
    )

    timings = {"baseline": [], "candidate": []}
    rebuilds = {"baseline": [], "candidate": []}
    for repeat in range(args.repeats):
        order = [("baseline", args.baseline), ("candidate", args.candidate)]
        if repeat % 2:
            order.reverse()
        for label, plugin in order:
            text = common(plugin) + "\n".join(
                [
                    "thermo 1000000",
                    "thermo_style custom step pe pxx pyy pzz pxy pxz pyz",
                    f"run {args.warmup} post no",
                    f"run {args.steps}",
                    "",
                ]
            )
            output = execute(text, f"{label}-timing-{repeat}", label == "candidate")
            times = re.findall(r"Loop time of\s+([0-9.eE+-]+).*?for\s+(\d+)\s+steps", output)
            if len(times) != 2 or int(times[-1][1]) != args.steps:
                raise ValueError(f"Could not read timing from {label} run {repeat}")
            timings[label].append(float(times[-1][0]) / args.steps)
            found = re.findall(r"Neighbor list builds\s*=\s*(\d+)", output)
            rebuilds[label].append(int(found[-1]) if found else None)
    ratios = [a / b for a, b in zip(timings["baseline"], timings["candidate"])]
    results = {
        "settings": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "atoms": len(snapshots["baseline"][0]),
        "checks": checks,
        "seconds_per_step": timings,
        "neighbor_rebuilds": rebuilds,
        "paired_speedup": ratios,
    }
    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(
        f"atoms={results['atoms']} ranks={args.ranks} "
        f"baseline_ms={statistics.median(timings['baseline']) * 1000:.3f} "
        f"candidate_ms={statistics.median(timings['candidate']) * 1000:.3f} "
        f"paired_speedup={statistics.median(ratios):.3f}x"
    )


if __name__ == "__main__":
    main()
