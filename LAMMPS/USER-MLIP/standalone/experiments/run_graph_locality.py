#!/usr/bin/env python3
"""Compare equivalent moment-index layouts using the same LAMMPS plugin."""

import argparse
import json
import os
import re
import statistics
import subprocess
from pathlib import Path

from run_cpu_benchmark import command_input, differences, read_dump, read_global


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", type=Path, required=True)
    parser.add_argument("--plugin", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--elements", nargs="+", required=True)
    parser.add_argument("--model", action="append", required=True, help="name=/absolute/path.mtp")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    models = {}
    for value in args.model:
        name, path = value.split("=", 1)
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name in models:
            raise ValueError("Invalid or duplicate model label")
        models[name] = Path(path)
    if "original" not in models or len(models) < 2:
        raise ValueError("Supply original and at least one equivalent layout")
    args.output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    cpu = min(os.sched_getaffinity(0))

    def execute(text, stem):
        path = args.output / f"{stem}.in"
        path.write_text(text)
        result = subprocess.run(
            [
                "taskset",
                "-c",
                str(cpu),
                str(args.lmp.resolve()),
                "-log",
                "none",
                "-in",
                str(path.resolve()),
            ],
            cwd=args.output,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        (args.output / f"{stem}.log").write_text(result.stdout)
        if result.returncode:
            raise RuntimeError(f"{stem} failed; see its log")
        return result.stdout

    reference, global_reference, checks = None, None, {}
    for name, model in models.items():
        dump = args.output / f"{name}.dump"
        output = execute(
            command_input(args.plugin, model, args.data, args.elements, dump=dump), name + "-check"
        )
        values, global_values = read_dump(dump), read_global(output)
        if name == "original":
            reference, global_reference = values, global_values
        elif reference is None:
            raise ValueError("The original model must be listed first")
        else:
            checks[name] = differences(reference, values)
            delta = max(abs(a - b) for a, b in zip(global_reference, global_values))
            scale = max(1.0, *(abs(x) for x in global_reference))
            if delta > 1e-8 and delta / scale > 1e-10:
                raise ValueError(f"Global output mismatch for {name}: {delta}")
            checks[name]["global_max_abs"] = delta
    times = {name: [] for name in models}
    for repeat in range(args.repeats):
        order = list(models) if repeat % 2 == 0 else list(reversed(models))
        for name in order:
            output = execute(
                command_input(
                    args.plugin, models[name], args.data, args.elements, steps=args.steps
                ),
                f"{name}-{repeat}",
            )
            matches = re.findall(r"Loop time of\s+([0-9.eE+-]+).*?for\s+(\d+)\s+steps", output)
            if len(matches) != 2 or int(matches[-1][1]) != args.steps:
                raise ValueError("Cannot parse LAMMPS timings")
            if not re.search(r"Neighbor list builds\s*=\s*0", output):
                raise ValueError("Unexpected neighbor rebuild")
            times[name].append(float(matches[-1][0]) / args.steps)
    ratios = {
        name: [times["original"][i] / time for i, time in enumerate(values)]
        for name, values in times.items()
        if name != "original"
    }
    result = {
        "cpu": cpu,
        "steps": args.steps,
        "repeats": args.repeats,
        "checks": checks,
        "seconds_per_step": times,
        "paired_speedup": ratios,
    }
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, values in ratios.items():
        print(
            f"{name}: original/layout={statistics.median(values):.4f} "
            f"range=[{min(values):.4f},{max(values):.4f}]",
            flush=True,
        )


if __name__ == "__main__":
    main()
