#!/usr/bin/env python3
"""Paired, fixed-coordinate LAMMPS CPU experiment for classic MTP models.

Performance and numerical checks are separate.  The input corpus is private
and supplied through a manifest; no potentials or structures are published.
"""

import argparse
import json
import math
import os
import re
import statistics
import subprocess
from pathlib import Path


def quoted(path):
    value = str(Path(path).resolve())
    if '"' in value or "\n" in value:
        raise ValueError("Paths containing quotes or newlines are unsupported")
    return f'"{value}"'


def command_input(plugin, model, data, elements, *, dump=None, steps=None, mapping=None):
    if mapping is None:
        mapping = range(len(elements))
    mapping = " ".join(str(i) for i in mapping)
    result = [
        f"plugin load {quoted(plugin)}",
        "units metal",
        "atom_style atomic",
        "boundary p p p",
        f"read_data {quoted(data)}",
        f"pair_style mlip/opt {quoted(model)} {mapping}",
        "pair_coeff * *",
        "neighbor 2.0 bin",
        "neigh_modify every 1 delay 0 check yes",
        "thermo_style custom step pe pxx pyy pzz pxy pxz pyz",
        "thermo_modify format float %.17g",
    ]
    if dump is not None:
        result.extend(
            [
                "compute site_energy all pe/atom",
                "compute site_virial all stress/atom NULL virial",
                f"dump output all custom 1 {quoted(dump)} id type fx fy fz c_site_energy "
                + " ".join(f"c_site_virial[{i}]" for i in range(1, 7)),
                "dump_modify output sort id format float %.17g",
                "thermo 1",
                "run 0",
            ]
        )
    else:
        result.extend(["thermo 10000000", "run 2 post no", f"run {steps}"])
    return "\n".join(result) + "\n"


def read_dump(path):
    lines = path.read_text().splitlines()
    count = int(lines[lines.index("ITEM: NUMBER OF ATOMS") + 1])
    start = next(i for i, line in enumerate(lines) if line.startswith("ITEM: ATOMS ")) + 1
    rows = [[float(item) for item in line.split()] for line in lines[start : start + count]]
    if len(rows) != count or any(
        len(row) != 12 or not all(map(math.isfinite, row)) for row in rows
    ):
        raise ValueError(f"Invalid atom dump {path}")
    return rows


def read_global(output):
    lines = output.splitlines()
    headers = [i for i, line in enumerate(lines) if line.split()[:2] == ["Step", "PotEng"]]
    if not headers:
        raise ValueError("Missing LAMMPS global E/virial output")
    for line in lines[headers[-1] + 1 :]:
        fields = line.split()
        if len(fields) == 8 and fields[0] == "0":
            values = [float(x) for x in fields[1:]]
            if all(map(math.isfinite, values)):
                return values
    raise ValueError("Invalid LAMMPS global E/virial output")


def differences(reference, candidate, *, atol=1e-8, rtol=1e-10):
    if len(reference) != len(candidate):
        raise ValueError("Different output shapes")
    if any(row[:2] != other[:2] for row, other in zip(reference, candidate)):
        raise ValueError("Different atom IDs/types")
    result = {}
    for name, begin, end in (("force", 2, 5), ("site_energy", 5, 6), ("site_virial", 6, 12)):
        pairs = [(a[j], b[j]) for a, b in zip(reference, candidate) for j in range(begin, end)]
        maximum = max(abs(a - b) for a, b in pairs)
        reference_norm = math.sqrt(sum(a * a for a, _ in pairs))
        error_norm = math.sqrt(sum((a - b) ** 2 for a, b in pairs))
        relative = error_norm / max(reference_norm, 1e-300)
        if maximum > atol and relative > rtol:
            raise ValueError(f"{name} mismatch: max={maximum}, rel_l2={relative}")
        result[name] = {"max_abs": maximum, "relative_l2": relative}
    return result


def check_dispatch(name, variant, output, special_names, expected_widths):
    if variant in special_names and "MTP_OPT_LAB_BASIC=generated" not in output:
        raise RuntimeError(f"{name} {variant} did not use its generated kernel")
    if variant in expected_widths:
        marker = f"MTP_OPT_LAB_BATCH_WIDTH={expected_widths[variant]}"
        if marker not in output:
            raise RuntimeError(
                f"{name} {variant} did not use batch width {expected_widths[variant]}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--specializations", type=Path)
    parser.add_argument("--extra", action="append", default=[], metavar="NAME=PLUGIN")
    parser.add_argument("--extra-special", action="append", default=[], metavar="NAME=DIR")
    parser.add_argument("--expect-batch", action="append", default=[], metavar="NAME=WIDTH")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="*")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--min-steps", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--target-seconds", type=float, default=0.5)
    args = parser.parse_args()

    def named(entries):
        result = {}
        for entry in entries:
            name, separator, value = entry.partition("=")
            if not separator or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not value:
                parser.error(f"Expected NAME=VALUE, got {entry!r}")
            if name in result:
                parser.error(f"Duplicate name {name!r}")
            result[name] = value
        return result

    extras = named(args.extra)
    special_dirs = named(args.extra_special)
    expected_widths = named(args.expect_batch)
    names = ["baseline", "simd", "generated", *extras, *special_dirs]
    if len(names) != len(set(names)):
        parser.error("Variant names must be unique and not baseline, simd, or generated")
    if any(value not in ("2", "4", "8", "16") for value in expected_widths.values()):
        parser.error("Expected batch widths must be 2, 4, 8 or 16")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.corpus / "manifest.json").read_text())
    cases = [c for c in manifest["cases"] if not args.cases or c["name"] in args.cases]
    if not cases or (args.cases and len(cases) != len(args.cases)):
        raise ValueError("Unknown or empty case selection")
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env["MTP_OPT_LAB_TRACE"] = "1"
    affinity = sorted(os.sched_getaffinity(0))
    if not affinity:
        raise RuntimeError("No CPUs in the job affinity mask")
    cpu = affinity[0]
    env["MTP_CPU_LAB_PINNED_CPU"] = str(cpu)

    def execute(input_text, stem):
        input_path = args.output / f"{stem}.in"
        input_path.write_text(input_text)
        command = [
            "taskset",
            "-c",
            str(cpu),
            str(args.lmp.resolve()),
            "-log",
            "none",
            "-in",
            str(input_path.resolve()),
        ]
        run = subprocess.run(
            command,
            cwd=args.output,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        (args.output / f"{stem}.log").write_text(run.stdout)
        if run.returncode:
            raise RuntimeError(f"{stem} failed ({run.returncode}); see its log")
        if "Loading plugin" not in run.stdout:
            raise RuntimeError(f"{stem} did not load the plugin")
        return run.stdout

    results = {"schema": 1, "cpu": cpu, "affinity": affinity, "repeats": args.repeats, "cases": []}
    for case in cases:
        name = case["name"]
        model = args.corpus / case["model"]
        data = args.corpus / case["data"]
        variants = {"baseline": args.baseline, "simd": args.candidate}
        variants.update({key: Path(value) for key, value in extras.items()})
        special_names = set()
        if args.specializations and (args.specializations / f"{name}.so").exists():
            variants["generated"] = args.specializations / f"{name}.so"
            special_names.add("generated")
        for key, directory in special_dirs.items():
            plugin = Path(directory) / f"{name}.so"
            if not plugin.is_file():
                raise ValueError(f"Missing specialization {key} for {name}: {plugin}")
            variants[key] = plugin
            special_names.add(key)
        if not set(expected_widths).issubset(variants):
            raise ValueError(f"Expected batch variant missing for {name}")

        check = {}
        ref_dump = None
        ref_global = None
        for variant, plugin in variants.items():
            dump = args.output / f"{name}-{variant}.dump"
            output = execute(
                command_input(plugin, model, data, case["elements"], dump=dump),
                f"{name}-{variant}-check",
            )
            check_dispatch(name, variant, output, special_names, expected_widths)
            atom_values, global_values = read_dump(dump), read_global(output)
            if ref_dump is None:
                ref_dump, ref_global = atom_values, global_values
            else:
                check[variant] = differences(ref_dump, atom_values)
                diff = max(abs(a - b) for a, b in zip(ref_global, global_values))
                scale = max(1.0, *(abs(x) for x in ref_global))
                if diff > 1e-8 and diff / scale > 1e-10:
                    raise ValueError(f"{name} {variant} global mismatch {diff}")
                check[variant]["global_max_abs"] = diff
        pilot = execute(
            command_input(args.baseline, model, data, case["elements"], steps=3), f"{name}-pilot"
        )
        match = re.findall(r"Loop time of\s+([0-9.eE+-]+).*?for\s+(\d+)\s+steps", pilot)
        if len(match) != 2 or int(match[-1][1]) != 3:
            raise ValueError("Could not read pilot timing")
        per_step = float(match[-1][0]) / 3
        steps = max(args.min_steps, min(args.max_steps, round(args.target_seconds / per_step)))
        timings = {variant: [] for variant in variants}
        for repeat in range(args.repeats):
            order = list(variants) if repeat % 2 == 0 else list(reversed(variants))
            for variant in order:
                output = execute(
                    command_input(variants[variant], model, data, case["elements"], steps=steps),
                    f"{name}-{variant}-{repeat}",
                )
                check_dispatch(name, variant, output, special_names, expected_widths)
                match = re.findall(r"Loop time of\s+([0-9.eE+-]+).*?for\s+(\d+)\s+steps", output)
                if len(match) != 2 or int(match[-1][1]) != steps:
                    raise ValueError("Could not read timing")
                if not re.search(r"Neighbor list builds\s*=\s*0", output):
                    raise ValueError("Unexpected neighbor rebuild in fixed-geometry test")
                timings[variant].append(float(match[-1][0]) / steps)
        paired = {
            v: [timings["baseline"][i] / value for i, value in enumerate(values)]
            for v, values in timings.items()
            if v != "baseline"
        }
        record = {
            **case,
            "steps": steps,
            "correctness": check,
            "seconds_per_step": timings,
            "paired_baseline_speedup": paired,
        }
        results["cases"].append(record)
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        summary = " ".join(f"{v}={statistics.median(p):.3f}x" for v, p in paired.items())
        print(
            f"{name} atoms={case['atoms']} basic={case['basic']} products={case['products']} "
            f"nu={case['max_nu']} steps={steps} {summary}",
            flush=True,
        )


if __name__ == "__main__":
    main()
