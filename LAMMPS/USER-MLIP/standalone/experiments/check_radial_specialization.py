"""Compare two installed plugins on the same short NVE trajectory and radial model."""

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from run_regression import PRESSURE, dump_rows, thermo


def snapshot(path):
    return f"""compute e all pe/atom
compute s all stress/atom NULL pair
compute p all pressure NULL pair
thermo_style custom step vol pe c_p[*]
thermo_modify norm no format float %.17g
dump d all custom 1 "{path}" id fx fy fz c_e c_s[*]
dump_modify d sort id format float %.17g
run 0
undump d
thermo_style custom step pe
uncompute e
uncompute s
uncompute p
"""


def measure(args, label, repeat):
    directory = args.work / f"{label}-{repeat}"
    directory.mkdir(parents=True, exist_ok=True)
    plugin = getattr(args, label)
    style = (
        "mlip/opt"
        if args.backend == "cpu"
        else f"mlip/gpudirect device {args.backend} precision fp64 model_specialization yes"
    )
    script = f"""plugin load "{plugin}"
units metal
atom_style atomic
read_data "{args.data}"
pair_style {style}
pair_coeff * * "{args.model}" {' '.join(args.mapping)}
neighbor 1.0 bin
neigh_modify delay 0 every 1 check yes
velocity all create 20.0 87491 mom yes rot no dist gaussian
fix integrate all nve
timestep {args.timestep}
thermo {args.warmup + args.steps + 1}
"""
    script += snapshot("start.dump")
    script += f"run {args.warmup}\nrun {args.steps}\n"
    script += snapshot("end.dump")
    (directory / "in").write_text(script)
    with (directory / "log").open("w") as log:
        subprocess.run(
            [args.lmp, "-log", "none", "-in", "in"],
            cwd=directory,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            env=dict(os.environ, OMP_NUM_THREADS="1", MTP_OPT_LAB_TRACE="1", MTP_OPT_LAB_WORK="1"),
        )
    log = (directory / "log").read_text()
    loops = re.findall(r"Loop time of ([\d.eE+\-]+) on \d+ procs for (\d+) steps", log)
    if [int(steps) for _, steps in loops] != [0, args.warmup, args.steps, 0]:
        raise ValueError(f"Missing MD loop in {directory}")
    counts = {}
    if args.backend == "cpu":
        generated = "MTP_OPT_LAB_FORWARD=generated" in log
        if label == "reference" and generated:
            raise ValueError(f"Expected a generic CPU reference in {directory}")
        if label == "candidate":
            work = re.search(r"MTP_TUNER_WORK (\{[^\n]+\})", log)
            if not work:
                raise ValueError(f"Missing CPU work counters in {directory}")
            counters = json.loads(work[1])
            counts["tiled_neighbors"] = (
                counters["effective_neighbors"] - counters["forward_scalar_neighbors"]
            )
            if not generated or counts["tiled_neighbors"] <= 0:
                raise ValueError(f"Forward neighbor tiles were not used in {directory}")
    else:
        dispatch = re.search(r"AOT launches: graph (\d+),[^\n]*radial-direct (\d+)", log)
        if (
            not dispatch
            or int(dispatch[1]) == 0
            or (int(dispatch[2]) > 0) != (label == "candidate")
        ):
            raise ValueError(f"Unexpected graph or radial dispatch in {directory}")
        counts = {"graph": int(dispatch[1]), "radial_direct": int(dispatch[2])}
    frames = [f for f in thermo(log) if "c_p[1]" in f]
    if len(frames) != 2:
        raise ValueError(f"Missing E/F/virial snapshots in {directory}")
    values = {
        k: [] for k in ("energy_eV", "force_eV_A", "site_energy_eV", "virial_eV", "site_virial_eV")
    }
    for name, frame in zip(("start", "end"), frames):
        values["energy_eV"].append(frame["PotEng"])
        values["virial_eV"].extend(
            frame[f"c_p[{k}]"] * frame["Volume"] / PRESSURE for k in range(1, 7)
        )
        for row in dump_rows(directory / f"{name}.dump"):
            values["force_eV_A"].extend(row[1:4])
            values["site_energy_eV"].append(row[4])
            values["site_virial_eV"].extend(-v / PRESSURE for v in row[5:])
    return float(loops[2][0]) * 1000 / args.steps, values, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("lmp", "model", "data", "reference", "candidate", "work"):
        parser.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--mapping", nargs="+", required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda", "hip"), required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timestep", type=float, default=0.0001)
    args = parser.parse_args()
    if min(args.steps, args.warmup, args.repeats) < 1:
        parser.error("steps, warmup and repeats must be positive")
    samples = {"reference": [], "candidate": []}
    maxima = {}
    dispatch = {}
    for i in range(args.repeats):
        outputs = {}
        for label in list(samples) if i % 2 == 0 else list(reversed(samples)):
            elapsed, outputs[label], dispatch[label] = measure(args, label, i)
            samples[label].append(elapsed)
        for key, expected in outputs["reference"].items():
            actual = outputs["candidate"][key]
            if (
                not expected
                or len(actual) != len(expected)
                or not all(
                    math.isfinite(a)
                    and math.isfinite(b)
                    and math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-9)
                    for a, b in zip(actual, expected)
                )
            ):
                raise ValueError(f"{key} differs in repeat {i} at {args.work}")
            maxima[key] = max(
                maxima.get(key, 0.0), max(abs(a - b) for a, b in zip(actual, expected))
            )
    medians = {label: statistics.median(v) for label, v in samples.items()}
    result = {
        "backend": args.backend,
        "warmup": args.warmup,
        "steps": args.steps,
        "timestep_ps": args.timestep,
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "dispatch": dispatch,
        "samples_ms_per_step": samples,
        "median_ms_per_step": medians,
        "speedup": medians["reference"] / medians["candidate"],
        "max_abs_differences": maxima,
    }
    (args.work / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
