#!/usr/bin/env python3
"""10 ps precision-specific NVE, timestep convergence and restart on bound MTP dimers."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import shlex
import tempfile
from process_run import run_logged
from precision_policy import MODES, drift_limit


def execute(command, env, log):
    result = run_logged(command, env, log, 900)
    log.write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(result.stdout)
    return result.stdout


def energies(output):
    rows = []
    reading = False
    for line in output.splitlines():
        fields = line.split()
        if fields == ["Step", "Time", "PotEng", "KinEng", "TotEng"]:
            reading = True
            continue
        if reading:
            try:
                row = list(map(float, fields))
            except ValueError:
                reading = False
                continue
            if len(row) != 5:
                reading = False
            else:
                rows.append(row)
    if not rows or not all(math.isfinite(x) for row in rows for x in row):
        raise AssertionError("Missing or nonfinite NVE energies")
    return rows


def positions(path):
    lines = path.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("ITEM: ATOMS"))
    return sorted([list(map(float, line.split())) for line in lines[start + 1 :]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", choices=MODES, default="fp64")
    parser.add_argument("--lmp", required=True, type=Path)
    parser.add_argument("--plugin", type=Path, help="Omit for styles built into lmp")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--restart-ranks", type=int, default=1)
    parser.add_argument("--cpu-style", default="mlip/opt")
    parser.add_argument("--device", choices=["cpu", "cuda", "hip"], default="cpu")
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--rank-wrapper", default="")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--vary-dimers",
        action="store_true",
        help="Use distinct bond lengths to exercise charge redistribution responses",
    )
    parser.add_argument(
        "--gpu-id",
        default="auto",
        help="Explicit sharing is useful for supplemental tests on a single GPU",
    )
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    temporary = tempfile.TemporaryDirectory(prefix="native-nve-") if not args.work else None
    work = args.work.resolve() if args.work else Path(temporary.name)
    work.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(args.threads)
    if args.device != "cpu":
        env["IMRMLP_REQUIRE_GPU"] = "1"
    if args.model:
        model = work / ('deployed-model' + args.model.suffix)
        model.write_bytes(args.model.read_bytes())
    else:
        model = work / "stable-dimer.mtp"
        # Exact manufactured V(r)=0.1*(r-2.5)^2*(r-5)^2; the two site
        # contributions give a bound, nontrivial FP64 integration test.
        model.write_text(
            "MTP\nversion = 1.1.0\npotential_name = StableDimer\nscaling = 1\n"
            "species_count = 1\npotential_tag =\nradial_basis_type = RBChebyshev\n"
            "min_dist = 0.5\nmax_dist = 5\nradial_basis_size = 3\nradial_funcs_count = 1\n"
            "radial_coeffs\n0-0\n{2.59375, 1.125, 2.53125}\n"
            "alpha_moments_count = 1\nalpha_index_basic_count = 1\n"
            "alpha_index_basic = {{0, 0, 0, 0}}\nalpha_index_times_count = 0\nalpha_index_times = {}\n"
            "alpha_scalar_moments = 1\nalpha_moment_mapping = {0}\nspecies_coeffs = {0}\nmoment_coeffs = {0.05}\n"
        )
    plugin = f"plugin load {args.plugin.resolve()}\n" if args.plugin else ""
    setup = "units metal\natom_style atomic\nboundary p p p\nnewton on\nprocessors * 1 1\n"
    setup += "region box block 0 48 0 12 0 12 units box\ncreate_box 1 box\n"
    for index, center in enumerate([2.0, 14.0, 26.0, 38.0]):
        length = 2.53 + 0.02 * index if args.vary_dimers else 2.55
        for x in [center, center + length]:
            setup += f"create_atoms 1 single {x:.17g} 2 2 units box\n"
    setup += "mass * 27\nvelocity all set 0 0 0\nneighbor 0.5 bin\nneigh_modify every 1 delay 0 check yes\n"
    monitor = "fix integrate all nve\nthermo 100\nthermo_style custom step time pe ke etotal\nthermo_modify format float %.17g\n"
    command = (
        shlex.split(args.mpiexec)
        + ["-n", str(args.ranks)]
        + shlex.split(args.rank_wrapper)
        + [str(args.lmp.resolve()), "-log", "none", "-in"]
    )
    results = {}
    comparisons = {}
    if args.device == 'cpu' and args.precision != 'fp64':
        parser.error('reduced precision requires a GPU')
    reduced = args.precision != 'fp64'
    devices = (
        ["cpu"]
        if args.device == "cpu"
        else (
            ["cpu", args.device + "-fp64", args.device + "-" + args.precision]
            if reduced
            else ["cpu", args.device]
        )
    )
    for device in devices:
        low = reduced and device == args.device + '-' + args.precision
        precision = args.precision if low else 'fp64'
        style = (
            args.cpu_style
            if device == "cpu"
            else f"mlip/gpudirect device {args.device} precision {precision} gpu_id {args.gpu_id}"
        )
        pair = f"pair_style {style}\npair_coeff * * {model} 0\n"
        results[device] = {}
        for dt in [0.001, 0.0005]:
            steps = round(args.duration / dt)
            label = f"{device}-{dt}"
            dump = work / f"{label}.dump"
            script = work / f"in.{label}"
            final_dump = f"write_dump all custom {dump} id x y z vx vy vz modify sort id format float %.17g\n"
            script.write_text(
                plugin + setup + pair + monitor + f"timestep {dt}\nrun {steps}\n" + final_dump
            )
            output = execute(command + [str(script)], env, work / f"{label}.log")
            if (
                'Lost atoms' in output
                or 'Dangerous builds = 0' not in output
                or 'nan' in output.lower().split()
            ):
                raise AssertionError(
                    'Invalid trajectory or missing zero-dangerous-build evidence: ' + label
                )
            rows = energies(output)
            drift = max(abs(row[4] - rows[0][4]) for row in rows) / 8.0
            if drift > (1e-4 if low else 1e-5):
                raise AssertionError(f"Unstable bound-dimer NVE: {label} max drift {drift} eV/atom")
            results[device][str(dt)] = {
                "duration_ps": args.duration,
                "steps": steps,
                "maximum_drift_eV_per_atom": drift,
            }
            if dt == 0.001:
                restart = work / f"{device}.restart"
                first = work / f"in.{device}.first"
                first.write_text(
                    plugin
                    + setup
                    + pair
                    + monitor
                    + f"timestep {dt}\nrun {steps // 2}\nwrite_restart {restart}\n"
                )
                execute(command + [str(first)], env, work / f"{device}.first.log")
                continued_dump = work / f"{device}.continued.dump"
                second = work / f"in.{device}.second"
                second.write_text(
                    plugin
                    + f"read_restart {restart}\n"
                    + monitor
                    + f"run {steps - steps // 2}\n"
                    + f"write_dump all custom {continued_dump} id x y z vx vy vz modify sort id format float %.17g\n"
                )
                execute(
                    shlex.split(args.mpiexec)
                    + ["-n", str(args.restart_ranks)]
                    + shlex.split(args.rank_wrapper)
                    + [str(args.lmp.resolve()), "-log", "none", "-in", str(second)],
                    env,
                    work / f"{device}.second.log",
                )
                before, after = positions(dump), positions(continued_dump)
                if len(before) != len(after) or any(a[0] != b[0] for a, b in zip(before, after)):
                    raise AssertionError(f"{device} restart atom identities differ")
                if low:
                    # Different rank counts change summation order. Continue to
                    # judge the restarted dynamics by energy conservation.
                    resumed = energies((work / f"{device}.second.log").read_text())
                    restart_drift = max(abs(row[4] - rows[0][4]) for row in resumed) / 8.0
                    ref = results[args.device + '-fp64'][str(dt)]['maximum_drift_eV_per_atom']
                    if restart_drift > drift_limit(ref):
                        raise AssertionError(f"{device} restarted NVE drift {restart_drift}")
                    results[device][str(dt)]['restart_drift_eV_per_atom'] = restart_drift
                else:
                    for left, right in zip(before, after):
                        if any(
                            abs(a - b) > 1e-8 + 2e-9 * max(abs(a), abs(b))
                            for a, b in zip(left, right)
                        ):
                            raise AssertionError(f"{device} NVE restart continuation differs")
        coarse = results[device]["0.001"]["maximum_drift_eV_per_atom"]
        fine = results[device]["0.0005"]["maximum_drift_eV_per_atom"]
        if not low and fine > 0.4 * coarse + 1e-10:
            raise AssertionError(
                f"{device} timestep halving failed to reduce energy error: {coarse}, {fine}"
            )
    if reduced:
        for dt in ["0.001", "0.0005"]:
            ref = results[args.device + '-fp64'][dt]['maximum_drift_eV_per_atom']
            value = results[args.device + '-' + args.precision][dt]['maximum_drift_eV_per_atom']
            if value > drift_limit(ref):
                raise AssertionError(
                    f'{args.precision} NVE drift {value} exceeds {drift_limit(ref)} at {dt}'
                )
            comparisons[dt] = dict(fp64_drift=ref, candidate_drift=value, limit=drift_limit(ref))
    if args.device != "cpu" and not reduced:
        for dt in ["0.001", "0.0005"]:
            increment = (
                results[args.device][dt]["maximum_drift_eV_per_atom"]
                - results["cpu"][dt]["maximum_drift_eV_per_atom"]
            )
            if increment > 1e-5:
                raise AssertionError("GPU drift increment exceeds 1e-5 eV/atom/10 ps")
            reference = positions(work / f"cpu-{dt}.dump")
            deployed = positions(work / f"{args.device}-{dt}.dump")
            if len(reference) != len(deployed):
                raise AssertionError("CPU/GPU final NVE atom count differs")
            position_error = velocity_error = 0.0
            for left, right in zip(reference, deployed):
                if len(left) != 7 or len(right) != 7 or left[0] != right[0]:
                    raise AssertionError("CPU/GPU final NVE atom mapping differs")
                for column, (a, b) in enumerate(zip(left[1:], right[1:]), 1):
                    if (
                        not math.isfinite(a)
                        or not math.isfinite(b)
                        or abs(a - b) > 1e-8 + 2e-9 * max(abs(a), abs(b))
                    ):
                        raise AssertionError(
                            f"CPU/GPU final NVE trajectory differs at dt={dt}, atom={left[0]}, column={column}"
                        )
                    if column <= 3:
                        position_error = max(position_error, abs(a - b))
                    else:
                        velocity_error = max(velocity_error, abs(a - b))
            comparisons[dt] = {
                "drift_increment_eV_per_atom": increment,
                "maximum_position_difference_angstrom": position_error,
                "maximum_velocity_difference_angstrom_per_ps": velocity_error,
            }
    (work / "dynamics.json").write_text(
        json.dumps(
            {
                "ranks": args.ranks,
                "threads": args.threads,
                "precision": args.precision,
                "models": results,
                "gpu_cpu_comparison": comparisons,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(results, indent=2))
    if temporary:
        temporary.cleanup()


if __name__ == "__main__":
    main()
