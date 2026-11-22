#!/usr/bin/env python3
"""Check experimental classic-MTP batches against a scalar LAMMPS plugin.

Uses an odd number of atoms, different atom types, several MPI decompositions,
force-only and E/F/virial requests, and ordinary and self-referencing graphs.
The latter checks legacy execution equivalence, not physical model quality.
"""

import argparse
import json
import math
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

from run_cpu_benchmark import command_input, differences, quoted, read_dump, read_global


def write_model(path, self_reference, radial_size=2):
    if not 1 <= radial_size <= 12:
        raise ValueError("Fixture supports radial sizes from 1 through 12")
    terms = [
        (1, 1, 1, 6),
        (2, 2, 1, 6),
        (3, 3, 1, 6),
        (0, 4, 1, 7),
        (5, 5, 1, 7),
        (6, 7, 1, 8),
    ]
    if self_reference:
        # Exercise output-as-right, output-as-left, and output-as-both dependencies.
        terms.append((4, 8, 1, 8))
        terms.append((8, 4, 1, 8))
        terms.append((8, 8, 1, 8))
    terms.append((7, 8, 1, 9))
    rows = ", ".join("{" + ", ".join(map(str, row)) + "}" for row in terms)
    lines = [
        "MTP",
        "version = 1.1.0",
        "potential_name = batch_test",
        "scaling = 1",
        "species_count = 2",
        "potential_tag =",
        "radial_basis_type = RBChebyshev",
        "min_dist = 0.5",
        "max_dist = 4.8",
        f"radial_basis_size = {radial_size}",
        "radial_funcs_count = 2",
        "radial_coeffs",
    ]
    radial = [
        (0.021, 0.004, -0.003, 0.002, 0.001, -0.0005,
         0.0004, -0.0002, 0.00013, -0.00011, 0.00009, -0.00007),
        (0.012, -0.003, 0.002, -0.001, 0.0007, 0.0003,
         -0.0002, 0.0001, -0.00009, 0.00007, -0.00005, 0.00003),
    ]
    coeffs = ["{" + ", ".join(map(str, row[:radial_size])) + "}" for row in radial]
    for central in range(2):
        for neighbor in range(2):
            lines += [f"{central}-{neighbor}", *coeffs]
    lines += [
        "alpha_moments_count = 10",
        "alpha_index_basic_count = 6",
        (
            "alpha_index_basic = {{0, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, "
            "{0, 0, 0, 1}, {1, 0, 0, 0}, {1, 1, 0, 0}}"
        ),
        f"alpha_index_times_count = {len(terms)}",
        "alpha_index_times = {" + rows + "}",
        "alpha_scalar_moments = 6",
        "alpha_moment_mapping = {0, 4, 6, 7, 8, 9}",
        "species_coeffs = {0.1, -0.1}",
        "moment_coeffs = {0.03, 0.02, 0.01, -0.005, 0.003, 0.001}",
    ]
    path.write_text("\n".join(lines) + "\n")


def write_structure(path):
    positions = [
        (1, 0.8, 1.4, 2.1),
        (2, 3.1, 1.8, 2.4),
        (1, 5.9, 2.1, 2.8),
        (2, 9.7, 1.8, 2.4),
        (2, 1.2, 4.5, 2.4),
        (1, 3.7, 4.8, 2.7),
        (2, 6.1, 4.6, 2.2),
    ]
    lines = [
        "Batch regression fixture",
        "",
        "7 atoms",
        "2 atom types",
        "",
        "0 12 xlo xhi",
        "0 12 ylo yhi",
        "0 12 zlo zhi",
        "",
        "Masses",
        "",
        "1 26.9815385",
        "2 58.6934",
        "",
        "Atoms # atomic",
        "",
    ]
    lines += [f"{i} {kind} {x} {y} {z}" for i, (kind, x, y, z) in enumerate(positions, 1)]
    path.write_text("\n".join(lines) + "\n")


def force_only_input(plugin, model, data, dump):
    return "\n".join(
        [
            f"plugin load {quoted(plugin)}",
            "units metal",
            "atom_style atomic",
            "boundary p p p",
            f"read_data {quoted(data)}",
            f"pair_style mlip/opt {quoted(model)} 0 1",
            "pair_coeff * *",
            "neighbor 0.5 bin",
            "neigh_modify every 1 delay 0 check yes",
            "thermo 1",
            "thermo_style custom step atoms",
            "uncompute thermo_pe",
            "uncompute thermo_press",
            # Setup may request energy even with force-only thermo. No integrator
            # is installed: advance beyond setup without moving the atoms.
            "run 2",
            (
                f"write_dump all custom {quoted(dump)} id type fx fy fz "
                "modify sort id format float %.17g"
            ),
            "",
        ]
    )


def force_dump(path):
    lines = path.read_text().splitlines()
    count = int(lines[lines.index("ITEM: NUMBER OF ATOMS") + 1])
    start = next(i for i, line in enumerate(lines) if line.startswith("ITEM: ATOMS ")) + 1
    rows = [[float(item) for item in line.split()] for line in lines[start : start + count]]
    if len(rows) != 7 or any(len(row) != 5 or not all(map(math.isfinite, row)) for row in rows):
        raise ValueError("Invalid force-only dump")
    return rows


def fp32_differences(reference, candidate):
    if len(reference) != len(candidate) or any(
        a[:2] != b[:2] for a, b in zip(reference, candidate)
    ):
        raise ValueError("Different atom IDs/types")
    result = {}
    for name, begin, end, atol in (
        ("force", 2, 5, 1e-7),
        ("site_energy", 5, 6, 1e-7),
        ("site_virial", 6, 12, 1e-3),
    ):
        pairs = [(a[i], b[i]) for a, b in zip(reference, candidate) for i in range(begin, end)]
        maximum = max(abs(a - b) for a, b in pairs)
        norm = math.sqrt(sum(a * a for a, _ in pairs))
        relative = math.sqrt(sum((a - b) ** 2 for a, b in pairs)) / max(norm, 1e-300)
        if maximum > atol and relative > 5e-6:
            raise ValueError(f"FP32 {name} mismatch: max={maximum}, rel_l2={relative}")
        result[name] = {"max_abs": maximum, "relative_l2": relative}
    return result


def finite_difference(args, work, model, data, env):
    """Use energies as an independent oracle for selected force components."""
    original = data.read_text().splitlines()
    first = original.index("Atoms # atomic") + 2
    step = 1e-5

    def evaluate(atom, axis, displacement):
        tag = f"finite-a{atom}-d{axis}-{displacement:+.0f}"
        lines = original.copy()
        values = lines[first + atom - 1].split()
        if int(values[0]) != atom:
            raise ValueError("Unexpected fixture atom ordering")
        values[2 + axis] = format(float(values[2 + axis]) + displacement * step, ".17g")
        lines[first + atom - 1] = " ".join(values)
        displaced = work / f"{tag}.data"
        displaced.write_text("\n".join(lines) + "\n")
        inp, dump = work / f"{tag}.in", work / f"{tag}.dump"
        inp.write_text(command_input(args.candidate, model, displaced, ["Al", "Ni"], dump=dump))
        command = [str(args.lmp.resolve()), "-log", "none", "-in", str(inp)]
        run = subprocess.run(
            command,
            cwd=work,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        (work / f"{tag}.log").write_text(run.stdout)
        if run.returncode or f"MTP_OPT_LAB_BATCH_WIDTH={args.width}" not in run.stdout:
            raise RuntimeError(f"Finite-difference run {tag} failed; see its log")
        return read_global(run.stdout)[0], read_dump(dump)

    _, reference = evaluate(1, 0, 0)
    errors = []
    for atom, axis in ((1, 0), (1, 1), (1, 2), (7, 0)):
        plus, _ = evaluate(atom, axis, 1)
        minus, _ = evaluate(atom, axis, -1)
        numerical = -(plus - minus) / (2 * step)
        actual = reference[atom - 1][2 + axis]
        error = abs(numerical - actual)
        if error > 1e-7 + 1e-5 * abs(actual):
            raise ValueError(f"Finite-difference force mismatch: {atom}, {axis}, {error}")
        errors.append(error)
    return {"components": len(errors), "step_angstrom": step, "max_abs": max(errors)}


def run_test(args, work):
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env["MTP_OPT_LAB_TRACE"] = "1"
    data = work / "structure.data"
    write_structure(data)
    results = []
    cases = [("ordinary", False, 2), ("self-reference", True, 2)]
    if args.include_radial8:
        cases.append(("radial8", True, 8))
    for case_name, self_reference, radial_size in cases:
        model = work / f"{case_name}.mtp"
        write_model(model, self_reference, radial_size)
        for ranks in args.ranks:
            for mode in ("all", "force"):
                outputs = {}
                for label, plugin in (("baseline", args.baseline), ("batch", args.candidate)):
                    tag = f"{model.stem}-r{ranks}-{mode}-{label}"
                    inp, dump = work / (tag + ".in"), work / (tag + ".dump")
                    input_text = (
                        command_input(plugin, model, data, ["Al", "Ni"], dump=dump)
                        if mode == "all"
                        else force_only_input(plugin, model, data, dump)
                    )
                    inp.write_text(input_text)
                    command = [] if ranks == 1 else shlex.split(args.mpiexec) + ["-n", str(ranks)]
                    command += [str(args.lmp.resolve()), "-log", "none", "-in", str(inp)]
                    run = subprocess.run(
                        command,
                        cwd=work,
                        env=env,
                        text=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                    (work / (tag + ".log")).write_text(run.stdout)
                    if run.returncode:
                        raise RuntimeError(f"{tag} failed; see its log\n{run.stdout[-2000:]}")
                    if (
                        label == "batch"
                        and f"MTP_OPT_LAB_BATCH_WIDTH={args.width}" not in run.stdout
                    ):
                        raise RuntimeError(f"{tag} did not select the expected batch width")
                    if (
                        label == "batch"
                        and args.fp32_graph
                        and "MTP_OPT_LAB_GRAPH_PRECISION=fp32" not in run.stdout
                    ):
                        raise RuntimeError(f"{tag} did not select the FP32 graph")
                    if mode == "all":
                        outputs[label] = (read_dump(dump), read_global(run.stdout))
                    else:
                        outputs[label] = force_dump(dump)
                if mode == "all":
                    comparator = fp32_differences if args.fp32_graph else differences
                    diff = comparator(outputs["baseline"][0], outputs["batch"][0])
                    a, b = outputs["baseline"][1], outputs["batch"][1]
                    global_max = max(abs(x - y) for x, y in zip(a, b))
                    atol, rtol = (1e-4, 5e-6) if args.fp32_graph else (1e-8, 1e-10)
                    if global_max > atol and global_max / max(1.0, *(abs(x) for x in a)) > rtol:
                        raise ValueError(f"Global output mismatch: {global_max}")
                    diff["global_max_abs"] = global_max
                else:
                    a, b = outputs["baseline"], outputs["batch"]
                    if any(x[:2] != y[:2] for x, y in zip(a, b)):
                        raise ValueError("Atom IDs/types changed")
                    maximum = max(abs(x[k] - y[k]) for x, y in zip(a, b) for k in range(2, 5))
                    if maximum > (1e-6 if args.fp32_graph else 1e-8):
                        raise ValueError(f"Force-only mismatch: {maximum}")
                    diff = {"force_max_abs": maximum}
                results.append(
                    {
                        "self_reference": self_reference,
                        "ranks": ranks,
                        "mode": mode,
                        "differences": diff,
                    }
                )
                print(model.stem, f"ranks={ranks}", mode, json.dumps(diff), flush=True)
    if not args.fp32_graph:
        model = work / "ordinary.mtp"
        finite = finite_difference(args, work, model, data, env)
        results.append({"finite_difference": finite})
        print("finite_difference", json.dumps(finite), flush=True)
    (work / "results.json").write_text(json.dumps(results, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--width", type=int, choices=(2, 4, 8, 16), required=True)
    parser.add_argument("--fp32-graph", action="store_true", help="check the mixed-precision graph")
    parser.add_argument(
        "--include-radial8", action="store_true", help="also check an 8-term radial basis"
    )
    parser.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--mpiexec", default="mpirun")
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    if not args.ranks or min(args.ranks) < 1:
        parser.error("Ranks must be positive")
    if args.work:
        work = args.work.resolve()
        work.mkdir(parents=True, exist_ok=False)
        run_test(args, work)
    else:
        with tempfile.TemporaryDirectory(prefix="mtp-batch-test-") as directory:
            run_test(args, Path(directory))


if __name__ == "__main__":
    main()
