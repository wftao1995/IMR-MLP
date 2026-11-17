#!/usr/bin/env python3
"""Check forward dispatch, fallback, empty partitions and E/F/virial transitions.

Use a plugin generated from test_batch_lammps.write_model's basic indices.
Retains every input, model, log and numerical comparison in --work.
"""

import argparse
import json
import math
import os
import re
import shlex
import subprocess
from pathlib import Path

from mtp_tuner_candidates import read_work
from run_cpu_benchmark import command_input, differences, read_dump, read_global
from test_batch_lammps import fp32_differences, write_model, write_structure
from tune_mtp_cpu import compare_snapshots, read_forces


def nonlinear_fixture(text, head, projection_tail=False):
    coefficients = {
        "q2": [0.7, -0.2, 0.08, 0.03, -0.04],
        "fs": [0.7],
        "n1": [0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8, 0.1, -0.2],
        "n2": [0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8, 0.1, -0.2, 0.3, -0.4],
    }[head]
    tag = dict(
        schema="gpml.mtp.metadata",
        version=1,
        type="MTP_M",
        model=f"mtp_m_{head}",
        q=2 if head in ("q2", "fs") else 3,
        model_coeffs_count=len(coefficients),
    )
    if head in ("n1", "n2"):
        tag["nn"] = dict(activation="TANH", hidden_layers=[2] if head == "n1" else [2, 1])
    species = "{0.1, -0.1, 0.12, -0.14, -0.09, 0.17"
    projection = (
        "{0.03, 0.02, 0.01, -0.005, 0.003, 0.001, 0.02, "
        "-0.012, 0.04, 0.02, -0.01, 0.004, 0.03, -0.001"
    )
    if tag["q"] == 3:
        species += ", 0.03, 0.05"
        projection += ", 0.012, -0.03, 0.02, 0.005, 0.004, -0.03, 0.013"
    if projection_tail:
        # Five descriptors exercise one four-row block and one remaining row.
        tag["q"] = 5
        coefficients = [
            *coefficients[:3], 0.02, -0.01,
            *coefficients[3:6], -0.04, 0.03,
            *coefficients[6:],
        ]
        tag["model_coeffs_count"] = len(coefficients)
        species += ", 0.02, -0.07, 0.06, -0.01"
        projection += ", -0.02, 0.03, -0.001, 0.04, -0.01, 0.05, 0.01"
        projection += ", 0.01, 0.02, 0.05, -0.03, 0.02, -0.04, 0.02"
    return (
        text.replace("potential_tag =", "potential_tag = " + json.dumps(tag))
        .replace("alpha_scalar_moments = 6", "alpha_scalar_moments = 7")
        .replace(
            "alpha_moment_mapping = {0, 4, 6, 7, 8, 9}",
            "alpha_moment_mapping = {0, 4, 6, 7, 8, 9, 9}",
        )
        .replace(
            "species_coeffs = {0.1, -0.1}",
            "species_coeffs = " + species + "}",
        )
        .replace(
            "moment_coeffs = {0.03, 0.02, 0.01, -0.005, 0.003, 0.001}",
            "moment_coeffs = " + projection + "}",
        )
        + "model_coeffs = {" + ", ".join(map(str, coefficients)) + "}\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("lmp", "baseline", "candidate", "work"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--forward-width", type=int, choices=(2, 4, 8), required=True)
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--radial-kernel", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--forward-accumulation", action="store_true")
    parser.add_argument("--accumulator-header-fallback", action="store_true")
    parser.add_argument("--terminal-weights", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--angular-mode", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--angular-header-fallback", action="store_true")
    parser.add_argument("--header-fallback", action="store_true")
    parser.add_argument("--fp32-graph", action="store_true")
    heads = parser.add_mutually_exclusive_group()
    heads.add_argument("--head", choices=("q2", "fs", "n1", "n2"))
    heads.add_argument("--q2", dest="head", action="store_const", const="q2")
    parser.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 8])
    parser.add_argument("--launcher", default="mpirun --oversubscribe --bind-to none")
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, MTP_OPT_LAB_TRACE="1", MTP_OPT_LAB_WORK="1", OMP_NUM_THREADS="1")
    if args.head:
        env["MTP_OPT_LAB_STEP"] = "1"
    base = work / "fixture.mtp"
    write_model(base, False, 8)
    model_text = base.read_text()
    start, end = model_text.index("radial_basis_type"), model_text.index("radial_funcs_count")
    split = "radial_basis_split = 1\n" + "".join(
        f"pair {i // 2} {i % 2}\nradial_basis_type = RBChebyshev\n"
        f"min_dist = {0.2 + i * 0.1}\nmax_dist = {4.2 + i * 0.2}\nradial_basis_size = 8\n"
        for i in range(4)
    )
    cases = {
        "ordinary8": (model_text, "generated", "supported"),
        "split8": (model_text[:start] + split + model_text[end:], "generated", "supported"),
        "other-basis": (
            model_text.replace("RBChebyshev", "RBChebyCos"),
            "fallback",
            "radial_basis",
        ),
        "mismatch": (
            model_text.replace("{{0, 0, 0, 0}", "{{0, 2, 0, 0}"),
            "fallback",
            "basic_indices",
        ),
        "zero-neighbors": (model_text, "generated", "supported"),
        "cutoff": (model_text, "generated", "supported"),
    }
    short = work / "short.mtp"
    write_model(short, False, 2)
    cases["short-basis"] = (short.read_text(), "fallback", "radial_basis")
    if args.head in ("n1", "n2"):
        cases["projection-tail"] = (model_text, "generated", "supported")
    results = []
    for name, (text, dispatch, reason) in cases.items():
        if args.header_fallback:
            dispatch, reason = "fallback", "header_version"
        model, data = work / (name + ".mtp"), work / (name + ".data")
        model.write_text(
            nonlinear_fixture(text, args.head, projection_tail=name == "projection-tail")
            if args.head
            else text
        )
        write_structure(data)
        lines = data.read_text().splitlines()
        if name == "zero-neighbors":
            lines = [line.replace("0 12 ", "0 120 ") for line in lines]
            first = lines.index("Atoms # atomic") + 2
            for i in range(first, first + 7):
                row = lines[i].split()
                lines[i] = " ".join(row[:2] + [str(10 * float(v)) for v in row[2:]])
        if name == "cutoff":
            first = lines.index("Atoms # atomic") + 2
            lines[first] = "1 1 0 1 1"
            lines[first + 1] = f"2 2 {math.nextafter(4.8, 0):.17g} 1 1"
            # Coincident/near-coincident neighbors are avoided; the third atom tests cutoff
            # from a different direction while preserving exact near-cutoff distances.
            lines[first + 2] = f"3 1 0 {1 + math.nextafter(4.8, 10):.17g} 1"
        data.write_text("\n".join(lines) + "\n")
        for ranks in args.ranks:
            outputs = {}
            force_outputs = {}
            for label, plugin in (("reference", args.baseline), ("candidate", args.candidate)):
                tag = f"{name}-r{ranks}-{label}"
                dump, inp = work / (tag + ".dump"), work / (tag + ".in")
                script = command_input(plugin.resolve(), model, data, ["Al", "Ni"], dump=dump)
                # Exercise force -> E/F/virial -> force -> E/F/virial in one Pair instance.
                prefix, rest = script.split("compute site_energy", 1)
                # Setup can still request energy. With no integrator, two real
                # steps exercise force-only execution at the same coordinates,
                # including after an energy compute's previously scheduled step.
                force = "thermo_style custom step atoms\nuncompute thermo_pe\nuncompute thermo_press\nthermo 1\nrun 2\nreset_timestep 0\n"
                restore_thermo = (
                    "compute thermo_pe all pe\ncompute thermo_press all pressure thermo_temp\n"
                )
                force_dump = work / (tag + ".force.dump")
                force_again_dump = work / (tag + ".force-again.dump")
                write_force = lambda path: (
                    f'write_dump all custom "{path}" id type fx fy fz modify sort id format float %.17g\n'
                )
                script = (
                    prefix
                    + force
                    + write_force(force_dump)
                    + restore_thermo
                    + "thermo_style custom step pe pxx pyy pzz pxy pxz pyz\n"
                )
                script += "compute site_energy" + rest
                script += (
                    "undump output\nuncompute site_energy\nuncompute site_virial\n"
                    + force
                    + write_force(force_again_dump)
                )
                script += (
                    restore_thermo
                    + "compute site_energy all pe/atom\ncompute site_virial all stress/atom NULL virial\n"
                )
                script += "thermo_style custom step pe pxx pyy pzz pxy pxz pyz\n"
                script += rest[rest.index("dump output") :]
                inp.write_text(script)
                cmd = shlex.split(args.launcher) + ["-n", str(ranks)] if ranks > 1 else []
                cmd += [str(args.lmp.resolve()), "-log", "none", "-in", str(inp)]
                run = subprocess.run(
                    cmd,
                    env=env,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    check=False,
                    timeout=90,
                )
                (work / (tag + ".log")).write_text(run.stdout)
                if run.returncode:
                    raise RuntimeError(f"{tag} failed: {run.stdout[-1500:]}")
                batched_head = (
                    args.head and label == "candidate" and dispatch == "generated" and not args.fp32_graph
                )
                if args.head:
                    steps = re.findall(
                        r"MTP_OPT_STEP rank=(\d+) step=1 eflag=0 vflag=0 batched_q2=\d batched_head=(\d)",
                        run.stdout,
                    )
                    kind = {"q2": 1, "fs": 2, "n1": 3, "n2": 4}[args.head]
                    if sorted((int(rank), int(batched)) for rank, batched in steps) != [
                        (rank, kind if batched_head else 0) for rank in range(ranks)
                    ]:
                        raise RuntimeError(f"{tag}: unexpected nonlinear head dispatch or request flags")
                if label == "candidate" and (not args.head or batched_head):
                    if any(row["energy_requested"] for row in read_work(run.stdout, ranks)):
                        raise RuntimeError(f"{tag}: force probe unexpectedly requested energy")
                    for marker in (
                        f"MTP_OPT_LAB_FORWARD_NEIGHBOR_WIDTH={args.forward_width}",
                        f"MTP_OPT_LAB_FORWARD={dispatch}",
                        f"reason={reason}",
                        f"MTP_OPT_LAB_SHARED_CACHE={int(args.shared and dispatch == 'generated')}",
                    ):
                        if marker not in run.stdout.split():
                            raise RuntimeError(f"{tag}: missing {marker}")
                    if args.terminal_weights and not args.head:
                        for marker in (
                            f"MTP_OPT_LAB_GRAPH_TERMINAL_WEIGHTS={args.terminal_weights}",
                            "MTP_OPT_LAB_TERMINAL_WEIGHTS=prepared",
                        ):
                            if marker not in run.stdout.split():
                                raise RuntimeError(f"{tag}: missing {marker}")
                    if args.radial_kernel:
                        for marker in (
                            f"MTP_OPT_LAB_RADIAL_KERNEL={args.radial_kernel}",
                            f"MTP_OPT_LAB_RADIAL_PATH={'packed' if dispatch == 'generated' else 'fallback'}",
                        ):
                            if marker not in run.stdout.split():
                                raise RuntimeError(f"{tag}: missing {marker}")
                    if args.forward_accumulation:
                        path = "generated" if dispatch == "generated" and not args.accumulator_header_fallback else "fallback"
                        for marker in (
                            "MTP_OPT_LAB_FORWARD_ACCUMULATION=1",
                            f"MTP_OPT_LAB_FORWARD_ACCUMULATOR={path}",
                        ):
                            if marker not in run.stdout.split():
                                raise RuntimeError(f"{tag}: missing {marker}")
                    if args.angular_mode:
                        angular = (
                            "fallback"
                            if args.angular_header_fallback or name == "mismatch"
                            else "generated"
                        )
                        for marker in (
                            f"MTP_OPT_LAB_ANGULAR_CONTRACTION={args.angular_mode}",
                            f"MTP_OPT_LAB_ANGULAR={angular}",
                        ):
                            if marker not in run.stdout.split():
                                raise RuntimeError(f"{tag}: missing {marker}")
                outputs[label] = read_dump(dump), read_global(run.stdout)
                force_outputs[label] = [read_forces(p) for p in (force_dump, force_again_dump)]
            a, b = outputs["reference"], outputs["candidate"]
            diff = (fp32_differences if args.fp32_graph else differences)(a[0], b[0])
            # Pressure is emitted in bar, energy is total eV.
            energy = abs(a[1][0] - b[1][0]) / len(a[0])
            pressure = max(abs(x - y) for x, y in zip(a[1][1:], b[1][1:])) / 10000
            if not args.fp32_graph and (energy > 1e-10 or pressure > 1e-8):
                raise AssertionError((name, energy, pressure))
            force_errors = [
                compare_snapshots((ref, [0] * 7), (cand, [0] * 7))["force_max_eV_A"]
                for ref, cand in zip(force_outputs["reference"], force_outputs["candidate"])
            ]
            if not args.fp32_graph and max(force_errors) > 1e-8:
                raise AssertionError((name, "force-only", force_errors))
            results.append(
                {
                    "case": name,
                    "ranks": ranks,
                    "dispatch": dispatch,
                    "differences": diff,
                    "force_only_max_eV_A": force_errors,
                    "energy_per_atom_eV": energy,
                    "pressure_GPa": pressure,
                }
            )
            print(name, ranks, "PASS", flush=True)
    (work / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
