#!/usr/bin/env python3
"""Export a reproducible forward-kernel screen; generated model data stays private."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from generate_mtp_basic import basic_indices, generate, integer_field


def prepare(model, output):
    data = model.read_text()
    if output.exists():
        raise ValueError(f"Refusing to overwrite {output}")
    rows = basic_indices(data)
    channels = integer_field(data, "radial_funcs_count")
    species = integer_field(data, "species_count")
    radial_size = integer_field(data, "radial_basis_size")
    if (
        max(row[0] for row in rows) + 1 != channels
        or not 1 <= radial_size <= 64
        or not re.search(r"radial_basis_type\s*=\s*RBChebyshev\s*\n", data)
        or "radial_basis_split" in data
    ):
        raise ValueError("Probe requires a full-channel, ordinary shared Chebyshev model with 1–64 terms")
    numbers = lambda s: [
        float(x) for x in re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", s)
    ]
    raw = data.split("radial_coeffs", 1)[1].split("alpha_moments_count", 1)[0]
    pieces = re.split(r"(?m)^\s*(\d+)-(\d+)\s*$", raw)
    coefficients = {}
    for i in range(1, len(pieces), 3):
        key = int(pieces[i]), int(pieces[i + 1])
        values = numbers(pieces[i + 2])
        if key in coefficients or len(values) != channels * radial_size:
            raise ValueError("Invalid pair coefficients")
        coefficients[key] = values
    if set(coefficients) != {(a, b) for a in range(species) for b in range(species)}:
        raise ValueError("Incomplete radial coefficients")
    parameters = [
        float(re.search(rf"(?m)^\s*{key}\s*=\s*(\S+)", data)[1])
        for key in ("min_dist", "max_dist", "scaling")
    ]
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    output.mkdir(parents=True)
    (output / "radial.txt").write_text(
        " ".join(map(str, [channels, species * species, *parameters]))
        + "\n"
        + "\n".join(
            " ".join(format(v, ".17g") for v in coefficients[key]) for key in sorted(coefficients)
        )
        + "\n"
    )
    (output / "kernel.h").write_text(
        generate(rows, digest, direct_separable=True, radial_size=radial_size)
    )
    directory = Path(__file__).resolve().parent
    shutil.copy2(directory / "forward_radial_micro.cpp", output)
    shutil.copy2(directory.parents[1] / "opt/mtp_neighbor_cpu.h", output)
    record = {
        "model_sha256": digest,
        "basic": len(rows),
        "channels": channels,
        "radial_size": radial_size,
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir()},
        "compile": [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-ffp-contract=fast",
            "-fopenmp-simd",
            "-I.",
            "forward_radial_micro.cpp",
            "-o",
            "micro",
        ],
        "run": ["./micro", "radial.txt"],
        "note": "Synthetic geometry; not a full-step benchmark",
    }
    (output / "source-record.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    prepare(args.model, args.output)
