#!/usr/bin/env python3
"""Prepare a reproducible terminal-row kernel probe without embedding a model in C++."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from generate_mtp_basic import array_span
from generate_terminal_rows_probe import generate
from reorder_mtp_graph import graph_arrays


def prepare(model, output):
    if output.exists():
        raise ValueError(f"Refusing to overwrite {output}")
    data = model.read_text()
    basic, moments, rules, mapping, _, _ = graph_arrays(data)
    lo, hi = array_span(data, "moment_coeffs")
    coefficients = [
        float(x) for x in re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", data[lo:hi])
    ]
    if len(coefficients) != len(mapping):
        raise ValueError("Scalar mapping/coefficient count mismatch")
    directory = Path(__file__).resolve().parent
    include = directory.parents[1] / "opt"
    header = generate(include / "mtp_graph_reverse_plan.h")
    output.mkdir(parents=True)
    with (output / "graph.txt").open("w") as stream:
        stream.write(f"{basic} {moments} {len(rules)} {len(mapping)}\n")
        for rule in rules:
            stream.write(" ".join(map(str, rule)) + "\n")
        for index, coefficient in zip(mapping, coefficients):
            stream.write(f"{index} {coefficient:.17g}\n")
    for name in ("mtp_graph_cpu.h", "mtp_graph_reverse_plan.h"):
        shutil.copy2(include / name, output / name)
    for name in ("terminal_rows.h", "terminal_rows_micro.cpp"):
        shutil.copy2(directory / name, output / name)
    (output / "terminal_rows_probe.h").write_text(header)
    record = {
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "basic": basic,
        "moments": moments,
        "rules": len(rules),
        "scalars": len(mapping),
        "sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(output.iterdir())
            if p.is_file()
        },
        "compile": [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-ffp-contract=fast",
            "-DMTP_OPT_LAB_GRAPH_VECTOR",
            "-I.",
            "terminal_rows_micro.cpp",
            "-o",
            "micro",
        ],
        "explicit_fma_extra_flag": "-DMTP_ROWS_EXPLICIT_FMA",
        "adapter_seed_initialization_extra_flag": "-DMTP_ROWS_INIT_SEEDS",
        "run": ["./micro", "graph.txt"],
        "paired_run": ["./micro", "graph.txt", "0", "-2", "10000"],
        "note": "graph.txt contains model data; keep it outside version control",
    }
    (output / "source-record.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"output": str(output), "model_sha256": record["model_sha256"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.model, args.output)
