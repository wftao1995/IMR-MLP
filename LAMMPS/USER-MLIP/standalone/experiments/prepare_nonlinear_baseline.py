#!/usr/bin/env python3
"""Prepare the InSe N1/N2 performance-study warm starts and actual-data fitting inputs.

This is a near-linear benchmark initialization, not a general fitting prescription.
It writes commands.json; the caller runs the main framework trainer separately.
No private data or fitted coefficients are bundled in this script.
"""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path


def initialize(parent, head):
    def values(name):
        found = re.findall(r"(?m)^" + name + r" = \{([^}]*)\}", parent)
        if len(found) != 1:
            raise ValueError("expected one classic parameter block: " + name)
        return [float(x) for x in found[0].split(",") if x.strip()]

    base, species = values("moment_coeffs"), values("species_coeffs")
    if len(species) != 2 or "model_coeffs" in parent:
        raise ValueError("this experiment requires a classic two-species InSe parent")
    scales, epsilon = [1.0, 0.5, -0.3, 0.2], 0.01
    rng = random.Random(20261117)
    first, factors = [], []
    for hidden in range(16):
        mixing = [rng.uniform(0.1, 0.3) for _ in range(4)]
        factor = 0.8 + 0.4 * hidden / 15
        norm = sum(x * y for x, y in zip(mixing, scales))
        first += [factor * x / norm for x in mixing]
        factors.append(factor)
    if head == "n1":
        coefficients = first + [1 / (16 * epsilon * f) for f in factors] + [0.0] * 16
    else:
        second = [1 / (16 * f) for _ in range(8) for f in factors]
        coefficients = first + [0.0] * 16 + second + [0.0] * 8 + [1 / (8 * epsilon)] * 8
    metadata = {
        "schema": "gpml.mtp.metadata",
        "version": 1,
        "type": "MTP_M",
        "model": "mtp_m_" + head,
        "q": 4,
        "model_coeffs_count": len(coefficients),
        "elements": ["In", "Se"],
        "nn": {"activation": "TANH", "hidden_layers": [16] if head == "n1" else [16, 8]},
    }
    text, count = re.subn(
        r"(?m)^potential_tag = [^\n]*",
        "potential_tag = " + json.dumps(metadata, sort_keys=True, separators=(",", ":")),
        parent,
    )
    if count != 1:
        raise ValueError("expected one potential_tag")
    text = re.sub(r"(?m)^(moment_coeffs = \{[^}]*\})", r"\1\nmodel_coeffs = {}", text)
    for name, data in (
        ("species_coeffs", species + [0.0] * 8),
        ("moment_coeffs", [epsilon * scale * x for scale in scales for x in base]),
        ("model_coeffs", coefficients),
    ):
        text = re.sub(
            r"(?m)^" + name + r" = \{[^}]*\}",
            name + " = {" + ", ".join(format(v, ".17g") for v in data) + "}",
            text,
        )
    return text


def frames(path):
    lines, records, position = path.read_text().splitlines(keepends=True), [], 0
    while position < len(lines):
        end = position + int(lines[position]) + 2
        if end > len(lines):
            raise ValueError("truncated extxyz file")
        records.append("".join(lines[position:end]))
        position = end
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--trainer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    parent = args.parent.read_text().split("MVS_v")[0]
    train = frames(args.data_root / "dev_train.xyz")
    if len(train) < 48:
        raise ValueError("at least 48 training frames are required")
    random.Random(20261117).shuffle(train)
    (root / "train.xyz").write_text("".join(train[:48]))
    (root / "valid.xyz").write_bytes((args.data_root / "dev_valid.xyz").read_bytes())
    (root / "index.map").write_bytes((args.data_root / "index.map").read_bytes())
    commands = []
    for head in ("n1", "n2"):
        work = root / head
        work.mkdir()
        (work / "initial.mtp").write_text(initialize(parent, head))
        settings = f"""index {root / 'index.map'}
trainset {root / 'train.xyz'}
trainset-format extxyz
pot:pottype mtp_m
pot:potfile {work / 'initial.mtp'}
pot:typemap {root / 'index.map'}
pot:extmodel mtp_m_{head}
pot:n_input 4
pot:n_neuron 16
pot:activation_function TANH
fit:device cpu
fit:energy_weight 1
fit:force_weight 0.1
fit:stress_weight 0.001
fit:energy_pow 1
fit:force_pow 0
fit:stress_pow 1
fit:penalty_weight 1e-8
fit:weight_L2 1e-8
fit:parameter_scaling group_auto
fit:scale_floor .01
fit:scale_ceiling 1
fit:scaled_step_max .01
fit:bfgs_maxiteration 30
fit:save_every 10
fit:save_to {work / 'checkpoint.gpm'}
"""
        if head == "n2":
            settings += "pot:n_neuron2 8\n"
        (work / "fit.ini").write_text(settings)
        commands.append(
            [
                str(args.trainer.resolve()),
                "trainnlpot",
                "--settings",
                str(work / "fit.ini"),
                "--do-lbfgs",
                "--num_threads",
                "12",
                "--output",
                str(work / "fitted.gpm"),
                "--testset",
                str(root / "valid.xyz"),
                "--testset-format",
                "extxyz",
            ]
        )
    hashes = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file()
    }
    (root / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
    (root / "inputs.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    main()
