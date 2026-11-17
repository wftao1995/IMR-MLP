#!/usr/bin/env python3
"""Numerically screen every scalar in a classic MTP contraction graph under rotations.

Uses synthetic asymmetric neighborhoods and independent scalar radial weights,
not the fitted linear coefficients. This can expose broken basis contractions
even when their fitted weights vanish. It is a screening test, not a symbolic
proof or a test of the radial evaluator, forces, or periodic neighbor handling.
Requires NumPy; no model files are modified.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from generate_mtp_basic import basic_indices
from reorder_mtp_graph import graph_arrays


def evaluate(rows, moments, terms, mapping, directions, weights):
    values = np.zeros((moments, directions.shape[0]))
    for i, (mu, x, y, z) in enumerate(rows):
        angular = directions[:, :, 0] ** x
        angular *= directions[:, :, 1] ** y
        angular *= directions[:, :, 2] ** z
        values[i] = np.sum(weights[:, :, mu] * angular, axis=1)
    for left, right, coefficient, out in terms:
        values[out] += coefficient * values[left] * values[right]
    return values[mapping]


def audit(text, seed=20261112, environments=12, rotations=8, atol=1e-12, rtol=1e-9):
    if environments < 2 or rotations < 2 or atol <= 0 or rtol <= 0:
        raise ValueError("use at least two environments/rotations and positive tolerances")
    rows = basic_indices(text)
    basic, moments, terms, mapping, _, _ = graph_arrays(text)
    assert basic == len(rows)
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(environments, 19, 3))
    directions /= np.linalg.norm(directions, axis=2)[:, :, None]
    # Each channel has distinct rotation-invariant neighbor weights. Signed
    # weights exercise cancellations; positive cases prevent only testing zero.
    weights = rng.uniform(0.05, 0.25, size=(environments, 19, 1 + max(r[0] for r in rows)))
    weights[environments // 2 :] *= rng.choice((-1.0, 1.0), weights[environments // 2 :].shape)
    reference = evaluate(rows, moments, terms, mapping, directions, weights)
    errors = np.zeros(len(mapping))
    magnitude = np.max(np.abs(reference), axis=1)
    finite = bool(np.isfinite(reference).all())
    for _ in range(rotations):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        q[:, 0] *= np.linalg.det(q)
        actual = evaluate(rows, moments, terms, mapping, directions @ q, weights)
        finite &= bool(np.isfinite(actual).all())
        errors = np.maximum(errors, np.max(np.abs(actual - reference), axis=1))
        magnitude = np.maximum(magnitude, np.max(np.abs(actual), axis=1))
    normalized = errors / (atol + rtol * magnitude)
    failed = np.flatnonzero(normalized > 1)
    worst = np.argsort(normalized)[-10:][::-1]
    return {
        "passed": finite and not len(failed),
        "seed": seed,
        "environments": environments,
        "rotations": rotations,
        "neighbors": 19,
        "atol": atol,
        "rtol": rtol,
        "finite": finite,
        "basic": basic,
        "moments": moments,
        "rules": len(terms),
        "scalars": len(mapping),
        "max_nu": max(sum(r[1:]) for r in rows),
        "radial_channels": len({r[0] for r in rows}),
        "failed_scalar_indices": failed.tolist(),
        "max_tolerance_ratio": float(np.max(normalized)),
        "worst_scalars": [
            {
                "scalar": int(i),
                "absolute_error": float(errors[i]),
                "magnitude": float(magnitude[i]),
                "tolerance_ratio": float(normalized[i]),
            }
            for i in worst
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for path in args.models:
        raw = path.read_bytes()
        result = audit(raw.decode("latin-1"))
        result.update(model=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest())
        results.append(result)
        print(
            path.name,
            result["passed"],
            "failed scalars",
            len(result["failed_scalar_indices"]),
            "max tolerance ratio",
            result["max_tolerance_ratio"],
            flush=True,
        )
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return int(any(not r["passed"] for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
