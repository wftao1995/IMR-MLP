#!/usr/bin/env python3
"""Relabel classic MTP intermediate moments for a controlled locality experiment.

No terms, coefficients, basic indices, or operation order are changed. This is
an experimental diagnostic, not a model-pruning or fitting tool.
"""

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path

from generate_mtp_basic import array_span, integer_field


def graph_arrays(text):
    if re.search(r"^\s*(?:model_coeffs|mtp_model|mtpr_model)\s*=", text, re.MULTILINE):
        raise ValueError("Only ordinary linear MTP models are supported")
    if re.search(r'"model"\s*:\s*"(?!linear")', text):
        raise ValueError("Only ordinary linear MTP models are supported")
    basic = integer_field(text, "alpha_index_basic_count")
    moments = integer_field(text, "alpha_moments_count")
    terms_count = integer_field(text, "alpha_index_times_count")
    scalar_count = integer_field(text, "alpha_scalar_moments")
    if not 0 < basic <= moments:
        raise ValueError("Invalid MTP moment dimensions")
    t0, t1 = array_span(text, "alpha_index_times")
    m0, m1 = array_span(text, "alpha_moment_mapping")
    pattern = r"\{\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\}"
    raw = text[t0:t1]
    terms = [tuple(map(int, row)) for row in re.findall(pattern, raw)]
    if len(terms) != terms_count or re.sub(r"[\s{},]", "", re.sub(pattern, "", raw)):
        raise ValueError("Invalid MTP product rules")
    mapping_raw = text[m0:m1]
    mapping = [int(value) for value in re.findall(r"-?\d+", mapping_raw)]
    if len(mapping) != scalar_count or re.sub(r"[\s{},]", "", re.sub(r"-?\d+", "", mapping_raw)):
        raise ValueError("Invalid MTP scalar mapping")
    if any(
        not (0 <= left < moments and 0 <= right < moments and basic <= out < moments)
        for left, right, _, out in terms
    ):
        raise ValueError("Invalid MTP product index")
    if any(not 0 <= value < moments for value in mapping):
        raise ValueError("Invalid MTP scalar index")
    return basic, moments, terms, mapping, (t0, t1), (m0, m1)


def reorder(text, method, seed=20261106):
    basic, moments, terms, mapping, times_span, mapping_span = graph_arrays(text)
    order = list(range(basic, moments))
    if method == "random":
        random.Random(seed).shuffle(order)
    elif method == "frequency":
        access = collections.Counter()
        for left, right, _, out in terms:
            access[left] += 1
            access[right] += 1
            access[out] += 2
        access.update(mapping)
        order.sort(key=lambda index: (-access[index], index))
    else:
        raise ValueError("Unknown ordering")
    permutation = list(range(basic)) + [0] * (moments - basic)
    for destination, old in enumerate(order, start=basic):
        permutation[old] = destination
    new_terms = [
        (permutation[left], permutation[right], coefficient, permutation[out])
        for left, right, coefficient, out in terms
    ]
    new_mapping = [permutation[value] for value in mapping]
    replacements = [
        (
            *times_span,
            "{" + ", ".join("{" + ", ".join(map(str, row)) + "}" for row in new_terms) + "}",
        ),
        (*mapping_span, "{" + ", ".join(map(str, new_mapping)) + "}"),
    ]
    for begin, end, value in sorted(replacements, reverse=True):
        text = text[:begin] + value + text[end:]
    return text, permutation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=("random", "frequency"), required=True)
    parser.add_argument("--seed", type=int, default=20261106)
    args = parser.parse_args()
    source = args.model.read_bytes()
    result, permutation = reorder(source.decode("latin-1"), args.method, args.seed)
    encoded = result.encode("latin-1")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(encoded)
    meta = {
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "output_sha256": hashlib.sha256(encoded).hexdigest(),
        "method": args.method,
        "seed": args.seed,
        "moments": len(permutation),
    }
    args.output.with_suffix(args.output.suffix + ".json").write_text(
        json.dumps(meta, indent=2) + "\n"
    )
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
