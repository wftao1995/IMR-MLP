"""Candidate plans and runtime validation for the experimental CPU tuner."""

import json
import re
import statistics


def candidate(precision, width, neighbor=0, contraction="separable", forward=0, shared=False):
    name = f"{precision}_c{width}_{contraction}_n{neighbor}"
    if forward:
        name += f"_f{forward}_{'shared' if shared else 'aos'}"
    return {
        "name": name,
        "precision": precision,
        "width": width,
        "basic": "generated",
        "v512": False,
        "pipeline": "current",
        "contraction": contraction,
        "neighbor_width": neighbor,
        "forward_width": forward,
        "shared_cache": shared,
    }


def center_candidates(widths, precisions, neighbors):
    anchor = 8 if 8 in neighbors else max(neighbors)
    return [candidate(p, w, anchor) for p in precisions for w in widths]


def best_per_precision(configs, records, cases, repeats, count=2):
    """Select complete, numerically valid candidates independently for each rank layout."""
    result = []
    for rank_records in records.values():
        for precision in ("fp64", "fp32"):
            scored = []
            for config in configs:
                if config.get("pipeline") != "current" or config["precision"] != precision:
                    continue
                rows = [rank_records[c].get(config["name"], {}) for c in cases]
                if any(
                    not r.get("valid")
                    or r.get("accuracy_failed")
                    or len(r.get("timings", [])) != repeats
                    for r in rows
                ):
                    continue
                score = statistics.mean(
                    statistics.median(t["seconds_per_step"] for t in r["timings"]) for r in rows
                )
                scored.append((score, config["name"], config))
            result.extend(c for _, _, c in sorted(scored)[:count])
    return list({c["name"]: c for c in result}.values())


def neighbor_candidates(selected, neighbors):
    result = []
    for c in selected:
        result += [candidate(c["precision"], c["width"], n) for n in sorted(set(neighbors) | {0})]
        result.append(candidate(c["precision"], c["width"], contraction="grouped"))
    return list({c["name"]: c for c in result}.values())


def forward_candidates(selected, widths):
    return [
        candidate(c["precision"], c["width"], c["neighbor_width"], forward=f, shared=shared)
        for c in selected
        if c.get("contraction") == "separable"
        for f in widths
        for shared in (False, True)
    ]


def latest_candidates(
    widths, precisions, neighbors=(8,), forwards=(4, 8), angular=(0, 2), v512=False, radial_size=8
):
    """A bounded portfolio of existing paths, including old mixed error controls.

    The width lists are independent. This is deliberately not a claim that the
    Cartesian product of every experimental compiler switch has been searched.
    Parents precede children and never inherit a child's error envelope.
    """

    def choices(values, allowed, label):
        if not values or len(set(values)) != len(values) or any(v not in allowed for v in values):
            raise ValueError(f"invalid or duplicate {label}")

    choices(precisions, ("fp64", "fp32"), "precisions")
    choices(neighbors, (0, 2, 4, 8), "reverse neighbor widths")
    choices(forwards, (2, 4, 8), "forward neighbor widths")
    choices(angular, (0, 1, 2), "angular modes")
    result = []
    for p in precisions:
        centers = widths[p] if isinstance(widths, dict) else widths
        choices(centers, (2, 4, 8, 16), "center widths")
        for w in centers:
            for n in neighbors:
                direct = candidate(p, w, n)
                direct["comparison_role"] = "baseline"
                result.append(direct)
                shared = candidate(p, w, n, forward=8, shared=True)
                shared.update(reverse_plan=1, reverse_block=16, comparison_role="baseline")
                shared["name"] += "_rp1b16"
                if p == "fp32":
                    shared["parent"] = direct["name"]
                result.append(shared)
                for f in forwards:
                    for a in angular:
                        c = candidate(p, w, n, forward=f, shared=True)
                        c.update(
                            reverse_plan=1,
                            reverse_block=16,
                            # Higher orders avoid conversion to monomial coefficients.
                            radial_kernel=2 if radial_size <= 12 else 1,
                            forward_accumulation=True,
                            angular_mode=a,
                            comparison_role="baseline" if f == 8 and a in (0, 2) else "candidate",
                        )
                        c["name"] += f"_rp1b16_rh{c['radial_kernel']}_acc_a{a}"
                        if p == "fp32":
                            c["parent"] = shared["name"]
                        result.append(c)
    if v512:
        copies = []
        for c in result:
            if c["width"] < 8:
                continue
            clone = dict(c, name=c["name"] + "_v512", v512=True, comparison_role="candidate")
            if clone.get("parent"):
                clone["parent"] += "_v512"
            elif clone["precision"] == "fp32":
                clone["parent"] = c["name"]
            copies.append(clone)
        result.extend(copies)
    return list({c["name"]: c for c in result}.values())


def is_experimental(config):
    """Allow an explicit prior accepted baseline in later optimization rounds."""
    role = config.get("comparison_role")
    if role is not None:
        if role not in ("baseline", "candidate"):
            raise ValueError("comparison_role must be baseline or candidate")
        return role == "candidate"
    return bool(
        config.get("forward_width")
        or config.get("reverse_plan")
        or config.get("angular_mode")
        or config.get("terminal_weights")
        or config.get("radial_kernel")
        or config.get("forward_accumulation")
        or config.get("terminal_projection")
        or config.get("forward_graph_fp32")
    )


def validate_markers(config, text):
    observed = {}
    for key, value in re.findall(r"MTP_OPT_LAB_(\w+)=([^\s]+)", text):
        observed.setdefault(key, set()).add(value)
    if any(len(values) > 1 for values in observed.values()):
        raise RuntimeError("conflicting runtime markers across ranks or initialization calls")

    def reject_other(key, value):
        if key in observed and observed[key] != {str(value)}:
            raise RuntimeError(f"unexpected runtime marker: {key}")

    if config["basic"] != "external":
        reject_other("BATCH_WIDTH", config["width"])
        reject_other("GRAPH_TERMINAL_WEIGHTS", config.get("terminal_weights", 0))
        reject_other("GRAPH_REVERSE_PLAN", config.get("reverse_plan", 0))
        reject_other("ANGULAR_CONTRACTION", config.get("angular_mode", 0))
        reject_other("RADIAL_KERNEL", config.get("radial_kernel", 0))
        reject_other("FORWARD_ACCUMULATION", int(config.get("forward_accumulation", False)))
        if config.get("reverse_plan"):
            reject_other("GRAPH_REVERSE_BLOCK", config.get("reverse_block", 8))
    if config.get("pipeline") == "current":
        reject_other("NEIGHBOR_WIDTH", config["neighbor_width"])
        reject_other("NEIGHBOR_PRECISION", "fp64")
        if not config.get("expected_forward_fallback"):
            reject_other("FORWARD_NEIGHBOR_WIDTH", config.get("forward_width", 0))
            reject_other("SHARED_CACHE", int(config.get("shared_cache", False)))
            if not config.get("forward_width") and "FORWARD" in observed:
                raise RuntimeError("scalar forward control unexpectedly enabled a forward kernel")
    expected = []
    if bool(config.get("profile_stages")) != (observed.get("PROFILE") == {"1"}):
        raise RuntimeError("diagnostic profile marker mismatch; cannot rank instrumented binaries")
    heads = {key.lower() for key in ("Q2", "FS", "N1", "N2") if key in observed}
    head = config.get("expected_head")
    if head:
        if (
            heads != {head}
            or not config.get("full_graph")
            or (config["precision"] != "fp64" and not config.get("forward_graph_fp32"))
        ):
            raise RuntimeError("nonlinear head/full-graph runtime marker mismatch")
        expected.append(f"MTP_OPT_LAB_{head.upper()}=batched")
    elif heads and config["basic"] != "external":
        raise RuntimeError("unexpected nonlinear batched head")
    if config["basic"] == "generated":
        expected.append("MTP_OPT_LAB_BASIC=generated")
    if config["width"]:
        expected.append(f"MTP_OPT_LAB_BATCH_WIDTH={config['width']}")
    for option, marker in (
        ("terminal_projection", "TERMINAL_PROJECTION"),
        ("forward_graph_fp32", "FORWARD_GRAPH_FP32"),
        ("forward_graph_promote", "FORWARD_GRAPH_PROMOTE"),
    ):
        reject_other(marker, int(bool(config.get(option))))
        if config.get(option):
            expected.append(f"MTP_OPT_LAB_{marker}=1")
    if config.get("forward_graph_fp32"):
        expected.append("MTP_OPT_LAB_ADJOINT_PRECISION=fp64")
    if config.get("terminal_weights"):
        expected += [
            f"MTP_OPT_LAB_GRAPH_TERMINAL_WEIGHTS={config['terminal_weights']}",
            "MTP_OPT_LAB_TERMINAL_WEIGHTS=prepared",
        ]
    if config.get("radial_kernel"):
        expected += [
            f"MTP_OPT_LAB_RADIAL_KERNEL={config['radial_kernel']}",
            "MTP_OPT_LAB_RADIAL_PATH=packed",
        ]
    if config.get("forward_accumulation"):
        expected += [
            "MTP_OPT_LAB_FORWARD_ACCUMULATION=1",
            "MTP_OPT_LAB_FORWARD_ACCUMULATOR=generated",
        ]
    if config.get("angular_mode"):
        expected += [
            f"MTP_OPT_LAB_ANGULAR_CONTRACTION={config['angular_mode']}",
            "MTP_OPT_LAB_ANGULAR=generated",
        ]
    if config.get("reverse_plan"):
        expected += [
            f"MTP_OPT_LAB_GRAPH_REVERSE_PLAN={config['reverse_plan']}",
            f"MTP_OPT_LAB_GRAPH_REVERSE_BLOCK={config.get('reverse_block', 8)}",
            "MTP_OPT_LAB_REVERSE_SCHEDULE=packed",
        ]
    if config.get("reverse_plan", 0) >= 4:
        counts = observed.get("COLUMN_FORCE_RULES", ())
        if not counts or any(not n.isdecimal() or int(n) <= 0 for n in counts):
            raise RuntimeError("shared-column force blocks inactive")
    if config.get("reverse_plan") == 3:
        # Nonlinear heads always use the full schedule. Linear force steps
        # may instead select the separately packed force graph.
        keys = ["FIXED_FULL_RULES"]
        if not config.get("full_graph"):
            keys.append("FIXED_FORCE_RULES")
        for key in keys:
            count = next(iter(observed.get(key, ())), "")
            if not count.isdecimal() or int(count) <= 0:
                raise RuntimeError(
                    f"fixed FP64 reverse blocks inactive: {key}={count or 'missing'}"
                )
    if ("MTP_OPT_LAB_GRAPH_PRECISION=fp32" in text) != (config["precision"] == "fp32"):
        raise RuntimeError("graph precision marker mismatch")
    if config.get("pipeline") == "current":
        expected += [
            "MTP_OPT_LAB_DIRECT_CONTRACTION=1",
            "MTP_OPT_LAB_GEOMETRY_CACHE=1",
            "MTP_OPT_LAB_GRAPH_RUNTIME=packed",
            "MTP_OPT_LAB_GRAPH_VECTOR=1",
        ]
        if config.get("full_graph"):
            if any(
                k in observed for k in ("GRAPH_LEAF_SKIP", "GRAPH_LEAF_COMPACT", "TERMINAL_WEIGHTS")
            ):
                raise RuntimeError("nonlinear full graph unexpectedly uses terminal pruning")
        else:
            expected += ["MTP_OPT_LAB_GRAPH_LEAF_SKIP=1", "MTP_OPT_LAB_GRAPH_LEAF_COMPACT=packed"]
        if config["contraction"] == "separable":
            expected.append("MTP_OPT_LAB_DIRECT_SEPARABLE=generated")
        else:
            expected.append("MTP_OPT_LAB_DIRECT_GROUPED=1")
            if "MTP_OPT_LAB_DIRECT_SEPARABLE=generated" in text:
                raise RuntimeError("grouped control unexpectedly used separable contraction")
        if config["neighbor_width"]:
            expected += [
                f"MTP_OPT_LAB_NEIGHBOR_WIDTH={config['neighbor_width']}",
                "MTP_OPT_LAB_NEIGHBOR_PRECISION=fp64",
            ]
        if config.get("forward_width"):
            expected += [
                f"MTP_OPT_LAB_FORWARD_NEIGHBOR_WIDTH={config['forward_width']}",
                "MTP_OPT_LAB_FORWARD=generated",
                f"MTP_OPT_LAB_SHARED_CACHE={int(config['shared_cache'])}",
            ]
    for marker in expected:
        # Match complete tokens, so widths 1 and 16 cannot be confused.
        if not re.search(re.escape(marker) + r"(?=\s|$)", text):
            raise RuntimeError(f"missing runtime marker or fallback: {marker}")
    return sorted(set(re.findall(r"MTP_OPT_LAB_[^\s]+", text)))


def read_work(text, ranks):
    records = {}
    for line in text.splitlines():
        marker = "MTP_TUNER_WORK "
        if marker in line:
            record = json.loads(line.split(marker, 1)[1])
            if record["rank"] in records:
                raise ValueError("duplicate rank workload record")
            records[record["rank"]] = record
    if set(records) != set(range(ranks)):
        raise ValueError("incomplete rank workload records")
    return [records[i] for i in range(ranks)]
