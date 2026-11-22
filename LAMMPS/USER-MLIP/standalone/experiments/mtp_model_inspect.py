"""Inspect original model bytes with the deployment reader and plan compatible kernels."""

import copy
import fcntl
import hashlib
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

from mtp_tuner_candidates import latest_candidates

HERE = Path(__file__).resolve().parent
NONLINEAR = {"q2", "fs", "n1", "n2"}
TERMINAL_ENERGY_POLICIES = ("on", "off", "compare")


def rss_limit(matrix):
    # Reports predating the explicit policy retain their original 5% gate.
    value = matrix.get("max_rss_growth", 0.05)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("max_rss_growth must be a finite nonnegative fraction")
    return value


def build_probe(work, jobs=4, compiler=None, zstd=False):
    """Fresh standalone reader build: no LAMMPS, MPI, Python binding or conversion needed."""
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=False)
    command = [
        "cmake",
        "-S",
        str(HERE.parent),
        "-B",
        str(work),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DMTP_BACKEND=CPU",
        "-DMTP_BUILD_ADAPTERS=OFF",
        "-DMTP_BUILD_MPI_TESTS=OFF",
        "-DMTP_BUILD_TESTS=ON",
        "-DMTP_ZSTD=" + ("ON" if zstd else "OFF"),
    ]
    if compiler:
        command.append("-DCMAKE_CXX_COMPILER=" + compiler)
    for label, args in [
        ("configure", command),
        ("build", ["cmake", "--build", str(work), "--target", "mtp_model_probe", "-j", str(jobs)]),
    ]:
        with (work / (label + ".log")).open("w") as stream:
            subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=1800)
    return work / "mtp_model_probe"


def cached_probe(work, cache, identity, jobs=4, compiler=None, zstd=False):
    """Cache the executable, never the model inspection result."""
    started = time.monotonic()
    key = hashlib.sha256(
        json.dumps(
            {"schema": 1, "identity": identity, "compiler": compiler, "zstd": zstd}, sort_keys=True
        ).encode()
    ).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    entry = cache / ("inspector-" + key)
    target = work / "mtp_model_probe"
    with (cache / ("inspector-" + key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        hit = False
        try:
            record = json.loads((entry / "record.json").read_text())
            binary = entry / "mtp_model_probe"
            hit = (
                isinstance(record, dict)
                and record.get("key") == key
                and record.get("sha256") == hashlib.sha256(binary.read_bytes()).hexdigest()
            )
        except (OSError, ValueError, KeyError):
            pass
        if hit:
            work.mkdir(parents=True, exist_ok=False)
            shutil.copy2(binary, target)
        else:
            target = build_probe(work, jobs, compiler, zstd)
            entry.mkdir(exist_ok=True)
            temporary = entry / "probe.tmp"
            shutil.copy2(target, temporary)
            temporary.replace(entry / "mtp_model_probe")
            record = {"key": key, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
            temporary = entry / "record.tmp"
            temporary.write_text(json.dumps(record) + "\n")
            temporary.replace(entry / "record.json")
    return target, dict(record, cache_hit=hit, elapsed_seconds=time.monotonic() - started)


def inspect_model(model, probe):
    path = Path(model).resolve(strict=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    p = subprocess.run(
        [str(probe), "--tuner-json", str(path)],
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    if p.returncode:
        raise ValueError(f"model inspection failed for {path}: {p.stderr.strip()}")
    info = json.loads(p.stdout)
    if info.get("schema") != 1 or info.get("sha256") != digest:
        raise ValueError("model inspector schema/hash mismatch; rebuild the inspector")
    if "radial_size" not in info:
        # Older optional probe binaries only classified the eight-term fast path.
        info["ordinary_chebyshev"] = info["radial8"]
        info["radial_size"] = 8 if info["radial8"] else None
    if info.get("head") not in NONLINEAR | {"linear", "li"}:
        raise ValueError("model inspector reported an unsupported head")
    rows = info["basic_indices"]
    if (
        not rows
        or len(rows) > 4096
        or any(
            len(r) != 4
            or any(type(i) is not int or i < 0 for i in r)
            or r[0] >= info["radial_channels"]
            for r in rows
        )
    ):
        raise ValueError("unsupported basic indices for generated kernels")
    reasons = []
    forward_radial = info["ordinary_chebyshev"] and 1 <= info["radial_size"] <= 64
    if info["radial_size"] is None:
        reasons.append("rebuild the model inspector to discover the radial shape")
    elif not forward_radial and info["head"] in NONLINEAR:
        reasons.append(
            "batched nonlinear heads require 1–64 ordinary Chebyshev terms on every species pair"
        )
    if info["scalar_gather"]:
        reasons.append("scalar-gather models do not use the shared batched path")
    info.update(
        path=str(path),
        basic_count=len(rows),
        nu_max=max(sum(r[1:]) for r in rows),
        forward_radial_supported=forward_radial,
        optimization_supported=not reasons,
        fallback_reasons=reasons,
    )
    return info


def mapping_indices(mapping, info):
    if not mapping:
        raise ValueError("provide one model species index or element symbol per LAMMPS atom type")
    result = []
    for value in mapping:
        if type(value) is int or isinstance(value, str) and value.isdecimal():
            index = int(value)
        elif isinstance(value, str) and value and info["elements"].count(value) == 1:
            index = info["elements"].index(value)
        else:
            raise ValueError(
                f"unknown or ambiguous species mapping {value!r}; use explicit indices"
            )
        if not 0 <= index < info["species_count"]:
            raise ValueError("species mapping exceeds model species count")
        result.append(index)
    return result


def terminal_energy_candidates(configs, head, policy):
    if policy is not None and policy not in TERMINAL_ENERGY_POLICIES:
        raise ValueError("terminal_energy must be on, off or compare")
    result = []
    for c in configs:
        eligible = head == "linear" and c["precision"] == "fp64" and not c.get("forward_graph_fp32")
        enabled = c.get("fold_terminal_energy", eligible)
        if type(enabled) is not bool or (enabled and not eligible):
            raise ValueError("fold_terminal_energy requires a boolean and a classic FP64 MTP")
        if policy == "compare" and eligible:
            result.append(dict(c, fold_terminal_energy=False, comparison_role="baseline"))
            result.append(
                dict(
                    c,
                    name=c["name"] + "_fold_on",
                    fold_terminal_energy=True,
                    comparison_role="candidate",
                )
            )
        else:
            if policy is not None:
                enabled = eligible and policy == "on"
            result.append(dict(c, fold_terminal_energy=enabled))
    return result


def model_candidates(info, spec):
    nonlinear = info["head"] in NONLINEAR
    explicit = spec.get("variants") is not None
    if explicit and (not isinstance(spec["variants"], list) or not spec["variants"]):
        raise ValueError("variants must be a nonempty list")
    paired = spec.get("portfolio") == "fp64-reverse"
    precisions = spec.get("precisions", ["fp64"] if nonlinear or paired else ["fp64", "fp32"])
    if paired and (explicit or precisions != ["fp64"]):
        raise ValueError("fp64-reverse generates paired FP64 variants; use fp64 precision")
    if not precisions or any(p not in ("fp64", "fp32") for p in precisions):
        raise ValueError("precisions must contain fp64 and/or fp32")
    if nonlinear and not explicit and any(p != "fp64" for p in precisions):
        raise ValueError("nonlinear MTP-M heads support FP64 optimization only; use auto or fp64")
    generic = {
        "name": "fp64_generic",
        "precision": "fp64",
        "width": 0,
        "basic": "generic",
        "v512": False,
        "comparison_role": "baseline",
    }
    if not info["optimization_supported"]:
        if explicit:
            raise ValueError(
                "explicit variants cannot override model capability: "
                + "; ".join(info["fallback_reasons"])
            )
        return terminal_energy_candidates([generic], info["head"], spec.get("terminal_energy"))
    forward_radial = info.get("forward_radial_supported", True)
    spec = copy.deepcopy(spec)
    if spec.get("portfolio", "full") not in ("full", "compact", "fp64-reverse"):
        raise ValueError("portfolio must be full, compact or fp64-reverse")
    if forward_radial and spec.get("portfolio") == "compact" and not explicit:
        spec.setdefault("angular_modes", [0, 2] if info.get("nu_max", 0) >= 4 else [0])
    planned = (
        copy.deepcopy(spec.get("variants"))
        if explicit
        else latest_candidates(
            spec.get("widths", {"fp64": [8], "fp32": [16]}),
            precisions,
            spec.get("neighbor_widths", [8]),
            spec.get("forward_widths", [4] if paired else [4, 8]),
            spec.get("angular_modes", [0] if paired else [0, 2]),
            spec.get("prefer_512", False),
            radial_size=info.get("radial_size", 8),
        )
    )
    if not forward_radial:
        if explicit and any(c.get("forward_width") for c in planned):
            raise ValueError("forward variants require a supported ordinary Chebyshev basis")
        planned = [c for c in planned if not c.get("forward_width")]
        if paired:
            return terminal_energy_candidates([generic], info["head"], spec.get("terminal_energy"))
    if any(
        c.get("reverse_plan", 0) >= 4
        and (nonlinear or c.get("full_graph") or c.get("precision") != "fp64")
        for c in planned
    ):
        raise ValueError("shared-column variants require a compact FP64 force graph")
    if any(c.get("precision") not in precisions for c in planned):
        raise ValueError("explicit variants conflict with the requested precisions")
    if forward_radial and spec.get("portfolio") == "compact" and not explicit:
        parents = {c.get("parent") for c in planned}
        planned = [c for c in planned if c.get("radial_kernel") or c["name"] in parents]
    if nonlinear:
        if explicit and any(
            not c.get("forward_width") or c.get("terminal_weights") for c in planned
        ):
            raise ValueError("nonlinear variants require forward blocks and an unpruned full graph")
        planned = [c for c in planned if c.get("forward_width")]
        for c in planned:
            if c["precision"] != "fp64" and not c.get("forward_graph_fp32"):
                raise ValueError("nonlinear mixed variants require forward_graph_fp32")
            if c.get("forward_graph_fp32") and (
                c["precision"] != "fp32" or not c.get("reverse_plan")
            ):
                raise ValueError("forward_graph_fp32 requires fp32 precision and reverse plan")
            c.update(expected_head=info["head"], full_graph=True)
            # The established nonlinear baseline is C8/F4/N8 with the selected radial kernel,
            # ordinary angular contraction. Keep any explicit user roles.
            if not explicit:
                current = (
                    c["width"] == 8
                    and c["neighbor_width"] == 8
                    and c["forward_width"] == 4
                    and not c.get("angular_mode")
                    and not c.get("v512")
                )
                c["comparison_role"] = "baseline" if current else "candidate"
        if not planned:
            raise ValueError("nonlinear MTP-M optimization requires a forward neighbor block")
    if paired:
        controls = [c for c in planned if c.get("forward_accumulation")]
        planned = []
        for control in controls:
            control["comparison_role"] = "baseline"
            planned.append(control)
            coverage = info.get("fp64_reverse_blocks")
            if coverage is not None:
                needed = coverage["full_rules" if nonlinear else "nonterminal_rules"]
                if not coverage["packed"] or needed == 0:
                    continue
            trial = dict(
                control,
                name=control["name"].replace("_rp1b16", "_rp3b16"),
                reverse_plan=3,
                comparison_role="candidate",
            )
            planned.append(trial)
    # The generic plugin always validates snapshots, but its much slower MD
    # samples are optional when selecting among existing optimized variants.
    if spec.get("include_generic", nonlinear and spec.get("portfolio", "full") == "full"):
        planned.insert(0, generic)
    return terminal_energy_candidates(planned, info["head"], spec.get("terminal_energy"))
