#!/usr/bin/env python3
"""Export a configuration supported by independent evidence, and check its deployment bundle."""

import argparse
import json
import shutil
import statistics
import tempfile
from pathlib import Path

from mtp_tuner_candidates import is_experimental
from tune_mtp_cpu import FIELDS, machine_info, quoted, sha256, within_limits
from tune_mtp_suite import rank_rows, write_json
from verify_mtp_confirmation import verify


def choose(reports, case, name=None, mixed_limits=None):
    verdict = verify(reports)
    if mixed_limits is not None and (
        set(mixed_limits) != set(FIELDS)
        or not within_limits(dict.fromkeys(FIELDS, 0), mixed_limits)
    ):
        raise ValueError("mixed limits require three finite nonnegative bounds")
    configs = {c["name"]: c for c in reports[0]["matrix"]["configs"] if c.get("case", case) == case}
    rankings = [rank_rows(report, case, mixed_limits)[0] for report in reports]
    eligible = set(configs)
    for ranking in rankings:
        eligible &= {r["name"] for r in ranking if r["eligible"]}
    eligible = {
        n
        for n in eligible
        if not is_experimental(configs[n]) or verdict["accepted"].get(case, {}).get(n, False)
    }
    if name is not None:
        if name not in eligible:
            raise ValueError(
                "requested configuration lacks independent acceptance or explicit precision limits"
            )
    else:
        if not eligible:
            raise ValueError(
                "no independently supported configuration satisfies the precision limits"
            )
        # Normalize within each allocation so a slower node cannot dominate selection.
        scores = {n: [] for n in eligible}
        for ranking in rankings:
            measured = {r["name"]: r["median_seconds_per_step"] for r in ranking}
            scale = min(measured[n] for n in eligible)
            for n in eligible:
                scores[n].append(measured[n] / scale)
        name = min(eligible, key=lambda n: (statistics.mean(scores[n]), n))
    return configs[name], verdict


def input_text(root, mapping):
    return "\n".join(
        [
            "# Include after read_data; atom type ordering must match manifest.json.",
            "plugin load " + quoted(root / "plugin.so"),
            "pair_style mlip/opt " + quoted(root / "model") + " " + " ".join(map(str, mapping)),
            "pair_coeff * *",
            "",
        ]
    )


def export_bundle(paths, case, output, name=None, mixed_limits=None):
    reports = [json.loads(p.read_text()) for p in paths]
    config, verdict = choose(reports, case, name, mixed_limits)
    first = reports[0]
    case_info = next(c for c in first["matrix"]["cases"] if c["name"] == case)
    model, plugin = Path(case_info["model"]), Path(config["plugin"])
    if sha256(model) != first["inputs"][case]["model"]:
        raise ValueError("model changed since validation")
    if sha256(plugin) != first["plugin_hashes"][config["name"]]:
        raise ValueError("plugin changed since validation")
    output = output.resolve()
    if output.exists():
        raise ValueError("bundle output must be new")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mtp-export-", dir=output.parent) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        shutil.copy2(model, staging / "model")
        shutil.copy2(plugin, staging / "plugin.so")
        evidence = {
            "scope": "independent_candidate_acceptance"
            if is_experimental(config)
            else "validated_existing_baseline",
            "case": case_info,
            "config": config,
            "mixed_limits": mixed_limits,
            "verification": verdict,
            "reports": [
                {
                    "source": str(p.resolve()),
                    "sha256": sha256(p),
                    "allocation": d["allocation"],
                    "mode": d["args"]["mode"],
                    "row": d["cases"][case][config["name"]],
                }
                for p, d in zip(paths, reports)
            ],
        }
        write_json(staging / "evidence.json", evidence)
        manifest = {
            "schema": 1,
            "config": config["name"],
            "precision": config["precision"],
            "scope": evidence["scope"],
            "mapping": case_info["mapping"],
            "validated_data_sha256": first["inputs"][case]["data"],
            "machine": {k: first["machine"][k] for k in ("cpu_model", "architecture")},
            "lammps_sha256": first["lammps_sha256"],
            "max_rss_growth": verdict["max_rss_growth"],
            "files": {n: sha256(staging / n) for n in ("model", "plugin.so", "evidence.json")},
        }
        write_json(staging / "manifest.json", manifest)
        (staging / "pair_style.in").write_text(input_text(output, case_info["mapping"]))
        (staging / "README.txt").write_text(
            "Use the validated LAMMPS binary and matching MPI/runtime environment on the recorded CPU.\n"
            "Run mtp_cpu.py check --bundle PATH --lmp LMP --write-input after moving this directory.\n"
            "Include pair_style.in after read_data. Check that atom types follow manifest.json mapping.\n"
            "The performance evidence applies to the recorded model, structure, task and parallel layout.\n"
        )
        staging.rename(output)
    return manifest


def check_bundle(root, lmp, write_input=False):
    root = root.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema") != 1 or set(manifest["files"]) != {
        "model",
        "plugin.so",
        "evidence.json",
    }:
        raise ValueError("unsupported bundle schema or file set")
    for name, digest in manifest["files"].items():
        if sha256(root / name) != digest:
            raise ValueError("bundle content changed: " + name)
    if sha256(lmp) != manifest["lammps_sha256"]:
        raise ValueError("LAMMPS binary differs from the validated executable")
    machine = machine_info([])
    if any(machine[k] != manifest["machine"][k] for k in ("cpu_model", "architecture")):
        raise ValueError("CPU differs from the validated build target; tune on this machine first")
    if write_input:
        (root / "pair_style.in").write_text(input_text(root, manifest["mapping"]))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("export")
    p.add_argument("--reports", type=Path, nargs="+", required=True)
    p.add_argument("--case", required=True)
    p.add_argument(
        "--config",
        help="optional explicit name; otherwise choose among accepted candidates and verified baselines",
    )
    p.add_argument("--mixed-limits", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("check")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--lmp", type=Path, required=True)
    p.add_argument("--write-input", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "export":
            result = export_bundle(
                args.reports,
                args.case,
                args.output,
                args.config,
                json.loads(args.mixed_limits.read_text()) if args.mixed_limits else None,
            )
        else:
            result = check_bundle(args.bundle, args.lmp, args.write_input)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, StopIteration) as error:
        parser.exit(1, f"mtp_cpu: {error}\n")


if __name__ == "__main__":
    main()
