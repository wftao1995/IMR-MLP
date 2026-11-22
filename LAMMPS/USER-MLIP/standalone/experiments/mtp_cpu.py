#!/usr/bin/env python3
"""Unified CPU entry for short-range MTP/MTP-M .mtp and .gpm models.

inspect: read model capabilities without conversion.
build/tune: compile model-compatible candidates; tune also screens fresh timings.
screen/confirm/verify/audit: reuse the established measurement and acceptance tools.
export/check: export independently supported model/plugin bundles and check identities.
Run a subcommand with --help for its options. RSS growth defaults to 10% for new builds.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from mtp_model_inspect import (
    TERMINAL_ENERGY_POLICIES,
    build_probe,
    inspect_model,
    model_candidates,
    rss_limit,
)
from run_mtp_ablation import MODE_HELP, performance_mode
from tune_mtp_cpu import FIELDS, positive_int, within_limits
from tune_mtp_suite import build, read_spec, screen, write_json

HERE = Path(__file__).resolve().parent
DELEGATES = {
    "reverse-access": ("analyze_reverse_access.py", []),
    "profile-report": ("analyze_mtp_profile.py", []),
    "export": ("mtp_cpu_deploy.py", ["export"]),
    "check": ("mtp_cpu_deploy.py", ["check"]),
    "screen": ("tune_mtp_suite.py", ["screen"]),
    "confirm": ("run_mtp_ablation.py", []),
    "verify": ("verify_mtp_confirmation.py", []),
    "audit": ("tune_mtp_suite.py", ["audit"]),
}


def precision_override(choice):
    if choice == "auto":
        return {}
    return {"precisions": ["fp64"] if choice == "fp64" else ["fp64", "fp32"]}


def prepare_spec(args):
    if args.spec:
        if args.model or args.data or args.mapping:
            raise ValueError("use either --spec or --model/--data/--mapping")
        overrides = {
            key: str(getattr(args, key).resolve(strict=True))
            for key in ("lmp", "lammps_src", "model_probe")
            if getattr(args, key) is not None
        }
        spec = read_spec(args.spec, overrides)
    else:
        if not all((args.model, args.data, args.mapping, args.lmp, args.lammps_src)):
            raise ValueError(
                "provide --model, --data, --mapping, --lmp and --lammps-src, or --spec"
            )
        spec = {
            "lmp": str(args.lmp.resolve(strict=True)),
            "lammps_src": str(args.lammps_src.resolve(strict=True)),
            "cases": [
                {
                    "name": args.name,
                    "model": str(args.model.resolve(strict=True)),
                    "data": str(args.data.resolve(strict=True)),
                    "mapping": args.mapping,
                    "replicate": args.replicate,
                    "timestep": args.timestep,
                }
            ],
        }
    for key in (
        "lmp",
        "lammps_src",
        "compiler",
        "arch_flags",
        "max_rss_growth",
        "zstd",
        "model_probe",
        "portfolio",
        "terminal_energy",
    ):
        value = getattr(args, key)
        if value is not None:
            spec[key] = str(value.resolve(strict=True)) if isinstance(value, Path) else value
    spec.update(precision_override(args.precision))
    for key in ("widths", "neighbor_widths", "forward_widths", "angular_modes"):
        if getattr(args, key) is not None:
            spec[key] = getattr(args, key)
    spec.setdefault("max_rss_growth", 0.10)
    rss_limit(spec)
    return spec


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in DELEGATES:
        name, tail = argv[0], argv[1:]
        script, prefix = DELEGATES[name]
        if name == "confirm" and not any(a in ("-h", "--help") for a in tail):
            for option, value in (("--steps", "2000"), ("--warmup", "200"), ("--repeats", "5")):
                if not any(a == option or a.startswith(option + "=") for a in tail):
                    tail += [option, value]
        return subprocess.run(
            [sys.executable, str(HERE / script), *prefix, *tail], check=False
        ).returncode
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    model_options = argparse.ArgumentParser(add_help=False)
    model_options.add_argument(
        "--precision",
        choices=("auto", "fp64", "both"),
        default="auto",
        help="auto: linear FP64+mixed graph, nonlinear FP64 only",
    )
    p = sub.add_parser(
        "inspect", parents=[model_options], help="inspect .mtp/.gpm using the deployment reader"
    )
    p.add_argument("--model", type=Path, required=True)
    p.add_argument(
        "--output", type=Path, required=True, help="new directory for metadata and reader build"
    )
    p.add_argument("--model-probe", type=Path, help="optional prebuilt mtp_model_probe")
    p.add_argument("--portfolio", choices=("full", "compact", "fp64-reverse"), default="full")
    terminal_energy_help = "classic FP64 MTP: on (default), off, or paired off/on builds"
    p.add_argument("--terminal-energy", choices=TERMINAL_ENERGY_POLICIES, help=terminal_energy_help)
    p.add_argument("--build-jobs", "--jobs", type=positive_int, default=4)
    p.add_argument("--compiler")
    p.add_argument(
        "--zstd", action="store_true", help="enable compressed GPM support; requires libzstd"
    )
    for command in ("build", "tune"):
        p = sub.add_parser(
            command,
            parents=[model_options],
            help="build compatible candidates" + (" and measure" if command == "tune" else ""),
        )
        p.add_argument(
            "--spec", type=Path, help="multi-case suite JSON; paths relative to that file"
        )
        p.add_argument("--model", type=Path)
        p.add_argument("--data", type=Path)
        p.add_argument(
            "--mapping",
            "--elements",
            nargs="+",
            help="one model index or element symbol per LAMMPS atom type",
        )
        p.add_argument("--name", default="model")
        p.add_argument("--replicate", nargs=3, type=positive_int, default=[1, 1, 1])
        p.add_argument("--timestep", "--md-timestep", type=float, default=0.001)
        p.add_argument("--lmp", "--lammps", type=Path)
        p.add_argument("--lammps-src", "--lammps-source", type=Path)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--compiler")
        p.add_argument(
            "--arch-flags", help="default: -march=native; use --arch-flags=... for leading '-' "
        )
        p.add_argument("--build-cache", type=Path)
        p.add_argument("--build-jobs", "--jobs", type=positive_int, default=4)
        p.add_argument("--portfolio", choices=("full", "compact", "fp64-reverse"))
        p.add_argument(
            "--terminal-energy", choices=TERMINAL_ENERGY_POLICIES, help=terminal_energy_help
        )
        p.add_argument("--model-jobs", type=positive_int, default=1)
        p.add_argument(
            "--variant-jobs",
            type=positive_int,
            default=1,
            help="independent plugin builds per model; each uses up to --build-jobs workers",
        )
        p.add_argument("--model-probe", type=Path)
        p.add_argument("--zstd", action="store_true", default=None)
        p.add_argument("--widths", nargs="+", type=int)
        p.add_argument("--neighbor-widths", nargs="+", type=int)
        p.add_argument("--forward-widths", nargs="+", type=int)
        p.add_argument("--angular-modes", nargs="+", type=int)
        p.add_argument(
            "--max-rss-growth", type=float, help="fraction; default 0.10 (10%%) for new matrices"
        )
        if command == "tune":
            p.add_argument("--scratch-root", type=Path)
            p.add_argument("--ranks", nargs="+", type=positive_int)
            p.add_argument("--launcher", default="mpirun --nooversubscribe --bind-to none")
            p.add_argument(
                "--modes",
                nargs="+",
                type=performance_mode,
                help=MODE_HELP,
                default=["md", "force"],
            )
            p.add_argument("--steps", type=positive_int, default=1000)
            p.add_argument("--warmup", type=positive_int, default=200)
            p.add_argument("--repeats", type=positive_int, default=3)
            p.add_argument("--mixed-limits", type=Path)
    for command in DELEGATES:
        sub.add_parser(command, help="delegate to the existing tool; use this subcommand's --help")
    args = parser.parse_args(argv)
    try:
        out = args.output.resolve()
        if out.exists():
            raise ValueError(
                "output directory must be new; existing measurements are never overwritten"
            )
        if args.command == "inspect":
            out.mkdir(parents=True)
            probe = (
                args.model_probe.resolve(strict=True)
                if args.model_probe
                else build_probe(out / "inspector", args.build_jobs, args.compiler, args.zstd)
            )
            info = inspect_model(args.model, probe)
            write_json(out / "model-info.json", info)
            candidates = model_candidates(
                info,
                {
                    "portfolio": args.portfolio,
                    "terminal_energy": args.terminal_energy,
                    **precision_override(args.precision),
                },
            )
            write_json(out / "candidates.json", candidates)
            print(json.dumps({k: v for k, v in info.items() if k != "basic_indices"}, indent=2))
            return 0
        spec = prepare_spec(args)
        limits = None
        if args.command == "tune":
            if len(set(args.modes)) != len(args.modes):
                raise ValueError("duplicate task modes")
            limits = json.loads(args.mixed_limits.read_text()) if args.mixed_limits else None
            if limits is not None and (
                set(limits) != set(FIELDS) or not within_limits(dict.fromkeys(FIELDS, 0), limits)
            ):
                raise ValueError("mixed limits must contain three finite nonnegative bounds")
        out.mkdir(parents=True)
        spec_path = out / "requested-spec.json"
        write_json(spec_path, spec)
        build(
            read_spec(spec_path),
            out / "build",
            args.build_jobs,
            args.build_cache,
            args.model_jobs,
            args.variant_jobs,
        )
        print("Matrix:", out / "build" / "matrix.json", flush=True)
        if args.command == "tune":
            failed = False
            for mode in args.modes:
                result = screen(
                    out / "build" / "matrix.json",
                    out / ("screen-" + mode),
                    args.ranks,
                    args.launcher,
                    args.steps,
                    args.warmup,
                    args.repeats,
                    limits,
                    mode,
                    args.scratch_root,
                )
                failed |= result["status"] != "complete"
            return int(failed)
        return 0
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"mtp_cpu: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
