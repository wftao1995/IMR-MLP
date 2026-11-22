#!/usr/bin/env python3
"""Interleave prebuilt CPU variants and retain accuracy, timing and per-rank RSS.

A JSON matrix supplies lmp, reference_plugin, cases (model/data/mapping/replicate),
and configs (tuner candidate dictionaries with plugin and optional case/parent).
This runner never selects a production configuration. The tuner handles selection.
"""

import argparse
import datetime
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from mtp_tuner_candidates import is_experimental, read_work, validate_markers
from mtp_tuner_storage import (
    load_checkpoint,
    open_session,
    preserve_incomplete,
    rank_storage,
    save_checkpoint,
)
from tune_mtp_cpu import (
    FIELDS,
    compare_snapshots,
    cpu_list,
    default_template,
    force_snapshot_task,
    machine_info,
    parse_timing,
    positive_int,
    read_forces,
    read_observables,
    read_rank_affinity,
    render_input,
    run_command,
    sha256,
    snapshot_task,
    timing_task,
    validate_binding,
    within_limits,
)


def allocated_cores():
    seen, cpus = set(), []
    for cpu in sorted(os.sched_getaffinity(0)):
        siblings = Path(
            f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
        ).read_text()
        if siblings not in seen:
            seen.add(siblings)
            cpus.append(cpu)
    return cpus


def execution_layout(config, available):
    """Select physical cores by allocation-relative index, never outside the allocation."""
    indices = config.get("cpu_indices", list(range(len(available))))
    if (
        not isinstance(indices, list)
        or not indices
        or any(type(i) is not int or not 0 <= i < len(available) for i in indices)
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("cpu_indices must be unique indices into the allocated cores")
    cores = [available[i] for i in indices]
    grid = config.get("processors")
    if grid is not None and (
        not isinstance(grid, list)
        or len(grid) != 3
        or any(type(n) is not int or n <= 0 for n in grid)
        or grid[0] * grid[1] * grid[2] != len(cores)
    ):
        raise ValueError("processors must be three positive dimensions whose product is ranks")
    if config.get("numa_policy", "default") not in ("default", "local", "interleave"):
        raise ValueError("numa_policy must be default, local or interleave")
    return cores, grid


def read_processor_grid(text):
    grids = re.findall(r"(\d+) by (\d+) by (\d+) MPI processor grid", text)
    if not grids:
        raise ValueError("LAMMPS processor grid is absent")
    return [int(n) for n in grids[-1]]


MODE_HELP = "standard, md, force, energy, rebuild or energy-N (NVE, PE every N steps, 0 for none)"


def performance_mode(mode):
    if mode in ("standard", "md", "force", "energy", "rebuild"):
        return mode
    match = re.fullmatch(r"energy-(0|[1-9][0-9]{0,9})", mode)
    if match and int(match[1]) <= 2**31 - 1:
        return mode
    raise argparse.ArgumentTypeError(MODE_HELP)


def scheduled_energy_requests(mode, warmup, steps):
    if not mode.startswith("energy-"):
        return None
    every = int(mode.removeprefix("energy-"))
    return (warmup + steps) // every - warmup // every if every else 0


def performance_task(mode, warmup, steps):
    if mode == "force" or mode.startswith("energy-"):
        task = ["unfix mtptune_integrator"] if mode == "force" else []
        task.append("thermo_style custom step atoms")
        if mode == "force":
            task.append("thermo 1000000")
        else:
            # A numeric thermo interval can also schedule the PE compute on the last
            # step of each run. Keep thermo outside both loops at every PE cadence.
            task += [
                f"variable mtptune_after equal step+{max(warmup, steps) + 1}",
                "thermo v_mtptune_after",
            ]
        task += [
            "uncompute thermo_press",
            "uncompute thermo_pe",
            "uncompute thermo_temp",
        ]
        if mode not in ("force", "energy-0"):
            every = int(mode.removeprefix("energy-"))
            task += [
                "compute mtptune_pe all pe",
                f"fix sample_energy all ave/time {every} 1 {every} c_mtptune_pe",
            ]
        return "\n".join([*task, f"run {warmup} post no", f"run {steps}"])
    task = timing_task(warmup, steps).replace(
        "thermo_style custom step pe pxx", "thermo_style custom step pe ke etotal temp pxx"
    )
    if mode == "energy":
        return task.replace(
            "thermo 1000000", "thermo 1000000\nfix sample_energy all ave/time 1 1 1 c_thermo_pe"
        )
    return task.replace("thermo 1000000", "thermo 20") if mode == "md" else task


def snapshot_terminal_energy(enabled, text, ranks):
    records = re.findall(r"^MTP_FOLD_TERMINAL_ENERGY=(\w+) active=(\d+)\s*$", text, re.MULTILINE)
    if not records:
        return "inactive" if enabled else "off"
    if not enabled or len(records) != ranks or len(set(records)) != 1:
        raise ValueError("terminal energy snapshot markers disagree with the build or MPI ranks")
    status = records[0][0]
    if status not in ("ready", "fallback"):
        raise ValueError(f"unknown terminal energy snapshot marker: {status}")
    return status


def force_timing_flags(text, ranks):
    rows = re.findall(r"MTP_OPT_STEP rank=(\d+) step=\d+ eflag=(\d+) vflag=(\d+)", text)
    if sorted(int(r) for r, _, _ in rows) != list(range(ranks)) or any(
        int(e) or int(v) for _, e, v in rows
    ):
        raise ValueError("force timing requires verified eflag=0/vflag=0 on every rank")
    if "MTP_FOLD_TERMINAL_ENERGY=" in text or re.search(
        r"MTP_OPT_STEP[^\n]* folded_energy=1\b", text
    ):
        raise ValueError("force timing unexpectedly initialized or used terminal energy folding")
    return "eflag0-vflag0-v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse verified checkpoints in the same allocation only",
    )
    parser.add_argument("--launcher", default="mpirun --oversubscribe --bind-to none")
    parser.add_argument("--ranks", type=positive_int)
    parser.add_argument(
        "--cpu-list", type=cpu_list, help="explicit CPUs from the scheduler allocation"
    )
    parser.add_argument(
        "--scratch-root",
        type=Path,
        help="single-node shared local directory for rank records; archived even on failure",
    )
    parser.add_argument(
        "--fresh-snapshots",
        action="store_true",
        help="disable identical generic/reference snapshot reuse for overhead comparisons",
    )
    parser.add_argument("--steps", type=positive_int, default=1000)
    parser.add_argument("--warmup", type=positive_int, default=200)
    parser.add_argument("--repeats", type=positive_int, default=3)
    parser.add_argument(
        "--mode",
        type=lambda m: m if m in ("nve", "profile") else performance_mode(m),
        help=MODE_HELP + "; nve and profile are diagnostics. Defaults to the screening workload.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[4928459, 20261106, 1357911])
    parser.add_argument("--profile-ranks", default="0,24,48,72")
    parser.add_argument("--mpi-profile", type=Path, help="diagnostic-only PMPI shared library")
    parser.add_argument(
        "--session-id",
        help="unique local benchmark session ID on a machine without a scheduler",
    )
    args = parser.parse_args()
    if any(int(os.environ.get(k, "1")) != 1 for k in ("SLURM_JOB_NUM_NODES", "SLURM_NNODES")):
        parser.error("this runner requires a single-node allocation")
    allocation = os.environ.get("SLURM_JOB_ID", os.environ.get("PBS_JOBID"))
    if args.session_id and allocation:
        parser.error("--session-id cannot override a scheduler allocation")
    matrix = json.loads(args.matrix.read_text())
    if args.mode is None:
        try:
            args.mode = performance_mode(matrix.get("screen_mode", "standard"))
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
    if not matrix.get("cases") or not matrix.get("configs"):
        parser.error(
            "matrix has no cases/candidates; no new configuration qualified for confirmation"
        )
    out = args.output.resolve()
    cpus = args.cpu_list or allocated_cores()
    if not set(cpus) <= set(os.sched_getaffinity(0)):
        parser.error("CPU list lies outside the allowed affinity mask")
    siblings = {
        Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text()
        for cpu in cpus
    }
    if len(siblings) != len(cpus):
        parser.error("use one CPU per physical core")
    if args.ranks is not None:
        if not 0 < args.ranks <= len(cpus):
            parser.error("rank count exceeds allocated physical cores")
        cpus = cpus[: args.ranks]
    ranks = len(cpus)
    env = dict(
        os.environ,
        MTP_LAB_CPU_LIST=json.dumps(cpus),
        MTP_OPT_LAB_TRACE="1",
        MTP_OPT_LAB_WORK="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        I_MPI_PIN="0",
        OMPI_MCA_hwloc_base_binding_policy="none",
    )
    diagnostic = any(c.get("profile_stages") for c in matrix["configs"])
    if diagnostic and args.mode != "profile":
        parser.error("profile builds must run in diagnostic profile mode")
    if args.mode == "profile":
        env["MTP_OPT_LAB_PROFILE_RANKS"] = args.profile_ranks
    env.pop("MTP_OPT_LAB_STEP", None)
    limits = dict(zip(FIELDS, (1e-8, 1e-10, 1e-8)))
    reference = {
        "name": "reference",
        "precision": "fp64",
        "width": 0,
        "basic": "external",
        "plugin": matrix["reference_plugin"],
    }
    result = {
        "matrix": matrix,
        "matrix_sha256": sha256(args.matrix),
        "machine": machine_info(cpus),
        "lammps_sha256": sha256(Path(matrix["lmp"])),
        "args": vars(args).copy(),
        "scheduled_energy_requests": scheduled_energy_requests(args.mode, args.warmup, args.steps),
        "allocation": allocation or args.session_id,
        "allocation_kind": "scheduler" if allocation else "unmanaged_session",
        "rank_output_protocol": "rank-files-v1",
        "rank_storage": "local-archive-v1" if args.scratch_root else "shared-files-v1",
        "diagnostic": args.mode == "profile" or bool(args.mpi_profile),
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "ranks": ranks,
        "cpus": cpus,
        "cases": {},
        "status": "running",
        "scheduler_environment": {
            key: os.environ.get(key)
            for key in (
                "SLURM_NTASKS",
                "SLURM_CPUS_PER_TASK",
                "SLURM_CPUS_ON_NODE",
                "SLURM_JOB_CPUS_PER_NODE",
            )
        },
        "mpi_profile_sha256": sha256(args.mpi_profile) if args.mpi_profile else None,
    }
    result["args"] = {k: str(v) if isinstance(v, Path) else v for k, v in result["args"].items()}
    result["plugin_hashes"] = {
        c["name"]: sha256(Path(c["plugin"])) for c in [reference, *matrix["configs"]]
    }
    if (
        matrix.get("reference_plugin_sha256", result["plugin_hashes"]["reference"])
        != result["plugin_hashes"]["reference"]
    ):
        parser.error("reference plugin changed since build")
    for config in matrix["configs"]:
        if (
            config.get("sha256", result["plugin_hashes"][config["name"]])
            != result["plugin_hashes"][config["name"]]
        ):
            parser.error(f"plugin changed since build: {config['name']}")
    for case in matrix["cases"]:
        for key in ("model", "data"):
            if case.get(key + "_sha256", sha256(Path(case[key]))) != sha256(Path(case[key])):
                parser.error(f"{case['name']}: {key} changed since build")

    identity = {
        k: result[k]
        for k in (
            "matrix_sha256",
            "machine",
            "lammps_sha256",
            "allocation",
            "cpus",
            "plugin_hashes",
        )
    }
    identity["args"] = {k: v for k, v in result["args"].items() if k != "resume"}
    identity["inputs"] = {
        c["name"]: {k: sha256(Path(c[k])) for k in ("model", "data")} for c in matrix["cases"]
    }
    identity["tools"] = {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")}
    identity["environment"] = {
        k: v
        for k, v in env.items()
        if k.startswith(("OMPI_", "I_MPI_", "MTP_", "OMP_", "MKL_", "OPENBLAS_"))
        or k in ("PATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "LOADEDMODULES")
    }
    session_lock = open_session(out, identity, args.resume)
    result["resumed"] = args.resume
    result["reused_checkpoints"] = []

    def save():
        tmp = out / "results.tmp"
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        tmp.replace(out / "results.json")

    def execute(case, config, tag, task, seed=4928459):
        selected_cpus, grid = execution_layout(config, cpus)
        selected_ranks = len(selected_cpus)
        work = out / case["name"] / f"{config['name']}-{tag}"
        outputs = []
        for line in task.splitlines():
            tokens = shlex.split(line)
            if tokens and tokens[0] in ("dump", "write_dump"):
                outputs.append(Path(tokens[5 if tokens[0] == "dump" else 3]))
        if args.resume:
            checkpoint = load_checkpoint(work)
            if checkpoint is not None:
                result["reused_checkpoints"].append(str(work))
                return checkpoint
            preserve_incomplete(work, outputs)
        work.mkdir(parents=True)
        template = default_template(
            case.get("replicate", [1, 1, 1]), 300, case.get("timestep", 0.001), 2
        )
        if slab := case.get("frozen_prefix"):
            atoms, frozen = slab["atoms_per_cell"], slab["frozen_atoms"]
            if type(atoms) is not int or type(frozen) is not int or not 0 < frozen < atoms:
                raise ValueError("invalid frozen slab atom counts")
            template = template.replace(
                "velocity all create ",
                f'variable mtptune_mobile atom "((id-1)%{atoms})>={frozen}"\n'
                "group mtptune_mobile variable mtptune_mobile\n"
                f'if "$(count(mtptune_mobile)*{atoms}) != $(count(all)*{atoms - frozen})" '
                'then "quit 1"\n'
                "velocity mtptune_mobile create ",
                1,
            ).replace(
                "fix mtptune_integrator all nve", "fix mtptune_integrator mtptune_mobile nve", 1
            )
        if case.get("no_virial"):
            task = "\n".join(
                re.sub(r"\s+p(?:xx|yy|zz|xy|xz|yz)\b", "", line)
                if line.startswith("thermo_style ")
                else re.sub(r"\$\(p(?:xx|yy|zz|xy|xz|yz):%\.17g\)", "0", line)
                if line.startswith('print "MTP_TUNER_')
                else line
                for line in task.splitlines()
            )
        template = template.replace("4928459", str(seed))
        if grid is not None:
            template = template.replace(
                "read_data ", "processors " + " ".join(map(str, grid)) + "\nread_data ", 1
            )
        if args.mode == "rebuild":
            template = template.replace("every 1 delay 0 check yes", "every 10 delay 0 check no")
        inp, log = work / "input.in", work / "output.log"
        inp.write_text(
            render_input(
                template,
                Path(config["plugin"]),
                Path(case["model"]),
                Path(case["data"]),
                case["mapping"],
                task,
            )
        )
        local_env = env.copy()
        if tag == "force-flags":
            local_env["MTP_OPT_LAB_STEP"] = "1"
        local_env["MTP_LAB_CPU_LIST"] = json.dumps(selected_cpus)
        if args.mpi_profile:
            diagnostic = work / "mpi-profile"
            diagnostic.mkdir()
            local_env["MTP_MPI_DIAGNOSTICS_DIR"] = str(diagnostic)
            local_env["LD_PRELOAD"] = str(args.mpi_profile.resolve()) + (
                ":" + local_env["LD_PRELOAD"] if local_env.get("LD_PRELOAD") else ""
            )
        if "mpi_yield_when_idle" in config:
            value = config["mpi_yield_when_idle"]
            if type(value) is not int or value not in (0, 1):
                raise ValueError("mpi_yield_when_idle must be 0 or 1")
            local_env["OMPI_MCA_mpi_yield_when_idle"] = str(value)
        with rank_storage(work, args.scratch_root) as (rss, rank_logs):
            local_env["MTP_TUNER_RSS_DIR"] = str(rss)
            local_env["MTP_TUNER_RANK_LOG_DIR"] = str(rank_logs)
            target = [matrix["lmp"], "-log", "none", "-in", str(inp)]
            numa = config.get("numa_policy", "default")
            if numa != "default":
                executable = shutil.which("numactl")
                if not executable:
                    raise ValueError("numactl is required by the requested memory policy")
                target = [
                    executable,
                    "--localalloc" if numa == "local" else "--interleave=all",
                    *target,
                ]
            command = [
                *shlex.split(config.get("launcher", args.launcher)),
                "-n",
                str(selected_ranks),
                sys.executable,
                str(Path(__file__).with_name("mtp_rank_launch.py")),
                *target,
            ]
            (work / "command.json").write_text(json.dumps(command))
            launched = time.monotonic()
            text = run_command(command, work, local_env, log, 1800, rank_logs, selected_ranks)
            launch_wall_seconds = time.monotonic() - launched
            check = dict(config)
            if config.get("expected_forward_fallback"):
                check["forward_width"] = 0
                if "MTP_OPT_LAB_FORWARD=fallback" not in text.split():
                    raise RuntimeError(f"expected forward fallback absent: {log}")
            markers = validate_markers(check, text)
            actual_grid = read_processor_grid(text)
            if grid is not None and actual_grid != grid:
                raise RuntimeError("observed processor grid differs from the request")
            layout = read_rank_affinity(text, selected_ranks)
            validate_binding(layout, selected_cpus)
            peak = [
                json.loads((rss / f"rank-{r}.json").read_text())["maxrss_KiB"] / 1024
                for r in range(selected_ranks)
            ]
            sample = {
                "launch_wall_seconds": launch_wall_seconds,
                "ranks": selected_ranks,
                "cpus": selected_cpus,
                "processors": grid,
                "processor_grid": actual_grid,
                "numa_policy": numa,
                "launcher": config.get("launcher", args.launcher),
                "mpi_yield_when_idle": local_env.get("OMPI_MCA_mpi_yield_when_idle"),
                "log": str(log),
                "input_sha256": sha256(inp),
                "runtime_markers": markers,
                "affinity": layout,
                "rank_peak_rss_MiB": peak,
                "peak_rss_median_MiB": statistics.median(peak),
            }
            if config.get("pipeline") == "current":
                sample["rank_work"] = read_work(text, selected_ranks)
        # Publish only after rank records have been archived successfully.
        save_checkpoint(work, sample, outputs)
        return text, sample

    save()
    for case in matrix["cases"]:
        configs = [c for c in matrix["configs"] if c.get("case", case["name"]) == case["name"]]
        if not configs:
            continue
        rows = result["cases"][case["name"]] = {}
        result.setdefault("inputs", {})[case["name"]] = {
            "model": sha256(Path(case["model"])),
            "data": sha256(Path(case["data"])),
        }
        dump = out / f"{case['name']}-reference.dump"
        force_dump = dump.with_suffix(".force.dump")
        try:
            reference_text, reference_sample = execute(
                case,
                reference,
                "snapshot",
                snapshot_task(dump) + "\n" + force_snapshot_task(force_dump),
            )
            ref = read_forces(dump), read_observables(reference_text)
            force_ref = (
                read_forces(force_dump),
                read_observables(reference_text, "MTP_TUNER_FORCE_OBS"),
            )
        except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
            for config in configs:
                rows[config["name"]] = {
                    "valid": False,
                    "samples": [],
                    "error": f"reference failed: {exc}",
                }
            print("REFERENCE FAILED", case["name"], str(exc), flush=True)
            save()
            continue
        for config in configs:
            row = rows[config["name"]] = {"valid": False, "samples": []}
            try:
                path = out / f"{case['name']}-{config['name']}.dump"
                force_path = path.with_suffix(".force.dump")
                reuse = (
                    not args.fresh_snapshots
                    and config.get("basic") == "generic"
                    and result["plugin_hashes"][config["name"]]
                    == result["plugin_hashes"]["reference"]
                    and execution_layout(config, cpus) == execution_layout(reference, cpus)
                    and config.get("launcher", args.launcher) == args.launcher
                    and str(
                        config.get(
                            "mpi_yield_when_idle",
                            env.get("OMPI_MCA_mpi_yield_when_idle"),
                        )
                    )
                    == str(env.get("OMPI_MCA_mpi_yield_when_idle"))
                    and config.get("numa_policy", "default") == "default"
                )
                if reuse:
                    text, snap = reference_text, reference_sample
                    shutil.copy2(dump, path)
                    shutil.copy2(force_dump, force_path)
                    validate_markers(config, text)
                    row["snapshot_reused_from"] = "reference"
                else:
                    text, snap = execute(
                        case,
                        config,
                        "snapshot",
                        snapshot_task(path) + "\n" + force_snapshot_task(force_path),
                    )
                errors = compare_snapshots(ref, (read_forces(path), read_observables(text)))
                force_errors = compare_snapshots(
                    force_ref,
                    (read_forces(force_path), read_observables(text, "MTP_TUNER_FORCE_OBS")),
                )
                row.update(
                    errors=errors,
                    force_errors=force_errors,
                    force_probe="no-energy-compute-v1",
                    snapshot=snap,
                )
                if "fold_terminal_energy" in config:
                    row["terminal_energy"] = snapshot_terminal_energy(
                        config["fold_terminal_energy"], text, snap["ranks"]
                    )
                if args.mode in ("force", "energy-0"):
                    flags, diagnostic = execute(
                        case, config, "force-flags", performance_task(args.mode, 1, 1)
                    )
                    row["force_timing_flags"] = force_timing_flags(flags, diagnostic["ranks"])
                    row["force_timing_diagnostic"] = diagnostic
                if config["precision"] == "fp64" and not all(
                    within_limits(e, limits) for e in (errors, force_errors)
                ):
                    raise ValueError("FP64 energy/force-only numerical limits exceeded")
                if (
                    is_experimental(config)
                    and config["precision"] == "fp32"
                    and not config.get("parent")
                    and not config.get("forward_graph_fp32")
                ):
                    raise ValueError(
                        "experimental mixed precision requires an existing mixed parent"
                    )
                if config.get("forward_graph_fp32"):
                    study = config.get("study_limits", {})
                    if set(study) != set(FIELDS) or not all(
                        math.isfinite(v) and v > 0 for v in study.values()
                    ):
                        raise ValueError(
                            "forward-only mixed experiments require finite positive study_limits"
                        )
                    if not all(within_limits(e, study) for e in (errors, force_errors)):
                        raise ValueError("forward-only mixed study limits exceeded")
                    row["study_only"] = True
                if config.get("parent"):
                    parent = rows.get(config["parent"], {})
                    if not parent.get("valid"):
                        raise ValueError("mixed parent failed")
                    envelope = {k: 1.1 * max(parent["errors"][k], limits[k]) for k in FIELDS}
                    row["engineering_limits"] = envelope
                    force_envelope = {
                        k: 1.1 * max(parent["force_errors"][k], limits[k]) for k in FIELDS
                    }
                    row["force_engineering_limits"] = force_envelope
                    if not within_limits(errors, envelope) or not within_limits(
                        force_errors, force_envelope
                    ):
                        raise ValueError(
                            "mixed experimental energy/force-only error exceeds parent envelope"
                        )
                row["valid"] = True
                row["report_only"] = bool(config.get("expected_forward_fallback"))
                if (
                    matrix.get("terminal_energy") == "compare"
                    and config.get("fold_terminal_energy")
                    and row["terminal_energy"] != "ready"
                ):
                    row.update(report_only=True, error="folding inactive in the energy snapshot")
            except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
                row["error"] = str(exc)
            save()
        repetitions = len(args.seeds) if args.mode == "nve" else args.repeats
        for rep in range(repetitions):
            # Reverse the same rotation on the second round of each pair (also for two configs).
            start = (rep - rep % 2) % len(configs)
            order = configs[start:] + configs[:start]
            if rep % 2:
                order = list(reversed(order))
            for config in order:
                row = rows[config["name"]]
                if not row["valid"]:
                    continue
                try:
                    task = performance_task(args.mode, args.warmup, args.steps)
                    if args.mode == "nve":
                        task = f"thermo_style custom step pe ke etotal temp\nthermo_modify format float %.17g\nthermo 1000\nrun {args.steps}\n"
                    text, sample = execute(
                        case,
                        config,
                        f"time{rep}",
                        task,
                        args.seeds[rep] if args.mode == "nve" else 4928459,
                    )
                    sample["repeat"] = rep
                    if args.mode == "nve":
                        sample["seed"] = args.seeds[rep]
                    else:
                        sample.update(parse_timing(text, args.steps))
                    row["samples"].append(sample)
                    print(
                        case["name"],
                        config["name"],
                        rep,
                        sample.get("seconds_per_step", "NVE"),
                        flush=True,
                    )
                except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
                    row.setdefault("failures", []).append(str(exc))
                    print("FAILED", case["name"], config["name"], str(exc), flush=True)
                save()
    result["status"] = (
        "complete"
        if all(
            r["valid"] and not r.get("failures")
            for rows in result["cases"].values()
            for r in rows.values()
        )
        else "completed_with_failures"
    )
    result["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    save()
    session_lock.close()
    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
