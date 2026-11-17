#!/usr/bin/env python3
"""Run model-specific MTP variants on all allocated physical CPU cores.

The manifest, model inputs, generated plug-ins, and machine-specific LAMMPS
installation are supplied in LAB_ROOT; see FULLNODE_RESULTS_zh.md.
"""

import json
import math
import os
import re
import statistics
import subprocess
import sys
import traceback
from pathlib import Path

root = Path(os.environ["LAB_ROOT"]).resolve()
sys.path.insert(0, str(root / "package/standalone/experiments"))
from run_cpu_benchmark import command_input, quoted, read_dump, read_global

manifest = json.loads((root / "corpus/manifest.json").read_text())
if len(sys.argv) != 2:
    raise SystemExit("Usage: run_fullnode_benchmark.py GROUP_ID")
group = sys.argv[1]
cases = [c for c in manifest["cases"] if c["group"] == group]
if not cases:
    raise SystemExit(f"No cases match group {group!r}")
affinity = sorted(os.sched_getaffinity(0))
cpus = []
seen = set()
topology = []
for cpu in affinity:
    topo = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    socket = (topo / "physical_package_id").read_text().strip()
    core = (topo / "core_id").read_text().strip()
    siblings = (topo / "thread_siblings_list").read_text().strip()
    node = [
        p.name for p in Path(f"/sys/devices/system/cpu/cpu{cpu}").glob("node[0-9]*")
    ]
    topology.append(
        {"cpu": cpu, "socket": socket, "core": core, "siblings": siblings, "numa": node}
    )
    if siblings not in seen:
        seen.add(siblings)
        cpus.append(cpu)
if os.environ.get("MTP_LAB_LOGICAL_CPUS") == "1":
    cpus = affinity
ranks = len(cpus)
if ranks < 2:
    raise RuntimeError("Expected an allocated multicore compute node")
env = os.environ.copy()
env.update(
    MTP_LAB_CPU_LIST=json.dumps(cpus),
    MTP_OPT_LAB_TRACE="1",
    I_MPI_PIN="0",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    OMPI_MCA_hwloc_base_binding_policy="none",
)
launcher = (
    ["mpirun"]
    if os.environ["LAB_PLATFORM"] == "h2"
    else ["mpirun", "--oversubscribe", "--bind-to", "none"]
)
lmp = Path(os.environ["LAB_LMP"])
results = root / os.environ.get("MTP_LAB_OUTPUT_DIR", "results")
results.mkdir(exist_ok=True)
(results / "topology.json").write_text(
    json.dumps(
        {
            "hostname": os.uname().nodename,
            "cpus": cpus,
            "ranks": ranks,
            "affinity": affinity,
            "topology": topology,
        },
        indent=2,
    )
    + "\n"
)

variants = {"original": root / "original-build/mtp_standalone_plugin.so"}
for precision in ["fp64", "fp32"]:
    for width in (2, 4, 8, 16):
        variants[f"{precision}_{width}"] = (
            root / "plugins" / f"{group}-{precision}_{width}.so"
        )
variants["fp32_16v512"] = root / "plugins" / f"{group}-fp32_16v512.so"


def run(case, variant, label, text):
    name = case["name"]
    work = results / name
    work.mkdir(exist_ok=True)
    stem = f"{label}-{variant}"
    inp = work / f"{stem}.in"
    log = work / f"{stem}.log"
    inp.write_text(text)
    cmd = [
        *launcher,
        "-np",
        str(ranks),
        sys.executable,
        str(root / "rank-exec.py"),
        str(lmp),
        "-log",
        "none",
        "-in",
        str(inp),
    ]
    p = subprocess.run(
        cmd,
        cwd=work,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=900,
        check=False,
    )
    log.write_text(p.stdout)
    if p.returncode:
        raise RuntimeError(
            f"{stem}: MPI exited {p.returncode}, see {log}; tail: {p.stdout[-500:]}"
        )
    if variant != "original":
        width = re.search(r"_(\d+)", variant).group(1)
        if (
            "MTP_OPT_LAB_BASIC=generated" not in p.stdout
            or f"MTP_OPT_LAB_BATCH_WIDTH={width}" not in p.stdout
        ):
            raise RuntimeError(
                f"{stem}: expected generated kernel and width marker absent"
            )
        is_float = "MTP_OPT_LAB_GRAPH_PRECISION=fp32" in p.stdout
        if is_float != variant.startswith("fp32"):
            raise RuntimeError(f"{stem}: precision marker mismatch")
    return p.stdout


def inputs(case, plugin, dump=None, steps=None):
    model = root / "corpus" / case["model"]
    data = root / "corpus" / case["data"]
    if dump is not None:
        s = command_input(plugin, model, data, case["elements"], dump=dump)
    else:
        s = "\n".join(
            [
                f"plugin load {quoted(plugin)}",
                "units metal",
                "atom_style atomic",
                "boundary p p p",
                f"read_data {quoted(data)}",
                f"pair_style mlip/opt {quoted(model)} "
                + " ".join(map(str, range(len(case["elements"])))),
                "pair_coeff * *",
                "neighbor 2.0 bin",
                "neigh_modify every 1 delay 0 check yes",
                "velocity all create 300.0 4928459 mom yes rot yes dist gaussian loop geom",
                "fix integrator all nve",
                "timestep 0.0001",
                "thermo 1000000",
                "thermo_style custom step pe pxx pyy pzz pxy pxz pyz",
                "run 3 post no",
                f"run {steps}",
                "",
            ]
        )
    line = f"read_data {quoted(data)}\n"
    assert s.count(line) == 1
    return s.replace(
        line, line + "replicate " + " ".join(map(str, case["replicate"])) + "\n", 1
    )


def timing(output, steps):
    m = re.findall(r"Loop time of\s+([0-9.eE+-]+).*?for\s+(\d+)\s+steps", output)
    if len(m) != 2 or int(m[-1][1]) != steps:
        raise ValueError("Missing timed loop")
    b = re.findall(r"Neighbor list builds\s*=\s*(\d+)", output)
    cpu = re.findall(r"([0-9.]+)% CPU use", output)

    def sec(k):
        matches = re.findall(
            r"^" + k + r"\s*\|[^\n]*\|\s*([0-9.]+)\s*$", output, re.MULTILINE
        )
        return float(matches[-1]) if matches else None

    return {
        "seconds_per_step": float(m[-1][0]) / steps,
        "neighbor_rebuilds": int(b[-1]) if b else None,
        "cpu_use_percent": float(cpu[-1]) if cpu else None,
        "pair_percent": sec("Pair"),
        "comm_percent": sec("Comm"),
    }


def compare(a, b):
    rows0, g0 = a
    rows1, g1 = b
    if len(rows0) != len(rows1) or any(x[:2] != y[:2] for x, y in zip(rows0, rows1)):
        raise ValueError("atom mismatch")
    d = [x[k] - y[k] for x, y in zip(rows0, rows1) for k in range(2, 5)]
    v = [x[k] for x in rows0 for k in range(2, 5)]
    return {
        "max_force_eV_A": max(map(abs, d)),
        "rms_force_eV_A": math.sqrt(sum(x * x for x in d) / len(d)),
        "rms_reference_force_eV_A": math.sqrt(sum(x * x for x in v) / len(v)),
        "energy_per_atom_eV": abs(g0[0] - g1[0]) / len(rows0),
        "max_pressure_GPa": max(abs(a - b) for a, b in zip(g0[1:], g1[1:])) * 1e-4,
    }


def one_case(case):
    print("CASE START", case["name"], "ranks", ranks, flush=True)
    work = results / case["name"]
    work.mkdir(exist_ok=True)
    result = {
        "case": case,
        "ranks": ranks,
        "pilot": {},
        "errors": {},
        "seconds_per_step": {},
        "snapshots": {},
    }

    def save():
        (work / "results.json").write_text(json.dumps(result, indent=2) + "\n")

    # Two longer, oppositely ordered pilot runs reduce noisy width selection.
    ordered = list(variants)
    for rep in range(2):
        order = ordered if rep == 0 else list(reversed(ordered))
        for name in order:
            try:
                output = run(
                    case, name, f"pilot{rep}", inputs(case, variants[name], steps=80)
                )
                record = timing(output, 80)
                result["pilot"].setdefault(name, []).append(record)
                print(
                    "PILOT",
                    case["name"],
                    rep,
                    name,
                    record["seconds_per_step"],
                    flush=True,
                )
            except (
                OSError,
                RuntimeError,
                ValueError,
                IndexError,
                subprocess.SubprocessError,
            ) as exc:
                result["errors"][f"pilot{rep}-" + name] = str(exc)
                print("PILOT ERROR", case["name"], rep, name, repr(exc), flush=True)
            save()
    if "original" not in result["pilot"]:
        result["status"] = "original_failed"
        save()
        return
    selected = {}
    for precision in ("fp64", "fp32"):
        names = [n for n in result["pilot"] if n.startswith(precision + "_")]
        if names:
            selected[precision] = min(
                names,
                key=lambda n: statistics.median(
                    x["seconds_per_step"] for x in result["pilot"][n]
                ),
            )
    result["selected"] = selected
    save()
    # Snapshot checks run on the identical full-size structure and same MPI layout.
    snapshots = {}
    for name in ["original"] + list(selected.values()):
        try:
            dump = work / f"snapshot-{name}.dump"
            out = run(case, name, "snapshot", inputs(case, variants[name], dump=dump))
            snapshots[name] = (read_dump(dump), read_global(out))
        except (
            OSError,
            RuntimeError,
            ValueError,
            IndexError,
            subprocess.SubprocessError,
        ) as exc:
            result["errors"]["snapshot-" + name] = str(exc)
            print("SNAPSHOT ERROR", case["name"], name, repr(exc), flush=True)
        save()
    if "original" in snapshots:
        for precision, name in selected.items():
            if name in snapshots:
                result["snapshots"][precision] = compare(
                    snapshots["original"], snapshots[name]
                )
    save()
    # Alternate order to reduce systematic effects of frequency/temperature drift.
    allnames = ["original"] + list(selected.values())
    result["seconds_per_step"] = {x: [] for x in allnames}
    for rep in range(3):
        order = allnames[rep % len(allnames) :] + allnames[: rep % len(allnames)]
        for name in order:
            try:
                output = run(
                    case, name, f"final{rep}", inputs(case, variants[name], steps=100)
                )
                result["seconds_per_step"][name].append(timing(output, 100))
                print(
                    "FINAL",
                    case["name"],
                    rep,
                    name,
                    result["seconds_per_step"][name][-1]["seconds_per_step"],
                    flush=True,
                )
            except (
                OSError,
                RuntimeError,
                ValueError,
                IndexError,
                subprocess.SubprocessError,
            ) as exc:
                result["errors"][f"final{rep}-{name}"] = str(exc)
                print("FINAL ERROR", case["name"], name, repr(exc), flush=True)
            save()
    result["status"] = "partial" if result["errors"] else "complete"
    save()
    print("CASE DONE", case["name"], json.dumps(selected), flush=True)


failed = False
for case in cases:
    try:
        one_case(case)
        record = json.loads((results / case["name"] / "results.json").read_text())
        if record.get("status") != "complete":
            failed = True
    except (
        OSError,
        RuntimeError,
        ValueError,
        IndexError,
        subprocess.SubprocessError,
    ) as exc:
        failed = True
        print("CASE ERROR", case["name"], repr(exc), flush=True)
        traceback.print_exc()
print("GROUP FAILED" if failed else "GROUP DONE", group, flush=True)
if failed:
    raise SystemExit(1)
