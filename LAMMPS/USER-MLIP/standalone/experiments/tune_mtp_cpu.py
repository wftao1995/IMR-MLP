#!/usr/bin/env python3
"""Tune classic LAMMPS mlip/opt CPU plugins for specified systems and MPI layouts.

Builds isolated experimental variants, checks E/F/pressure against a pure-FP64
reference, and times the same dynamics input repeatedly. See CPU_TUNER_zh.md.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from generate_mtp_basic import basic_indices, generate, integer_field
from mtp_rank_launch import collect_rank_logs
from mtp_tuner_candidates import (
    best_per_precision,
    candidate,
    center_candidates,
    forward_candidates,
    is_experimental,
    latest_candidates,
    neighbor_candidates,
    read_work,
    validate_markers,
)
from run_cpu_benchmark import quoted

EXPERIMENTS = Path(__file__).resolve().parent
STANDALONE = EXPERIMENTS.parent
RANK_EXEC = EXPERIMENTS / "mtp_rank_launch.py"
COUNTER_EXEC = EXPERIMENTS / "mtp_rank_counter.py"
FIELDS = ("force_max_eV_A", "energy_per_atom_eV", "pressure_max_GPa")


def positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def finite_nonnegative(value: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return result


def cpu_list(value: str) -> list[int]:
    result = []
    for item in value.split(","):
        start, sep, end = item.partition("-")
        if not start.isdigit() or (sep and (not end.isdigit() or int(end) < int(start))):
            raise argparse.ArgumentTypeError("expected CPUs such as 0-3,8,10-12")
        result.extend(range(int(start), int(end) + 1) if sep else [int(start)])
    if len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("CPU list contains duplicates")
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def machine_info(affinity: list[int]) -> dict:
    model = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    siblings = set()
    for cpu in affinity:
        try:
            path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            siblings.add(path.read_text().strip())
        except OSError:
            siblings.add(str(cpu))
    return {
        "hostname": platform.node(),
        "architecture": platform.machine(),
        "cpu_model": model,
        "logical_cpus_available": len(affinity),
        "physical_cores_available": len(siblings),
    }


def make_configs(widths: list[int], basic_modes: list[str], precisions: list[str], v512: bool):
    configs = [
        {
            "name": "fp64_0_generic",
            "precision": "fp64",
            "width": 0,
            "basic": "generic",
            "v512": False,
        }
    ]
    for basic in basic_modes:
        if basic != "generic":
            configs.append(
                {
                    "name": f"fp64_0_{basic}",
                    "precision": "fp64",
                    "width": 0,
                    "basic": basic,
                    "v512": False,
                }
            )
        for precision in precisions:
            for width in widths:
                variants = [False, True] if v512 and width in (8, 16) else [False]
                for prefer512 in variants:
                    name = f"{precision}_{width}_{basic}" + ("_v512" if prefer512 else "")
                    configs.append(
                        {
                            "name": name,
                            "precision": precision,
                            "width": width,
                            "basic": basic,
                            "v512": prefer512,
                        }
                    )
    return configs


def default_template(
    replicate: list[int],
    temperature: float,
    timestep: float,
    skin: float,
) -> str:
    return "\n".join(
        [
            "plugin load @MTP_PLUGIN@",
            "units metal",
            "atom_style atomic",
            "boundary p p p",
            "read_data @MTP_DATA@",
            "replicate " + " ".join(map(str, replicate)),
            "pair_style mlip/opt @MTP_MODEL@ @MTP_MAPPING@",
            "pair_coeff * *",
            f"neighbor {skin:.17g} bin",
            "neigh_modify every 1 delay 0 check yes",
            f"velocity all create {temperature:.17g} 4928459 mom yes rot yes dist gaussian loop geom",
            "fix mtptune_integrator all nve",
            f"timestep {timestep:.17g}",
            "@MTP_TASK@",
            "",
        ]
    )


def check_template(template: str) -> None:
    for token in (
        "@MTP_PLUGIN@",
        "@MTP_MODEL@",
        "@MTP_DATA@",
        "@MTP_MAPPING@",
        "@MTP_TASK@",
    ):
        if template.count(token) != 1:
            raise ValueError(f"input template must contain {token} exactly once")
    if not re.search(r"^\s*units\s+metal\s*(?:#.*)?$", template, re.MULTILINE | re.IGNORECASE):
        raise ValueError("input template must explicitly set 'units metal'")
    required_commands = (
        r"^\s*plugin\s+load\s+@MTP_PLUGIN@\s*(?:#.*)?$",
        r"^\s*read_data\s+@MTP_DATA@(?:[ \t]+[^\n]*)?$",
        r"^\s*pair_style\s+mlip/opt\s+@MTP_MODEL@\s+@MTP_MAPPING@\s*(?:#.*)?$",
        r"^\s*@MTP_TASK@\s*$",
    )
    if any(
        not re.search(pattern, template, re.MULTILINE | re.IGNORECASE)
        for pattern in required_commands
    ):
        raise ValueError("template must use placeholders in the documented LAMMPS commands")
    if len(re.findall(r"^[ \t]*pair_style[ \t]+", template, re.MULTILINE | re.IGNORECASE)) != 1:
        raise ValueError("template must have exactly one pair_style command")
    before, after = template.split("@MTP_TASK@")
    if any(line.strip() and not line.lstrip().startswith("#") for line in after.splitlines()):
        raise ValueError("@MTP_TASK@ must be the last command in the template")
    if re.search(
        r"^\s*(?:run|minimize|write_data|write_restart|restart|shell)\s",
        before,
        re.MULTILINE | re.IGNORECASE,
    ):
        raise ValueError(
            "template is an initialization prefix; remove run and output-changing commands"
        )


def render_input(
    template: str, plugin: Path, model: Path, data: Path, mapping: list[int], task: str
) -> str:
    return (
        template.replace("@MTP_PLUGIN@", quoted(plugin))
        .replace("@MTP_MODEL@", quoted(model))
        .replace("@MTP_DATA@", quoted(data))
        .replace("@MTP_MAPPING@", " ".join(map(str, mapping)))
        .replace("@MTP_TASK@", task)
    )


def snapshot_task(dump: Path) -> str:
    names = ("pe", "pxx", "pyy", "pzz", "pxy", "pxz", "pyz")
    values = " ".join(f"$({name}:%.17g)" for name in names)
    return "\n".join(
        [
            "thermo_style custom step pe pxx pyy pzz pxy pxz pyz",
            "thermo 1",
            "thermo_modify format float %.17g",
            f"dump mtptunecheck all custom 1 {quoted(dump)} id type fx fy fz",
            "dump_modify mtptunecheck sort id format float %.17g",
            "run 0 post no",
            f'print "MTP_TUNER_OBS {values}"',
        ]
    )


def force_snapshot_task(dump: Path) -> str:
    """After the energy snapshot, exercise actual force-only timesteps at fixed positions."""
    values = " ".join(f"$({name}:%.17g)" for name in ("pxx", "pyy", "pzz", "pxy", "pxz", "pyz"))
    return "\n".join(
        [
            "undump mtptunecheck",
            "unfix mtptune_integrator",
            "thermo_style custom step atoms pxx pyy pzz pxy pxz pyz",
            # Some LAMMPS builds schedule every existing time-dependent compute.
            "uncompute thermo_pe",
            "thermo_modify format float %.17g",
            "thermo 1",
            "run 2 post no",
            f"write_dump all custom {quoted(dump)} id type fx fy fz modify sort id format float %.17g",
            f'print "MTP_TUNER_FORCE_OBS 0 {values}"',
        ]
    )


def timing_task(warmup: int, steps: int) -> str:
    return "\n".join(
        [
            "thermo_style custom step pe pxx pyy pzz pxy pxz pyz",
            "thermo 1000000",
            f"run {warmup} post no",
            f"run {steps}",
        ]
    )


def read_forces(path: Path) -> list[tuple[int, int, float, float, float]]:
    rows = []
    count = None
    with path.open() as stream:
        for line in stream:
            if line.strip() == "ITEM: NUMBER OF ATOMS":
                count = int(next(stream))
            elif line.startswith("ITEM: ATOMS "):
                if count is None:
                    raise ValueError(f"missing atom count in {path}")
                for _ in range(count):
                    fields = next(stream).split()
                    if len(fields) != 5:
                        raise ValueError(f"invalid force dump {path}")
                    row = (int(fields[0]), int(fields[1]), *map(float, fields[2:]))
                    if not all(math.isfinite(x) for x in row):
                        raise ValueError(f"non-finite force dump {path}")
                    rows.append(row)
                break
    if count is None or len(rows) != count or not rows or len({row[0] for row in rows}) != count:
        raise ValueError(f"invalid atom count or duplicate IDs in {path}")
    return sorted(rows)


def read_observables(output: str, marker: str = "MTP_TUNER_OBS") -> list[float]:
    matches = re.findall(re.escape(marker) + r"[ \t]+([0-9.eE+\- \t]+)", output)
    if len(matches) != 1:
        raise ValueError("missing or duplicated MTP_TUNER_OBS line")
    values = [float(x) for x in matches[0].split()]
    if len(values) != 7 or not all(map(math.isfinite, values)):
        raise ValueError("invalid energy/pressure values")
    return values


def read_rank_affinity(output: str, ranks: int) -> list[dict]:
    found = re.findall(r"MTP_TUNER_AFFINITY\s+(\{[^\n\r]+\})", output)
    rows = [json.loads(item) for item in found]
    if (
        len(rows) != ranks
        or {row.get("rank") for row in rows} != set(range(ranks))
        or any(not row.get("host") or not row.get("cpus") for row in rows)
    ):
        raise ValueError("MPI rank affinity records are incomplete")
    return sorted(rows, key=lambda row: row["rank"])


def validate_binding(layout, cpus):
    if len({row["host"] for row in layout}) != 1:
        raise ValueError("CPU tuner requires a single-node allocation")
    if cpus and any(row["cpus"] != [cpus[row["rank"]]] for row in layout):
        raise ValueError("actual rank binding differs from --cpu-list")


def check_accuracy(config, row, parent, fp64_limits, fp32_limits):
    """Require both call modes; engineering limits do not imply production approval."""
    if config["precision"] == "fp32" and config.get("parent"):
        if not parent.get("valid"):
            raise ValueError("mixed parent snapshot is unavailable")
        for field, label in (
            ("errors", "engineering_limits"),
            ("force_errors", "force_engineering_limits"),
        ):
            envelope = {k: 1.1 * max(parent[field][k], fp64_limits[k]) for k in FIELDS}
            row[label] = envelope
            if not within_limits(row[field], envelope):
                row["accuracy_failed"] = True
                raise ValueError(
                    "mixed energy/force-only error exceeds the existing mixed envelope"
                )
    limits = fp64_limits if config["precision"] == "fp64" else fp32_limits
    row["eligible"] = limits is not None and all(
        within_limits(row[field], limits) for field in ("errors", "force_errors")
    )
    if config["precision"] == "fp64" and not row["eligible"]:
        row["accuracy_failed"] = True
        raise ValueError("FP64 energy/force-only numerical limits exceeded")
    row["valid"] = True


def compare_snapshots(reference, candidate) -> dict:
    left, gl = reference
    right, gr = candidate
    if len(left) != len(right) or any(a[:2] != b[:2] for a, b in zip(left, right)):
        raise ValueError("reference and candidate atom IDs or types differ")
    maximum = 0.0
    square_sum = 0.0
    for a, b in zip(left, right):
        for k in range(2, 5):
            difference = a[k] - b[k]
            maximum = max(maximum, abs(difference))
            square_sum += difference * difference
    if not math.isfinite(square_sum):
        raise ValueError("non-finite force difference")
    return {
        "force_max_eV_A": maximum,
        "force_rms_eV_A": math.sqrt(square_sum / (3 * len(left))),
        "energy_per_atom_eV": abs(gl[0] - gr[0]) / len(left),
        "pressure_max_GPa": max(abs(a - b) for a, b in zip(gl[1:], gr[1:])) * 1e-4,
    }


def within_limits(errors: dict, limits: dict) -> bool:
    return all(
        k in errors
        and k in limits
        and math.isfinite(errors[k])
        and math.isfinite(limits[k])
        and 0 <= errors[k] <= limits[k]
        for k in FIELDS
    )


def parse_timing(output: str, steps: int) -> dict:
    loops = re.findall(r"Loop time of\s+([0-9.eE+-]+).*?for\s+(\d+)\s+steps", output)
    if len(loops) < 2 or int(loops[-1][1]) != steps:
        raise ValueError("cannot find the requested LAMMPS timing loop")
    elapsed = float(loops[-1][0])
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("invalid LAMMPS loop time")
    rebuilds = re.findall(r"Neighbor list builds\s*=\s*(\d+)", output)
    cpu = re.findall(r"([0-9.]+)% CPU use", output)
    neighbors = re.findall(r"Ave neighs/atom\s*=\s*([0-9.eE+-]+)", output)

    def percentage(section):
        found = re.findall(r"^" + section + r"\s*\|[^\n]*\|\s*([0-9.]+)\s*$", output, re.MULTILINE)
        return float(found[-1]) if found else None

    def section_seconds(section):
        rows = re.findall(r"^" + section + r"\s*\|([^\n]+)$", output, re.MULTILINE)
        return float(rows[-1].split("|")[1]) if rows else None

    return {
        "loop_seconds": elapsed,
        "pair_seconds": section_seconds("Pair"),
        "comm_seconds": section_seconds("Comm"),
        "seconds_per_step": elapsed / steps,
        "cpu_use_percent": float(cpu[-1]) if cpu else None,
        "neighbor_rebuilds": int(rebuilds[-1]) if rebuilds else None,
        "neighbors_per_atom": float(neighbors[-1]) if neighbors else None,
        "pair_percent": percentage("Pair"),
        "comm_percent": percentage("Comm"),
    }


def diagnostic(model_info: dict, config: dict, neighbor_count: float | None) -> dict:
    width = config["width"]
    if not width:
        return {"graph_MiB": None, "jacobian_MiB_estimate": None}
    scalar_bytes = 4 if config["precision"] == "fp32" else 8
    graph = 2 * model_info["moments"] * width * scalar_bytes / (1024 * 1024)
    jacobian = (
        None
        if neighbor_count is None
        else width * neighbor_count * 3 * model_info["basic"] * 8 / (1024 * 1024)
    )
    if config.get("pipeline") == "current":
        radial = (
            None
            if neighbor_count is None
            else width * neighbor_count * 16 * model_info["radial_channels"] / 1024**2
        )
        geometry = (
            None
            if neighbor_count is None
            else width * neighbor_count * 32 * (model_info["max_nu"] + 2) / 1024**2
        )
        return {
            "graph_MiB": graph,
            "jacobian_MiB_estimate": 0,
            "radial_MiB_estimate": radial,
            "geometry_MiB_estimate": geometry,
            "note": "allocated estimates, not active force graph or process RSS",
        }
    return {"graph_MiB": graph, "jacobian_MiB_estimate": jacobian}


def median_value(samples: list[dict], field: str) -> str:
    values = [sample[field] for sample in samples if sample[field] is not None]
    return f"{statistics.median(values):.1f}" if values else "—"


def choose(records: dict, configs: list[dict], cases: list[str], repetitions: int) -> dict:
    scored = []
    for config in configs:
        per_case = [records[case].get(config["name"], {}) for case in cases]
        if any(
            not row.get("valid")
            or row.get("accuracy_failed")
            or len(row.get("timings", [])) != repetitions
            for row in per_case
        ):
            continue
        means = [
            statistics.median(x["seconds_per_step"] for x in row["timings"]) for row in per_case
        ]
        spread = max(
            max(x["seconds_per_step"] for x in row["timings"])
            / min(x["seconds_per_step"] for x in row["timings"])
            for row in per_case
        )
        scored.append(
            {
                "name": config["name"],
                "precision": config["precision"],
                "mean_seconds_per_step": statistics.mean(means),
                "max_sample_ratio": spread,
                "eligible": all(row.get("eligible", False) for row in per_case),
            }
        )
    scored.sort(key=lambda row: row["mean_seconds_per_step"])

    def first(predicate):
        return next((row["name"] for row in scored if predicate(row)), None)

    eligible = [row for row in scored if row["eligible"]]
    ambiguous = False
    if len(eligible) > 1:
        gap = eligible[1]["mean_seconds_per_step"] / eligible[0]["mean_seconds_per_step"] - 1
        variation = max(row["max_sample_ratio"] - 1 for row in eligible[:2])
        ambiguous = gap <= max(0.03, variation)
    return {
        "ranked": scored,
        "best_fp64": first(lambda row: row["precision"] == "fp64" and row["eligible"]),
        "best_fp32_measured": first(lambda row: row["precision"] == "fp32"),
        "recommended": first(lambda row: row["eligible"]),
        "recommendation_scope": "screening",
        "requires_independent_confirmation": any(
            is_experimental(c) and c["name"] == first(lambda row: row["eligible"]) for c in configs
        ),
        "ambiguous": ambiguous,
    }


def last_stage_selection(result: dict) -> dict:
    """Do not compare an eliminated candidate's old time with freshly measured finalists."""
    stage = result["search_stages"][-1]
    configs = [c for c in result["configs"] if c["name"] in stage["candidates"]]
    cases = [d["case"] for d in result["data"]]
    return {
        str(n): choose(stage["records"][str(n)], configs, cases, result["repeats"])
        for n in result["ranks"]
    }


def search_complete(result: dict) -> bool:
    return all(s["recommended"] for s in result["selection"].values()) and all(
        row.get("valid")
        and not row.get("accuracy_failed")
        and len(row.get("timings", [])) == result["repeats"]
        for stage in result["search_stages"]
        for frames in stage["records"].values()
        for rows in frames.values()
        for row in rows.values()
    )


def make_report(result: dict) -> str:
    lines = [
        "# MTP CPU 自动调参结果",
        "",
        f"机器：{result['machine']['hostname']}；CPU：{result['machine']['cpu_model']}。",
        f"势函数：`{result['model']['path']}`；SHA-256：`{result['model']['sha256']}`。",
        f"结构数：{len(result['data'])}；每次 {result['steps']} 步，重复 {result['repeats']} 次。",
        f"完整调参耗时：{result['elapsed_seconds']:.1f} 秒；构建耗时不计入每步速度。",
        "多结构得分是各结构单步耗时中位数的算术平均；只比较本次实际搜索的候选。",
        "Pair/Comm 为各次 LAMMPS 墙钟占比的中位数；重建次数上限为单次计时段内的最大次数。",
        "",
    ]
    if result["fp32_limits"] is None:
        lines.extend(
            [
                "未提供 FP32 误差阈值：混合 FP32 的速度和偏差会列出，但不进入自动推荐。",
                "",
            ]
        )
    if result["repeats"] < 3:
        lines.extend(["重复次数少于 3 次，结果不足以评估稳定性。", ""])
    if result.get("selection_stage"):
        lines.extend(
            [
                f"最终排名仅使用 `{result['selection_stage']}` 阶段内交错重测的候选；早期筛选样本完整保留于 JSON。",
                "",
            ]
        )
    if "overall" in result:
        overall = result["overall"]
        lines.extend(
            [
                (
                    f"所有已测试并行设置中，最快合格配置：{overall['ranks']} ranks，"
                    f"`{overall['name']}`，{overall['mean_seconds_per_step'] * 1000:.4f} ms/步。"
                ),
                "",
            ]
        )
    for ranks in result["ranks"]:
        selection = result["selection"][str(ranks)]
        lines.extend(
            [
                f"## {ranks} MPI ranks × {result['threads']} OpenMP threads",
                "",
                (
                    f"推荐：`{selection['recommended']}`；"
                    f"最快合格 FP64：`{selection['best_fp64']}`；"
                    f"最快已测 FP32：`{selection['best_fp32_measured']}`。"
                ),
                "",
            ]
        )
        if selection["ambiguous"]:
            lines.append("前两名差距接近测量波动，建议增加步数和重复次数。")
            lines.append("")
        layout_count = len(result["rank_affinity_layouts"][str(ranks)])
        if layout_count:
            layout = result["rank_affinity_layouts"][str(ranks)][0]
            broad = sum(len(row["cpus"]) > 1 for row in layout)
            if broad:
                lines.append(
                    f"{broad} 个 rank 的 CPU 掩码包含多个逻辑 CPU；实际执行位置可由系统调度。"
                )
                lines.append("")
        if layout_count > 1:
            lines.append(f"实测到 {layout_count} 种 rank 绑定布局，详见 `results.json`。")
            lines.append("")
        lines.extend(
            [
                "| 候选 | 均值 ms/步 | 相对参考 | 重复极值比 | Pair % | Comm % | 重建次数上限 | 数值门槛 | 力最大差 eV/Å | 能量/原子差 eV | 压力最大差 GPa |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
            ]
        )
        by_name = {item["name"]: item for item in selection["ranked"]}
        reference = by_name.get(result["reference"])
        for item in selection["ranked"]:
            name = item["name"]
            rows = [result["records"][str(ranks)][case["case"]][name] for case in result["data"]]
            errors = {key: max(row["errors"][key] for row in rows) for key in FIELDS}
            samples = [sample for row in rows for sample in row["timings"]]

            rebuilds = [
                sample["neighbor_rebuilds"]
                for sample in samples
                if sample["neighbor_rebuilds"] is not None
            ]
            ratio = (
                reference["mean_seconds_per_step"] / item["mean_seconds_per_step"]
                if reference
                else None
            )
            verdict = (
                "通过"
                if item["eligible"]
                else (
                    "未设置 FP32 阈值"
                    if item["precision"] == "fp32" and result["fp32_limits"] is None
                    else "未通过"
                )
            )
            lines.append(
                f"| {name} | {item['mean_seconds_per_step'] * 1000:.4f} | "
                f"{f'{ratio:.3f}×' if ratio else '—'} | {item['max_sample_ratio']:.3f} | "
                f"{median_value(samples, 'pair_percent')} | {median_value(samples, 'comm_percent')} | "
                f"{max(rebuilds) if rebuilds else '—'} | {verdict} | "
                f"{errors[FIELDS[0]]:.3g} | {errors[FIELDS[1]]:.3g} | {errors[FIELDS[2]]:.3g} |"
            )
        final_names = set(result["search_stages"][-1]["candidates"])
        omitted = sorted(final_names - set(by_name))
        if omitted:
            lines.extend(
                [
                    "",
                    "未能完成的候选：`"
                    + "`, `".join(omitted)
                    + "`；原因见 `results.json` 和日志。",
                ]
            )
        name = selection["recommended"]
        if name:
            detail = selection["recommended_details"]
            estimate = detail["workspace_estimate"]
            graph = (
                "不适用" if estimate["graph_MiB"] is None else f"{estimate['graph_MiB']:.3f} MiB"
            )
            jacobian = (
                "未知"
                if estimate["jacobian_MiB_estimate"] is None
                else f"{estimate['jacobian_MiB_estimate']:.3f} MiB"
            )
            lines.extend(
                [
                    "",
                    f"推荐插件：`{detail['plugin']}`",
                    f"插件 SHA-256：`{detail['sha256']}`",
                    "",
                    "```lammps",
                    f"plugin load {quoted(Path(detail['plugin']))}",
                    "```",
                    "",
                    (
                        f"每 rank 两个图数组估算：{graph}；"
                        f"邻居雅可比估算：{jacobian}。"
                        "估算基于平均邻居数，不是硬件计数器或实际缓存占用。"
                    ),
                ]
            )
        lines.append("")
    if "profiles" in result:
        lines.extend(
            [
                "## 硬件计数器（独立采样）",
                "",
                (
                    "仅统计 rank 0 主线程的用户态事件，包含启动、初始化和预热；"
                    "该结果不参与计时排名，事件含义依 CPU/内核而异。"
                ),
                "",
                "| ranks | 候选 | IPC | 缓存未命中 / 千指令 | 未命中 / 访问 | 最低运行覆盖率 |",
                "| ---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for ranks, entries in result["profiles"].items():
            for name, samples in entries.items():
                metrics = []
                for sample in samples:
                    events = sample.get("counter", {}).get("events", {})
                    ref = events.get("cache_references", events.get("l1d_read_accesses", {}))
                    miss = events.get("cache_misses", events.get("l1d_read_misses", {}))
                    values = [
                        events.get("cycles", {}),
                        events.get("instructions", {}),
                        ref,
                        miss,
                    ]
                    if any(
                        row.get("scaled_count") is None or not row.get("time_enabled_ns")
                        for row in values
                    ):
                        continue
                    cycles, instructions, references, misses = [
                        row["scaled_count"] for row in values
                    ]
                    if cycles <= 0 or instructions <= 0 or references <= 0:
                        continue
                    coverage = min(
                        row["time_running_ns"] / row["time_enabled_ns"] for row in values
                    )
                    metrics.append(
                        (
                            instructions / cycles,
                            1000 * misses / instructions,
                            100 * misses / references,
                            100 * coverage,
                        )
                    )
                if metrics:
                    med = [statistics.median(row[i] for row in metrics) for i in range(4)]
                    lines.append(
                        f"| {ranks} | {name} | {med[0]:.3f} | {med[1]:.3f} | {med[2]:.2f}% | {med[3]:.1f}% |"
                    )
                else:
                    lines.append(f"| {ranks} | {name} | 不可用 | — | — | — |")
        lines.append("")
    lines.extend(
        [
            "计时包含 LAMMPS 积分与 MPI 通信；邻居重建次数、Pair/Comm 占比、逐次数据和错误详见 `results.json` 及日志。",
            "仅做相同初始构型的 FP64 对照；混合精度的长时间动力学仍需按实际任务验证。",
            "",
        ]
    )
    return "\n".join(lines)


def run_command(
    cmd: list[str], cwd: Path, env: dict, log: Path, timeout: int, rank_logs=None, ranks=None
) -> str:
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        if rank_logs is not None:
            output += "\n" + collect_rank_logs(rank_logs, ranks)[0]
        log.write_text(output + "\nTIMEOUT\n")
        raise RuntimeError(f"timed out; see {log}") from exc
    error = None
    if rank_logs is not None:
        captured, error = collect_rank_logs(rank_logs, ranks)
        proc.stdout += "\n" + captured
    log.write_text(proc.stdout)
    if proc.returncode:
        raise RuntimeError(f"command exited {proc.returncode}; see {log}")
    if error:
        raise RuntimeError(f"{error}; see {log}")
    return proc.stdout


def build_identity(args):
    manifest = json.loads((STANDALONE / "manifest.json").read_text())
    bundled = (STANDALONE / "vendor/mtp_metadata.h").is_file()
    root = STANDALONE.parent if bundled else STANDALONE.parents[2]
    source = {
        e["destination"]: sha256(root / e["destination" if bundled else "source"])
        for e in manifest["files"]
    }
    compiler = shutil.which(args.compiler or os.environ.get("CXX", "c++"))
    if compiler is None:
        raise RuntimeError("C++ compiler is unavailable")
    commands = [
        [compiler, "--version"],
        [compiler, "-dumpmachine"],
        [compiler, "-show"],
        [compiler, "--showme"],
        ["ldd", str(args.lmp)],
    ]
    descriptions = []
    dependencies = {}
    for cmd in commands:
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
            descriptions.append(
                {
                    "command": cmd,
                    "returncode": result.returncode,
                    "stdout": re.sub(r"0x[0-9a-fA-F]+", "<address>", result.stdout)
                    if cmd[0] == "ldd"
                    else result.stdout,
                    "stderr": result.stderr,
                }
            )
            if cmd[0] == "ldd":
                for path in re.findall(r"(?:=>\s+)?(/[^\s]+)", result.stdout):
                    if Path(path).is_file():
                        dependencies[path] = sha256(Path(path))
        except (OSError, subprocess.SubprocessError) as exc:
            descriptions.append({"command": cmd, "error": str(exc)})
    lammps_root = args.lammps_src
    if (lammps_root / "src").is_dir():
        lammps_root /= "src"
    headers = {str(p.relative_to(lammps_root)): sha256(p) for p in sorted(lammps_root.rglob("*.h"))}
    return {
        "source": source,
        "lammps_headers": headers,
        "lammps": sha256(args.lmp),
        "compiler": str(Path(compiler).resolve()),
        "compiler_sha256": sha256(Path(compiler)),
        "commands": descriptions,
        "dependencies": dependencies,
        "cpu": {
            k.strip(): v.strip()
            for line in Path("/proc/cpuinfo").read_text().split("\n\n")[0].splitlines()
            if ":" in line
            for k, v in [line.split(":", 1)]
            if k.strip() in ("vendor_id", "cpu family", "model", "model name", "stepping", "flags")
        },
        "abi": args.lammps_definitions,
        "arch": args.arch_flags,
        "environment": {
            k: os.environ.get(k)
            for k in (
                "CXXFLAGS",
                "CPPFLAGS",
                "LDFLAGS",
                "CPATH",
                "CPLUS_INCLUDE_PATH",
                "LIBRARY_PATH",
                "LD_LIBRARY_PATH",
                "LOADEDMODULES",
            )
        },
    }


def build_plugins(args, configs, output: Path, headers: dict, env: dict) -> None:
    plugins = output / "plugins"
    plugins.mkdir(exist_ok=True)
    identity = args.build_identity
    switches = re.findall(r"option\((MTP_LAB_\w+)", (STANDALONE / "CMakeLists.txt").read_text())

    def build_one(config):
        name = config["name"]
        build = output / "builds" / name
        arch = args.arch_flags + (" -mprefer-vector-width=512" if config["v512"] else "")
        header = (
            headers[config.get("contraction", "legacy")] if config["basic"] == "generated" else None
        )
        flags = {key: "OFF" for key in switches}
        flags.update(
            MTP_FOLD_TERMINAL_ENERGY="ON"
            if config.get("fold_terminal_energy", config["precision"] == "fp64")
            else "OFF",
            MTP_LAB_PROFILE_STAGES="ON" if config.get("profile_stages") else "OFF",
            MTP_ZSTD="ON" if getattr(args, "zstd", False) else "OFF",
            MTP_LAB_BATCH_WIDTH=str(config["width"]),
            MTP_LAB_FP32_GRAPH="ON"
            if config["precision"] == "fp32" and not config.get("forward_graph_fp32")
            else "OFF",
            MTP_LAB_FORWARD_GRAPH_FP32="ON" if config.get("forward_graph_fp32") else "OFF",
            MTP_LAB_FORWARD_GRAPH_PROMOTE="ON" if config.get("forward_graph_promote") else "OFF",
            MTP_LAB_TERMINAL_PROJECTION="ON" if config.get("terminal_projection") else "OFF",
            MTP_LAB_SIMD_BASIC="ON" if config["basic"] == "simd" else "OFF",
            MTP_LAB_BASIC_HEADER=str(header) if header else "",
            MTP_LAB_GRAPH_HEADER="",
            MTP_LAB_NEIGHBOR_WIDTH="0",
            MTP_LAB_FORWARD_NEIGHBOR_WIDTH="0",
            MTP_LAB_RADIAL_KERNEL=str(config.get("radial_kernel", 0)),
            MTP_LAB_FORWARD_ACCUMULATION="ON" if config.get("forward_accumulation") else "OFF",
            MTP_LAB_GRAPH_TERMINAL_WEIGHTS=str(config.get("terminal_weights", 0)),
            MTP_LAB_GRAPH_REVERSE_PLAN=str(config.get("reverse_plan", 0)),
            MTP_LAB_ANGULAR_CONTRACTION=str(config.get("angular_mode", 0)),
            MTP_LAB_GRAPH_REVERSE_BLOCK=str(config.get("reverse_block", 8)),
        )
        if config.get("pipeline") == "current":
            for key in (
                "DIRECT_CONTRACTION",
                "GEOMETRY_CACHE",
                "GRAPH_RUNTIME",
                "GRAPH_VECTOR",
            ):
                flags["MTP_LAB_" + key] = "ON"
            for key in ("GRAPH_LEAF_SKIP", "GRAPH_LEAF_COMPACT"):
                flags["MTP_LAB_" + key] = "OFF" if config.get("full_graph") else "ON"
            flags["MTP_LAB_NEIGHBOR_WIDTH"] = str(config["neighbor_width"])
            flags["MTP_LAB_FORWARD_NEIGHBOR_WIDTH"] = str(config.get("forward_width", 0))
            flags["MTP_LAB_SHARED_NEIGHBOR_CACHE"] = "ON" if config.get("shared_cache") else "OFF"
        cache_flags = dict(
            flags, MTP_LAB_BASIC_HEADER=sha256(header) if flags["MTP_LAB_BASIC_HEADER"] else ""
        )
        key = hashlib.sha256(
            json.dumps(
                {"identity": identity, "flags": cache_flags, "arch": arch}, sort_keys=True
            ).encode()
        ).hexdigest()
        config["build_key"] = key
        destination = plugins / f"{name}.so"
        entry = args.build_cache / key if args.build_cache else None
        lock = None
        started = time.monotonic()
        print(f"BUILD {name}", flush=True)
        try:
            if entry:
                entry.parent.mkdir(parents=True, exist_ok=True)
                lock = (entry.parent / (key + ".lock")).open("a")
                fcntl.flock(lock, fcntl.LOCK_EX)
                record = entry / "record.json"
                if record.is_file() and (entry / "plugin.so").is_file():
                    try:
                        stored = json.loads(record.read_text())
                        if stored["key"] == key and sha256(entry / "plugin.so") == stored["sha256"]:
                            shutil.copy2(entry / "plugin.so", destination)
                            config.update(
                                plugin=str(destination),
                                sha256=stored["sha256"],
                                build_seconds=time.monotonic() - started,
                                cache_hit=True,
                            )
                            return
                    except (ValueError, KeyError, OSError):
                        pass
            command = [
                "cmake",
                "-S",
                str(STANDALONE),
                "-B",
                str(build),
                "-DCMAKE_CXX_STANDARD=20",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DMTP_BACKEND=CPU",
                "-DMTP_OPENMP=OFF",
                "-DMTP_BUILD_TESTS=OFF",
                "-DMTP_BUILD_MPI_TESTS=OFF",
                f"-DMTP_ARCH_FLAGS={arch}",
                f"-DLAMMPS_SOURCE_DIR={args.lammps_src}",
                f"-DMTP_LAMMPS_DEFINITIONS={args.lammps_definitions}",
            ]
            command += [f"-D{k}={v}" for k, v in sorted(flags.items())]
            if args.compiler:
                command.append(f"-DCMAKE_CXX_COMPILER={args.compiler}")
            run_command(command, output, env, output / f"build-{name}.log", args.build_timeout)
            run_command(
                [
                    "cmake",
                    "--build",
                    str(build),
                    "--target",
                    "mtp_standalone_plugin",
                    "--parallel",
                    str(args.build_jobs),
                ],
                output,
                env,
                output / f"build-{name}-compile.log",
                args.build_timeout,
            )
            shutil.copy2(build / "mtp_standalone_plugin.so", destination)
            digest = sha256(destination)
            config.update(
                plugin=str(destination),
                sha256=digest,
                build_seconds=time.monotonic() - started,
                cache_hit=False,
            )
            if entry:
                with tempfile.TemporaryDirectory(dir=entry.parent, prefix="publish-") as tmp:
                    staging = Path(tmp) / "entry"
                    staging.mkdir()
                    shutil.copy2(destination, staging / "plugin.so")
                    (staging / "record.json").write_text(json.dumps({"key": key, "sha256": digest}))
                    if entry.exists():
                        shutil.rmtree(entry)
                    staging.rename(entry)
        except (OSError, RuntimeError) as exc:
            config["build_error"] = str(exc)
            print(f"BUILD FAILED {name}: {exc}", flush=True)
        finally:
            if lock:
                lock.close()

    workers = getattr(args, "variant_jobs", 1)
    if workers == 1:
        for config in configs:
            build_one(config)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(build_one, configs))


def build_metadata(output: Path) -> dict:
    metadata = {"compiler": None, "compiler_version": None, "source_sha256": {}}
    cache = next((output / "builds").glob("*/CMakeCache.txt"), output / "missing-cache")
    if cache.is_file():
        match = re.search(r"^CMAKE_CXX_COMPILER:FILEPATH=(.+)$", cache.read_text(), re.MULTILINE)
        if match:
            metadata["compiler"] = match.group(1)
            try:
                info = subprocess.run(
                    [match.group(1), "--version"],
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=10,
                    check=False,
                )
                metadata["compiler_version"] = info.stdout.splitlines()[0] if info.stdout else None
            except (OSError, subprocess.SubprocessError):
                pass
    for path in (
        STANDALONE / "CMakeLists.txt",
        STANDALONE.parent / "opt/pair_MLIP_opt.cpp",
        STANDALONE.parent / "opt/pair_MLIP_opt_batch.inc",
        STANDALONE.parent / "opt/mtp_graph_cpu.h",
        STANDALONE.parent / "opt/mtp_terminal_energy.h",
        EXPERIMENTS / "generate_mtp_basic.py",
    ):
        if path.is_file():
            metadata["source_sha256"][str(path)] = sha256(path)
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", type=Path, required=True, help="matching LAMMPS executable")
    parser.add_argument(
        "--lammps-src",
        type=Path,
        required=True,
        help="matching LAMMPS source root or src",
    )
    parser.add_argument("--model", type=Path, required=True, help="classic linear .mtp model")
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        required=True,
        help="one or more LAMMPS data files",
    )
    parser.add_argument(
        "--mapping",
        type=int,
        nargs="+",
        required=True,
        help="model species index for each LAMMPS atom type",
    )
    parser.add_argument("--output", type=Path, required=True, help="new, isolated output directory")
    parser.add_argument(
        "--ranks",
        type=positive_int,
        nargs="+",
        required=True,
        help="one or more MPI rank counts",
    )
    parser.add_argument(
        "--launcher",
        default="mpirun",
        help="MPI launcher and binding options; -n is appended",
    )
    parser.add_argument(
        "--cpu-list",
        type=cpu_list,
        help="ordered CPUs for rank binding, e.g. 0-31,64-95",
    )
    parser.add_argument(
        "--threads", type=positive_int, default=1, help="OMP_NUM_THREADS (default: 1)"
    )
    parser.add_argument(
        "--widths", type=int, nargs="+", choices=(2, 4, 8, 16), default=[2, 4, 8, 16]
    )
    parser.add_argument(
        "--basic",
        nargs="+",
        choices=("generic", "generated", "simd"),
        default=["generic", "generated"],
    )
    parser.add_argument(
        "--precision", nargs="+", choices=("fp64", "fp32"), default=["fp64", "fp32"]
    )
    parser.add_argument(
        "--prefer-512",
        action="store_true",
        help="also test widths 8/16 compiled with -mprefer-vector-width=512",
    )
    parser.add_argument(
        "--reference-plugin",
        type=Path,
        help="optional existing pure-FP64 plugin to compare",
    )
    parser.add_argument(
        "--input-template",
        type=Path,
        help="custom safe initialization prefix; see documentation",
    )
    parser.add_argument("--replicate", type=positive_int, nargs=3, default=[1, 1, 1])
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--timestep", type=float, default=0.0001, help="ps in metal units")
    parser.add_argument("--skin", type=float, default=2.0, help="neighbor skin in Å")
    parser.add_argument("--warmup", type=positive_int, default=3)
    parser.add_argument("--steps", type=positive_int, default=200)
    parser.add_argument("--repeats", type=positive_int, default=3)
    parser.add_argument("--keep-dumps", action="store_true", help="retain per-atom snapshot dumps")
    parser.add_argument(
        "--fp64-max-force-error",
        type=finite_nonnegative,
        default=1e-8,
        help="FP64 maximum force difference in eV/Å",
    )
    parser.add_argument(
        "--fp64-max-energy-error",
        type=finite_nonnegative,
        default=1e-10,
        help="FP64 energy-per-atom difference in eV",
    )
    parser.add_argument(
        "--fp64-max-pressure-error",
        type=finite_nonnegative,
        default=1e-8,
        help="FP64 maximum pressure difference in GPa",
    )
    parser.add_argument(
        "--max-force-error",
        type=finite_nonnegative,
        help="FP32 maximum force difference (eV/Å)",
    )
    parser.add_argument(
        "--max-energy-error",
        type=finite_nonnegative,
        help="FP32 energy-per-atom difference (eV)",
    )
    parser.add_argument(
        "--max-pressure-error",
        type=finite_nonnegative,
        help="FP32 maximum pressure difference (GPa)",
    )
    parser.add_argument("--compiler", help="CMake C++ compiler, e.g. mpicxx")
    parser.add_argument(
        "--lammps-definitions",
        default="LAMMPS_SMALLBIG",
        help="semicolon-separated ABI definitions matching target LAMMPS",
    )
    parser.add_argument("--arch-flags", default="-march=native", help="CPU flags; no fast-math")
    parser.add_argument("--build-jobs", type=positive_int, default=8)
    parser.add_argument("--build-timeout", type=positive_int, default=1800)
    parser.add_argument("--run-timeout", type=positive_int, default=900)
    parser.add_argument(
        "--profile",
        action="store_true",
        help="separately sample rank 0 hardware counters for fast/slow candidates",
    )
    parser.add_argument("--profile-steps", type=positive_int, default=200)
    parser.add_argument("--profile-repeats", type=positive_int, default=2)
    parser.add_argument("--profile-events", choices=("general", "l1"), default="general")
    parser.add_argument(
        "--profile-frame",
        type=int,
        default=0,
        help="zero-based data-file index to profile",
    )
    parser.add_argument(
        "--search-space", choices=("legacy", "current", "forward", "latest"), default="legacy"
    )
    parser.add_argument(
        "--neighbor-widths", type=int, nargs="+", choices=(0, 2, 4, 8), default=[0, 2, 4, 8]
    )
    parser.add_argument(
        "--forward-widths", type=int, nargs="+", choices=(2, 4, 8), default=[2, 4, 8]
    )
    parser.add_argument("--build-cache", type=Path, help="optional content-addressed plugin cache")
    parser.add_argument("--angular-modes", type=int, nargs="+", choices=(0, 1, 2), default=[0, 2])
    args = parser.parse_args()
    if args.prefer_512 and args.search_space in ("current", "forward"):
        parser.error(
            "--prefer-512 is supported by legacy and latest; current/forward do not enumerate it"
        )
    if len(set(args.neighbor_widths)) != len(args.neighbor_widths) or len(
        set(args.forward_widths)
    ) != len(args.forward_widths):
        parser.error("neighbor and forward widths must not contain duplicates")
    bounds = (args.max_force_error, args.max_energy_error, args.max_pressure_error)
    if any(x is not None for x in bounds) and not all(x is not None for x in bounds):
        parser.error("provide all three FP32 error limits, or none")
    if (
        len(set(args.ranks)) != len(args.ranks)
        or len(set(args.widths)) != len(args.widths)
        or len(set(args.basic)) != len(args.basic)
        or len(set(args.precision)) != len(args.precision)
    ):
        parser.error("rank counts and candidate options must not contain duplicates")
    if not all(math.isfinite(x) and x > 0 for x in (args.temperature, args.timestep, args.skin)):
        parser.error("temperature, timestep, and skin must be finite and positive")
    if any(x < 0 for x in args.mapping):
        parser.error("mapping values must be nonnegative")
    if not shlex.split(args.launcher):
        parser.error("launcher must not be empty")
    if args.profile_frame < 0 or args.profile_frame >= len(args.data):
        parser.error("--profile-frame must index one of the data files")
    if args.cpu_list and (len(args.cpu_list) < max(args.ranks) or args.threads != 1):
        parser.error("--cpu-list needs at least max(ranks) CPUs and --threads 1")
    available = sorted(os.sched_getaffinity(0))
    if args.cpu_list and not set(args.cpu_list).issubset(available):
        parser.error("--cpu-list contains CPUs outside this job's affinity mask")
    if "fast-math" in args.arch_flags or "-Ofast" in args.arch_flags:
        parser.error("fast-math is not supported")
    try:
        args.lmp = args.lmp.resolve(strict=True)
        args.lammps_src = args.lammps_src.resolve(strict=True)
        args.model = args.model.resolve(strict=True)
        args.data = [p.resolve(strict=True) for p in args.data]
        if args.reference_plugin:
            args.reference_plugin = args.reference_plugin.resolve(strict=True)
        template = (
            args.input_template.read_text()
            if args.input_template
            else default_template(args.replicate, args.temperature, args.timestep, args.skin)
        )
        check_template(template)
        model_bytes = args.model.read_bytes()
        model_text = model_bytes.decode("latin-1")
        rows = basic_indices(model_text)
        model_info = {
            "basic": len(rows),
            "moments": integer_field(model_text, "alpha_moments_count"),
            "products": integer_field(model_text, "alpha_index_times_count"),
            "scalars": integer_field(model_text, "alpha_scalar_moments"),
            "max_nu": max(sum(row[1:]) for row in rows),
            "radial_channels": max(row[0] for row in rows) + 1,
            "radial_size": integer_field(model_text, "radial_basis_size"),
        }
        species = integer_field(model_text, "species_count")
        if max(args.mapping) >= species:
            raise ValueError(f"mapping exceeds model species_count={species}")
        for data in args.data:
            with data.open() as stream:
                head = [line for _, line in zip(range(200), stream)]
            counts = [
                int(m.group(1))
                for line in head
                if (m := re.match(r"^\s*(\d+)\s+atom types\s*(?:#.*)?$", line))
            ]
            if len(counts) != 1 or counts[0] != len(args.mapping):
                raise ValueError(f"atom types in {data} do not match --mapping")
        args.output = args.output.resolve()
        args.output.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    output = args.output
    (output / "runs").mkdir()
    headers = {}
    for mode in ("legacy", "grouped", "separable"):
        header = output / f"mtp_basic_{mode}.h"
        header.write_text(
            generate(
                rows,
                hashlib.sha256(model_bytes).hexdigest(),
                radial_size=model_info["radial_size"],
                share_radial=True,
                direct_grouped=mode != "legacy",
                direct_separable=mode == "separable",
            )
        )
        headers[mode] = header
    if args.build_cache:
        args.build_cache = args.build_cache.resolve()
    args.build_identity = build_identity(args)
    (output / "build-environment.json").write_text(json.dumps(args.build_identity, indent=2) + "\n")
    (output / "input-template.in").write_text(template)
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS=str(args.threads),
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MTP_OPT_LAB_TRACE="1",
    )
    if args.cpu_list:
        env.update(I_MPI_PIN="0", OMPI_MCA_hwloc_base_binding_policy="none")
    configs = make_configs(args.widths, args.basic, args.precision, args.prefer_512)
    if args.search_space != "legacy":
        configs = configs[:1] + center_candidates(args.widths, args.precision, args.neighbor_widths)
    if args.search_space == "latest":
        configs = configs[:1] + latest_candidates(
            args.widths,
            args.precision,
            args.neighbor_widths,
            args.forward_widths,
            args.angular_modes,
            args.prefer_512,
            radial_size=model_info["radial_size"],
        )
    started = time.monotonic()
    build_plugins(args, configs, output, headers, env)
    baseline = next(c for c in configs if c["name"] == "fp64_0_generic")
    if args.reference_plugin:
        baseline = {
            "name": "reference",
            "precision": "fp64",
            "width": 0,
            "basic": "external",
            "v512": False,
            "plugin": str(args.reference_plugin),
            "sha256": sha256(args.reference_plugin),
        }
        configs.insert(0, baseline)
    if "plugin" not in baseline:
        raise SystemExit(f"could not build the FP64 reference; inspect logs in {output}")
    fp64_limits = dict(
        zip(
            FIELDS,
            (
                args.fp64_max_force_error,
                args.fp64_max_energy_error,
                args.fp64_max_pressure_error,
            ),
        )
    )
    fp32_limits = dict(zip(FIELDS, bounds)) if all(x is not None for x in bounds) else None
    cases = [f"frame{i:03d}" for i in range(len(args.data))]
    records = {str(n): {case: {} for case in cases} for n in args.ranks}
    result = {
        "schema": 1,
        "model": {"path": str(args.model), "sha256": sha256(args.model), **model_info},
        "data": [
            {"case": case, "path": str(data), "sha256": sha256(data)}
            for case, data in zip(cases, args.data)
        ],
        "lammps": str(args.lmp),
        "lammps_sha256": sha256(args.lmp),
        "lammps_source": str(args.lammps_src),
        "lammps_definitions": args.lammps_definitions,
        "machine": machine_info(available),
        "compiler_requested": args.compiler,
        "arch_flags": args.arch_flags,
        "build": build_metadata(output),
        "template_sha256": hashlib.sha256(template.encode()).hexdigest(),
        "template_mode": "custom" if args.input_template else "generated",
        "mapping": args.mapping,
        "keep_dumps": args.keep_dumps,
        "launcher": args.launcher,
        "ranks": args.ranks,
        "threads": args.threads,
        "cpu_list": args.cpu_list,
        "affinity": available,
        "rank_affinity_layouts": {str(n): [] for n in args.ranks},
        "warmup": args.warmup,
        "steps": args.steps,
        "repeats": args.repeats,
        "fp64_limits": fp64_limits,
        "fp32_limits": fp32_limits,
        "reference": baseline["name"],
        "profile_settings": {
            "enabled": args.profile,
            "frame": args.profile_frame,
            "steps": args.profile_steps,
            "repeats": args.profile_repeats,
            "events": args.profile_events,
        },
        "search_space": args.search_space,
        "rank_output_protocol": "rank-files-v1",
        "search_stages": [],
        "configs": configs,
        "records": records,
        "status": "running",
    }

    def save():
        temp = output / "results.json.tmp"
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temp.replace(output / "results.json")

    save()
    launcher = shlex.split(args.launcher)
    active_stage = "initial"

    def execute(config, ranks, data, case, label, task, counter_path=None):
        work = output / "runs" / active_stage / f"r{ranks}" / case
        work.mkdir(parents=True, exist_ok=True)
        stem = f"{config['name']}-{label}"
        inp = work / f"{stem}.in"
        inp.write_text(
            render_input(template, Path(config["plugin"]), args.model, data, args.mapping, task)
        )
        command = [*launcher, "-n", str(ranks)]
        local_env = env.copy()
        local_env["MTP_OPT_LAB_WORK"] = "1"
        rank_logs = work / (stem + "-rank-logs")
        rank_logs.mkdir()
        local_env["MTP_TUNER_RANK_LOG_DIR"] = str(rank_logs)
        rss_dir = None
        if label.startswith("time") and counter_path is None:
            rss_dir = work / (stem + "-rss")
            rss_dir.mkdir()
            local_env["MTP_TUNER_RSS_DIR"] = str(rss_dir)
        if args.cpu_list:
            local_env["MTP_LAB_CPU_LIST"] = json.dumps(args.cpu_list[:ranks])
        if counter_path is not None:
            local_env["MTP_TUNER_COUNTER_FILE"] = str(counter_path)
            local_env["MTP_TUNER_COUNTER_SET"] = args.profile_events
            command += [sys.executable, str(COUNTER_EXEC)]
        else:
            command += [sys.executable, str(RANK_EXEC)]
        command += [str(args.lmp), "-log", "none", "-in", str(inp)]
        text = run_command(
            command, work, local_env, work / f"{stem}.log", args.run_timeout, rank_logs, ranks
        )
        layout = read_rank_affinity(text, ranks)
        validate_binding(layout, args.cpu_list)
        layouts = result["rank_affinity_layouts"][str(ranks)]
        if layout not in layouts:
            layouts.append(layout)
        row = records[str(ranks)][case].get(config["name"])
        if row is not None:
            row["runtime_markers"] = sorted(set(re.findall(r"MTP_OPT_LAB_[^\s]+", text)))
            row["fallback_reasons"] = sorted(
                set(re.findall(r"MTP_OPT_LAB_[^\n]*fallback[^\n]*", text))
            )
        validate_markers(config, text)
        if row is not None and config.get("pipeline") == "current":
            row["rank_work"] = read_work(text, ranks)
        if rss_dir is not None:
            rss = [json.loads((rss_dir / f"rank-{i}.json").read_text()) for i in range(ranks)]
            if row is not None:
                row["rank_peak_rss_MiB"] = [x["maxrss_KiB"] / 1024 for x in rss]
                row.setdefault("rss_samples", {})[label] = row["rank_peak_rss_MiB"]
                row["peak_rss_median_MiB"] = statistics.median(
                    statistics.median(values) for values in row["rss_samples"].values()
                )

        return text

    def run_stage(stage_configs, label):
        nonlocal active_stage
        active_stage = "" if label == "legacy" else label
        result["search_stages"].append(
            {"stage": label, "candidates": [c["name"] for c in stage_configs]}
        )
        for ranks in args.ranks:
            for case, data in zip(cases, args.data):
                dump = output / "runs" / active_stage / f"r{ranks}" / case / "reference.dump"
                force_dump = dump.with_suffix(".force.dump")
                dump.parent.mkdir(parents=True, exist_ok=True)
                print(f"REFERENCE ranks={ranks} {case}", flush=True)
                try:
                    text = execute(
                        baseline,
                        ranks,
                        data,
                        case,
                        "snapshot",
                        snapshot_task(dump) + "\n" + force_snapshot_task(force_dump),
                    )
                    reference = read_forces(dump), read_observables(text)
                    force_reference = (
                        read_forces(force_dump),
                        read_observables(text, "MTP_TUNER_FORCE_OBS"),
                    )
                except (
                    OSError,
                    ValueError,
                    RuntimeError,
                    StopIteration,
                    IndexError,
                ) as exc:
                    result["status"] = "reference_failed"
                    result["reference_error"] = str(exc)
                    save()
                    raise SystemExit(f"reference failed for ranks={ranks}, {case}: {exc}") from exc
                if not args.keep_dumps:
                    dump.unlink()
                    force_dump.unlink()
                for config in stage_configs:
                    row = {"valid": False, "eligible": False, "timings": []}
                    records[str(ranks)][case][config["name"]] = row
                    if "plugin" not in config:
                        row["error"] = config.get("build_error", "missing plugin")
                        continue
                    try:
                        if config is baseline:
                            snap = reference
                            force_snap = force_reference
                        else:
                            path = dump.parent / f"{config['name']}.dump"
                            force_path = path.with_suffix(".force.dump")
                            text = execute(
                                config,
                                ranks,
                                data,
                                case,
                                "snapshot",
                                snapshot_task(path) + "\n" + force_snapshot_task(force_path),
                            )
                            snap = read_forces(path), read_observables(text)
                            force_snap = (
                                read_forces(force_path),
                                read_observables(text, "MTP_TUNER_FORCE_OBS"),
                            )
                            if not args.keep_dumps:
                                path.unlink()
                                force_path.unlink()
                        errors = compare_snapshots(reference, snap)
                        row["errors"] = errors
                        row["force_errors"] = compare_snapshots(force_reference, force_snap)
                        row["force_probe"] = "no-energy-compute-v1"
                        if config.get("forward_width") and config["precision"] == "fp32":
                            config.setdefault(
                                "parent",
                                candidate("fp32", config["width"], config["neighbor_width"])[
                                    "name"
                                ],
                            )
                        parent_row = records[str(ranks)][case].get(config.get("parent"), {})
                        check_accuracy(config, row, parent_row, fp64_limits, fp32_limits)
                        del snap, force_snap
                    except (
                        OSError,
                        ValueError,
                        RuntimeError,
                        StopIteration,
                        IndexError,
                    ) as exc:
                        row["error"] = str(exc)
                        print(
                            f"SNAPSHOT FAILED ranks={ranks} {case} {config['name']}: {exc}",
                            flush=True,
                        )
                    save()
                del reference, force_reference
        for rep in range(args.repeats):
            order = (
                stage_configs[rep % len(stage_configs) :]
                + stage_configs[: rep % len(stage_configs)]
            )
            if rep % 2:
                order = list(reversed(order))
            for config in order:
                for ranks in args.ranks:
                    for case, data in zip(cases, args.data):
                        row = records[str(ranks)][case][config["name"]]
                        if not row["valid"]:
                            continue
                        print(
                            f"TIME {rep + 1}/{args.repeats} ranks={ranks} {case} {config['name']}",
                            flush=True,
                        )
                        try:
                            text = execute(
                                config,
                                ranks,
                                data,
                                case,
                                f"time{rep}",
                                timing_task(args.warmup, args.steps),
                            )
                            sample = parse_timing(text, args.steps)
                            sample["repeat"] = rep
                            sample["rank_peak_rss_MiB"] = row["rss_samples"][f"time{rep}"]
                            row["timings"].append(sample)
                        except (OSError, ValueError, RuntimeError) as exc:
                            row["timing_error"] = str(exc)
                            print(f"TIME FAILED {config['name']}: {exc}", flush=True)
                        save()

        result["search_stages"][-1]["records"] = copy.deepcopy(
            {
                rank: {
                    case: {c["name"]: frames[case][c["name"]] for c in stage_configs}
                    for case in cases
                }
                for rank, frames in records.items()
            }
        )
        save()

    run_stage(
        configs, args.search_space if args.search_space in ("legacy", "latest") else "center_width"
    )
    if args.search_space in ("current", "forward"):
        selected = best_per_precision(configs, records, cases, args.repeats)
        next_configs = neighbor_candidates(selected, args.neighbor_widths)
        if args.search_space == "forward":
            stages = ["neighbor_width", "forward"]
        else:
            stages = ["neighbor_width"]
        for stage in stages:
            if stage == "forward":
                previous = result["search_stages"][-1]
                separable = [
                    c
                    for c in configs
                    if c.get("contraction") == "separable" and c["name"] in previous["candidates"]
                ]
                selected = best_per_precision(separable, previous["records"], cases, args.repeats)
                next_configs = forward_candidates(selected, args.forward_widths)
            existing = {c["name"] for c in configs}
            fresh = [c for c in next_configs if c["name"] not in existing]
            if not fresh:
                continue
            build_plugins(args, fresh, output, headers, env)
            configs.extend(fresh)
            # Remeasure parents and the reference alongside new variants. Stage-local
            # paths and copied stage records retain earlier raw samples without mixing
            # timings collected before and after a long compilation phase.
            controls = [baseline, *selected]
            stage_configs = list({c["name"]: c for c in [*controls, *fresh]}.values())
            run_stage(stage_configs, stage)
    result["selection_stage"] = result["search_stages"][-1]["stage"]
    result["selection"] = last_stage_selection(result)
    for ranks in args.ranks:
        selection = result["selection"][str(ranks)]
        for key in ("best_fp64", "best_fp32_measured", "recommended"):
            name = selection[key]
            if not name:
                continue
            config = next(c for c in configs if c["name"] == name)
            neighbors = [
                r["neighbors_per_atom"]
                for case in cases
                for r in records[str(ranks)][case][name]["timings"]
                if r["neighbors_per_atom"] is not None
            ]
            selection[key + "_details"] = {
                "plugin": config["plugin"],
                "sha256": config["sha256"],
                "workspace_estimate": diagnostic(
                    model_info,
                    config,
                    statistics.mean(neighbors) if neighbors else None,
                ),
            }
    best_ranks = [
        (ranks, result["selection"][str(ranks)])
        for ranks in args.ranks
        if result["selection"][str(ranks)]["recommended"]
    ]
    if best_ranks:

        def recommended_score(item):
            selection = item[1]
            return next(
                row["mean_seconds_per_step"]
                for row in selection["ranked"]
                if row["name"] == selection["recommended"]
            )

        ranks, selection = min(best_ranks, key=recommended_score)
        result["overall"] = {
            "ranks": ranks,
            "name": selection["recommended"],
            "mean_seconds_per_step": recommended_score((ranks, selection)),
            **selection["recommended_details"],
        }
    if args.profile:
        active_stage = "" if args.search_space == "legacy" else "hardware_profile"
        result["profiles"] = {}
        case = cases[args.profile_frame]
        data = args.data[args.profile_frame]
        for ranks in args.ranks:
            scored = result["selection"][str(ranks)]["ranked"]
            targets = []
            for precision in ("fp64", "fp32"):
                group = [row["name"] for row in scored if row["precision"] == precision]
                if group:
                    targets.extend([group[0], group[-1]])
            targets = list(dict.fromkeys(targets))
            result["profiles"][str(ranks)] = {}
            for name in targets:
                config = next(c for c in configs if c["name"] == name)
                result["profiles"][str(ranks)][name] = []
                for rep in range(args.profile_repeats):
                    work = output / "runs" / active_stage / f"r{ranks}" / case
                    counter = work / f"{name}-profile-{args.profile_events}-{rep}.json"
                    print(
                        f"PROFILE ranks={ranks} {case} {name} {rep + 1}/{args.profile_repeats}",
                        flush=True,
                    )
                    try:
                        text = execute(
                            config,
                            ranks,
                            data,
                            case,
                            f"profile-{args.profile_events}-{rep}",
                            timing_task(args.warmup, args.profile_steps),
                            counter,
                        )
                        sample = {
                            "timing": parse_timing(text, args.profile_steps),
                            "counter": json.loads(counter.read_text()),
                        }
                    except (OSError, ValueError, RuntimeError) as exc:
                        sample = {"error": str(exc)}
                        print(f"PROFILE FAILED {name}: {exc}", flush=True)
                    result["profiles"][str(ranks)][name].append(sample)
                    save()
    result["elapsed_seconds"] = time.monotonic() - started
    result["status"] = "complete" if search_complete(result) else "partial"
    save()
    report = make_report(result)
    report += "\n## Execution paths and process memory\n\n"
    report += "| Candidate | Center / reverse / forward widths | Contraction / cache | Cache hit |\n|---|---|---|---|\n"
    for c in configs:
        report += (
            f"| {c['name']} | {c['width']} / {c.get('neighbor_width', 0)} / {c.get('forward_width', 0)} "
            f"| {c.get('contraction', 'jacobian')} / {'shared' if c.get('shared_cache') else 'original'} "
            f"| {c.get('cache_hit', False)} |\n"
        )
    report += "\n| Ranks / frame / candidate | Peak RSS median MiB/rank | Live workspace / capacity MiB/rank | Effective neighbors | Reverse / forward scalar fraction |\n|---|---|---|---|---|\n"
    fallbacks = []
    for ranks, frames in records.items():
        for case, candidates in frames.items():
            for name, row in candidates.items():
                work = row.get("rank_work", [])
                neighbors = sum(w["effective_neighbors"] for w in work)
                tails = [
                    sum(w.get(key, 0) for w in work) / max(1, neighbors)
                    for key in ("reverse_scalar_neighbors", "forward_scalar_neighbors")
                ]
                workspace = []
                for key in ("logical_live_workspace_bytes", "workspace_capacity_bytes"):
                    values = [w[key] / 1024**2 for w in work if key in w]
                    workspace.append(f"{statistics.median(values):.4f}" if values else "—")
                report += (
                    f"| {ranks} / {case} / {name} | {row.get('peak_rss_median_MiB', '—')} "
                    f"| {' / '.join(workspace)} | {neighbors} | {tails[0]:.2%} / {tails[1]:.2%} |\n"
                )
                if row.get("fallback_reasons"):
                    fallbacks.append(
                        f"{ranks}/{case}/{name}: " + "; ".join(row["fallback_reasons"])
                    )
    if fallbacks:
        report += (
            "\nFallbacks (excluded from optimization ranking):\n\n"
            + "\n".join("- " + item for item in fallbacks)
            + "\n"
        )
    report += (
        "\nRSS is the median across rounds of per-rank medians and includes process/runtime/shared pages. "
        "Workspace records describe the last batch in the first compute call (energy_requested records its mode); "
        "logical live values exclude read-only model data, LAMMPS storage and stack temporaries. "
        "They are not measured cache occupancy or exclusive node memory. Every timing sample retains per-rank RSS.\n"
    )
    (output / "report.md").write_text(report)
    print("RESULT", json.dumps(result["selection"], indent=2), flush=True)
    if fp32_limits is None and "fp32" in args.precision:
        print(
            "FP32 was measured but is not eligible for recommendation without all three error limits.",
            flush=True,
        )
    print(f"Results: {output / 'results.json'}", flush=True)
    print(f"Report: {output / 'report.md'}", flush=True)
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
