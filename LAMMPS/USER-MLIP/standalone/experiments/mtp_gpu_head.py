"""Read deployment models and specialize dense short-range MTP-M inference."""

import collections
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from generate_mtp_gpu_aot import generate, schedule
from mtp_model_inspect import cached_probe

HERE = Path(__file__).resolve().parent
HEAD_STRATEGIES = (
    "generic",
    "materialized",
    "fused",
    "network_fused",
    "li_aot",
    "li_fused",
    "li_compact",
)
HEADS = {
    "li": "MTPMLinear",
    "q2": "MTPMQuadratic",
    "fs": "MTPMAsinh",
    "n1": "MTPMNN1",
    "n2": "MTPMNN2",
}


def device_probe_source(backend, gpu_id):
    """Query the process-visible ordinal, respecting scheduler visibility masks."""
    api = "cuda" if backend == "CUDA" else "hip"
    property_type = "cudaDeviceProp" if backend == "CUDA" else "hipDeviceProp_t"
    include = "cuda_runtime.h" if backend == "CUDA" else "hip/hip_runtime.h"
    arch = (
        'std::to_string(p.major) + std::to_string(p.minor)'
        if backend == "CUDA"
        else 'std::string(p.gcnArchName).substr(0, std::string(p.gcnArchName).find(\':\'))'
    )
    return f'''#include <{include}>
#include <iostream>
#include <iomanip>
#include <string>
int main() {{
    {property_type} p{{}};
    auto error = {api}GetDeviceProperties(&p, {gpu_id});
    if (error != {api}Success) {{ std::cerr << {api}GetErrorString(error); return 1; }}
    std::cout << "{{\\\"name\\\":" << std::quoted(p.name)
              << ",\\\"architecture\\\":" << std::quoted({arch})
              << ",\\\"warp_size\\\":" << p.warpSize
              << ",\\\"multiprocessors\\\":" << p.multiProcessorCount
              << ",\\\"total_memory_bytes\\\":" << p.totalGlobalMem << "}}\\n";
}}
'''


def inspect_gpu_model(model, probe=None, *, jobs=4):
    data = Path(model).read_bytes()

    # Read only the GPM storage manifest to select the reader's optional codec.
    # All model semantics, topology and fingerprints come from the deployment reader.
    zstd = False
    if data.startswith(b"GPMLMODL"):
        length = int.from_bytes(data[16:24], "little")
        if length > min(len(data) - 64, 64 * 1024 * 1024):
            raise ValueError("Invalid GPM manifest size")
        storage = json.loads(data[64 : 64 + length])
        zstd = any(block["codec"] == "zstd" for block in storage["blocks"])

    def inspect(binary):
        proc = subprocess.run(
            [binary, "--gpu-tuner-json", model],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if proc.returncode:
            raise ValueError(proc.stderr.strip() or "Deployment reader failed")
        info = json.loads(proc.stdout)
        if info["sha256"] != hashlib.sha256(data).hexdigest() or "rules" not in info:
            raise ValueError("GPU inspector model hash or schema mismatch")
        info["requires_zstd"] = zstd
        return info

    if probe:
        return inspect(probe)
    source = HERE.parent
    manifest = json.loads((source / "manifest.json").read_text())
    bundled = (source / "vendor/mtp_metadata.h").is_file()
    root = source.parent if bundled else source.parents[2]
    inputs = [root / r["destination" if bundled else "source"] for r in manifest["files"]]
    key = [
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in inputs
        if p.suffix in (".h", ".cpp", ".txt") and p.is_file()
    ]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "mtp-gpu-reader"
    with tempfile.TemporaryDirectory() as work:
        binary, _ = cached_probe(Path(work) / "build", cache, key, jobs=jobs, zstd=zstd)
        return inspect(binary)


def graph_of(info):
    return len(info["basic_indices"]), info["moments"], info["rules"], info["mapping"]


def arrays(name, values, host=False):
    storage = "static constexpr" if host else "__device__ const"
    return f"{storage} int {name}[] = {{" + ",".join(map(str, values or [0])) + "};"


def generate_head(info, strategy="materialized"):
    if info["head"] not in HEADS or info["scalar_gather"]:
        raise ValueError("Head specialization requires an individual dense MTP-M head")
    if strategy in ("li_aot", "li_fused", "li_compact"):
        if info["head"] != "li" or info["descriptor_count"] != 1:
            raise ValueError("Classic AOT lowering requires a single LI channel")
        number = ("li_aot", "li_fused", "li_compact").index(strategy) + 1
        code, meta = generate(
            *graph_of(info),
            info["sha256"],
            radial_shape=(info["radial_size"], info["radial_channels"]),
            angular_rows=info["basic_indices"],
            mixed_overlay=True,
            basic_transpose=True,
            fuse_terminal_energy=number >= 2,
            compact_fused_fp64=number == 3,
        )
        if number >= 2 and not meta["fused_terminal_tiles"]:
            raise ValueError("No fusible terminal tiles in this LI graph")
        code = f"#define MTP_GPU_LINEARIZED_LI {number}\n" + code
        meta.update(
            head="li", strategy=strategy, header_sha256=hashlib.sha256(code.encode()).hexdigest()
        )
        return code, meta
    if strategy == "network_fused" and info["head"] not in ("n1", "n2"):
        raise ValueError("Direct projection in the neural head requires N1 or N2")
    if strategy not in ("materialized", "fused", "network_fused"):
        raise ValueError("Unknown head projection strategy")
    basic, declared, rules, mapping = graph_of(info)
    forward, reverse, used, active = schedule(basic, declared, rules, mapping)
    if active > 65535 or not mapping:
        raise ValueError("Head row grid requires 1..65535 moment slots and a scalar mapping")
    ordered = sorted(used | set(range(basic)))
    slots = {dst: i for i, dst in enumerate(ordered + sorted(set(range(active)) - set(ordered)))}
    remap = {
        dst: slots[k] for k, dst in enumerate(sorted(set(range(basic)) | {r[3] for r in rules}))
    }
    scalars = [remap[dst] for dst in mapping]
    seeds = collections.defaultdict(list)
    for i, dst in enumerate(scalars):
        seeds[dst].append(i)
    d = info["descriptor_count"]
    live = len(ordered)
    goffset = (live + 1) // 2 * 2
    if (strategy != "network_fused" and goffset + 2 * d > active) or 2 * basic > active:
        raise ValueError("Compact moment workspace cannot hold double precision head gradients")
    code = [
        "#pragma once",
        "#define MTP_GPU_HEAD_NETWORK_LAYOUT 1",
        "namespace HeadAot {",
        f"constexpr int head = int(MTPGpuModel::{HEADS[info['head']]});",
        f"constexpr int dims={d}, basic={basic}, stride={active}, live={live}, gradient_offset={goffset};",
        f"constexpr int h1={info['hidden1']}, h2={info['hidden2']}, activation={info['activation']}, scalars={len(mapping)};",
        f"constexpr bool fused={'true' if strategy == 'fused' else 'false'};",
        f"constexpr bool network_fused={'true' if strategy == 'network_fused' else 'false'};",
        arrays("scalar_slot", scalars),
    ]
    offsets = [0]
    ids = []
    for i in range(active):
        ids.extend(seeds[i])
        offsets.append(len(ids))
    code.extend([arrays("seed_begin", offsets), arrays("scalar_id", ids)])
    for name, layers in (("fw", forward), ("rv", reverse)):
        starts = []
        dsts = []
        offset = [0]
        terms = []
        for rows in layers:
            starts.append(len(dsts))
            for dst, entries in rows:
                dsts.append(slots[dst])
                terms.extend((slots[x[0]], slots[x[1]], x[2]) for x in entries)
                offset.append(len(terms))
        starts.append(len(dsts))
        code.extend(
            [
                arrays(name + "_level", starts, True),
                arrays(name + "_dst", dsts),
                arrays(name + "_begin", offset),
                arrays(name + "_term", [v for row in terms for v in row]),
            ]
        )
    # One partial per forward tile, shared between all centers. The retained
    # projection is tiled by scalar index in both layouts.
    starts = [0]
    for rows in forward:
        starts.append(starts[-1] + (len(rows) + 7) // 8)
    projected = (len(mapping) + 31) // 32
    partials = projected + (starts[-1] if strategy == "fused" else 0)
    if strategy != "network_fused" and partials * d > active:
        raise ValueError("Projection tiles exceed retired adjoint scratch")
    code.extend(
        [
            arrays("fw_tile", starts, True),
            f"constexpr int levels={len(forward)}, projected={projected}, partials={partials};",
            arrays("model_rules", [v for r in rules for v in r], True),
            arrays("model_mapping", mapping, True),
            "inline bool matches(const MTPGpuPotentialView &p) {",
            f"  if(int(p.model)!=head || p.scalar_gather || p.alpha_index_basic_count!=basic || p.alpha_moments_count!={declared} || p.alpha_index_times_count!={len(rules)} || p.alpha_scalar_moments!=scalars || p.descriptor_count!=dims || p.model_hidden1!=h1 || p.model_hidden2!=h2 || int(p.model_activation)!=activation) return false;",
            f"  return std::equal(model_rules,model_rules+{4 * len(rules)},p.alpha_index_times) && std::equal(model_mapping,model_mapping+scalars,p.alpha_moment_mapping);",
            "}",
            "}",
        ]
    )
    header = "\n".join(code) + "\n"
    return header, {
        "head": info["head"],
        "source_sha256": info["sha256"],
        "strategy": strategy,
        "header_sha256": hashlib.sha256(header.encode()).hexdigest(),
        "active": active,
        "partial_rows": partials * d,
    }
