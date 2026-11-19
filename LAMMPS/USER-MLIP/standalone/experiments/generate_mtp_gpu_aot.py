#!/usr/bin/env python3
"""Generate experimental layered CUDA/HIP graph code; weights remain runtime data.

The generated header contains model topology. Keep it outside version control.
Each bounded code tile handles independent destinations in one dependency level.
Threads span centers in transposed workspaces, reused by lifetime. Long rows use
FP64 sums with selectable independent accumulators; reverse rows initialize
their own seeds on first write.
"""

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path


def test_fixture():
    rules = [(0, 1, 1, 3)] * 33 + [(0, 0, 2, 4)]
    rules += [(3, 4, -1, 7)] * 513 + [(7, 7, 1, 9)]
    return 3, 10, rules, [0, 3, 3, 7, 9, 2, 2, 9]


def schedule(basic, moments, rules, mapping):
    levels = [-1] * moments
    levels[:basic] = [0] * basic
    for left, right, _, out in rules:
        if levels[left] < 0 or levels[right] < 0 or out < basic or out in (left, right):
            raise ValueError("AOT requires topologically ordered, nonaliasing composite rules")
        levels[out] = max(levels[out], 1 + max(levels[left], levels[right]))
    if any(levels[index] < 0 for index in mapping):
        raise ValueError("Undefined scalar moment")
    remap = {old: new for new, old in enumerate(i for i, level in enumerate(levels) if level >= 0)}
    used = {remap[i] for left, right, _, _ in rules for i in (left, right)}
    forward, reverse = [], []
    reverse_position = 0
    for level in range(1, max(levels) + 1):
        f, r = collections.defaultdict(list), collections.defaultdict(list)
        for left, right, coefficient, out in rules:
            if levels[out] != level:
                continue
            if levels[left] >= level or levels[right] >= level:
                raise ValueError("Rule is incompatible with the GPU level schedule")
            left, right, out = remap[left], remap[right], remap[out]
            f[out].append((left, right, coefficient))
            r[left].append((out, right, coefficient))
            r[right].append((out, left, coefficient))
        forward.append(sorted(f.items()))
        rows = []
        for destination, entries in sorted(r.items()):
            packed = []
            for source, other, coefficient in entries:
                packed.append((source, other, coefficient, reverse_position))
                reverse_position += 1
            rows.append((destination, packed))
        reverse.append(rows)
    return forward, reverse, used, len(remap)


def tiles(rows, limit):
    result, current, size = [], [], 0
    for row in rows:
        if current and (size + len(row[1]) > limit or len(current) >= 32):
            result.append(current)
            current, size = [], 0
        current.append(row)
        size += len(row[1])
    if current:
        result.append(current)
    return result


def analyze_graph(basic, moments, rules, mapping):
    """Describe every dependency level; static work is not measured kernel time."""
    forward, reverse, used, active = schedule(basic, moments, rules, mapping)

    def row_stats(rows):
        lengths = sorted(len(entries) for _, entries in rows)
        terms = sum(lengths)
        return {
            "rows": len(rows),
            "terms": terms,
            "max_row_terms": max(lengths, default=0),
            "mean_row_terms": terms / len(rows) if rows else 0.0,
            "long_rows_over_128": sum(length > 128 for length in lengths),
        }

    layers = []
    for level, (f, r) in enumerate(zip(forward, reverse), 1):
        backward = row_stats(r)
        layers.append(
            {
                "level": level,
                "forward": row_stats(f),
                "reverse": backward,
                "terminal_outputs": sum(destination not in used for destination, _ in f),
                "reverse_operand_slots": len({other for _, row in r for _, other, _, _ in row}),
                # Include the longest serial sum as well as aggregate work.
                # This is a portable shortlist heuristic, not a device cost model.
                "priority_score": backward["terms"] + backward["max_row_terms"],
            }
        )
    return {
        "basic_moments": basic,
        "active_moments": active,
        "rules": len(rules),
        "level_count": len(layers),
        "layers": layers,
        "priority_metric": "reverse terms + longest reverse row (static, not measured time)",
        "level_numbering": "forward dependency depth, starting at 1; reverse executes descending",
    }


def angular_code(rows, grouped=False, radial_transpose=False):
    """Contract radial channels sharing a monomial before its spatial derivative.

    Only indices are compiled in. Adjoint weights, radial values and geometry
    remain runtime data. The tile bounds preserve partial basic-tile launches.
    A separate host guard also checks nu, which need not equal angular degree
    for every caller of the standalone API.
    """
    groups = collections.defaultdict(list)
    for i, (mu, x, y, z) in enumerate(rows):
        groups[x, y, z].append((i, mu))
    lines = [
        "#if defined(MTP_GPU_AOT_ANGULAR) || defined(MTP_GPU_AOT_BASIC)",
        "inline bool angular_matches(const MTPGpuPotentialView &view) {",
        f"  if (view.alpha_index_basic_count != {len(rows)} || !view.alpha_index_basic) return false;",
        "  static constexpr int indices[] = {"
        + ",".join(str(v) for row in rows for v in row)
        + "};",
        f"  for (int i = 0; i < {4 * len(rows)}; ++i) if (indices[i] != view.alpha_index_basic[i]) return false;",
        f"  for (int i = 0; i < {len(rows)}; ++i) {{",
        "    const int degree = indices[4*i+1] + indices[4*i+2] + indices[4*i+3];",
        "    if (view.nu_arr_list && view.nu_arr_list[i] != degree) return false;",
        "  }",
        "  return true;",
        "}",
        "template <typename WorkReal>",
        "__device__ __forceinline__ void angular_force(const WorkReal *adj, int begin, int end, const double *vm, const double *dm, const double *dp, const double *cp, const double *rv, double inv, double &fx, double &fy, double &fz) {",
        f"  for (int group = threadIdx.y; group < {len(groups)}; group += blockDim.y) {{",
        "    switch (group) {",
    ]
    bodies = []
    for group, ((x, y, z), entries) in enumerate(groups.items()):
        start = len(lines)
        lines += [f"    case {group}: {{", "      double val = 0.0, der = 0.0;"]
        for i, mu in entries:
            lines += [
                f"      if (begin <= {i} && {i} < end) {{",
                f"        const double a = adj[{i}];",
                f"        val += a * vm[{mu}];",
                f"        der += a * dm[{mu}];",
                "      }",
            ]
        degree = x + y + z
        lines += [
            f"      val *= dp[{degree}];",
            f"      der = der * dp[{degree}] - {degree}.0 * val * inv;",
        ]

        # Omit zero powers and derivative components at generation time.
        def monomial(exponents):
            return (
                " * ".join(
                    f"cp[{3 * (power + 1) + axis}]" for axis, power in enumerate(exponents) if power
                )
                or "1.0"
            )

        lines.append(f"      const double common = ({monomial((x, y, z))}) * der * inv;")
        for axis, (name, power) in enumerate(zip(("fx", "fy", "fz"), (x, y, z))):
            lines.append(f"      {name} += common * rv[{axis}];")
            if power:
                exponent = [x, y, z]
                exponent[axis] -= 1
                lines.append(f"      {name} += {power}.0 * val * ({monomial(exponent)});")
        lines += ["      break;", "    }"]
        bodies.append(lines[start + 1 : -2])
    lines += ["    }", "  }", "}"]
    if grouped:
        # The full basic tile and 32x4 force layout are common. Specializing
        # each y lane removes the group dispatch loop and exposes shared loads
        # for reuse. Other layouts and partial tiles keep the generic helper.
        lines = [
            line.replace("void angular_force(", "void angular_force_generic(") for line in lines
        ]
        lines += [
            "template <typename WorkReal>",
            "__device__ __forceinline__ void angular_force(const WorkReal *adj, int begin, int end, const double *vm, const double *dm, const double *dp, const double *cp, const double *rv, double inv, double &fx, double &fy, double &fz) {",
            f"  if (blockDim.y != 4 || begin != 0 || end < {len(rows)}) {{",
            "    angular_force_generic(adj, begin, end, vm, dm, dp, cp, rv, inv, fx, fy, fz);",
            "    return;",
            "  }",
            "  switch (threadIdx.y) {",
        ]
        for warp in range(4):
            body = [
                line
                for group in range(warp, len(bodies), 4)
                for line in ["    {", *bodies[group], "    }"]
            ]
            # Keep the exact arithmetic sequence; only name repeated loads.
            refs = sorted(set(re.findall(r"(?:vm|dm|dp|cp|rv)\[\d+\]", "\n".join(body))))
            lines.append(f"    case {warp}: {{")
            for ref in refs:
                name = ref.replace("[", "_").replace("]", "")
                lines.append(f"      const double {name} = {ref};")
                body = [line.replace(ref, name) for line in body]
            lines.extend(body)
            lines += ["      break;", "    }"]
        lines += ["  }", "}"]
    lines.append("#endif")
    if radial_transpose:
        # vm and dm start at the current neighbor lane in a channel-major tile.
        lines = [re.sub(r"(vm|dm)\[(\d+)\]", r"\1[\2 * blockDim.x]", line) for line in lines]
    return lines, len(groups)


def basic_layout(rows, warps=4, balanced=False):
    groups = collections.defaultdict(list)
    for i, (mu, x, y, z) in enumerate(rows):
        groups[x, y, z].append((i, mu))
    if type(warps) is not int or warps not in (2, 4, 8):
        raise ValueError("Basic warps must be 2, 4 or 8")
    if type(balanced) is not bool:
        raise ValueError("Basic balanced must be boolean")
    result = [[] for _ in range(warps)]
    work = [0] * warps
    slots = [0] * warps
    items = list(groups.items())
    if balanced:
        items.sort(key=lambda item: -(len(item[1]) + sum(v != 0 for v in item[0])))
    for group, item in enumerate(items):
        target = (
            min(range(warps), key=lambda i: (slots[i], work[i], i)) if balanced else group % warps
        )
        result[target].append(item)
        slots[target] += len(item[1])
        work[target] += len(item[1]) + sum(v != 0 for v in item[0])
    return result


def basic_code(rows, radial_mode, transpose=False, warps=4, balanced=False):
    """Keep per-neighbor basic sums in registers, sharing radial/geometry data.

    A configurable number of 32-lane groups process one center. Each group owns
    complete angular groups, so one monomial serves all radial channels. No edge or moment cache is added.
    The neighbor width stays 32, preserving each moment's accumulation order.
    """
    warps = basic_layout(rows, warps, balanced)
    register_count = max(1, max(sum(len(e) for _, e in warp) for warp in warps))
    supported = 0 < len(rows) <= 512 and register_count <= 64
    lines = [
        "#ifdef MTP_GPU_AOT_BASIC",
        f"constexpr bool basic_supported = {str(supported).lower()};",
        f"constexpr int basic_warps = {len(warps)};",
    ]
    # Bound generated register state for unusually large models; the host falls back.
    if not supported:
        warps = [[] for _ in warps]
        register_count = 1
    lines += [
        "template <typename WorkReal>",
        "__global__ void basic_moments(MTP_GPU_AOT_PARAMETER pot, const int *centers, const int *offsets, const int *neighbors, const double *vectors, const int *type, const double *x, WorkReal *moments, int n) {",
        *(["  pot.direct_chebyshev = false;"] if radial_mode == "shared" else []),
        "  extern __shared__ double shared[];",
        "  const int center = blockIdx.x, lane = threadIdx.x, atom = centers[center];",
        "  double *rb = shared, *vm = rb + 32 * pot.rb_size;",
        "  double *dp = vm + 32 * pot.max_mu;",
        "  double *cp = dp + 32 * pot.max_alpha_index_basic;",
        "  double *rv = cp + 32 * pot.coord_power_count * 3;",
        "  double *inv = rv + 32 * 3, *valid = inv + 32;",
        f"  WorkReal acc[{register_count}] = {{}};",
        "  const int count = offsets[center + 1] - offsets[center];",
        "  for (int begin = 0; begin < count; begin += 32) {",
        "    const int jj = begin + lane;",
        "    if (threadIdx.y == 0) {",
        "      if (jj < count) fill_pair_cache(pot, lane, center, atom, jj, offsets, neighbors, vectors, type, x, rb, nullptr, vm, nullptr, dp, cp, rv, inv, valid, false, false);",
        "      else valid[lane] = 0.0;",
        "    }",
        "    __syncthreads();",
        *(
            [
                "    if (radial_shape_supported && pot.rb_size == radial_size && pot.max_mu == radial_channels && !pot.pair_radial_cache) {",
                "      if (valid[lane] != 0.0) {",
                "        const int atj = neighbors[offsets[center] + jj];",
                "        const int pair = pot.spmap[type[atom]] * pot.species_count + pot.spmap[type[atj]];",
                f"        for (int mu = threadIdx.y; mu < radial_channels; mu += {len(warps)}) {{",
                "          const double *coeff = pot.radial_coeffs + (size_t(pair) * pot.radial_func_count + mu) * radial_size;",
                "          double value = 0.0;",
                "          #pragma unroll",
                "          for (int xi = 0; xi < radial_size; ++xi) value += coeff[xi] * rb[lane * radial_size + xi];",
                "          vm[lane * radial_channels + mu] = value;",
                "        }",
                "      }",
                "    } else",
            ]
            if radial_mode == "shared"
            else []
        ),
        "      contract_pair_radial<false>(pot, atom, jj, center, offsets, neighbors, type, valid, rb, nullptr, vm, nullptr);",
        "    __syncthreads();",
        "    if (valid[lane] != 0.0) {",
        "      const double *v = vm + lane * pot.max_mu;",
        "      const double *d = dp + lane * pot.max_alpha_index_basic;",
        "      const double *p = cp + lane * pot.coord_power_count * 3;",
        "      switch (threadIdx.y) {",
    ]
    for warp, items in enumerate(warps):
        lines.append(f"      case {warp}: {{")
        slot = 0
        for (x, y, z), entries in items:
            factors = [f"d[{x + y + z}]"] + [
                f"p[{3 * (power + 1) + axis}]" for axis, power in enumerate((x, y, z)) if power
            ]
            lines += ["        {", f"          const double angular = {' * '.join(factors)};"]
            for _, mu in entries:
                lines.append(f"          acc[{slot}] += static_cast<WorkReal>(v[{mu}] * angular);")
                slot += 1
            lines.append("        }")
        lines += ["        break;", "      }"]
    lines += [
        "      }",
        "    }",
        "    __syncthreads();",
        "  }",
        "  #pragma unroll",
        f"  for (int i = 0; i < {register_count}; ++i) {{",
        "    double sum = static_cast<double>(acc[i]);",
        "    for (int delta = 16; delta > 0; delta /= 2)",
        "      sum += shuffle_down_32(sum, delta);",
        "    acc[i] = static_cast<WorkReal>(sum);",
        "  }",
        "  if (lane == 0) {",
        "    switch (threadIdx.y) {",
    ]
    for warp, items in enumerate(warps):
        lines.append(f"    case {warp}:")
        slot = 0
        for _, entries in items:
            for i, _ in entries:
                lines.append(
                    f"      moments[{f'size_t({i}) * n + center' if transpose else f'size_t(center) * pot.alpha_moments_count + {i}'}] = acc[{slot}];"
                )
                slot += 1
        lines.append("      break;")
    lines += ["    }", "  }", "}", "#endif"]
    return lines


def reverse_policy(override, default):
    """Resolve one reverse level without changing forward arithmetic or layout."""
    if override is None:
        return dict(default)
    if not isinstance(override, dict) or set(override) - set(default):
        raise ValueError("Reverse level must contain tile_terms, threads, accumulators or chunk")
    result = dict(default, **override)
    if any(type(v) is not int for v in result.values()):
        raise ValueError("Reverse level controls must be integers")
    if not 16 <= result["tile_terms"] <= 2048 or result["threads"] not in (64, 128, 256):
        raise ValueError("Invalid reverse level tile or threads")
    if result["accumulators"] not in (1, 2, 4, 8) or result["chunk"] not in (0, 32, 64, 128):
        raise ValueError("Invalid reverse level accumulation or chunk")
    return result


def normalize_reverse_levels(
    overrides, default, level_count=None, *, reverse_level2=None, reverse_level3=None
):
    """Canonicalize arbitrary positive level IDs and the old level-2/3 aliases."""
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict):
        raise TypeError("reverse_levels must be an object mapping level IDs to policies")
    result = {}
    for key, policy in overrides.items():
        if type(key) is int and key > 0:
            level = key
        elif isinstance(key, str) and key.isascii() and key.isdecimal() and str(int(key)) == key:
            level = int(key)
        else:
            raise ValueError(f"Invalid reverse level ID: {key!r}")
        if level < 1 or (level_count is not None and level > level_count):
            raise ValueError(f"Reverse level {level} is absent from the model")
        if str(level) in result or not isinstance(policy, dict):
            raise ValueError(f"Duplicate level or invalid policy for reverse level {level}")
        result[str(level)] = reverse_policy(policy, default)
    for name, level, policy in (
        ("reverse_level2", 2, reverse_level2),
        ("reverse_level3", 3, reverse_level3),
    ):
        if policy is not None:
            normalized = normalize_reverse_levels({str(level): policy}, default, level_count)
            if str(level) in result and result[str(level)] != normalized[str(level)]:
                raise ValueError(f"Conflicting {name} and reverse_levels[{level}]")
            result.update(normalized)
    return {key: result[key] for key in sorted(result, key=int)}


def normalize_reverse_split_levels(levels):
    if (
        not isinstance(levels, (tuple, list))
        or not levels
        or any(type(i) is not int or i not in (2, 3) for i in levels)
        or len(set(levels)) != len(levels)
    ):
        raise ValueError("Expected distinct reverse split levels from 2 and 3")
    return sorted(levels)


def generate(
    basic,
    moments,
    rules,
    mapping,
    source_hash,
    limit=256,
    radial_shape=(0, 0),
    angular_rows=None,
    threads=128,
    reverse_accumulators=1,
    basic_radial="inherit",
    reverse_chunk=0,
    mixed_overlay=False,
    basic_transpose=False,
    reverse_level2=None,
    reverse_level3=None,
    reverse_levels=None,
    basic_warps=4,
    basic_balance=False,
    angular_grouped=False,
    reverse_row_order="original",
    parameter_mode="value",
    reverse_reuse_level=0,
    force_radial_transpose=False,
    reverse_adjoint_cache=0,
    force_wave64=False,
    fuse_terminal_energy=False,
    reverse_split_row_terms=0,
    reverse_split_levels=(2, 3),
    compact_fused_fp64=False,
):
    if compact_fused_fp64 and not fuse_terminal_energy:
        raise ValueError("Compact fused FP64 workspace requires terminal energy fusion")
    if parameter_mode not in ("value", "const", "grid-constant"):
        raise ValueError("Invalid parameter mode")
    if parameter_mode != "value" and basic_radial == "shared":
        raise ValueError("Read-only parameters require basic_radial=inherit")
    basic_layout(angular_rows or [], basic_warps, basic_balance)
    if type(angular_grouped) is not bool:
        raise ValueError("Angular grouped must be boolean")
    if reverse_row_order not in ("original", "length"):
        raise ValueError("Invalid reverse row order")
    if not 16 <= limit <= 2048:
        raise ValueError("Tile term limit must be between 16 and 2048")
    if threads not in (64, 128, 256):
        raise ValueError("Graph threads must be 64, 128 or 256")
    if reverse_accumulators not in (1, 2, 4, 8):
        raise ValueError("Reverse accumulators must be 1, 2, 4 or 8")
    if basic_radial not in ("inherit", "shared"):
        raise ValueError("Basic radial mode must be inherit or shared")
    if reverse_chunk not in (0, 32, 64, 128):
        raise ValueError("Reverse chunk must be 0, 32, 64 or 128")
    if angular_rows is not None and len(angular_rows) != basic:
        raise ValueError("Basic/angular counts differ")
    forward, reverse, used, active = schedule(basic, moments, rules, mapping)
    if type(reverse_reuse_level) is not int or not 0 <= reverse_reuse_level <= len(reverse):
        raise ValueError("Invalid reverse reuse level")
    if type(force_radial_transpose) is not bool:
        raise ValueError("force_radial_transpose must be boolean")
    if type(reverse_split_row_terms) is not int or reverse_split_row_terms < 0:
        raise ValueError("Reverse row split threshold must be a nonnegative integer")
    reverse_split_levels = normalize_reverse_split_levels(reverse_split_levels)
    if type(reverse_adjoint_cache) is not int or reverse_adjoint_cache not in (0, 2, 4):
        raise ValueError("Level 2 adjoint cache must be 0, 2 or 4")
    default_reverse = {
        "tile_terms": limit,
        "threads": threads,
        "accumulators": reverse_accumulators,
        "chunk": reverse_chunk,
    }
    overrides = normalize_reverse_levels(
        reverse_levels,
        default_reverse,
        len(reverse),
        reverse_level2=reverse_level2,
        reverse_level3=reverse_level3,
    )
    reverse_policies = {
        level: overrides.get(str(level), dict(default_reverse))
        for level in range(1, len(reverse) + 1)
    }
    defined = sorted(set(range(basic)) | {out for _, _, _, out in rules})
    remap = {old: new for new, old in enumerate(defined)}
    # Keep basic slots first so the pair kernels can export all basic adjoints.
    adjoint_map = {moment: slot for slot, moment in enumerate(sorted(used | set(range(basic))))}
    seeds = collections.defaultdict(list)
    for scalar, moment in enumerate(mapping):
        seeds[remap[moment]].append(scalar)
    first_reverse = {}
    for level, rows in enumerate(reverse, 1):
        for destination, _ in rows:
            first_reverse[destination] = level
    energy_tile_size = max(32, (len(mapping) + active - 1) // active)
    # Retain operands first. Terminal forward values are dead after energy;
    # their storage is then reused by reverse adjoints. Only basic pair data and
    # energy partials need a separate buffer, with disjoint ranges through finish.
    adjoint_count = len(adjoint_map)
    moment_order = sorted(adjoint_map) + sorted(set(range(active)) - set(adjoint_map))
    moment_map = {old: new for new, old in enumerate(moment_order)}
    moment_workspace = max(active, 2 * adjoint_count)
    # Each center reserves an even number of float operands, so double adjoints
    # stay aligned for odd chunk sizes too. Terminal values die before seed/reverse.
    mixed_adjoint_offset = (adjoint_count + 1) // 2 * 2
    mixed_moment_workspace = (
        max(active, mixed_adjoint_offset + 2 * adjoint_count) if mixed_overlay else active
    )
    # Forward tiles write one double per center into retired terminal storage.
    # The energy kernel consumes it before seed/reverse can overwrite it.
    fused_tiles = {}
    if fuse_terminal_energy:
        for level, rows in enumerate(forward, 1):
            for tile, block in enumerate(tiles(rows, limit)):
                if any(dst not in used and seeds[dst] for dst, _ in block):
                    fused_tiles[level, tile] = len(fused_tiles)
        if (
            mixed_adjoint_offset + 2 * len(fused_tiles) > mixed_moment_workspace
            or adjoint_count + len(fused_tiles) > moment_workspace
        ):
            fused_tiles.clear()
    if compact_fused_fp64 and fused_tiles:
        # Fused tiles store only retained moments. The next range holds tile
        # partials through energy reduction, then holds the reverse adjoints.
        moment_workspace = adjoint_count + max(adjoint_count, len(fused_tiles))
    retained = [i for i, old in enumerate(mapping) if remap[old] in adjoint_map]
    energy_entries = len(retained) + len(fused_tiles) if fused_tiles else len(mapping)
    energy_tiles = (energy_entries + energy_tile_size - 1) // energy_tile_size
    adjoint_workspace = basic + energy_tiles
    mixed_adjoint_workspace = (
        adjoint_workspace if mixed_overlay else adjoint_count + adjoint_workspace
    )
    radial_size, radial_channels = radial_shape
    radial_supported = 0 < radial_size <= 64 and 0 < radial_channels <= 64
    lines = [
        "// Generated by generate_mtp_gpu_aot.py. Model topology; do not commit.",
        f"// Input SHA-256: {source_hash}",
        "#pragma once",
        "#define MTP_GPU_AOT_LAYOUT_VERSION 3",
        *(
            [
                "#if !defined(IMRMLP_CUDA) || !defined(__CUDACC_VER_MAJOR__) || __CUDACC_VER_MAJOR__ < 12",
                '#error "grid-constant parameters require CUDA 12+ and SM70+"',
                "#endif",
                "#define MTP_GPU_AOT_PARAMETER const __grid_constant__ DevicePotential",
            ]
            if parameter_mode == "grid-constant"
            else [
                "#define MTP_GPU_AOT_PARAMETER "
                + ("const " if parameter_mode == "const" else "")
                + "DevicePotential"
            ]
        ),
        *(["#define MTP_GPU_FORCE_RADIAL_TRANSPOSE 1"] if force_radial_transpose else []),
        *(["#define MTP_GPU_FORCE_WAVE64 1"] if force_wave64 else []),
        "namespace GraphAot {",
        f"constexpr bool radial_shape_supported = {str(radial_supported).lower()};",
        f"constexpr int radial_size = {radial_size if radial_supported else 1};",
        f"constexpr int radial_channels = {radial_channels if radial_supported else 1};",
        f"constexpr int basic_count = {basic}, moment_count = {active};",
        f"constexpr int adjoint_count = {adjoint_count}, adjoint_workspace = {adjoint_workspace};",
        f"constexpr int moment_workspace = {moment_workspace};",
        f"constexpr int mixed_moment_workspace = {mixed_moment_workspace};",
        f"constexpr int mixed_adjoint_workspace = {mixed_adjoint_workspace};",
        f"constexpr bool mixed_overlay = {str(mixed_overlay).lower()};",
        f"constexpr bool basic_transpose = {str(basic_transpose).lower()};",
        "__device__ const int scalar_moments[] = {"
        + ",".join(str(moment_map[remap[m]]) for m in mapping or [0])
        + "};",
        *(
            [
                "__device__ const int retained_scalars[] = {"
                + ",".join(map(str, retained or [0]))
                + "};"
            ]
            if fused_tiles
            else []
        ),
        "inline bool matches(const MTPGpuPotentialView &view) {",
        f"  if (view.alpha_index_basic_count != {basic} || view.alpha_moments_count != {moments} ||",
        f"      view.alpha_index_times_count != {len(rules)} || view.alpha_scalar_moments != {len(mapping)}) return false;",
        "  static constexpr int rules[] = {",
        *["    " + ",".join(map(str, rule)) + "," for rule in rules],
        *(["    0,"] if not rules else []),
        "  };",
        "  static constexpr int mapping[] = {" + ",".join(map(str, mapping or [0])) + "};",
        f"  for (int i = 0; i < {4 * len(rules)}; ++i) if (rules[i] != view.alpha_index_times[i]) return false;",
        f"  for (int i = 0; i < {len(mapping)}; ++i) if (mapping[i] != view.alpha_moment_mapping[i]) return false;",
        "  return true;",
        "}",
    ]
    angular_groups = 0
    if angular_rows:
        angular_lines, angular_groups = angular_code(
            angular_rows, angular_grouped, force_radial_transpose
        )
        lines.extend(angular_lines)
        lines.extend(
            basic_code(angular_rows, basic_radial, basic_transpose, basic_warps, basic_balance)
        )
    else:
        lines += [
            "#if defined(MTP_GPU_AOT_ANGULAR) || defined(MTP_GPU_AOT_BASIC)",
            '#error "Regenerate AOT header with basic indices"',
            "#endif",
        ]

    def reverse_sum(entries, policy, initial="0.0", shared_operands=(), shared_adjoints=()):
        accumulators = min(policy["accumulators"], len(entries))
        result = [
            f"    double sum{i} = {initial if i == 0 else '0.0'};" for i in range(accumulators)
        ]
        for index, (source, other, coefficient, pos) in enumerate(entries):
            if source in used:
                adjoint = (
                    f"adj_{source}"
                    if source in shared_adjoints
                    else f"a[{adjoint_map[source]} * n]"
                )
                weight = f"({adjoint} * {coefficient}.0)"
            else:
                weight = f"w[{pos}].weight"
            operand = (
                f"cached_{other}" if other in shared_operands else f"m[{moment_map[other]} * n]"
            )
            result.append(f"    sum{index % accumulators} += {weight} * {operand};")
        result.append(
            "    const double sum = " + " + ".join(f"sum{i}" for i in range(accumulators)) + ";"
        )
        return result

    reverse_kernels = {}
    counts = {}
    reverse_helpers = 0
    reused_operand_count = 0
    reused_adjoint_count = 0
    for direction, levels in (("forward", forward), ("reverse", reverse)):
        counts[direction] = []
        for level, rows in enumerate(levels, 1):
            policy = reverse_policies[level] if direction == "reverse" else default_reverse
            chunk = policy["chunk"] if direction == "reverse" else 0
            if direction == "reverse" and reverse_row_order == "length":
                # Reorder independent destinations only; never reorder terms.
                rows = sorted(rows, key=lambda row: (len(row[1]), row[0]))
            split = (
                direction == "reverse" and level in reverse_split_levels and reverse_split_row_terms
            )
            partitions = [("", rows)]
            if split:
                short = [row for row in rows if len(row[1]) <= reverse_split_row_terms]
                long = [row for row in rows if len(row[1]) > reverse_split_row_terms]
                if short and long:
                    partitions = [("_short", short), ("_long", long)]
            blocks = []
            kernels = []
            for suffix, partition in partitions:
                group = tiles(partition, policy["tile_terms"])
                kernels.append((f"{direction}_level_{level}{suffix}", len(blocks), len(group)))
                blocks.extend(group)
            if direction == "reverse":
                reverse_kernels[level] = kernels
            counts[direction].append(len(blocks))
            for tile, block in enumerate(blocks):
                name = f"{direction}_{level}_{tile}"
                helpers = {}
                if chunk:
                    for destination, entries in block:
                        if len(entries) <= chunk:
                            continue
                        helpers[destination] = []
                        # Bound operand live ranges without an extra workspace
                        # or kernel launch. Passing the running sum preserves
                        # the original summation order when accumulators == 1.
                        for start in range(0, len(entries), chunk):
                            helper = f"{name}_row_{destination}_{start}"
                            helpers[destination].append(helper)
                            lines.append(
                                f"template <typename MomentReal> __device__ __noinline__ double {helper}(const MomentReal *m, const double *a, const SpecializedReverseTerm *w, size_t n, double initial) {{"
                            )
                            lines.extend(
                                reverse_sum(entries[start : start + chunk], policy, "initial")
                            )
                            lines += ["    return sum;", "}"]
                            reverse_helpers += 1
                lines += [
                    f"template <typename MomentReal> __device__ __noinline__ void {name}(MomentReal *m, double *a, const SpecializedReverseTerm *w, const double *c, size_t n, bool prune) {{"
                ]
                shared_operands = ()
                shared_adjoints = ()
                fused_slot = fused_tiles.get((level, tile)) if direction == "forward" else None
                if fused_slot is not None:
                    lines.append("  double tile_energy = 0.0;")
                for row_index, (destination, entries) in enumerate(block):
                    reuse_pair = direction == "reverse" and (
                        level == reverse_reuse_level or (level == 2 and reverse_adjoint_cache)
                    )
                    if reuse_pair and row_index % 2 == 0:
                        lines.append("  {")
                        shared_operands = ()
                        shared_adjoints = ()
                        if row_index + 1 < len(block):
                            next_dest, next_entries = block[row_index + 1]
                            if destination not in helpers and next_dest not in helpers:
                                # Only live forward operands are shared. Adjoint writes cannot
                                # overwrite them, even with the mixed workspace overlay.
                                common = {e[1] for e in entries} & {e[1] for e in next_entries}
                                if level == reverse_reuse_level:
                                    shared_operands = sorted(common)[:4]
                                if level == 2 and reverse_adjoint_cache:
                                    sources = {e[0] for e in entries} & {e[0] for e in next_entries}
                                    shared_adjoints = sorted(
                                        (sources & used) - {destination, next_dest}
                                    )[:reverse_adjoint_cache]
                                    for src in shared_adjoints:
                                        lines.append(
                                            f"  const double adj_{src} = a[{adjoint_map[src]} * n];"
                                        )
                                    reused_adjoint_count += len(shared_adjoints)
                                for other in shared_operands:
                                    lines.append(
                                        f"  const MomentReal cached_{other} = m[{moment_map[other]} * n];"
                                    )
                                reused_operand_count += len(shared_operands)
                    terminal = direction == "forward" and destination not in used
                    if terminal and fused_tiles and not seeds[destination]:
                        continue
                    lines.append("  if (!prune) {" if terminal else "  {")
                    if direction == "forward":
                        lines.append("    double sum = 0.0;")
                        for left, right, coefficient in entries:
                            lines.append(
                                f"    sum += {coefficient}.0 * m[{moment_map[left]} * n] * m[{moment_map[right]} * n];"
                            )
                        if terminal and fused_tiles:
                            lines.append(
                                "    const MomentReal rounded = static_cast<MomentReal>(sum);"
                            )
                            lines.extend(
                                f"    tile_energy += c[{s}] * rounded;" for s in seeds[destination]
                            )
                        else:
                            lines.append(f"    m[{moment_map[destination]} * n] = sum;")
                    else:
                        if destination in helpers:
                            lines.append("    double sum = 0.0;")
                            lines.extend(
                                f"    sum = {helper}(m, a, w, n, sum);"
                                for helper in helpers[destination]
                            )
                        else:
                            lines.extend(
                                reverse_sum(
                                    entries,
                                    policy,
                                    shared_operands=shared_operands,
                                    shared_adjoints=shared_adjoints,
                                )
                            )
                        slot = adjoint_map[destination]
                        if level == first_reverse[destination]:
                            lines.append("    double seed = 0.0;")
                            lines.extend(
                                f"    seed += c[{scalar}];" for scalar in seeds[destination]
                            )
                            lines.append(f"    a[{slot} * n] = seed + sum;")
                        else:
                            lines.append(f"    a[{slot} * n] += sum;")
                    lines.append("  }")
                    if reuse_pair and (row_index % 2 or row_index + 1 == len(block)):
                        lines.append("  }")
                if fused_slot is not None:
                    lines.append(f"  if (!prune) a[{fused_slot} * n] = tile_energy;")
                lines.append("}")
            for kernel, first, count in kernels:
                lines += [
                    f"template <typename MomentReal> __global__ void {kernel}(MomentReal *m, double *a, const SpecializedReverseTerm *w, const double *c, int n, bool prune) {{",
                    "  const int center = blockIdx.x * blockDim.x + threadIdx.x;",
                    "  if (center >= n) return;",
                    "  switch (blockIdx.y) {",
                    *[
                        f"    case {tile}: {direction}_{level}_{first + tile}(m + center, a + center, w, c, n, prune); break;"
                        for tile in range(count)
                    ],
                    "  }",
                    "}",
                ]
    # Basic moments not used by any product have no reverse row. Their direct
    # scalar coefficient still contributes a force, including duplicate mappings.
    seed_tiles = tiles([(m, seeds[m]) for m in range(basic) if m not in used], limit)
    for tile, rows in enumerate(seed_tiles):
        lines.append(
            f"__device__ __noinline__ void seed_{tile}(double *a, const double *c, size_t n) {{"
        )
        for moment, scalars in rows:
            lines.append("  {")
            lines.append("    double sum = 0.0;")
            lines.extend(f"    sum += c[{scalar}];" for scalar in scalars)
            lines.append(f"    a[{moment} * n] = sum;")
            lines.append("  }")
        lines.append("}")
    lines += [
        "__global__ void seed(double *a, const double *c, int n) {",
        "  const int center = blockIdx.x * blockDim.x + threadIdx.x;",
        "  if (center >= n) return;",
        "  switch (blockIdx.y) {",
        *[
            f"    case {tile}: seed_{tile}(a + center, c, n); break;"
            for tile in range(len(seed_tiles))
        ],
        "  }",
        "}",
    ]
    lines += [
        "template <typename MomentReal> __global__ void prepare(const MomentReal *input, MomentReal *m, int n) {",
        "  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (i >= size_t(n) * basic_count) return;",
        "  const size_t moment = i / n, center = i % n;",
        "  m[i] = input[center * basic_count + moment];",
        "}",
        "template <typename MomentReal> __global__ void energy_partial(DevicePotential pot, const MomentReal *m, double *partials, int n) {",
        "  const int center = blockIdx.x * blockDim.x + threadIdx.x;",
        "  if (center >= n) return;",
        "  double energy = 0.0;",
        f"  const int begin = blockIdx.y * {energy_tile_size};",
        *(
            [
                f"  const size_t offset = std::is_same_v<MomentReal, float> ? {mixed_adjoint_offset} : {adjoint_count};",
                "  const double *terminal = reinterpret_cast<const double *>(m + offset * n);",
                f"  for (int i = begin; i < begin + {energy_tile_size} && i < {energy_entries}; ++i) {{",
                f"    if (i < {len(retained)}) {{",
                "      const int s = retained_scalars[i];",
                "      energy += pot.moment_coeffs[s] * m[size_t(scalar_moments[s]) * n + center];",
                f"    }} else energy += terminal[size_t(i - {len(retained)}) * n + center];",
                "  }",
            ]
            if fused_tiles
            else [
                f"  for (int s = begin; s < begin + {energy_tile_size} && s < pot.alpha_scalar_moments; ++s)",
                "    energy += pot.moment_coeffs[s] * m[size_t(scalar_moments[s]) * n + center];",
            ]
        ),
        "  partials[size_t(blockIdx.y) * n + center] = energy;",
        "}",
        "__global__ void finish(DevicePotential pot, const int *centers, const int *type, const double *a, double *output, const double *partials, int n, double *sites, double *total) {",
        "  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (i >= size_t(n) * basic_count) return;",
        "  const size_t moment = i / n, center = i % n;",
        "  output[center * basic_count + moment] = a[moment * n + center];",
        "  if (moment == 0 && (sites || total)) {",
        "    double energy = 0.0;",
        f"    for (int tile = 0; tile < {energy_tiles}; ++tile) energy += partials[size_t(tile) * n + center];",
        "    const int atom = centers[center], species = pot.spmap[type[atom]];",
        "    energy += species >= 0 ? pot.species_coeffs[species] : 0.0;",
        "    if (sites) sites[atom] = energy;",
        "    if (total) atomic_add_double(total, energy);",
        "  }",
        "}",
        "template <typename MomentReal> inline void launch(DevicePotential pot, const int *centers, const int *type, MomentReal *m, double *scratch, int n, bool prune, double *sites, double *total, bool input_transposed = false) {",
        "  static_assert(std::is_same_v<MomentReal, float> || std::is_same_v<MomentReal, double>);",
        "  if (!input_transposed) prepare<<<(size_t(n) * basic_count + 255) / 256, 256>>>(reinterpret_cast<const MomentReal *>(scratch), m, n);",
        "  double *a;",
        "  if constexpr (std::is_same_v<MomentReal, double>) a = m + size_t(adjoint_count) * n;",
        (
            f"  else a = reinterpret_cast<double *>(m + size_t({mixed_adjoint_offset}) * n);"
            if mixed_overlay
            else "  else a = scratch + size_t(adjoint_workspace) * n;"
        ),
        "  double *partials = scratch + size_t(basic_count) * n;",
    ]
    forward_output = "a"
    if fused_tiles:
        lines.append(
            f"  const size_t offset = std::is_same_v<MomentReal, float> ? {mixed_adjoint_offset} : {adjoint_count};"
        )
        lines.append("  double *terminal = reinterpret_cast<double *>(m + offset * n);")
        forward_output = "terminal"
    for level, rows in enumerate(forward, 1):
        if rows:
            if not any(destination in used for destination, _ in rows):
                lines.append("  if (!prune)")
            lines.append(
                f"  forward_level_{level}<<<dim3((n + {threads - 1}) / {threads}, {counts['forward'][level - 1]}), {threads}>>>(m, {forward_output}, pot.specialized_reverse_entries, pot.moment_coeffs, n, prune);"
            )
    if energy_tiles:
        lines += [
            "  if (sites || total)",
            f"    energy_partial<<<dim3((n + {threads - 1}) / {threads}, {energy_tiles}), {threads}>>>(pot, m, partials, n);",
        ]
    if seed_tiles:
        lines.append(
            f"  seed<<<dim3((n + {threads - 1}) / {threads}, {len(seed_tiles)}), {threads}>>>(a, pot.moment_coeffs, n);"
        )
    for level in range(len(reverse), 0, -1):
        if reverse[level - 1]:
            rt = reverse_policies[level]["threads"]
            for kernel, _, count in reverse_kernels[level]:
                lines.append(
                    f"  {kernel}<<<dim3((n + {rt - 1}) / {rt}, {count}), {rt}>>>(m, a, pot.specialized_reverse_entries, pot.moment_coeffs, n, prune);"
                )
    lines += [
        "  finish<<<(size_t(n) * basic_count + 255) / 256, 256>>>(pot, centers, type, a, scratch, partials, n, sites, total);",
        "}",
        "} // namespace GraphAot",
        "",
    ]
    report = {
        "source_sha256": source_hash,
        "radial_shape": list(radial_shape),
        "radial_shape_supported": radial_supported,
        "basic": basic,
        "active_moments": active,
        "adjoint_moments": adjoint_count,
        "adjoint_workspace": adjoint_workspace,
        "moment_workspace": moment_workspace,
        "workspace_doubles_per_center": moment_workspace + adjoint_workspace,
        "mixed_moment_floats_per_center": mixed_moment_workspace,
        "mixed_adjoint_doubles_per_center": mixed_adjoint_workspace,
        "mixed_workspace_bytes_per_center": 4 * mixed_moment_workspace
        + 8 * mixed_adjoint_workspace,
        "mixed_overlay": mixed_overlay,
        "mixed_adjoint_offset_floats_per_center": mixed_adjoint_offset,
        "basic_transpose": basic_transpose,
        "reverse_policies": reverse_policies,
        "graph_analysis": analyze_graph(basic, moments, rules, mapping),
        "rules": len(rules),
        "levels": len(forward),
        "tile_term_limit": limit,
        "threads": threads,
        "reverse_accumulators": reverse_accumulators,
        "reverse_chunk": reverse_chunk,
        "reverse_helpers": reverse_helpers,
        "basic_register_supported": bool(angular_rows)
        and basic <= 512
        and max(
            sum(len(e) for _, e in warp)
            for warp in basic_layout(angular_rows, basic_warps, basic_balance)
        )
        <= 64,
        "parameter_mode": parameter_mode,
        "reverse_reuse_level": reverse_reuse_level,
        "reused_operand_count": reused_operand_count,
        "reverse_adjoint_cache": reverse_adjoint_cache,
        "reused_adjoint_count": reused_adjoint_count,
        "force_wave64": force_wave64,
        "fused_terminal_tiles": len(fused_tiles),
        "fused_scalar_entries": len(mapping) - len(retained) if fused_tiles else 0,
        "force_radial_transpose": force_radial_transpose,
        "basic_warps": basic_warps,
        "basic_balance": basic_balance,
        "basic_slots_per_lane": [
            sum(len(e) for _, e in warp)
            for warp in basic_layout(angular_rows or [], basic_warps, basic_balance)
        ],
        "angular_grouped": angular_grouped,
        "reverse_row_order": reverse_row_order,
        "basic_radial": basic_radial,
        "angular_groups": angular_groups,
        "tiles": counts,
        "seed_tiles": len(seed_tiles),
        "energy_tiles": energy_tiles,
    }
    if compact_fused_fp64:
        report["compact_fused_fp64"] = bool(fused_tiles)
    if reverse_split_row_terms:
        report["reverse_split_row_terms"] = reverse_split_row_terms
        report["reverse_split_levels"] = reverse_split_levels
        report["reverse_split_tiles"] = {
            name: count
            for kernels in reverse_kernels.values()
            if len(kernels) > 1
            for name, _, count in kernels
        }
    return "\n".join(lines), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path)
    source.add_argument("--test-fixture", action="store_true")
    parser.add_argument("--model-probe", type=Path, help="Standalone deployment inspector")
    parser.add_argument(
        "--head-strategy",
        choices=("materialized", "fused", "network_fused", "li_aot", "li_fused", "li_compact"),
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tile-terms", type=int, default=256)
    parser.add_argument("--threads", type=int, choices=(64, 128, 256), default=128)
    parser.add_argument("--reverse-accumulators", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--basic-radial", choices=("inherit", "shared"), default="inherit")
    parser.add_argument("--reverse-chunk", type=int, choices=(0, 32, 64, 128), default=0)
    parser.add_argument("--mixed-overlay", action="store_true")
    parser.add_argument("--basic-transpose", action="store_true")
    parser.add_argument(
        "--parameter-mode", choices=("value", "const", "grid-constant"), default="value"
    )
    parser.add_argument("--reverse-reuse-level", type=int, default=0)
    parser.add_argument(
        "--reverse-split-row-terms",
        type=int,
        default=0,
        help="Split reverse levels 2 and 3 into kernels for short and long rows (0 disables)",
    )
    parser.add_argument(
        "--reverse-split-levels", type=int, nargs="+", choices=(2, 3), default=(2, 3)
    )
    parser.add_argument("--force-radial-transpose", action="store_true")
    parser.add_argument("--reverse-adjoint-cache", type=int, choices=(0, 2, 4), default=0)
    parser.add_argument("--force-wave64", action="store_true")
    parser.add_argument("--fuse-terminal-energy", action="store_true")
    parser.add_argument(
        "--compact-fused-fp64",
        action="store_true",
        help="Size the FP64 fused workspace for live operands and the larger of tile partials or adjoints",
    )
    parser.add_argument("--basic-warps", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--basic-balance", action="store_true")
    parser.add_argument("--angular-grouped", action="store_true")
    parser.add_argument("--reverse-row-order", choices=("original", "length"), default="original")
    parser.add_argument("--reverse-level2", type=json.loads)
    parser.add_argument("--reverse-level3", type=json.loads)
    parser.add_argument(
        "--reverse-levels",
        type=json.loads,
        help='JSON level-to-policy map, e.g. {"5":{"threads":64}}',
    )
    args = parser.parse_args()
    if args.test_fixture:
        graph = test_fixture()
        data = json.dumps(graph).encode()
        radial_shape = (2, 2)
        angular_rows = [(0, 1, 1, 0), (1, 1, 1, 0), (0, 0, 0, 2)]
    else:
        data = args.model.read_bytes()
        from mtp_gpu_head import generate_head, graph_of, inspect_gpu_model

        info = inspect_gpu_model(args.model, args.model_probe)
        if info["head"] != "linear":
            code, report = generate_head(info, args.head_strategy or "materialized")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(code)
            args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report))
            return
        if args.head_strategy:
            parser.error("--head-strategy requires an MTP-M model")
        graph = graph_of(info)
        angular_rows = info["basic_indices"]
        radial_shape = (info["radial_size"], info["radial_channels"])
    code, report = generate(
        *graph,
        hashlib.sha256(data).hexdigest(),
        args.tile_terms,
        radial_shape,
        angular_rows,
        args.threads,
        args.reverse_accumulators,
        args.basic_radial,
        args.reverse_chunk,
        args.mixed_overlay,
        args.basic_transpose,
        args.reverse_level2,
        args.reverse_level3,
        args.reverse_levels,
        args.basic_warps,
        args.basic_balance,
        args.angular_grouped,
        args.reverse_row_order,
        args.parameter_mode,
        args.reverse_reuse_level,
        args.force_radial_transpose,
        args.reverse_adjoint_cache,
        args.force_wave64,
        args.fuse_terminal_energy,
        args.reverse_split_row_terms,
        args.reverse_split_levels,
        args.compact_fused_fp64,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(code)
    report["header_sha256"] = hashlib.sha256(code.encode()).hexdigest()
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
