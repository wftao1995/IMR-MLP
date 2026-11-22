#!/usr/bin/env python3
"""Generate an optional, model-checked basic-moment kernel for CPU experiments.

The generated kernel is ahead-of-time specialization, not a runtime JIT. It
keeps radial coefficients and geometry as runtime inputs. The radial basis size
and the four indices of each basic moment are fixed at compilation.
"""

import argparse
import hashlib
import re
from pathlib import Path

from generate_mtp_angular import angular_kernels


def integer_field(text, name):
    match = re.search(rf"^\s*{re.escape(name)}\s*=\s*(\d+)\s*$", text, re.MULTILINE)
    if not match:
        raise ValueError(f"Missing or invalid {name}")
    return int(match.group(1))


def array_span(text, name):
    match = re.search(rf"^\s*{re.escape(name)}\s*=\s*", text, re.MULTILINE)
    if not match or match.end() >= len(text) or text[match.end()] != "{":
        raise ValueError(f"Missing {name} array")
    depth = 0
    end = None
    for index in range(match.end(), len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                end = index + 1
                break
            if depth < 0:
                break
    if end is None:
        raise ValueError(f"Unterminated {name} array")
    return match.end(), end


def basic_indices(text):
    count = integer_field(text, "alpha_index_basic_count")
    radial_count = integer_field(text, "radial_funcs_count")
    begin, end = array_span(text, "alpha_index_basic")
    raw = text[begin:end]
    row_pattern = r"\{\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\}"
    rows = [tuple(map(int, values)) for values in re.findall(row_pattern, raw)]
    remainder = re.sub(row_pattern, "", raw)
    if re.sub(r"[\s{},]", "", remainder) or len(rows) != count:
        raise ValueError("Invalid basic-moment array or count")
    if not count or count > 4096 or any(mu >= radial_count for mu, *_ in rows):
        raise ValueError("Unsupported basic count or radial index")
    return rows


def forward_accumulator_kernels(rows, distance, power):
    """Keep independent neighbor-lane sums until the final tile of a center."""
    angular = {}
    for i, (mu, x, y, z) in enumerate(rows):
        angular.setdefault((x, y, z), []).append((i, mu))
    lines = [
        "#define MTP_LAB_FORWARD_ACCUMULATOR 1",
        f"inline constexpr int forward_basic_count = {len(rows)};",
        "// block and partial are distinct allocations owned by the caller.",
        "template <int W, bool Initialize> MTP_LAB_NOINLINE void forward_accumulate(",
        "    const double *__restrict block, double *__restrict partial)",
        "{",
    ]
    for (x, y, z), entries in angular.items():
        lines += [
            "#pragma omp simd",
            "    for (int lane = 0; lane < W; ++lane)",
            "    {",
            f"        const double angular = block[{distance + x + y + z} * W + lane] *",
            f"            (block[{power(0, x + 1)} * W + lane] * block[{power(1, y + 1)} * W + lane] * block[{power(2, z + 1)} * W + lane]);",
        ]
        for i, mu in entries:
            lines += [
                f"        if constexpr (Initialize) partial[{i} * W + lane] = block[{mu} * W + lane] * angular;",
                f"        else partial[{i} * W + lane] += block[{mu} * W + lane] * angular;",
            ]
        lines += ["    }"]
    lines += [
        "}",
        "template <int W> inline void forward_finish(const double *partial, double *moments)",
        "{",
        "    for (int i = 0; i < forward_basic_count; ++i)",
        "        for (int lane = 0; lane < W; ++lane)",
        "            moments[i] += partial[i * W + lane];",
        "}",
    ]
    return lines


def forward_block_kernels(rows, term):
    """Emit forward and reverse consumers of a shared [field][neighbor] tile."""
    mu_count = max(r[0] for r in rows) + 1
    degree_count = max(sum(r[1:]) for r in rows) + 1
    inverse = 2 * mu_count
    distance = inverse + 1
    coords = distance + degree_count
    fields = coords + 3 * (degree_count + 1)
    power = lambda a, n: coords + a * (degree_count + 1) + n
    lines = [
        "#define MTP_LAB_FORWARD_KERNEL 1",
        f"inline constexpr int neighbor_radial_count = {mu_count};",
        f"inline constexpr int neighbor_degree_count = {degree_count};",
        f"inline constexpr int neighbor_fields = {fields};",
        "template <int W> MTP_LAB_NOINLINE void forward_block(const double *block, double *moments)",
        "{",
    ]
    for i, (mu, x, y, z) in enumerate(rows):
        degree = x + y + z
        lines += [
            "    {",
            "        alignas(64) double contributions[W];",
            "#pragma omp simd",
            "        for (int lane = 0; lane < W; ++lane)",
            "        {",
            f"            const double value = block[{mu} * W + lane] * block[{distance + degree} * W + lane];",
            f"            const double monomial = block[{power(0, x + 1)} * W + lane] * block[{power(1, y + 1)} * W + lane] * block[{power(2, z + 1)} * W + lane];",
            "            contributions[lane] = value * monomial;",
            "        }",
            "        // Preserve the original neighbor summation order for each basic moment.",
            "        for (int lane = 0; lane < W; ++lane)",
            f"            moments[{i}] += contributions[lane];",
            "    }",
        ]
    lines += ["}"]
    lines += forward_accumulator_kernels(rows, distance, power)
    lines += [
        "template <int W> MTP_LAB_NOINLINE void contract_shared(const double *block,",
        "    double *const *positions, const int *neighbors, const double *center,",
        "    const double *g, double *out)",
        "{",
        "    using Real = double;",
        "    alignas(64) double a0[W] = {}, a1[W] = {}, a2[W] = {}, ar[W] = {};",
    ]
    angular = {}
    for i, (mu, x, y, z) in enumerate(rows):
        angular.setdefault((x, y, z), []).append((i, mu))
    for mu in sorted({r[0] for r in rows}):
        lines += [
            f"    const double *v{mu} = block + {mu} * W;",
            f"    const double *d{mu} = block + {mu_count + mu} * W;",
        ]
    for degree in sorted({sum(key) for key in angular}):
        lines += [f"    const double *dp{degree} = block + {distance + degree} * W;"]
    for a in range(3):
        powers = {key[a] + 1 for key in angular} | {key[a] for key in angular if key[a]}
        for n in sorted(powers):
            lines += [f"    const double *p{a}{n} = block + {power(a, n)} * W;"]
    lines += [f"    const double *inverse = block + {inverse} * W;"]
    for (x, y, z), entries in angular.items():
        lines += term(x, y, z, entries, True)
    lines += ["    for (int lane = 0; lane < W; ++lane)", "    {"]
    for a in range(3):
        lines += [
            f"        out[{a} * W + lane] = a{a}[lane] + ar[lane] * (positions[neighbors[lane]][{a}] - center[{a}]);"
        ]
    lines += ["    }", "}"]
    return lines


def separable_kernels(rows):
    """Contract radial channels, then angular derivatives; retain the radial scalar sum."""
    angular = {}
    for i, (mu, x, y, z) in enumerate(rows):
        angular.setdefault((x, y, z), []).append((i, mu))
    lines = [
        "#define MTP_LAB_SEPARABLE_KERNEL 2",
        "template <class Coord> MTP_LAB_NOINLINE void contract_separable(",
        "    const double *v, const double *d, const double *dp, const Coord *cp,",
        "    const double *r, double inv, const double *g, double *out)",
        "{",
        "    double a0 = 0.0, a1 = 0.0, a2 = 0.0, ar = 0.0;",
    ]

    def term(x, y, z, entries, vector):
        real = "Real" if vector else "double"
        coefficient = lambda i: f"Real(g[{i}])" if vector else f"g[{i}]"
        suffix = "[lane]" if vector else ""
        val = lambda mu: f"v{mu}[lane]" if vector else f"v[{mu}]"
        der = lambda mu: f"d{mu}[lane]" if vector else f"d[{mu}]"
        power = lambda axis, n: f"p{axis}{n}[lane]" if vector else f"cp[{n}].{'xyz'[axis]}"
        degree = x + y + z
        distance = f"dp{degree}[lane]" if vector else f"dp[{degree}]"
        inverse = "inverse[lane]" if vector else "inv"
        block = ["    {"]
        if vector:
            block += [
                "#pragma omp simd",
                "        for (int lane = 0; lane < W; ++lane)",
                "        {",
            ]
        block += [
            f"        const {real} rv = "
            + " + ".join(f"{coefficient(i)} * {val(mu)}" for i, mu in entries)
            + ";",
            f"        const {real} rd = "
            + " + ".join(f"{coefficient(i)} * {der(mu)}" for i, mu in entries)
            + ";",
            f"        const {real} value = rv * {distance};",
            f"        const {real} deriv = (rd * {distance} - {degree} * value * {inverse}) * {inverse};",
            f"        ar{suffix} += {power(0, x + 1)} * {power(1, y + 1)} * {power(2, z + 1)} * deriv;",
        ]
        for axis, exponent in enumerate((x, y, z)):
            if exponent:
                factors = [power(a, n + (a != axis)) for a, n in enumerate((x, y, z))]
                block.append(
                    f"        a{axis}{suffix} += {exponent} * value * " + " * ".join(factors) + ";"
                )
        if vector:
            block.append("        }")
        block.append("    }")
        return block

    for (x, y, z), entries in angular.items():
        lines += term(x, y, z, entries, False)
    lines += [f"    out[{a}] = a{a} + ar * r[{a}];" for a in range(3)]
    lines += [
        "}",
        "// Full neighbor tiles only. The caller handles the remainder with the scalar kernel.",
        "// Gather each input once; all arithmetic below is contiguous across neighbors.",
        "template <int W, class Real = double, class Coord> MTP_LAB_NOINLINE void contract_neighbors(",
        "    const double *radial, int mu_count, const double *dp, int degree_count,",
        "    const Coord *cp, const double *inv, double *const *positions,",
        "    const int *neighbors, const double *center, const double *g, double *out)",
        "{",
        "    static_assert(W == 2 || W == 4 || W == 8);",
        "    alignas(64) Real a0[W] = {}, a1[W] = {}, a2[W] = {}, ar[W] = {};",
    ]

    def pack(name, expression):
        lines.extend(
            [
                f"    alignas(64) Real {name}[W];",
                "#pragma omp simd",
                "    for (int lane = 0; lane < W; ++lane)",
                f"        {name}[lane] = Real({expression});",
            ]
        )

    for mu in sorted({row[0] for row in rows}):
        pack(f"v{mu}", f"radial[lane * 2 * mu_count + {mu}]")
        pack(f"d{mu}", f"radial[lane * 2 * mu_count + mu_count + {mu}]")
    for degree in sorted({sum(key) for key in angular}):
        pack(f"dp{degree}", f"dp[lane * degree_count + {degree}]")
    for axis in range(3):
        powers = {key[axis] + 1 for key in angular}
        powers.update(key[axis] for key in angular if key[axis])
        for n in sorted(powers):
            pack(f"p{axis}{n}", f"cp[lane * (degree_count + 1) + {n}].{'xyz'[axis]}")
    pack("inverse", "inv[lane]")
    for (x, y, z), entries in angular.items():
        lines += term(x, y, z, entries, True)
    lines += ["    for (int lane = 0; lane < W; ++lane)", "    {"]
    for axis in range(3):
        lines.append(
            f"        out[{axis} * W + lane] = a{axis}[lane] + ar[lane] * (positions[neighbors[lane]][{axis}] - center[{axis}]);"
        )
    lines += ["    }", "}"]
    lines += forward_block_kernels(rows, term)
    return lines


def generate(
    rows,
    source_hash,
    share_radial=False,
    direct_hoist=False,
    direct_grouped=False,
    direct_separable=False,
    radial_size=8,
):
    lines = [
        "// Generated by generate_mtp_basic.py; do not edit.",
        f"// Source SHA-256: {source_hash}",
        f"// share_radial: {str(share_radial).lower()}",
        f"// direct_hoist: {str(direct_hoist).lower()}",
        f"// direct_grouped: {str(direct_grouped).lower()}",
        "#pragma once",
        "#define MTP_LAB_DIRECT_KERNEL 1",
        f"#define MTP_LAB_RADIAL_SIZE {radial_size}",
        f"#define MTP_LAB_DIRECT_HOIST {int(direct_hoist)}",
        f"#define MTP_LAB_DIRECT_GROUPED {int(direct_grouped)}",
        "namespace MLIPOptLab {",
        f"static constexpr int basic_count = {len(rows)};",
        "static constexpr int expected[][4] = {",
    ]
    lines.extend(f"    {{{a}, {b}, {c}, {d}}}," for a, b, c, d in rows)
    lines.extend(
        [
            "};",
            "template <class Basic> bool matches(const Basic *basic, int count)",
            "{",
            "    if (count != basic_count || !basic) return false;",
            "    for (int i = 0; i < count; ++i)",
            "        if (basic[i].mu != expected[i][0] || basic[i].b1 != expected[i][1] ||",
            "            basic[i].b2 != expected[i][2] || basic[i].b3 != expected[i][3])",
            "            return false;",
            "    return true;",
            "}",
            "#if defined(__GNUC__) || defined(__clang__)",
            "#define MTP_LAB_NOINLINE __attribute__((noinline))",
            "#else",
            "#define MTP_LAB_NOINLINE",
            "#endif",
            "template <class Coord> MTP_LAB_NOINLINE void evaluate(",
            "    const double *val_mu, const double *der_mu, const double *dist_powers,",
            "    const Coord *coords_powers, const double *rvec, double rijinv,",
            "    double *moment_vals, double *jacobian)",
            "{",
        ]
    )
    if share_radial:
        for mu, degree in sorted({(mu, x + y + z) for mu, x, y, z in rows}):
            lines.extend(
                [
                    f"    const double val_{mu}_{degree} = val_mu[{mu}] * dist_powers[{degree}];",
                    (
                        f"    const double der_{mu}_{degree} = der_mu[{mu}] * "
                        f"dist_powers[{degree}] - {degree} * val_{mu}_{degree} * rijinv;"
                    ),
                ]
            )
    for i, (mu, x, y, z) in enumerate(rows):
        degree = x + y + z
        lines.append("    {")
        if share_radial:
            lines.extend(
                [
                    f"        const double val = val_{mu}_{degree};",
                    f"        const double der = der_{mu}_{degree};",
                ]
            )
        else:
            lines.extend(
                [
                    f"        double val = val_mu[{mu}], der = der_mu[{mu}];",
                    f"        const double rpowk = dist_powers[{degree}];",
                    "        val *= rpowk;",
                    f"        der = der * rpowk - {degree} * val * rijinv;",
                ]
            )
        lines.extend(
            [
                f"        const double pow0 = coords_powers[{x + 1}].x;",
                f"        const double pow1 = coords_powers[{y + 1}].y;",
                f"        const double pow2 = coords_powers[{z + 1}].z;",
                "        double mult0 = pow0 * pow1 * pow2;",
                f"        moment_vals[{i}] += val * mult0;",
                "        mult0 *= der * rijinv;",
                (
                    f"        jacobian[{i}] = mult0 * rvec[0] + "
                    f"{x} * val * coords_powers[{x}].x * pow1 * pow2;"
                ),
                (
                    f"        jacobian[{len(rows) + i}] = mult0 * rvec[1] + "
                    f"{y} * val * coords_powers[{y}].y * pow0 * pow2;"
                ),
                (
                    f"        jacobian[{2 * len(rows) + i}] = mult0 * rvec[2] + "
                    f"{z} * val * coords_powers[{z}].z * pow0 * pow1;"
                ),
                "    }",
            ]
        )
    lines.extend([
        "}",
        "template <class Coord> MTP_LAB_NOINLINE void forward(",
        "    const double *val_mu, const double *dist_powers,",
        "    const Coord *coords_powers, double *moment_vals)",
        "{",
    ])
    for i, (mu, x, y, z) in enumerate(rows):
        degree = x + y + z
        lines.append(
            f"    moment_vals[{i}] += (val_mu[{mu}] * dist_powers[{degree}]) * "
            f"(coords_powers[{x + 1}].x * coords_powers[{y + 1}].y * "
            f"coords_powers[{z + 1}].z);"
        )
    lines.extend([
        "}",
        "template <class Coord> MTP_LAB_NOINLINE void contract(",
        "    const double *val_mu, const double *der_mu, const double *dist_powers,",
        "    const Coord *coords_powers, const double *rvec, double rijinv,",
        "    const double *grad, double *result)",
        "{",
        "    double a0[4] = {}, a1[4] = {}, a2[4] = {};",
    ])

    def append_term(i, mu, x, y, z, degree, indent="    "):
        lines.extend([
            indent + "{",
            indent + f"    const double val = v{mu}_{degree};",
            indent + f"    const double pow0 = coords_powers[{x + 1}].x;",
            indent + f"    const double pow1 = coords_powers[{y + 1}].y;",
            indent + f"    const double pow2 = coords_powers[{z + 1}].z;",
            indent + f"    const double mult = pow0 * pow1 * pow2 * d{mu}_{degree} * rijinv;",
            indent + f"    const double g = grad[{i}];",
            indent + f"    a0[{i % 4}] += g * (mult * rvec[0] + "
            f"{x} * val * coords_powers[{x}].x * pow1 * pow2);",
            indent + f"    a1[{i % 4}] += g * (mult * rvec[1] + "
            f"{y} * val * coords_powers[{y}].y * pow0 * pow2);",
            indent + f"    a2[{i % 4}] += g * (mult * rvec[2] + "
            f"{z} * val * coords_powers[{z}].z * pow0 * pow1);",
            indent + "}",
        ])

    pairs = sorted({(mu, x + y + z) for mu, x, y, z in rows})
    if direct_grouped:
        # Keep only one (mu, degree) pair live while contracting its terms.
        # Regrouping changes floating-point summation order within each accumulator.
        grouped_rows = {}
        for i, (mu, x, y, z) in enumerate(rows):
            grouped_rows.setdefault((mu, x + y + z), []).append((i, x, y, z))
        for mu in sorted({row[0] for row in rows}):
            lines.extend([
                "    {",
                f"        const double radial_v = val_mu[{mu}];",
                f"        const double radial_d = der_mu[{mu}];",
            ])
            for _, degree in (pair for pair in pairs if pair[0] == mu):
                lines.extend([
                    "        {",
                    f"            const double v{mu}_{degree} = radial_v * dist_powers[{degree}];",
                    (f"            const double d{mu}_{degree} = radial_d * dist_powers[{degree}] - "
                     f"{degree} * v{mu}_{degree} * rijinv;"),
                ])
                for i, x, y, z in grouped_rows[(mu, degree)]:
                    append_term(i, mu, x, y, z, degree, "            ")
                lines.append("        }")
            lines.append("    }")
    else:
        if direct_hoist:
            for mu in sorted({row[0] for row in rows}):
                lines.extend([
                    f"    const double radial_v{mu} = val_mu[{mu}];",
                    f"    const double radial_d{mu} = der_mu[{mu}];",
                ])
        for mu, degree in pairs:
            val = f"radial_v{mu}" if direct_hoist else f"val_mu[{mu}]"
            der = f"radial_d{mu}" if direct_hoist else f"der_mu[{mu}]"
            lines.extend([
                f"    const double v{mu}_{degree} = {val} * dist_powers[{degree}];",
                (f"    const double d{mu}_{degree} = {der} * dist_powers[{degree}] - "
                 f"{degree} * v{mu}_{degree} * rijinv;"),
            ])
        for i, (mu, x, y, z) in enumerate(rows):
            append_term(i, mu, x, y, z, x + y + z)
    for axis in range(3):
        lines.append(f"    result[{axis}] = (a{axis}[0] + a{axis}[1]) + (a{axis}[2] + a{axis}[3]);")
    lines.append("}")
    if direct_separable:
        lines.extend(separable_kernels(rows))
        lines.extend(angular_kernels(rows))
    lines.extend(["#undef MTP_LAB_NOINLINE", "}", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--share-radial", action="store_true")
    parser.add_argument(
        "--direct-hoist", action="store_true",
        help="Explicitly load each radial channel once in the direct contraction kernel",
    )
    parser.add_argument(
        "--direct-grouped", action="store_true",
        help="Group direct contractions by radial channel and degree; changes summation order",
    )
    parser.add_argument(
        "--direct-separable", action="store_true",
        help="Contract radial channels per angular monomial; emit scalar and neighbor SIMD kernels",
    )
    args = parser.parse_args()
    model = args.model.read_bytes()
    # Older MTP files may contain non-UTF-8 comments; the syntax we parse is ASCII.
    rows = basic_indices(model.decode("latin-1"))
    result = generate(
        rows, hashlib.sha256(model).hexdigest(), args.share_radial,
        args.direct_hoist, args.direct_grouped, args.direct_separable,
        radial_size=integer_field(model.decode("latin-1"), "radial_basis_size"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(result)
    print(f"Generated {len(rows)} basic moments in {args.output}")


if __name__ == "__main__":
    main()
