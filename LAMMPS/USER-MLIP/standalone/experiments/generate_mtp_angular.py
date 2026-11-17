"""Emit angular-first contraction experiments with exact polynomial derivatives.

Horner differentiation shares the expression DAG; it does not use numerical
finite differences. Coefficients and basic adjoints remain runtime inputs.
"""


class Expressions:
    def __init__(self):
        self.lines = []
        self.cache = {}

    def op(self, operator, left, right):
        if operator == "+":
            if left == "0.0":
                return right
            if right == "0.0":
                return left
        if operator == "*":
            if "0.0" in (left, right):
                return "0.0"
            if left == "1.0":
                return right
            if right == "1.0":
                return left
        key = operator, left, right
        if key not in self.cache:
            name = f"t{len(self.lines)}"
            self.lines.append(f"const double {name} = {left} {operator} {right};")
            self.cache[key] = name
        return self.cache[key]

    def add(self, left, right):
        return self.op("+", left, right)

    def mul(self, left, right):
        return self.op("*", left, right)

    def horner(self, terms, axis=0):
        if axis == 3:
            return terms.get((), "0.0"), ["0.0"] * 3
        if not terms:
            return "0.0", ["0.0"] * 3
        groups = {}
        for powers, coefficient in terms.items():
            groups.setdefault(powers[0], {})[powers[1:]] = coefficient
        maximum = max(groups)
        value, gradient = self.horner(groups[maximum], axis + 1)
        for degree in range(maximum - 1, -1, -1):
            constant, derivative = self.horner(groups.get(degree, {}), axis + 1)
            new_gradient = []
            for a in range(3):
                partial = self.mul(gradient[a], f"u{axis}")
                if a == axis:
                    partial = self.add(partial, value)
                new_gradient.append(self.add(partial, derivative[a]))
            value = self.add(self.mul(value, f"u{axis}"), constant)
            gradient = new_gradient
        return value, gradient

    def monomials(self, terms):
        def power(axis, degree):
            value = "1.0"
            for _ in range(degree):
                value = self.mul(value, f"u{axis}")
            return value

        def monomial(powers):
            value = "1.0"
            for a, n in enumerate(powers):
                value = self.mul(value, power(a, n))
            return value

        value, gradient = "0.0", ["0.0"] * 3
        for powers, coefficient in terms.items():
            value = self.add(value, self.mul(coefficient, monomial(powers)))
            for a, n in enumerate(powers):
                if n:
                    derivative = list(powers)
                    derivative[a] -= 1
                    term = self.mul(self.mul(f"{n}.0", coefficient), monomial(derivative))
                    gradient[a] = self.add(gradient[a], term)
        return value, gradient


def angular_kernels(rows):
    channels = {}
    angular = {}
    for i, (mu, x, y, z) in enumerate(rows):
        channels.setdefault(mu, {}).setdefault((x, y, z), []).append(i)
        angular.setdefault((x, y, z), []).append((i, mu))
    lines = [
        "#define MTP_LAB_ANGULAR_KERNEL 1",
        "#if defined(__GNUC__) || defined(__clang__)",
        "#define MTP_LAB_ANGULAR_INLINE __attribute__((always_inline)) inline",
        "#else",
        "#define MTP_LAB_ANGULAR_INLINE inline",
        "#endif",
        f"inline constexpr int angular_count = {len(angular)};",
    ]

    def contract(name, precontract):
        result = [
            "template <int W, bool Horner> MTP_LAB_ANGULAR_INLINE void " + name + "(",
            "    const double *values, const double *derivatives, const double *direction,",
            (
                "    const double *inverse, const double *const *adjoints, double *out)"
                if precontract
                else "    const double *inverse, const double *g, double *out)"
            ),
            "{",
            "#pragma omp simd",
            "    for (int lane = 0; lane < W; ++lane)",
            "    {",
            "        const double u0 = direction[lane], u1 = direction[W + lane], u2 = direction[2 * W + lane];",
            "        double s = 0.0, a0 = 0.0, a1 = 0.0, a2 = 0.0;",
        ]
        for horner in (True, False):
            result += ["        if constexpr (Horner)" if horner else "        else", "        {"]
            for mu in range(8) if precontract else sorted(channels):
                e = Expressions()
                if precontract:
                    terms = {
                        p: f"adjoints[lane][{mu * len(angular) + a}]" for a, p in enumerate(angular)
                    }
                else:
                    terms = {}
                    for powers, indices in channels[mu].items():
                        coefficient = "0.0"
                        for i in indices:
                            coefficient = e.add(coefficient, f"g[{i}]")
                        terms[powers] = coefficient
                value, gradient = e.horner(terms) if horner else e.monomials(terms)
                result.append("            {")
                result += ["                " + line for line in e.lines]
                result.append(f"                s += derivatives[{mu} * W + lane] * {value};")
                for a in range(3):
                    if gradient[a] != "0.0":
                        result.append(
                            f"                a{a} += values[{mu} * W + lane] * {gradient[a]};"
                        )
                result.append("            }")
            result.append("        }")
        result += [
            "        const double radial = s - inverse[lane] * (u0 * a0 + u1 * a1 + u2 * a2);",
            *[
                f"        out[{a} * W + lane] = inverse[lane] * a{a} + radial * u{a};"
                for a in range(3)
            ],
            "    }",
            "}",
        ]
        return result

    lines += contract("contract_angular", False)
    mu_count = max(row[0] for row in rows) + 1
    lines += [
        "template <int W, bool Horner> MTP_LAB_NOINLINE void contract_angular_shared(",
        "    const double *block, double *const *positions, const int *neighbors,",
        "    const double *center, const double *g, double *out)",
        "{",
        "    alignas(64) double direction[3 * W];",
        f"    const double *inverse = block + {2 * mu_count} * W;",
        "#pragma omp simd",
        "    for (int lane = 0; lane < W; ++lane)",
        "        for (int a = 0; a < 3; ++a)",
        "            direction[a * W + lane] = (positions[neighbors[lane]][a] - center[a]) * inverse[lane];",
        f"    contract_angular<W, Horner>(block, block + {mu_count} * W, direction, inverse, g, out);",
        "}",
        "template <int W, bool Horner> MTP_LAB_NOINLINE void contract_angular_neighbors(",
        "    const double *radial, int mu_count, const double *inverse,",
        "    double *const *positions, const int *neighbors, const double *center,",
        "    const double *g, double *out)",
        "{",
        f"    alignas(64) double packed[{2 * mu_count} * W], direction[3 * W];",
        f"    for (int mu = 0; mu < {2 * mu_count}; ++mu)",
        "#pragma omp simd",
        "        for (int lane = 0; lane < W; ++lane)",
        "            packed[mu * W + lane] = radial[lane * 2 * mu_count + mu];",
        "#pragma omp simd",
        "    for (int lane = 0; lane < W; ++lane)",
        "        for (int a = 0; a < 3; ++a)",
        "            direction[a * W + lane] = (positions[neighbors[lane]][a] - center[a]) * inverse[lane];",
        f"    contract_angular<W, Horner>(packed, packed + {mu_count} * W, direction, inverse, g, out);",
        "}",
    ]
    # Prototype: ordered-pair coefficients, eight radial basis functions. The
    # preparation cost must be included once per center and neighbor species.
    lines += [
        "template <class = void> MTP_LAB_NOINLINE void prepare_radial_adjoint(const double *coefficients, const double *g, double *h)",
        "{",
    ]
    for a, entries in enumerate(angular.values()):
        lines += ["#pragma omp simd", "    for (int k = 0; k < 8; ++k)"]
        expression = " + ".join(f"g[{i}] * coefficients[{mu} * 8 + k]" for i, mu in entries)
        lines += [f"        h[k * angular_count + {a}] = {expression};"]
    lines += ["}"]
    lines += contract("contract_precontracted", True)
    return lines
