#define MTP_OPT_LAB_GRAPH_VECTOR
#include "LAMMPS/USER-MLIP/opt/mtp_terminal_energy.h"
#include <catch2/catch_all.hpp>
#include <array>
#include <limits>

namespace
{
struct Input
{
    int l1, l2, c, id;
};

using Group = MLIPOptGraphCPU::ForcePlan::Group;
const Input rules[] = {{0, 0, 1, 2}, {0, 1, -2, 2}, {0, 1, 2, 4}, {4, 1, 1, 5}, {4, 4, -3, 5}};
const Group groups[] = {{0, 2, 2, true}, {2, 3, 4, true}, {3, 5, 5, true}};
const int mapping[] = {0, 4, 2, 5};
const double coefficients[] = {0.25, -0.5, 1.5, -0.75};

template <int W> void check_polynomial()
{
    MLIPOptGraphCPU::TerminalEnergyPlan plan;
    plan.build(rules, 5, groups, 3, 2, 6, mapping, coefficients, 4);
    REQUIRE(plan.ready());
    REQUIRE(plan.active_count() == 3);
    std::array<double, 3 * W> m, grad;
    m.fill(std::numeric_limits<double>::quiet_NaN());
    grad.fill(std::numeric_limits<double>::quiet_NaN());
    std::array<double, W> energy;
    for (int i = 0; i < W; ++i)
    {
        m[i] = (i - 2.0) / 8.0;
        m[W + i] = (3.0 - i) / 16.0;
        energy[i] = i - 2.5;
    }
    plan.forward<W>(m.data());
    plan.energy_and_seed<W>(m.data(), grad.data(), energy.data());
    plan.backward<W>(m.data(), grad.data());
    for (int i = 0; i < W; ++i)
    {
        CAPTURE(W, i);
        const double x = m[i], y = m[W + i], t = 2 * x * y;
        const double dt = -0.5 - 0.75 * (y - 6 * t);
        REQUIRE(energy[i] == (i - 2.5 + 0.25 * x - 0.5 * t + 1.5 * (x * x - 2 * x * y) -
                              0.75 * (t * y - 3 * t * t)));
        REQUIRE(grad[i] == (0.25 + 1.5 * (2 * x - 2 * y) + 2 * y * dt));
        REQUIRE(grad[W + i] == (-3 * x - 0.75 * t + 2 * x * dt));
    }
}
}

TEST_CASE("Linear terminal folding preserves site energies and basic adjoints", "[mtp][cpu]")
{
    check_polynomial<1>();
    check_polynomial<8>();
}

TEST_CASE("Unsupported classic graph replaces a previous terminal plan with a fallback",
          "[mtp][cpu]")
{
    MLIPOptGraphCPU::TerminalEnergyPlan plan;
    plan.build(rules, 5, groups, 3, 2, 6, mapping, coefficients, 4);
    REQUIRE(plan.ready());
    SECTION("multiple writes to the same output")
    {
        const Group repeated[] = {{0, 1, 2, true}, {1, 2, 2, false}};
        plan.build(rules, 2, repeated, 2, 2, 3, mapping, coefficients, 1);
    }
    SECTION("a later group will define an input")
    {
        const Input forward[] = {{3, 0, 1, 2}, {0, 1, 1, 3}};
        const Group order[] = {{0, 1, 2, true}, {1, 2, 3, true}};
        plan.build(forward, 2, order, 2, 2, 4, mapping, coefficients, 1);
    }
    SECTION("the output aliases an operand")
    {
        const Input self[] = {{0, 2, 1, 2}};
        const Group group[] = {{0, 1, 2, false}};
        plan.build(self, 1, group, 1, 2, 3, mapping, coefficients, 1);
    }
    SECTION("two scalar slots seed the same adjoint")
    {
        const int duplicate[] = {2, 2};
        plan.build(rules, 5, groups, 3, 2, 6, duplicate, coefficients, 2);
    }
    SECTION("folding a finite coefficient would overflow")
    {
        const int id = 5;
        const double w = std::numeric_limits<double>::max();
        plan.build(rules, 5, groups, 3, 2, 6, &id, &w, 1);
    }
    SECTION("the graph has no products")
    {
        plan.build(rules, 0, groups, 0, 2, 2, mapping, coefficients, 1);
    }
    REQUIRE_FALSE(plan.ready());
    REQUIRE(plan.active_count() == 0);
}
