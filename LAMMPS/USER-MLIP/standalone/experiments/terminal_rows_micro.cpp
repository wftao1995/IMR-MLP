// Kernel-only screening; input graph is exported from the user's model locally.
#include "terminal_rows_probe.h"
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace MLIPOptGraphCPU;

struct Input
{
    int l1, l2, c, id;
};

struct Group
{
    int begin, end, id;
    bool assign;
};

volatile double sink;

template <class Real, int W> void bench(const ForcePlan &force, int only, int iterations)
{
    const int size = force.active_count;
    std::vector<Real> values(size * W + 1), seed, grad(size * W + 1);
    for (int i = 1; i <= size * W; ++i)
        values[i] = Real(.01 + .00001 * (i % 17));
#ifndef MTP_ROWS_INIT_SEEDS
    seed.resize(size * W + 1);
    for (auto s : force.seeds)
        for (int lane = 0; lane < W; ++lane)
            seed[1 + s.id * W + lane] = Real(s.coefficient);
#endif
    ReversePlan plan;
    plan.build(force.rules, 1, 16, size);
    TerminalWeights<Real> packed;
    packed.build(force, plan, 2);

    struct Candidate
    {
        const char *name;
        int threshold;
        bool soa;
        TerminalRows<Real> rows;
    };

    std::vector<Candidate> candidates{
        {"accepted", 0, false, {}},  {"packed", 0, false, {}},     {"aos1", 1, false, {}},
        {"aos32", 32, false, {}},    {"aos128", 128, false, {}},   {"soa1", 1, true, {}},
        {"soa8", 8, true, {}},       {"soa32", 32, true, {}},      {"soa128", 128, true, {}},
        {"soa512", 512, true, {}},   {"soa1p", 1, true, {}},       {"soa8p", 8, true, {}},
        {"soa32p", 32, true, {}},    {"soa128p", 128, true, {}},   {"soa512p", 512, true, {}},
        {"aos128p", 128, false, {}}, {"split1p", 1, true, {}},     {"split8p", 8, true, {}},
        {"split32p", 32, true, {}},  {"split128p", 128, true, {}}, {"split512p", 512, true, {}}};
    for (int i = 2; i < static_cast<int>(candidates.size()); ++i)
    {
        auto &c = candidates[i];
        if (i >= 16)
            c.rows.template build<true, true>(force, plan, c.threshold);
        else if (c.soa)
            c.rows.template build<true>(force, plan, c.threshold);
        else
            c.rows.template build<false>(force, plan, c.threshold);
        std::cerr << "{\"precision\":\"" << (sizeof(Real) == 8 ? "fp64" : "fp32")
                  << "\",\"variant\":\"" << c.name << "\",\"bytes\":" << c.rows.capacity_bytes()
                  << ",\"grouped_rules\":" << c.rows.grouped_rules
                  << ",\"grouped_updates\":" << c.rows.grouped_updates
                  << ",\"rows\":" << c.rows.rows.size()
                  << ",\"singleton_updates\":" << c.rows.singleton_updates << "}\n";
    }
    auto execute = [&](int variant)
    {
#ifdef MTP_ROWS_INIT_SEEDS
        std::fill(grad.begin(), grad.end(), Real(0));
        for (auto s : force.seeds)
            for (int lane = 0; lane < W; ++lane)
                grad[1 + s.id * W + lane] = Real(s.coefficient);
#else
        grad = seed;
#endif
        if (variant == 0)
            reverse_planned<Real, W>(plan, force.rules.data(), values.data() + 1, grad.data() + 1,
                                     &force);
        else if (variant == 1)
            reverse_planned<Real, W, 2>(plan, force.rules.data(), values.data() + 1,
                                        grad.data() + 1, &force, &packed);
        else if (variant >= 10 && candidates[variant].soa)
            reverse_terminal_rows<Real, W, true, true>(plan, force.rules.data(), values.data() + 1,
                                                       grad.data() + 1, &force,
                                                       &candidates[variant].rows);
        else if (variant >= 10)
            reverse_terminal_rows<Real, W, false, true>(plan, force.rules.data(), values.data() + 1,
                                                        grad.data() + 1, &force,
                                                        &candidates[variant].rows);
        else if (candidates[variant].soa)
            reverse_terminal_rows<Real, W, true>(plan, force.rules.data(), values.data() + 1,
                                                 grad.data() + 1, &force,
                                                 &candidates[variant].rows);
        else
            reverse_terminal_rows<Real, W, false>(plan, force.rules.data(), values.data() + 1,
                                                  grad.data() + 1, &force,
                                                  &candidates[variant].rows);
        sink = grad[1];
    };
    execute(0);
    const auto expected = grad;
    for (int v = 1; v < static_cast<int>(candidates.size()); ++v)
    {
        execute(v);
        double max_abs = 0.0, max_scaled = 0.0;
        for (std::size_t i = 0; i < grad.size(); ++i)
        {
            if (!std::isfinite(grad[i]) || !std::isfinite(expected[i]))
                throw std::runtime_error("nonfinite terminal row result");
            const double delta = std::abs(double(grad[i]) - double(expected[i]));
            max_abs = std::max(max_abs, delta);
            max_scaled = std::max(max_scaled, delta / (1.0 + std::abs(double(expected[i]))));
        }
        // Kernel screening only; physical E/F/pressure tolerances still require
        // a separate LAMMPS test before any production recommendation.
        if (max_scaled > 32.0 * std::numeric_limits<Real>::epsilon())
            throw std::runtime_error("terminal row kernel error limit exceeded");
        std::cerr << "{\"precision\":\"" << (sizeof(Real) == 8 ? "fp64" : "fp32")
                  << "\",\"variant\":\"" << candidates[v].name
                  << "\",\"max_abs\":" << std::setprecision(17) << max_abs
                  << ",\"max_scaled\":" << max_scaled << ",\"bitwise\":"
                  << (std::memcmp(grad.data(), expected.data(), grad.size() * sizeof(Real)) == 0)
                  << "}\n";
    }
    // Narrow confirmation alternates nearby controls/candidates in both orders.
    // It also permits the same zero-and-seed initialization as the adapter.
    const int paired_order[2][4] = {{0, 14, 1, 20}, {20, 1, 14, 0}};
    for (int rep = 0; rep < (only < 0 ? 5 : 1); ++rep)
        for (int k = 0; k < (only == -2 ? 4
                             : only < 0 ? static_cast<int>(candidates.size())
                                        : 1);
             ++k)
        {
            const int v = only == -2 ? paired_order[rep % 2][k]
                          : only < 0 ? (rep + k) % candidates.size()
                                     : only;
            for (int j = 0; j < (only == -2 ? 200 : 20); ++j)
                execute(v);
            const auto begin = std::chrono::steady_clock::now();
            for (int j = 0; j < iterations; ++j)
                execute(v);
            const double seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() /
                iterations;
            std::cout << "{\"precision\":\"" << (sizeof(Real) == 8 ? "fp64" : "fp32")
                      << "\",\"width\":" << W << ",\"variant\":\"" << candidates[v].name
                      << "\",\"initialization\":\""
#ifdef MTP_ROWS_INIT_SEEDS
                      << "seeds"
#else
                      << "copy"
#endif
                      << "\",\"protocol\":\"" << (only == -2 ? "paired" : "screen")
                      << "\",\"repeat\":" << rep << ",\"seconds\":" << std::setprecision(12)
                      << seconds << "}\n";
        }
}

int main(int argc, char **argv)
{
    if (argc < 2)
        return 2;
    std::ifstream in(argv[1]);
    int basic = 0, moments = 0, count = 0, scalars = 0;
    in >> basic >> moments >> count >> scalars;
    if (!in || basic < 0 || moments < 1 || count < 0 || scalars < 0)
        return 2;
    std::vector<Input> input(count);
    for (auto &r : input)
        in >> r.l1 >> r.l2 >> r.c >> r.id;
    std::vector<int> mapping(scalars);
    std::vector<double> coeff(scalars);
    for (int i = 0; i < scalars; ++i)
        in >> mapping[i] >> coeff[i];
    if (!in)
        return 2;
    std::vector<Rule> rules;
    if (!pack(input.data(), count, moments, rules))
        return 1;
    const auto terminal = terminals(input.data(), count, basic, moments);
    ForcePlan force;
    force.build(rules, static_cast<Group *>(nullptr), 0, terminal, nullptr, 0, mapping.data(),
                coeff.data(), scalars);
    const int precision = argc > 2 ? std::atoi(argv[2]) : 0;
    const int only = argc > 3 ? std::atoi(argv[3]) : -1;
    const int iterations = argc > 4 ? std::atoi(argv[4]) : 2000;
    if (iterations < 1 || only < -2 || only >= 21 ||
        (precision != 0 && precision != 32 && precision != 64))
        return 2;
    if (precision != 32)
        bench<double, 8>(force, only, iterations);
    if (precision != 64)
        bench<float, 16>(force, only, iterations);
}
