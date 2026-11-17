#pragma once

#include "mtp_graph_cpu.h"
#include <algorithm>
#include <type_traits>

namespace MLIPOptGraphCPU
{
// This is an execution schedule, not a reordered graph. Each lane visits the
// original rules in reverse order. Aliasing rules retain both ordered updates.
struct ReversePlan
{
    enum Kind : unsigned char
    {
        scalar,
        output,
        left_input,
        right_input
    };

    struct Block
    {
        int begin, end;
        std::uint16_t id;
        Kind kind;
        bool terminal;
    };

    std::vector<Block> blocks;
    int output_reuses = 0, input_reuses = 0, fallback_rules = 0;

    void build(const std::vector<Rule> &rules, int mode, int limit, int active_count = -1)
    {
        *this = ReversePlan{};
        auto append = [&](Block block)
        {
            if (block.kind == scalar && !blocks.empty() && blocks.back().kind == scalar &&
                blocks.back().terminal == block.terminal && blocks.back().begin == block.end &&
                blocks.back().end - block.begin <= limit)
                blocks.back().begin = block.begin;
            else
                blocks.push_back(block);
        };
        for (int end = static_cast<int>(rules.size()); end > 0;)
        {
            const Rule last = rules[end - 1];
            const bool leaf = active_count >= 0 && last.out >= active_count;
            auto safe = [](const Rule &r)
            {
                return r.out != r.left && r.out != r.right;
            };
            if (!safe(last))
            {
                append({end - 1, end, last.out, scalar, leaf});
                ++fallback_rules;
                --end;
                continue;
            }
            auto run = [&](Kind kind)
            {
                int begin = end - 1;
                for (; begin >= std::max(0, end - limit); --begin)
                {
                    const Rule r = rules[begin];
                    if (!safe(r) || (active_count >= 0 && r.out >= active_count) != leaf)
                        break;
                    if (kind == output
                            ? r.out != last.out
                            : (r.left == r.right ||
                               (kind == left_input ? r.left != last.left : r.right != last.right)))
                        break;
                }
                return begin + 1;
            };
            Kind kind = output;
            int begin = run(output);
            if (mode == 2)
                for (Kind input : {left_input, right_input})
                {
                    const int start = run(input);
                    if (end - start >= 2 && start <= begin)
                    {
                        kind = input;
                        begin = start;
                    }
                }
            const auto id = kind == output ? last.out : kind == left_input ? last.left : last.right;
            append({begin, end, id, end - begin == 1 ? scalar : kind, leaf});
            (kind == output ? output_reuses : input_reuses) += end - begin - 1;
            end = begin;
        }
    }
};

// Force-only terminal adjoints are model constants. Convert to the graph's
// arithmetic type before multiplying, so FP32 retains its original rounding.
template <class Real> struct TerminalWeights
{
    struct Entry
    {
        Real weight;
        std::uint16_t left, right;
    };

    std::vector<Real> flat;
    std::vector<Entry> entries;
    std::vector<ReversePlan::Block> blocks;
    int terminal_rules = 0;

    void build(const ForcePlan &force, const ReversePlan &schedule, int mode)
    {
        *this = TerminalWeights{};
        if (mode == 1)
            flat.assign(force.rules.size(), Real(0));
        std::vector<int> prefix(force.rules.size() + 1);
        for (int i = 0; i < static_cast<int>(force.rules.size()); ++i)
        {
            const Rule r = force.rules[i];
            if (r.out >= force.active_count)
            {
                const Real seed = Real(force.terminal_seeds[r.out - force.active_count]);
                const Real weight = seed * Real(r.coefficient);
                if (mode == 1)
                    flat[i] = weight;
                else
                    entries.push_back({weight, r.left, r.right});
                ++terminal_rules;
            }
            prefix[i + 1] = terminal_rules;
        }
        if (mode == 2)
        {
            blocks.reserve(schedule.blocks.size());
            for (auto block : schedule.blocks)
            {
                if (block.terminal)
                {
                    block.begin = prefix[block.begin];
                    block.end = prefix[block.end];
                    block.kind = ReversePlan::scalar;
                    // No rule reordering: merge adjacent terminal spans only.
                    if (!blocks.empty() && blocks.back().terminal &&
                        blocks.back().begin == block.end)
                    {
                        blocks.back().begin = block.begin;
                        continue;
                    }
                }
                blocks.push_back(block);
            }
        }
    }

    std::size_t capacity_bytes() const
    {
        return flat.capacity() * sizeof(Real) + entries.capacity() * sizeof(Entry) +
               blocks.capacity() * sizeof(ReversePlan::Block);
    }
};

#ifdef MTP_OPT_LAB_GRAPH_VECTOR
template <class Real, int W, int TerminalMode = 0, class Moment = Real>
__attribute__((noinline)) void reverse_planned(const ReversePlan &schedule, const Rule *rules,
                                               const typename std::common_type<Moment>::type *batch,
                                               Real *grad, const ForcePlan *force = nullptr,
                                               const TerminalWeights<Real> *terminal = nullptr)
{
    using V = LaneVector<Real, W>;
    const auto &blocks = TerminalMode == 2 ? terminal->blocks : schedule.blocks;
    for (const auto &block : blocks)
    {
        if constexpr (TerminalMode == 2)
        {
            if (block.terminal)
            {
                for (int i = block.end - 1; i >= block.begin; --i)
                {
                    const auto r = terminal->entries[i];
                    for (int lane = 0; lane < W; lane += V::lanes)
                    {
                        Real *right = grad + r.right * W + lane;
                        Real *left = grad + r.left * W + lane;
                        V::save(right,
                                V::load(right) + r.weight * V::load(batch + r.left * W + lane));
                        // Reload after the right update when both inputs coincide.
                        V::save(left,
                                V::load(left) + r.weight * V::load(batch + r.right * W + lane));
                    }
                }
                continue;
            }
        }
        if (block.kind == ReversePlan::scalar)
        {
            if (block.terminal)
            {
                for (int i = block.end - 1; i >= block.begin; --i)
                {
                    const Rule r = rules[i];
                    const Real weight =
                        TerminalMode == 1
                            ? terminal->flat[i]
                            : Real(force->terminal_seeds[r.out - force->active_count]) *
                                  Real(r.coefficient);
                    for (int lane = 0; lane < W; lane += V::lanes)
                    {
                        Real *right = grad + r.right * W + lane;
                        V::save(right,
                                V::load(right) + weight * V::load(batch + r.left * W + lane));
                    }
                    for (int lane = 0; lane < W; lane += V::lanes)
                    {
                        Real *left = grad + r.left * W + lane;
                        V::save(left, V::load(left) + weight * V::load(batch + r.right * W + lane));
                    }
                }
            }
            else
            {
                for (int i = block.end - 1; i >= block.begin; --i)
                {
                    const Rule r = rules[i];
                    for (int lane = 0; lane < W; lane += V::lanes)
                    {
                        Real *right = grad + r.right * W + lane;
                        V::save(right, V::load(right) + V::load(grad + r.out * W + lane) *
                                                            Real(r.coefficient) *
                                                            V::load(batch + r.left * W + lane));
                    }
                    for (int lane = 0; lane < W; lane += V::lanes)
                    {
                        Real *left = grad + r.left * W + lane;
                        V::save(left, V::load(left) + V::load(grad + r.out * W + lane) *
                                                          Real(r.coefficient) *
                                                          V::load(batch + r.right * W + lane));
                    }
                }
            }
        }
        else if (block.kind == ReversePlan::output)
        {
            // Keep all center-lane chunks live so rule metadata is decoded once.
            constexpr int chunks = W / V::lanes;
            typename V::Type seed[chunks];
            for (int k = 0; k < chunks; ++k)
                if (block.terminal)
                {
                    if constexpr (TerminalMode == 0)
                        for (int j = 0; j < V::lanes; ++j)
                            seed[k][j] =
                                Real(force->terminal_seeds[block.id - force->active_count]);
                }
                else
                    seed[k] = V::load(grad + block.id * W + k * V::lanes);
            for (int i = block.end - 1; i >= block.begin; --i)
            {
                const Rule r = rules[i];
                for (int k = 0; k < chunks; ++k)
                {
                    const int lane = k * V::lanes;
                    typename V::Type weight;
                    if constexpr (TerminalMode == 1)
                    {
                        if (block.terminal)
                            for (int j = 0; j < V::lanes; ++j)
                                weight[j] = terminal->flat[i];
                        else
                            weight = seed[k] * Real(r.coefficient);
                    }
                    else
                        weight = seed[k] * Real(r.coefficient);
                    Real *right = grad + r.right * W + lane;
                    Real *left = grad + r.left * W + lane;
                    V::save(right, V::load(right) + weight * V::load(batch + r.left * W + lane));
                    V::save(left, V::load(left) + weight * V::load(batch + r.right * W + lane));
                }
            }
        }
        else
        {
            // Cache the common value and adjoint; no output aliases this input.
            constexpr int chunks = W / V::lanes;
            typename V::Type value[chunks], acc[chunks];
            for (int k = 0; k < chunks; ++k)
            {
                value[k] = V::load(batch + block.id * W + k * V::lanes);
                acc[k] = V::load(grad + block.id * W + k * V::lanes);
            }
            for (int i = block.end - 1; i >= block.begin; --i)
            {
                const Rule r = rules[i];
                for (int k = 0; k < chunks; ++k)
                {
                    const int lane = k * V::lanes;
                    typename V::Type seed;
                    if (block.terminal)
                        for (int j = 0; j < V::lanes; ++j)
                            seed[j] = Real(force->terminal_seeds[r.out - force->active_count]);
                    else
                        seed = V::load(grad + r.out * W + lane);
                    const auto weight = seed * Real(r.coefficient);
                    if (block.kind == ReversePlan::right_input)
                    {
                        acc[k] += weight * V::load(batch + r.left * W + lane);
                        Real *left = grad + r.left * W + lane;
                        V::save(left, V::load(left) + weight * value[k]);
                    }
                    else
                    {
                        Real *right = grad + r.right * W + lane;
                        V::save(right, V::load(right) + weight * value[k]);
                        acc[k] += weight * V::load(batch + r.right * W + lane);
                    }
                }
            }
            for (int k = 0; k < chunks; ++k)
                V::save(grad + block.id * W + k * V::lanes, acc[k]);
        }
    }
}
#endif
} // namespace MLIPOptGraphCPU
