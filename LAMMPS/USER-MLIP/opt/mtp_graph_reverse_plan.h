#pragma once

#include "mtp_graph_cpu.h"
#include <algorithm>
#include <type_traits>

namespace MLIPOptGraphCPU
{
// Blocks preserve the original accumulation order of each individual adjoint.
struct ReversePlan
{
    enum Kind : unsigned char
    {
        scalar,
        output,
        left_input,
        right_input,
        unit3,
        contiguous_unit3,
        unit9,
        shared_columns
    };

#if defined(MTP_OPT_LAB_GRAPH_REVERSE_PLAN) && MTP_OPT_LAB_GRAPH_REVERSE_PLAN == 3
    static constexpr bool fixed_units = true;
#else
    static constexpr bool fixed_units = false;
#endif

    struct Block
    {
        int begin, end;
        std::uint16_t id;
        Kind kind;
        bool terminal;
    };

    std::vector<Block> blocks;
    int output_reuses = 0, input_reuses = 0, fallback_rules = 0;
    int fixed_rules = 0;
    int column_rules = 0, column_reuses = 0;

    // A tile can change the order of independent rows. A shared destination
    // must stay in one column and every output seed must be read-only.
    void fold_columns(const std::vector<Rule> &rules)
    {
        std::size_t dst = 0;
        for (std::size_t src = 0; src < blocks.size();)
        {
            Block tile = blocks[src];
            const int length = tile.end - tile.begin;
            int groups = 1;
            auto compatible = [&](const Block &next)
            {
                if (next.kind != output || next.terminal != tile.terminal ||
                    next.end - next.begin != length)
                    return false;
                for (int j = 0; j < length; ++j)
                {
                    const Rule r = rules[next.begin + j];
                    if (r.right != rules[tile.begin + j].right)
                        return false;
                    // Include both the original rows and the proposed row.
                    for (int i = next.begin; i < tile.end; ++i)
                    {
                        const Rule other = rules[i];
                        if (r.left == other.out || r.right == other.out || r.out == other.left ||
                            r.out == other.right || r.left == other.right || r.right == other.left)
                            return false;
                        if ((r.left == other.left || r.right == other.right) &&
                            (i - next.begin) % length != j)
                            return false;
                    }
                }
                return true;
            };
            // Check the first group as well: two of its left inputs could alias
            // across columns without appearing in any other group.
            if (tile.kind == output && src + 1 < blocks.size() && blocks[src + 1].kind == output &&
                compatible(tile))
                while (groups < 4 && src + groups < blocks.size() &&
                       compatible(blocks[src + groups]))
                    ++groups;
            if (groups > 1)
            {
                tile.begin = blocks[src + groups - 1].begin;
                tile.kind = shared_columns;
                tile.id = static_cast<std::uint16_t>(groups);
                column_rules += groups * length;
                column_reuses += (groups - 1) * length;
            }
            blocks[dst++] = tile;
            src += groups;
        }
        blocks.resize(dst);
    }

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
            (kind == output ? output_reuses : input_reuses) += end - begin - 1;
            const int length = end - begin;
            if (fixed_units && mode == 3 && !leaf && (length == 3 || length == 9) &&
                std::all_of(rules.begin() + begin, rules.begin() + end,
                            [](const Rule &r)
                            {
                                return r.coefficient == 1;
                            }))
            {
                kind = length == 3 ? unit3 : unit9;
                if (length == 3 && rules[begin + 1].left == last.left - 1 &&
                    rules[begin].left == last.left - 2 &&
                    rules[begin + 1].right == last.right - 1 &&
                    rules[begin].right == last.right - 2)
                    kind = contiguous_unit3;
                fixed_rules += length;
            }
            append({begin, end, id, end - begin == 1 ? scalar : kind, leaf});
            end = begin;
        }
        if (mode >= 4 && active_count >= 0)
            fold_columns(rules);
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
// The planner excludes output aliases. Inputs can coincide, so the second
// adjoint update must see the result of the first, even in the contiguous case.
template <int Count, bool Contiguous, class Real, int W>
inline void reverse_unit_block(const Rule *last, const Real *values, Real *grad)
{
    using V = LaneVector<Real, W>;
    for (int lane = 0; lane < W; lane += V::lanes)
    {
        const auto seed = V::load(grad + last->out * W + lane);
        for (int j = 0; j < Count; ++j)
        {
            const int l = Contiguous ? last->left - j : last[-j].left;
            const int r = Contiguous ? last->right - j : last[-j].right;
            auto *right = grad + r * W + lane;
            auto *left = grad + l * W + lane;
            V::save(right, V::load(right) + seed * V::load(values + l * W + lane));
            V::save(left, V::load(left) + seed * V::load(values + r * W + lane));
        }
    }
}

// The right input and its adjoint are independently optional for ablation.
// Within a column the output groups execute in their original reverse order.
template <int Groups, int Mode, int W>
inline void reverse_columns(const ReversePlan::Block &block, const Rule *rules,
                            const double *values, double *grad, const ForcePlan &force)
{
    using V = LaneVector<double, W>;
    using Vec = typename V::Type;
    const int length = (block.end - block.begin) / Groups;
    const Rule *last = rules + block.end - 1;
    for (int lane = 0; lane < W; lane += V::lanes)
    {
        Vec seeds[Groups];
        for (int g = 0; g < Groups; ++g)
        {
            const int out = last[-g * length].out;
            if (block.terminal)
                for (int k = 0; k < V::lanes; ++k)
                    seeds[g][k] = force.terminal_seeds[out - force.active_count];
            else
                seeds[g] = V::load(grad + out * W + lane);
        }
        for (int j = 0; j < length; ++j)
        {
            const int shared = last[-j].right * W + lane;
            Vec value{}, acc{};
            if constexpr (Mode & 1)
                value = V::load(values + shared);
            if constexpr (Mode & 2)
                acc = V::load(grad + shared);
            for (int g = 0; g < Groups; ++g)
            {
                const Rule r = last[-j - g * length];
                const auto weight = seeds[g] * double(r.coefficient);
                const int left = r.left * W + lane, right = r.right * W + lane;
                if constexpr (!(Mode & 2))
                    acc = V::load(grad + right);
                acc += weight * V::load(values + left);
                if constexpr (!(Mode & 2))
                    V::save(grad + right, acc);
                if constexpr (!(Mode & 1))
                    value = V::load(values + right);
                V::save(grad + left, V::load(grad + left) + weight * value);
            }
            if constexpr (Mode & 2)
                V::save(grad + shared, acc);
        }
    }
}

template <class Real, int W, int TerminalMode = 0, class Moment = Real, int Residency = 0>
__attribute__((noinline)) void reverse_planned(const ReversePlan &schedule, const Rule *rules,
                                               const typename std::common_type<Moment>::type *batch,
                                               Real *grad, const ForcePlan *force = nullptr,
                                               const TerminalWeights<Real> *terminal = nullptr)
{
    using V = LaneVector<Real, W>;
    const auto &blocks = TerminalMode == 2 ? terminal->blocks : schedule.blocks;
    for (const auto &block : blocks)
    {
        if constexpr (Residency > 0)
        {
            static_assert(TerminalMode == 0 && Residency <= 3);
            if (block.kind == ReversePlan::shared_columns)
            {
                if (block.id == 2)
                    reverse_columns<2, Residency, W>(block, rules, batch, grad, *force);
                else if (block.id == 3)
                    reverse_columns<3, Residency, W>(block, rules, batch, grad, *force);
                else
                    reverse_columns<4, Residency, W>(block, rules, batch, grad, *force);
                continue;
            }
        }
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
        if constexpr (ReversePlan::fixed_units && TerminalMode == 0 &&
                      std::is_same<Real, Moment>::value)
        {
            const Rule *last = rules + block.end - 1;
            switch (block.kind)
            {
            case ReversePlan::contiguous_unit3:
                reverse_unit_block<3, true, Real, W>(last, batch, grad);
                continue;
            case ReversePlan::unit3:
                reverse_unit_block<3, false, Real, W>(last, batch, grad);
                continue;
            case ReversePlan::unit9:
                reverse_unit_block<9, false, Real, W>(last, batch, grad);
                continue;
            default:
                break;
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
