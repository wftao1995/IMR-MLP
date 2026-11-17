#pragma once

// Kernel-only experiment. This header is not used by the LAMMPS adapter.
#include "mtp_graph_reverse_plan.h"
#include <stdexcept>
#include <cmath>

namespace MLIPOptGraphCPU
{
template <class Real> struct TerminalRows
{
    struct Entry
    {
        Real weight;
        std::uint16_t source;
    };

    struct Row
    {
        int begin, end;
        std::uint16_t destination;
    };

    std::vector<ReversePlan::Block> blocks;
    std::vector<typename TerminalWeights<Real>::Entry> entries;
    std::vector<Row> rows;
    std::vector<Entry> updates;
    std::vector<Real> weights;
    std::vector<std::uint16_t> sources;
    int grouped_rules = 0, grouped_updates = 0, singleton_updates = 0;

    template <bool SoA, bool SplitSingles = false>
    void build(const ForcePlan &force, const ReversePlan &schedule, int min_rules)
    {
        *this = TerminalRows{};
        if (min_rules < 1)
            throw std::invalid_argument("terminal row threshold must be positive");
        TerminalWeights<Real> packed;
        packed.build(force, schedule, 2);
        std::vector<std::vector<Entry>> pending(force.active_count);
        std::vector<int> touched;
        for (auto block : packed.blocks)
        {
            if (!block.terminal)
            {
                blocks.push_back(block);
                continue;
            }
            if (block.end - block.begin < min_rules)
            {
                const int start = entries.size();
                entries.insert(entries.end(), packed.entries.begin() + block.begin,
                               packed.entries.begin() + block.end);
                block.begin = start;
                block.end = entries.size();
                blocks.push_back(block);
                continue;
            }
            // First-touch row order. Within each row, retain every original
            // update, including both updates for identical left/right inputs.
            touched.clear();
            auto append = [&](int destination, int source, Real weight)
            {
                if (pending[destination].empty())
                    touched.push_back(destination);
                pending[destination].push_back({weight, std::uint16_t(source)});
            };
            for (int i = block.end - 1; i >= block.begin; --i)
            {
                const auto r = packed.entries[i];
                append(r.right, r.left, r.weight);
                append(r.left, r.right, r.weight);
            }
            grouped_rules += block.end - block.begin;
            block.begin = rows.size();
            const int singles_begin = entries.size();
            for (int destination : touched)
            {
                if constexpr (SplitSingles)
                    if (pending[destination].size() == 1)
                    {
                        const auto entry = pending[destination][0];
                        entries.push_back({entry.weight, entry.source, std::uint16_t(destination)});
                        ++singleton_updates;
                        ++grouped_updates;
                        pending[destination].clear();
                        continue;
                    }
                const int begin = SoA ? weights.size() : updates.size();
                for (const auto &entry : pending[destination])
                {
                    if constexpr (SoA)
                    {
                        weights.push_back(entry.weight);
                        sources.push_back(entry.source);
                    }
                    else
                        updates.push_back(entry);
                }
                const int end = SoA ? weights.size() : updates.size();
                rows.push_back({begin, end, std::uint16_t(destination)});
                grouped_updates += end - begin;
                pending[destination].clear();
            }
            block.end = rows.size();
            // This tag is private to the probe. All other terminal blocks use
            // packed scalar entries; nonterminal blocks keep their old tags.
            block.kind = ReversePlan::left_input;
            if (block.begin != block.end)
                blocks.push_back(block);
            if constexpr (SplitSingles)
                if (static_cast<int>(entries.size()) != singles_begin)
                {
                    block.begin = singles_begin;
                    block.end = entries.size();
                    block.kind = ReversePlan::right_input;
                    blocks.push_back(block);
                }
        }
    }

    std::size_t capacity_bytes() const
    {
        return blocks.capacity() * sizeof(ReversePlan::Block) +
               entries.capacity() * sizeof(typename TerminalWeights<Real>::Entry) +
               rows.capacity() * sizeof(Row) + updates.capacity() * sizeof(Entry) +
               weights.capacity() * sizeof(Real) + sources.capacity() * sizeof(std::uint16_t);
    }
};

#ifdef MTP_OPT_LAB_GRAPH_VECTOR
template <class Real, int W>
inline void accumulate_terminal_singletons(const TerminalRows<Real> &plan, int begin, int end,
                                           const Real *batch, Real *grad)
{
    using V = LaneVector<Real, W>;
    for (int i = begin; i < end; ++i)
    {
        const auto entry = plan.entries[i];
        for (int lane = 0; lane < W; lane += V::lanes)
        {
            Real *destination = grad + entry.right * W + lane;
            V::save(destination,
                    V::load(destination) + entry.weight * V::load(batch + entry.left * W + lane));
        }
    }
}

template <class Real, int W, bool SoA>
inline void accumulate_terminal_rows(const TerminalRows<Real> &plan, int begin, int end,
                                     const Real *batch, Real *grad)
{
    using V = LaneVector<Real, W>;
    constexpr int chunks = W / V::lanes;
    for (int i = begin; i < end; ++i)
    {
        const auto row = plan.rows[i];
        for (int k = 0; k < chunks; ++k)
        {
            auto acc = V::load(grad + row.destination * W + k * V::lanes);
            for (int j = row.begin; j < row.end; ++j)
            {
                const Real weight = SoA ? plan.weights[j] : plan.updates[j].weight;
                const int source = SoA ? plan.sources[j] : plan.updates[j].source;
#ifdef MTP_ROWS_EXPLICIT_FMA
                const auto value = V::load(batch + source * W + k * V::lanes);
                for (int lane = 0; lane < V::lanes; ++lane)
                    acc[lane] = std::fma(weight, value[lane], acc[lane]);
#else
                acc = acc + weight * V::load(batch + source * W + k * V::lanes);
#endif
            }
            V::save(grad + row.destination * W + k * V::lanes, acc);
        }
    }
}

template <class Real, int W, bool SoA>
inline void accumulate_terminal_rows_parallel(const TerminalRows<Real> &plan, int begin, int end,
                                              const Real *batch, Real *grad)
{
    using V = LaneVector<Real, W>;
    constexpr int chunks = W / V::lanes;
    for (int i = begin; i < end; ++i)
    {
        const auto row = plan.rows[i];
        typename V::Type acc[chunks];
        for (int k = 0; k < chunks; ++k)
            acc[k] = V::load(grad + row.destination * W + k * V::lanes);
        for (int j = row.begin; j < row.end; ++j)
        {
            const Real weight = SoA ? plan.weights[j] : plan.updates[j].weight;
            const int source = SoA ? plan.sources[j] : plan.updates[j].source;
            for (int k = 0; k < chunks; ++k)
            {
                const auto value = V::load(batch + source * W + k * V::lanes);
#ifdef MTP_ROWS_EXPLICIT_FMA
                for (int lane = 0; lane < V::lanes; ++lane)
                    acc[k][lane] = std::fma(weight, value[lane], acc[k][lane]);
#else
                acc[k] = acc[k] + weight * value;
#endif
            }
        }
        for (int k = 0; k < chunks; ++k)
            V::save(grad + row.destination * W + k * V::lanes, acc[k]);
    }
}

#endif
} // namespace MLIPOptGraphCPU
