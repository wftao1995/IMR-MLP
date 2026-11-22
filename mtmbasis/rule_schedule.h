// Copyright (c) 2026 IMR-MLP contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace mtmbasis_detail
{
using ProductRule = std::array<int, 4>;

// Estimate accumulator dependencies and cache-line traffic over eight consecutive rules.
// Forward values and reverse adjoints touch all three ids; reverse values touch both inputs.
inline std::int64_t schedule_penalty(const std::vector<ProductRule> &rules, int moments)
{
    std::vector<int> target(moments, -1), all_lines((moments + 7) / 8, -1),
        input_lines(all_lines.size(), -1);
    std::int64_t quarters = 0;
    for (int i = 0; i < static_cast<int>(rules.size()); ++i)
    {
        const int window = i / 8;
        const auto &r = rules[i];
        if (target[r[3]] == window)
            quarters += 4;
        target[r[3]] = window;
        for (int id : {r[0], r[1], r[3]})
        {
            if (all_lines[id / 8] != window)
                quarters += 2;
            all_lines[id / 8] = window;
        }
        for (int id : {r[0], r[1]})
        {
            if (input_lines[id / 8] != window)
                ++quarters;
            input_lines[id / 8] = window;
        }
    }
    return quarters;
}

struct RuleSchedule
{
    std::int64_t quarters;
    int tile;
};

// Input is the validated, target-sorted DAG. A level is ready only after all earlier
// levels finish. Interleave independent targets without changing their summation order.
inline RuleSchedule schedule_rules(std::vector<ProductRule> &rules, int moments)
{
    RuleSchedule best{schedule_penalty(rules, moments), 0};
    if (rules.size() < 2)
        return best;

    struct Group
    {
        int begin, end;
    };

    std::vector<int> depth(moments);
    std::vector<std::vector<Group>> levels;
    for (int i = 0; i < static_cast<int>(rules.size());)
    {
        const int begin = i, target = rules[i][3];
        int level = 0;
        do
        {
            level = std::max({level, depth[rules[i][0]] + 1, depth[rules[i][1]] + 1});
            ++i;
        } while (i < static_cast<int>(rules.size()) && rules[i][3] == target);
        depth[target] = level;
        if (level >= static_cast<int>(levels.size()))
            levels.resize(level + 1);
        levels[level].push_back({begin, i});
    }
    std::vector<ProductRule> winner, trial;
    trial.reserve(rules.size());
    for (int tile : {4, 8, 16})
    {
        trial.clear();
        for (const auto &level : levels)
            for (int first = 0; first < static_cast<int>(level.size()); first += tile)
            {
                const int end = std::min(first + tile, static_cast<int>(level.size()));
                int rows = 0;
                for (int j = first; j < end; ++j)
                    rows = std::max(rows, level[j].end - level[j].begin);
                for (int row = 0; row < rows; ++row)
                    for (int j = first; j < end; ++j)
                        if (row < level[j].end - level[j].begin)
                            trial.push_back(rules[level[j].begin + row]);
            }
        const auto penalty = schedule_penalty(trial, moments);
        if (penalty < best.quarters)
        {
            best = {penalty, tile};
            winner = trial;
        }
    }
    if (best.tile)
        rules.swap(winner);
    return best;
}
} // namespace mtmbasis_detail
