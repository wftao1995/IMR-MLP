// Copyright (c) 2026 IMR-MLP contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "mtm.h"

namespace mtmbasis_detail
{
// build_pot_from_tree repairs its argument for this particular evaluation. Keep the
// proposed branches intact: a branch pruned in one trial may be needed in the next.
struct NeverStop
{
    bool operator()() const
    {
        return false;
    }
};

template <class Evaluate, class Stop = NeverStop>
void optimize_random_restart(std::vector<int> &choices, const std::vector<int> &upper,
                             const std::vector<int> &order, double w1, double w2,
                             Evaluate &&evaluate, Stop stop = {})
{
    auto trial = choices;
    auto local_best = evaluate(trial);
    for (int sweep = 0; sweep < 2; ++sweep)
    {
        for (int pos : order)
        {
            const int starting_choice = choices[pos];
            int best_choice = starting_choice;
            for (int branch = 0; branch <= upper[pos]; ++branch)
            {
                if (stop())
                    return;
                if (branch == starting_choice)
                    continue;
                trial = choices;
                trial[pos] = branch;
                const auto score = evaluate(trial);
                if (weighted_fitness_better(score, local_best, w1, w2))
                {
                    local_best = score;
                    best_choice = branch;
                }
            }
            choices[pos] = best_choice;
        }
    }
}

// Each local move first screens alternative branches by weighted size. Refine at most
// two near the minimum and keep the incumbent on an exact tie. The next coordinate
// is evaluated from the winner of this comparison, independent of global checkpoints.
template <class Screen, class Refine, class Stop>
void optimize_scheduled_restart(std::vector<int> &choices, const std::vector<int> &upper,
                                const std::vector<int> &order, double w1, double w2, Screen screen,
                                Refine refine, Stop stop, size_t &changed)
{
    auto trial = choices;
    auto local = refine(trial);
    auto structural = [&](auto counts)
    {
        return w1 * counts.first + w2 * counts.second;
    };
    using Counts = std::pair<int, int>;

    struct Alternative
    {
        Counts counts;
        int branch;
    };

    std::vector<Alternative> alternatives;
    for (int sweep = 0; sweep < 2; ++sweep)
        for (int pos : order)
        {
            alternatives.clear();
            int coarse_choice = choices[pos];
            auto coarse_best = local.first;
            for (int branch = 0; branch <= upper[pos]; ++branch)
            {
                if (stop())
                    return;
                if (branch == choices[pos])
                    continue;
                trial = choices;
                trial[pos] = branch;
                auto counts = screen(trial);
                alternatives.push_back({counts, branch});
                if (weighted_fitness_better(counts, coarse_best, w1, w2))
                {
                    coarse_choice = branch;
                    coarse_best = counts;
                }
            }
            const auto end = alternatives.begin() + std::min<size_t>(2, alternatives.size());
            std::partial_sort(alternatives.begin(), end, alternatives.end(),
                              [&](const Alternative &a, const Alternative &b)
                              {
                                  if (a.counts == b.counts)
                                      return a.branch < b.branch;
                                  return weighted_fitness_better(a.counts, b.counts, w1, w2);
                              });
            int chosen = choices[pos];
            for (auto it = alternatives.begin(); it != end; ++it)
            {
                if (structural(it->counts) > 1.02 * structural(coarse_best))
                    break;
                if (stop())
                    return;
                trial = choices;
                trial[pos] = it->branch;
                const auto fine = refine(trial);
                if (fine.second < local.second ||
                    (fine.second == local.second &&
                     weighted_fitness_better(fine.first, local.first, w1, w2)))
                {
                    local = fine;
                    chosen = it->branch;
                }
            }
            changed += chosen != coarse_choice;
            choices[pos] = chosen;
        }
}
} // namespace mtmbasis_detail
