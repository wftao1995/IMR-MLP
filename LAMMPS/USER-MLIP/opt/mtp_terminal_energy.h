#pragma once

#include "mtp_graph_reverse_plan.h"
#include <cmath>
#include <numeric>
#include <utility>

namespace MLIPOptGraphCPU
{
// For a linear head, a terminal product w*x*y contributes w*y and w*x to the
// two input adjoints. Store both entries, including squares, in sparse target rows.
class TerminalEnergyPlan
{
    std::vector<Rule> rules_;
    std::vector<ForcePlan::Group> groups_;
    ReversePlan reverse_;
    std::vector<double> linear_, weights_;
    std::vector<std::uint16_t> columns_;
    std::vector<std::size_t> offsets_;

  public:
    bool ready() const
    {
        return !weights_.empty();
    }

    int active_count() const
    {
        return static_cast<int>(linear_.size());
    }

    template <class Input, class Group>
    void build(const Input *input, int count, const Group *groups, int group_count, int basic,
               int moments, const int *mapping, const double *coefficients, int scalar_count)
    {
        *this = {};
        std::vector<Rule> packed;
        if (!count || basic < 1 || basic > moments || !pack(input, count, moments, packed))
            return;
        // A later write to an input would invalidate evaluating all terminal
        // products from the final active values. Keep such graphs on the original path.
        std::vector<unsigned char> known(moments, 0);
        std::fill_n(known.begin(), basic, 1);
        for (int g = 0; g < group_count; ++g)
        {
            const auto &group = groups[g];
            if (!group.assign || known[group.id])
                return;
            for (int i = group.begin; i < group.end; ++i)
                if (!known[packed[i].left] || !known[packed[i].right])
                    return;
            known[group.id] = 1;
        }
        std::vector<double> coefficient(moments, 0.0);
        for (int i = 0; i < scalar_count; ++i)
        {
            const int id = mapping[i];
            if (id < 0 || id >= moments || known[id] != 1 || !std::isfinite(coefficients[i]))
                return;
            known[id] = 2; // Preserve the reader's semantics for duplicate scalar seeds.
            coefficient[id] = coefficients[i];
        }
        const auto terminal = terminals(input, count, basic, moments);
        TerminalEnergyPlan plan;
        std::vector<int> active(moments, -1);
        for (int id = 0; id < moments; ++id)
            if (!terminal[id])
            {
                active[id] = plan.active_count();
                plan.linear_.push_back(coefficient[id]);
            }
        plan.offsets_.resize(plan.active_count() + 1);
        for (int g = 0; g < group_count; ++g)
        {
            const auto &group = groups[g];
            const int begin = static_cast<int>(plan.rules_.size());
            for (int i = group.begin; i < group.end; ++i)
            {
                const auto &r = packed[i];
                if (terminal[group.id])
                {
                    if (!std::isfinite(coefficient[r.out] * r.coefficient))
                        return;
                    ++plan.offsets_[active[r.left] + 1];
                    ++plan.offsets_[active[r.right] + 1];
                }
                else
                    plan.rules_.push_back({static_cast<std::uint16_t>(active[r.left]),
                                           static_cast<std::uint16_t>(active[r.right]),
                                           r.coefficient,
                                           static_cast<std::uint16_t>(active[r.out])});
            }
            if (!terminal[group.id])
                plan.groups_.push_back(
                    {begin, static_cast<int>(plan.rules_.size()), active[group.id], true});
        }
        std::partial_sum(plan.offsets_.begin(), plan.offsets_.end(), plan.offsets_.begin());
        const auto entries = plan.offsets_.back();
        if (!entries)
            return;
        plan.columns_.resize(entries);
        plan.weights_.resize(entries);
        auto next = plan.offsets_;
        for (auto it = packed.rbegin(); it != packed.rend(); ++it)
        {
            if (!terminal[it->out])
                continue;
            const int left = active[it->left], right = active[it->right];
            const double w = coefficient[it->out] * it->coefficient;
            const auto to_right = next[right]++;
            const auto to_left = next[left]++;
            plan.columns_[to_right] = static_cast<std::uint16_t>(left);
            plan.columns_[to_left] = static_cast<std::uint16_t>(right);
            plan.weights_[to_right] = plan.weights_[to_left] = w;
        }
        plan.reverse_.build(plan.rules_, 1, 16);
        *this = std::move(plan);
    }

    template <int W> void forward(double *values) const
    {
#ifdef MTP_OPT_LAB_GRAPH_VECTOR
        MLIPOptGraphCPU::forward<double, W>(rules_.data(), groups_.data(), groups_.size(), values);
#else
        for (const auto &group : groups_)
            for (int lane = 0; lane < W; ++lane)
            {
                double sum = 0.0;
                for (int i = group.begin; i < group.end; ++i)
                {
                    const auto r = rules_[i];
                    sum += r.coefficient * values[r.left * W + lane] * values[r.right * W + lane];
                }
                values[group.id * W + lane] = sum;
            }
#endif
    }

    template <int W>
    __attribute__((noinline)) void energy_and_seed(const double *values, double *grad,
                                                   double *energy) const
    {
        // E = bias + (c + H*m/2) dot m, dE/dm = c + H*m. The caller supplies bias.
#ifdef MTP_OPT_LAB_GRAPH_VECTOR
        using V = LaneVector<double, W>;
        using Vec = typename V::Type;
        constexpr int chunks = W / V::lanes;
        Vec sum[chunks]{};
        for (int i = 0; i < active_count(); ++i)
        {
            Vec h[chunks]{};
            for (auto j = offsets_[i]; j < offsets_[i + 1]; ++j)
                for (int k = 0; k < chunks; ++k)
                    h[k] += weights_[j] * V::load(values + columns_[j] * W + k * V::lanes);
            for (int k = 0; k < chunks; ++k)
            {
                V::save(grad + i * W + k * V::lanes, linear_[i] + h[k]);
                sum[k] += (linear_[i] + 0.5 * h[k]) * V::load(values + i * W + k * V::lanes);
            }
        }
        for (int k = 0; k < chunks; ++k)
            V::save(energy + k * V::lanes, V::load(energy + k * V::lanes) + sum[k]);
#else
        for (int i = 0; i < active_count(); ++i)
        {
            double h[W] = {};
            for (auto j = offsets_[i]; j < offsets_[i + 1]; ++j)
            {
                const auto *other = values + columns_[j] * W;
                const double w = weights_[j];
#pragma omp simd
                for (int lane = 0; lane < W; ++lane)
                    h[lane] += w * other[lane];
            }
#pragma omp simd
            for (int lane = 0; lane < W; ++lane)
            {
                grad[i * W + lane] = linear_[i] + h[lane];
                energy[lane] += (linear_[i] + 0.5 * h[lane]) * values[i * W + lane];
            }
        }
#endif
    }

    template <int W> void backward(const double *values, double *grad) const
    {
#ifdef MTP_OPT_LAB_GRAPH_VECTOR
        reverse_planned<double, W>(reverse_, rules_.data(), values, grad);
#else
        for (auto it = rules_.rbegin(); it != rules_.rend(); ++it)
            for (int lane = 0; lane < W; ++lane)
            {
                const double w = grad[it->out * W + lane] * it->coefficient;
                grad[it->right * W + lane] += w * values[it->left * W + lane];
                grad[it->left * W + lane] += w * values[it->right * W + lane];
            }
#endif
    }

    double evaluate_site(double *values, double *grad, double bias) const
    {
        forward<1>(values);
        energy_and_seed<1>(values, grad, &bias);
        backward<1>(values, grad);
        return bias;
    }
};
}
