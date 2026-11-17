#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

namespace MLIPOptGraphCPU
{
struct Rule
{
    std::uint16_t left, right;
    std::int16_t coefficient;
    std::uint16_t out;
};
static_assert(sizeof(Rule) == 8, "unexpected graph rule layout");

// Only a single complete assignment to an unused output can be evaluated lazily.
// Repeated output groups, aliases, basic moments and forward references stay on the old path.
struct ProjectionPlan
{
    std::vector<unsigned char> skip;
    std::vector<int> group_for_moment;

    template <class Group>
    void build(const std::vector<Rule> &rules, const Group *groups, int count, int basic,
               int moments)
    {
        skip.assign(moments, 1);
        group_for_moment.assign(moments, -1);
        std::vector<int> occurrences(moments, 0);
        std::vector<int> last_write(moments, -1);
        for (int i = 0; i < basic; ++i)
            skip[i] = 0;
        for (int i = 0; i < static_cast<int>(rules.size()); ++i)
        {
            const auto &r = rules[i];
            skip[r.left] = skip[r.right] = 0;
            last_write[r.out] = i;
        }
        for (int g = 0; g < count; ++g)
        {
            ++occurrences[groups[g].id];
            group_for_moment[groups[g].id] = g;
            if (!groups[g].assign)
                skip[groups[g].id] = 0;
            for (int i = groups[g].begin; i < groups[g].end; ++i)
                if (last_write[rules[i].left] >= groups[g].end ||
                    last_write[rules[i].right] >= groups[g].end)
                    skip[groups[g].id] = 0;
        }
        for (int i = 0; i < moments; ++i)
        {
            skip[i] = skip[i] && occurrences[i] == 1;
            if (!skip[i])
                group_for_moment[i] = -1;
        }
    }
};

// A terminal value is never an input to any graph rule. Basic moments keep their IDs.
template <class Input>
std::vector<unsigned char> terminals(const Input *rules, int count, int basic, int moments)
{
    std::vector<unsigned char> result(moments, 1);
    for (int i = 0; i < basic; ++i)
        result[i] = 0;
    for (int i = 0; i < count; ++i)
        result[rules[i].l1] = result[rules[i].l2] = 0;
    return result;
}

struct ForcePlan
{
    struct Group
    {
        int begin, end, id;
        bool assign;
    };
    struct Seed
    {
        int id;
        double coefficient;
    };
    struct ReverseSpan
    {
        int begin, end;
        bool terminal;
    };
    int active_count = 0;
    std::vector<Rule> rules;
    std::vector<Group> groups;
    std::vector<int> zero_ids;
    std::vector<Seed> seeds;
    std::vector<double> terminal_seeds;
    std::vector<ReverseSpan> reverse_spans;

    // The packed rules have already been validated. Keep rule and accumulation order,
    // including forward references, repeated outputs and self-references.
    template <class InputGroup>
    void build(const std::vector<Rule> &input, const InputGroup *input_groups, int group_count,
               const std::vector<unsigned char> &terminal, const int *zeros, int zero_count,
               const int *mapping, const double *coefficients, int scalar_count)
    {
        *this = ForcePlan{};
        std::vector<int> remap(terminal.size());
        for (int i = 0; i < static_cast<int>(terminal.size()); ++i)
            if (!terminal[i])
                remap[i] = active_count++;
        int next = active_count;
        for (int i = 0; i < static_cast<int>(terminal.size()); ++i)
            if (terminal[i])
                remap[i] = next++;
        rules.reserve(input.size());
        for (const auto &r : input)
            rules.push_back({static_cast<std::uint16_t>(remap[r.left]),
                             static_cast<std::uint16_t>(remap[r.right]), r.coefficient,
                             static_cast<std::uint16_t>(remap[r.out])});
        for (int begin = 0; begin < static_cast<int>(input.size());)
        {
            const bool leaf = terminal[input[begin].out];
            int end = begin + 1;
            while (end < static_cast<int>(input.size()) && bool(terminal[input[end].out]) == leaf)
                ++end;
            reverse_spans.push_back({begin, end, leaf});
            begin = end;
        }
        for (int i = 0; i < group_count; ++i)
        {
            const auto &g = input_groups[i];
            if (!terminal[g.id])
                groups.push_back({g.begin, g.end, remap[g.id], g.assign});
        }
        for (int i = 0; i < zero_count; ++i)
            if (!terminal[zeros[i]])
                zero_ids.push_back(remap[zeros[i]]);
        terminal_seeds.assign(terminal.size() - active_count, 0.0);
        for (int i = 0; i < scalar_count; ++i)
        {
            const int id = remap[mapping[i]];
            if (id < active_count)
                seeds.push_back({id, coefficients[i]});
            else
                terminal_seeds[id - active_count] = coefficients[i];
        }
    }
};

// Validate before narrowing. A model outside the encoding keeps the original graph path.
template <class Input>
bool pack(const Input *input, int count, int moments, std::vector<Rule> &rules)
{
    rules.clear();
    if (count < 0 || moments < 1 || moments > 65536 || (count && !input))
        return false;
    for (int i = 0; i < count; ++i)
    {
        const auto &r = input[i];
        if (r.l1 < 0 || r.l1 >= moments || r.l2 < 0 || r.l2 >= moments || r.id < 0 ||
            r.id >= moments || r.c < -32768 || r.c > 32767)
            return false;
    }
    rules.reserve(count);
    for (int i = 0; i < count; ++i)
    {
        const auto &r = input[i];
        rules.push_back({static_cast<std::uint16_t>(r.l1), static_cast<std::uint16_t>(r.l2),
                         static_cast<std::int16_t>(r.c), static_cast<std::uint16_t>(r.id)});
    }
    return true;
}

#ifdef MTP_OPT_LAB_GRAPH_VECTOR
// Explicit vector values keep SIMD along contiguous atom lanes, not across graph rules.
// memcpy accepts unaligned arrays without type-punning or alignment assumptions.
template <class Real, int W> struct LaneVector
{
#ifdef __AVX__
    static constexpr int max_bytes = 32;
#else
    static constexpr int max_bytes = 16;
#endif
    static constexpr int bytes = W * sizeof(Real) < max_bytes ? W * sizeof(Real) : max_bytes;
    static constexpr int lanes = bytes / sizeof(Real);
    typedef Real Type __attribute__((vector_size(bytes)));
    static Type load(const Real *p)
    {
        Type v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }

    template <class Source> static Type load(const Source *p)
    {
        typedef Source Input __attribute__((vector_size(lanes * sizeof(Source))));
        Input v;
        std::memcpy(&v, p, sizeof(v));
        return __builtin_convertvector(v, Type);
    }
    static void save(Real *p, Type v) { std::memcpy(p, &v, sizeof(v)); }
};

template <class Real, int W, class Group>
__attribute__((noinline)) void forward(const Rule *rules, const Group *groups, int count,
                                       Real *batch, const unsigned char *terminal = nullptr)
{
    using V = LaneVector<Real, W>;
    using Vec = typename V::Type;
    constexpr int chunks = W / V::lanes;
    for (int g = 0; g < count; ++g)
    {
        const auto &group = groups[g];
#if defined(MTP_OPT_LAB_GRAPH_LEAF_SKIP) || defined(MTP_OPT_LAB_TERMINAL_PROJECTION)
        if (terminal && terminal[group.id])
            continue;
#endif
        if (group.assign)
        {
            Vec acc[chunks];
            const Rule first = rules[group.begin];
            for (int k = 0; k < chunks; ++k)
            {
                const int lane = k * V::lanes;
                acc[k] = Real(first.coefficient) * V::load(batch + first.left * W + lane) *
                         V::load(batch + first.right * W + lane);
            }
            for (int i = group.begin + 1; i < group.end; ++i)
            {
                const Rule r = rules[i];
                for (int k = 0; k < chunks; ++k)
                {
                    const int lane = k * V::lanes;
                    acc[k] += Real(r.coefficient) * V::load(batch + r.left * W + lane) *
                              V::load(batch + r.right * W + lane);
                }
            }
            for (int k = 0; k < chunks; ++k)
                V::save(batch + group.id * W + k * V::lanes, acc[k]);
        }
        else
        {
            for (int i = group.begin; i < group.end; ++i)
            {
                const Rule r = rules[i];
                for (int lane = 0; lane < W; lane += V::lanes)
                {
                    Real *out = batch + group.id * W + lane;
                    V::save(out, V::load(out) + Real(r.coefficient) *
                                     V::load(batch + r.left * W + lane) *
                                     V::load(batch + r.right * W + lane));
                }
            }
        }
    }
}

// Match forward()'s multiplication and summation order, but retain a terminal
// value only in a small temporary consumed immediately by FP64 projection.
template <class Real, int W, class Group>
__attribute__((always_inline)) inline void
project_terminal(const Rule *rules, const Group &group, const Real *batch, Real *value)
{
    using V = LaneVector<Real, W>;
    using Vec = typename V::Type;
    constexpr int chunks = W / V::lanes;
    Vec acc[chunks];
    const Rule first = rules[group.begin];
    for (int k = 0; k < chunks; ++k)
        acc[k] = Real(first.coefficient) * V::load(batch + first.left * W + k * V::lanes) *
                 V::load(batch + first.right * W + k * V::lanes);
    for (int i = group.begin + 1; i < group.end; ++i)
    {
        const Rule r = rules[i];
        for (int k = 0; k < chunks; ++k)
            acc[k] += Real(r.coefficient) * V::load(batch + r.left * W + k * V::lanes) *
                      V::load(batch + r.right * W + k * V::lanes);
    }
    for (int k = 0; k < chunks; ++k)
        V::save(value + k * V::lanes, acc[k]);
}

template <class Real, int W>
__attribute__((noinline)) void reverse(const Rule *rules, int count, const Real *batch, Real *grad)
{
    // The caller supplies distinct value and adjoint buffers; indices within grad may alias.
    using V = LaneVector<Real, W>;
    for (int i = count - 1; i >= 0; --i)
    {
        const Rule r = rules[i];
#ifdef MTP_OPT_LAB_GRAPH_REVERSE_PAIR
        if (r.out != r.left && r.out != r.right)
        {
            for (int lane = 0; lane < W; lane += V::lanes)
            {
                const auto weight = V::load(grad + r.out * W + lane) * Real(r.coefficient);
                const auto x = V::load(batch + r.left * W + lane);
                const auto y = V::load(batch + r.right * W + lane);
                Real *right = grad + r.right * W + lane;
                Real *left = grad + r.left * W + lane;
                V::save(right, V::load(right) + weight * x);
                // Read after the first store: left and right may be identical.
                V::save(left, V::load(left) + weight * y);
            }
            continue;
        }
#endif
        for (int lane = 0; lane < W; lane += V::lanes)
        {
            Real *right = grad + r.right * W + lane;
            V::save(right, V::load(right) + V::load(grad + r.out * W + lane) *
                              Real(r.coefficient) * V::load(batch + r.left * W + lane));
        }
        // Reload grad[out]: output may alias either input, including both inputs.
        for (int lane = 0; lane < W; lane += V::lanes)
        {
            Real *left = grad + r.left * W + lane;
            V::save(left, V::load(left) + V::load(grad + r.out * W + lane) *
                             Real(r.coefficient) * V::load(batch + r.right * W + lane));
        }
    }
}

template <class Real, int W>
__attribute__((noinline)) void reverse_force(const ForcePlan &plan, const Real *batch, Real *grad)
{
    using V = LaneVector<Real, W>;
    // Hoist terminal dispatch out of each rule without changing reverse traversal order.
    for (int s = static_cast<int>(plan.reverse_spans.size()) - 1; s >= 0; --s)
    {
        const auto &span = plan.reverse_spans[s];
        if (span.terminal)
        {
            for (int i = span.end - 1; i >= span.begin; --i)
            {
                const Rule r = plan.rules[i];
                // Inputs are always active, so a terminal out cannot alias either input.
                const Real weight = Real(plan.terminal_seeds[r.out - plan.active_count]) *
                                    Real(r.coefficient);
                for (int lane = 0; lane < W; lane += V::lanes)
                {
                    Real *right = grad + r.right * W + lane;
                    V::save(right, V::load(right) + weight * V::load(batch + r.left * W + lane));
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
            for (int i = span.end - 1; i >= span.begin; --i)
            {
                const Rule r = plan.rules[i];
                for (int lane = 0; lane < W; lane += V::lanes)
                {
                    Real *right = grad + r.right * W + lane;
                    V::save(right, V::load(right) + V::load(grad + r.out * W + lane) *
                                      Real(r.coefficient) * V::load(batch + r.left * W + lane));
                }
                for (int lane = 0; lane < W; lane += V::lanes)
                {
                    Real *left = grad + r.left * W + lane;
                    V::save(left, V::load(left) + V::load(grad + r.out * W + lane) *
                                     Real(r.coefficient) * V::load(batch + r.right * W + lane));
                }
            }
        }
    }
}
#endif
} // namespace MLIPOptGraphCPU
