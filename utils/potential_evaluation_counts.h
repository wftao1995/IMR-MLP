#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

namespace Utils
{
// Optional consumers take differences at a work boundary. Counts describe
// top-level physical operations, not FLOPs or nested calls to child potentials.
// Thread-local storage keeps independent property workers free of contention.
enum class PotentialWork : size_t
{
    Efs,
    ParameterVjp,
    Features,
    Curvature,
    Relaxation,
    Count
};
using PotentialWorkCounts = std::array<std::uint64_t, size_t(PotentialWork::Count)>;
inline thread_local PotentialWorkCounts potential_work_counts{};

inline void count_potential_work(PotentialWork work)
{
    ++potential_work_counts[size_t(work)];
}

inline PotentialWorkCounts potential_work_since(const PotentialWorkCounts &before)
{
    auto result = potential_work_counts;
    for (size_t i = 0; i < result.size(); ++i)
        result[i] -= before[i];
    return result;
}
}
