#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace MLIPCore::GpuDirect::Neighbors
{
using Offset = unsigned long long;

struct Tile
{
    int centers;
    std::size_t edges;
};

// Every sub-block up to this length fits even if a later output request
// reduces the inference workspace and shifts block boundaries.
inline int max_kernel_centers(const std::vector<Offset> &prefix)
{
    Offset max_degree = 1;
    for (size_t i = 1; i < prefix.size(); ++i)
        max_degree = std::max(max_degree, prefix[i] - prefix[i - 1]);
    if (max_degree > INT_MAX)
        throw std::runtime_error("device neighbor row exceeds 32-bit kernel offsets");
    return static_cast<int>(INT_MAX / max_degree);
}

// Prefixes are rank-wide; only the offsets passed to a force kernel are int.
inline Tile plan_tile(const std::vector<Offset> &prefix, int limit, std::size_t fixed,
                      std::size_t available, std::size_t per_center)
{
    const int owned = static_cast<int>(prefix.size() - 1);
    Tile tile{std::min(limit, owned), 0};
    while (tile.centers)
    {
        tile.edges = 0;
        for (int first = 0; first < owned; first += tile.centers)
        {
            auto last = first + std::min(owned - first, tile.centers);
            tile.edges =
                std::max(tile.edges, static_cast<std::size_t>(prefix[last] - prefix[first]));
        }
        const auto bytes = fixed + (std::size_t(tile.centers) + 1 + tile.edges) * sizeof(int) +
                           std::size_t(tile.centers) * per_center;
        if (bytes <= available && tile.edges <= INT_MAX)
            break;
        if (tile.centers == 1)
            throw std::runtime_error("single device neighbor row needs " + std::to_string(bytes) +
                                     " bytes, available " + std::to_string(available) +
                                     "; maximum supported edges/row " + std::to_string(INT_MAX));
        tile.centers = std::max(1, tile.centers / 2);
    }
    return tile;
}
} // namespace MLIPCore::GpuDirect::Neighbors
