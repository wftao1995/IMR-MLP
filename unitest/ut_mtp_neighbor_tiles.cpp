#include "runtime/mtp/gpu-direct/neighbor_tile.h"
#include <catch2/catch_test_macros.hpp>
#include <limits>

TEST_CASE("device neighbor tiles use rank-wide prefixes and bounded kernel offsets")
{
    using namespace MLIPCore::GpuDirect::Neighbors;
    constexpr Offset row = 1000000000;
    const std::vector<Offset> prefix{0, row, 2 * row, 3 * row, 4 * row};
    const auto tile = plan_tile(prefix, 4, 0, std::numeric_limits<std::size_t>::max(), 8);
    CHECK(max_kernel_centers(prefix) == 2);
    CHECK_THROWS(max_kernel_centers({0, Offset(INT_MAX) + 1}));
    CHECK(tile.centers == 2);
    CHECK(tile.edges == 2 * row);
    CHECK(plan_tile({0}, 0, 0, 0, 0).centers == 0);
    CHECK(plan_tile({0, 2, 503, 503}, 3, 32, 2052, 8).centers == 1);
    CHECK_THROWS(plan_tile({0, 501}, 1, 32, 2051, 8));
    CHECK_THROWS(
        plan_tile({0, Offset(INT_MAX) + 1}, 1, 0, std::numeric_limits<std::size_t>::max(), 0));
}
