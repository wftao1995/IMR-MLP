// Copyright (c) 2026 IMR-MLP contributors
// SPDX-License-Identifier: MIT

#include <catch2/catch_all.hpp>
#include "runtime/mtp/mlip.h"
#include <memory>

TEST_CASE("Classic CPU neighbor workspace retains capacity")
{
    MLIPCore::mlip model{};
    model.alpha_index_basic_count = 2;
    std::unique_ptr<MLIPCore::mlip_buffers, decltype(&MLIPCore::destroy_mlip_buffer)> buffers(
        new MLIPCore::mlip_buffers{}, MLIPCore::destroy_mlip_buffer);
    MLIPCore::extent_mlip_buffer(&model, buffers.get(), 8);
    const auto *first = buffers->moment_jacobian;
    for (int neighbors : {0, 4, 8})
    {
        MLIPCore::extent_mlip_buffer(&model, buffers.get(), neighbors);
        CHECK(buffers->moment_jacobian == first);
        CHECK(buffers->jnum_old == 8);
    }
    MLIPCore::extent_mlip_buffer(&model, buffers.get(), 12);
    CHECK(buffers->jnum_old == 12);
}

TEST_CASE("Classic linear projection preserves the first occurrence of repeated moments")
{
    int mapping[] = {2, 0, 2, 1, 0};
    double weights[] = {0.25, -1.0, 0.5, 0.125, 1.0};
    REQUIRE(MLIPCore::compact_linear_mapping(mapping, weights, 5, 3) == 3);
    CHECK(std::vector<int>(mapping, mapping + 3) == std::vector<int>{2, 0, 1});
    CHECK(std::vector<double>(weights, weights + 3) == std::vector<double>{0.75, 0.0, 0.125});
}
