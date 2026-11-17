#pragma once
#include <cstddef>
#include <stdexcept>

namespace MLIPCore::Family
{
// A family-wide ledger counts every model and persistent numerical workspace.
// It borrows the executor's accounting callback; it never allocates storage.
struct DeviceBudget
{
    std::size_t limit = 0;
    std::size_t (*usage)(const void *) = nullptr;
    const void *context = nullptr;
    mutable std::size_t growth_calls = 0;

    std::size_t used() const
    {
        return usage ? usage(context) : 0;
    }

    void grow(std::size_t old_bytes, std::size_t new_bytes) const
    {
        if (new_bytes <= old_bytes)
            return;
        ++growth_calls;
        if (!limit)
            return;
        const auto current = used();
        if (current > limit || new_bytes - old_bytes > limit - current)
            throw std::runtime_error(
                "standalone family device memory budget cannot fit fixed buffers and one center");
    }

    std::size_t available(std::size_t reusable = 0) const
    {
        const auto current = used();
        if (reusable > current)
            throw std::logic_error("invalid standalone memory credit");
        if (limit && (current > limit || limit - current + reusable == 0))
            throw std::runtime_error("standalone family device memory budget exhausted");
        return limit ? limit - current + reusable : 0;
    }
};
}
