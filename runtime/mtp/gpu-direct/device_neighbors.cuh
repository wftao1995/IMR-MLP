#pragma once

#include "gpu_runtime.h"
#include "neighbor_tile.h"
#include "mtp_gpu_direct.h"
#include <algorithm>
#include <cmath>
#include <climits>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>
#if defined(GPML_HIP)
#include <hipcub/hipcub.hpp>
#else
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#endif

namespace MLIPCore::GpuDirect::Neighbors
{
using namespace Runtime;
#if defined(GPML_HIP)
namespace primitives = hipcub;
#else
namespace primitives = cub;
#endif

inline void check(gpuError_t result)
{
    if (result != gpuSuccess)
        throw std::runtime_error(std::string("device neighbor list: ") + gpuGetErrorString(result));
}

struct AllocationFailure : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

struct Budget
{
    size_t bytes = 0, peak = 0, limit = 0;

    void require(size_t needed) const
    {
        if (needed > limit)
            throw std::runtime_error("device neighbors require " + std::to_string(needed) +
                                     " bytes, available " + std::to_string(limit) +
                                     " bytes after other GPU allocations");
    }
};

template <typename T> struct Buffer
{
    Budget &budget;
    T *data = nullptr;
    size_t size = 0;

    explicit Buffer(Budget &b) : budget(b) {}

    Buffer(const Buffer &) = delete;

    void clear()
    {
        if (data)
            gpuFree(data);
        data = nullptr;
        budget.bytes -= size * sizeof(T);
        size = 0;
    }

    ~Buffer()
    {
        clear();
    }

    void resize(size_t count)
    {
        if (size == count)
            return;
        clear();
        budget.require(budget.bytes + count * sizeof(T));
        if (count)
        {
            const auto status = gpuMalloc(reinterpret_cast<void **>(&data), count * sizeof(T));
#if defined(GPML_HIP)
            constexpr auto out_of_memory = hipErrorOutOfMemory;
#else
            constexpr auto out_of_memory = cudaErrorMemoryAllocation;
#endif
            if (status == out_of_memory)
                throw AllocationFailure("device neighbor allocation of " +
                                        std::to_string(count * sizeof(T)) + " bytes failed");
            check(status);
        }
        size = count;
        budget.bytes += count * sizeof(T);
        budget.peak = std::max(budget.peak, budget.bytes);
    }
};

struct Grid
{
    double lo[3], hi[3], inverse[3];
    int dims[3], global[3], lower[3], upper[3], span[3];

    // Match NBin::coord2bin at both faces of the bounding box. Stable radix
    // sorting also preserves LAMMPS's ascending local index within each bin.
    __device__ int global_bin(double x, int k) const
    {
        if (x >= hi[k])
            return int((x - hi[k]) * inverse[k]) + global[k];
        if (x >= lo[k])
            return min(int((x - lo[k]) * inverse[k]), global[k] - 1);
        return int((x - lo[k]) * inverse[k]) - 1;
    }

    __device__ int3 coordinates(const double *x) const
    {
        return make_int3(global_bin(x[0], 0), global_bin(x[1], 1), global_bin(x[2], 2));
    }

    __device__ int index(int i, int j, int k) const
    {
        return ((i - lower[0]) * dims[1] + (j - lower[1])) * dims[2] + (k - lower[2]);
    }
};

// Discover occupied bounds on the GPU, including remote and shifted image atoms.
// Only seven integers cross back to the allocation planner.
__global__ void occupied_bounds(Grid grid, const double *x, int n, int *bounds)
{
    __shared__ int low[128], high[128];
    const int lane = threadIdx.x;
    for (int k = 0; k < 3; ++k)
    {
        int lo = INT_MAX, hi = INT_MIN;
        for (int i = blockIdx.x * blockDim.x + lane; i < n; i += blockDim.x * gridDim.x)
        {
            double val = x[3 * i + k];
            double scaled = (val - grid.lo[k]) * grid.inverse[k];
            if (!(scaled > INT_MIN + 2. && scaled < INT_MAX - 2.))
            {
                atomicExch(bounds + 6, 1);
                continue;
            }
            int cell = grid.global_bin(val, k);
            lo = min(lo, cell);
            hi = max(hi, cell);
        }
        low[lane] = lo;
        high[lane] = hi;
        __syncthreads();
        for (int stride = 64; stride; stride /= 2)
        {
            if (lane < stride)
            {
                low[lane] = min(low[lane], low[lane + stride]);
                high[lane] = max(high[lane], high[lane + stride]);
            }
            __syncthreads();
        }
        if (!lane)
        {
            atomicMin(bounds + k, low[0]);
            atomicMax(bounds + 3 + k, high[0]);
        }
        __syncthreads();
    }
}

__global__ void assign_cells(Grid grid, int n, const double *x, int *keys, int *ids)
{
    int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n)
    {
        const double *p = x + 3 * i;
        ids[i] = i;
        const int3 cell = grid.coordinates(p);
        keys[i] = grid.index(cell.x, cell.y, cell.z);
    }
}

__global__ void cell_ranges(int n, const int *keys, int2 *ranges)
{
    int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n)
    {
        const int cell = keys[i];
        if (!i || keys[i - 1] != cell)
            ranges[cell].x = i;
        if (i + 1 == n || keys[i + 1] != cell)
            ranges[cell].y = i + 1;
    }
}

struct DenseBins
{
    const int2 *ranges;

    __device__ int2 find(Grid grid, int x, int y, int z) const
    {
        return ranges[grid.index(x, y, z)];
    }
};

__device__ bool cell_less(int3 a, int3 b)
{
    // Same order as the full-list stencil: z outermost, x innermost.
    if (a.z != b.z)
        return a.z < b.z;
    if (a.y != b.y)
        return a.y < b.y;
    return a.x < b.x;
}

struct SparseBins
{
    const int3 *cells;
    const int *starts;
    int count;

    __device__ int lower_bound(int3 key) const
    {
        int lo = 0, hi = count;
        while (lo < hi)
        {
            int mid = lo + (hi - lo) / 2;
            if (cell_less(cells[mid], key))
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }

    __device__ int2 find(Grid, int x, int y, int z) const
    {
        const int3 key = make_int3(x, y, z);
        const int pos = lower_bound(key);
        if (pos < count && !cell_less(key, cells[pos]))
            return make_int2(starts[pos], starts[pos + 1]);
        return make_int2(0, 0);
    }
};

__global__ void axis_keys(Grid grid, const double *x, int n, int axis, const int *order,
                          int *identity, int *keys)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        if (axis == 0)
            identity[i] = i;
        const int atom = axis == 0 ? i : order[i];
        keys[i] = grid.global_bin(x[size_t(atom) * 3 + axis], axis);
    }
}

// The inclusive scan of cell starts gives a one-based occupied-cell index.
template <bool Store>
__global__ void occupied_cells(Grid grid, const double *x, const int *order, int n, int *indices,
                               int3 *cells, int *starts)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int3 cell = grid.coordinates(x + size_t(order[i]) * 3);
    const bool first = !i || cell_less(grid.coordinates(x + size_t(order[i - 1]) * 3), cell);
    if constexpr (Store)
    {
        if (first)
        {
            cells[indices[i] - 1] = cell;
            starts[indices[i] - 1] = i;
        }
        if (i == n - 1)
            starts[indices[i]] = n;
    }
    else
        indices[i] = first;
}

template <class Bins, class Visitor>
__device__ void visit_ranges(Bins bins, Grid grid, const int *lower, const int *upper,
                             Visitor visit)
{
    if constexpr (std::is_same_v<Bins, SparseBins>)
    {
        // Compare the stencil volume with the occupied count without forming a 3D product.
        const auto width = [&](int axis)
        {
            return static_cast<unsigned long long>(1LL + upper[axis] - lower[axis]);
        };
        if (width(0) * width(1) > static_cast<unsigned>(bins.count) / width(2))
        {
            const int first = bins.lower_bound(make_int3(lower[0], lower[1], lower[2]));
            for (int k = first; k < bins.count; ++k)
            {
                const int3 c = bins.cells[k];
                if (c.z > upper[2])
                    break;
                if (c.y >= lower[1] && c.y <= upper[1] && c.x >= lower[0] && c.x <= upper[0])
                    visit(make_int2(bins.starts[k], bins.starts[k + 1]));
            }
            return;
        }
    }
    for (int z = lower[2]; z <= upper[2]; ++z)
        for (int y = lower[1]; y <= upper[1]; ++y)
            for (int x = lower[0]; x <= upper[0]; ++x)
                visit(bins.find(grid, x, y, z));
}

// LAMMPS has already shifted ghosts into the local Cartesian image, including
// triclinic images. A different local index with the same tag is a valid neighbor.
template <bool Fill, class Bins>
__global__ void rows(Grid grid, const double *x, const int *order, Bins bins, double cutsq,
                     int first, int count, Offset *prefix, int *offsets, int *edges)
{
    constexpr int lanes = 32;
    int row = int(blockIdx.x) * (blockDim.x / lanes) + threadIdx.x / lanes;
    if (row >= count)
        return;
    int lane = threadIdx.x % lanes, i = first + row;
    const double *p = x + 3 * i;
    int lower[3], upper[3];
    for (int k = 0; k < 3; ++k)
    {
        const long long cell = grid.global_bin(p[k], k);
        lower[k] = int(max(cell - grid.span[k], static_cast<long long>(grid.lower[k])));
        upper[k] = int(min(cell + grid.span[k], static_cast<long long>(grid.upper[k])));
    }
    Offset start = 0;
    if constexpr (Fill)
    {
        start = prefix[i] - prefix[first];
        if (offsets && lane == 0)
            offsets[row] = static_cast<int>(start);
    }
    int found = 0;
    auto visit = [&](int2 range)
    {
        for (int base = range.x; base < range.y; base += lanes)
        {
            int j = base + lane < range.y ? order[base + lane] : i;
            double dx = p[0] - x[3 * j], dy = p[1] - x[3 * j + 1], dz = p[2] - x[3 * j + 2];
            // Match the host builder's rounded products and inclusive cutoff.
            volatile double xx = dx * dx, yy = dy * dy, zz = dz * dz;
            bool inside = j != i && (xx + yy) + zz <= cutsq;
#if defined(GPML_HIP)
            const unsigned mask =
                unsigned(__ballot(inside) >> (threadIdx.x % warpSize / lanes * lanes));
#else
            const unsigned mask = __ballot_sync(0xffffffffu, inside);
#endif
            if constexpr (Fill)
                if (inside)
                    edges[start + found + __popc(mask & ((1u << lane) - 1u))] = j;
            found += __popc(mask);
        }
    };
    visit_ranges(bins, grid, lower, upper, visit);
    if (lane == 0)
    {
        if constexpr (Fill)
        {
            if (offsets && row + 1 == count)
                offsets[count] = static_cast<int>(start + found);
        }
        else
        {
            prefix[i + 1] = found;
        }
    }
}

// A rank-wide resident list can exceed INT_MAX entries. Rebase only the
// active rows when handing them to the existing 32-bit force kernels.
__global__ void rebase_offsets(const Offset *prefix, int count, int *offsets)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= count)
        offsets[i] = static_cast<int>(prefix[i] - prefix[0]);
}

struct List
{
    Budget budget;
    Buffer<double> snapshot{budget};
    Buffer<int> order{budget}, identity{budget}, offsets{budget}, edges{budget};
    Buffer<int2> ranges{budget};
    Buffer<int3> occupied{budget};
    Buffer<int> starts{budget};
    Buffer<Offset> prefix{budget};
    Grid grid{};
    double cutsq = 0;
    int owned = 0, total = 0, chunk = 0;
    Offset edge_count = 0;
    MTPNeighborMode mode = MTPNeighborMode::Host;
    std::vector<Offset> host_prefix;
    bool filled = false;
    int wide_chunk_limit = INT_MAX;

    void build(const MTPGpuComputeRequest &r, const double *device_x)
    {
        const int n = owned = r.inum, all = total = r.ntotal;
        cutsq = r.neighbor_cutoff_sq;
        if (!(cutsq > 0) || !std::isfinite(cutsq) || !(r.neighbor_bin_width > 0) ||
            !r.neighbor_box_lo || !r.neighbor_box_hi)
            throw std::runtime_error("invalid device neighbor grid geometry");
        if (!all)
        {
            host_prefix = {0};
            return;
        }
        for (int k = 0; k < 3; ++k)
        {
            grid.lo[k] = r.neighbor_box_lo[k];
            grid.hi[k] = r.neighbor_box_hi[k];
            double extent = grid.hi[k] - grid.lo[k];
            const double count = extent * (1 / r.neighbor_bin_width);
            if (!(extent > 0) || !(count < INT_MAX))
                throw std::runtime_error("invalid LAMMPS neighbor bin extent");
            grid.global[k] = std::max(1, int(count));
            grid.inverse[k] = 1 / (extent / grid.global[k]);
            const double reach = std::ceil(std::sqrt(cutsq) * grid.inverse[k]);
            if (!(reach < INT_MAX))
                throw std::runtime_error("device neighbor stencil exceeds int");
            grid.span[k] = int(reach);
        }
        size_t cells = 1;
        {
            int bounds[] = {INT_MAX, INT_MAX, INT_MAX, INT_MIN, INT_MIN, INT_MIN, 0};
            Buffer<int> scratch(budget);
            scratch.resize(7);
            check(gpuMemcpy(scratch.data, bounds, sizeof(bounds), gpuMemcpyHostToDevice));
            occupied_bounds<<<std::min(256, (all + 127) / 128), 128>>>(grid, device_x, all,
                                                                       scratch.data);
            check(gpuGetLastError());
            check(gpuMemcpy(bounds, scratch.data, sizeof(bounds), gpuMemcpyDeviceToHost));
            if (bounds[6])
                throw std::runtime_error("invalid device neighbor coordinate or bin index");
            for (int k = 0; k < 3; ++k)
            {
                const auto dim = static_cast<size_t>(1LL + bounds[k + 3] - bounds[k]);
                // A sparse key is a coordinate triple, so no product of extents is needed.
                cells = dim > INT_MAX / cells ? size_t(INT_MAX) + 1 : cells * dim;
                grid.dims[k] = dim <= INT_MAX ? int(dim) : 0;
                grid.lower[k] = bounds[k];
                grid.upper[k] = bounds[k + 3];
            }
        }
        snapshot.resize(size_t(all) * 3);
        check(gpuMemcpy(snapshot.data, device_x, snapshot.size * sizeof(double),
                        gpuMemcpyDeviceToDevice));
        identity.resize(all);
        order.resize(all);
        {
            Buffer<int> keys(budget), sorted(budget);
            keys.resize(all);
            sorted.resize(all);
            size_t temp = 0;
            int bits = 1;
            while ((size_t{1} << bits) < cells)
                ++bits;
            check(primitives::DeviceRadixSort::SortPairs(nullptr, temp, keys.data, sorted.data,
                                                         identity.data, order.data, all, 0, bits));
            const size_t available = budget.limit - budget.bytes;
            const size_t sparse_bytes = size_t(all) * (sizeof(int3) + sizeof(int)) + sizeof(int);
            if (cells <= INT_MAX && cells * sizeof(int2) <= sparse_bytes && temp <= available &&
                cells * sizeof(int2) <= available - temp)
            {
                ranges.resize(cells);
                check(gpuMemset(ranges.data, 0, cells * sizeof(int2)));
                assign_cells<<<(all + 127) / 128, 128>>>(grid, all, snapshot.data, keys.data,
                                                         identity.data);
                check(gpuGetLastError());
                Buffer<unsigned char> scratch(budget);
                scratch.resize(temp);
                check(primitives::DeviceRadixSort::SortPairs(scratch.data, temp, keys.data,
                                                             sorted.data, identity.data, order.data,
                                                             all, 0, bits));
                cell_ranges<<<(all + 127) / 128, 128>>>(all, sorted.data, ranges.data);
                check(gpuGetLastError());
            }
            else
                build_sparse(keys, sorted);
        }
        prefix.resize(size_t(n) + 1);
        check(gpuMemset(prefix.data, 0, sizeof(Offset)));
        if (n)
        {
            launch_rows<false>(0, n, nullptr, nullptr);
        }
        size_t temp = 0;
        check(primitives::DeviceScan::InclusiveSum(nullptr, temp, prefix.data, prefix.data, n + 1));
        Buffer<unsigned char> scratch(budget);
        scratch.resize(temp);
        check(primitives::DeviceScan::InclusiveSum(scratch.data, temp, prefix.data, prefix.data,
                                                   n + 1));
        check(gpuMemcpy(&edge_count, prefix.data + n, sizeof(Offset), gpuMemcpyDeviceToHost));
    }

    void build_sparse(Buffer<int> &keys, Buffer<int> &sorted)
    {
        const int blocks = (total + 127) / 128;
        // Three stable, signed radix passes preserve local-index order in each cell.
        // Full coordinates also work when their flattened index would exceed 64 bits.
        {
            Buffer<int> intermediate(budget);
            intermediate.resize(total);
            size_t temp = 0;
            check(primitives::DeviceRadixSort::SortPairs(nullptr, temp, keys.data, sorted.data,
                                                         identity.data, order.data, total));
            Buffer<unsigned char> scratch(budget);
            scratch.resize(temp);
            for (int axis = 0; axis < 3; ++axis)
            {
                const int *input =
                    axis == 0 ? identity.data : (axis == 1 ? order.data : intermediate.data);
                int *output = axis == 1 ? intermediate.data : order.data;
                axis_keys<<<blocks, 128>>>(grid, snapshot.data, total, axis, input, identity.data,
                                           keys.data);
                check(gpuGetLastError());
                check(primitives::DeviceRadixSort::SortPairs(scratch.data, temp, keys.data,
                                                             sorted.data, input, output, total));
            }
        }
        occupied_cells<false>
            <<<blocks, 128>>>(grid, snapshot.data, order.data, total, keys.data, nullptr, nullptr);
        check(gpuGetLastError());
        {
            size_t temp = 0;
            check(primitives::DeviceScan::InclusiveSum(nullptr, temp, keys.data, keys.data, total));
            Buffer<unsigned char> scratch(budget);
            scratch.resize(temp);
            check(primitives::DeviceScan::InclusiveSum(scratch.data, temp, keys.data, keys.data,
                                                       total));
        }
        int count;
        check(gpuMemcpy(&count, keys.data + total - 1, sizeof(count), gpuMemcpyDeviceToHost));
        sorted.clear();
        occupied.resize(count);
        starts.resize(size_t(count) + 1);
        occupied_cells<true><<<blocks, 128>>>(grid, snapshot.data, order.data, total, keys.data,
                                              occupied.data, starts.data);
        check(gpuGetLastError());
    }

    template <bool Fill> void launch_rows(int first, int n, int *row_offsets, int *row_edges)
    {
        const int blocks = (n + 3) / 4;
        if (occupied.size)
            rows<Fill><<<blocks, 128>>>(grid, snapshot.data, order.data,
                                        SparseBins{occupied.data, starts.data, int(occupied.size)},
                                        cutsq, first, n, prefix.data, row_offsets, row_edges);
        else
            rows<Fill><<<blocks, 128>>>(grid, snapshot.data, order.data, DenseBins{ranges.data},
                                        cutsq, first, n, prefix.data, row_offsets, row_edges);
        check(gpuGetLastError());
    }

    void fill(int first, int n, bool wide = false)
    {
        if (n)
            launch_rows<true>(first, n, wide ? nullptr : offsets.data, edges.data);
    }

    // Test oracle: download one chunk, retaining multiplicities and local image IDs.
    void verify(int first, int n, const int *device_offsets, const int *device_edges,
                const MTPGpuComputeRequest &r)
    {
        std::vector<int> off(n + 1);
        check(
            gpuMemcpy(off.data(), device_offsets, off.size() * sizeof(int), gpuMemcpyDeviceToHost));
        std::vector<int> indices(off.back() - off.front());
        if (!indices.empty())
            check(gpuMemcpy(indices.data(), device_edges + off.front(),
                            indices.size() * sizeof(int), gpuMemcpyDeviceToHost));
        for (int row = 0; row < n; ++row)
        {
            int i = first + row;
            std::vector<int> expected;
            for (int j = 0; j < r.numneigh[i]; ++j)
                expected.push_back(r.firstneigh[i][j] & r.neighbor_index_mask);
            auto begin = indices.begin() + (off[row] - off.front());
            auto end = begin + (off[row + 1] - off[row]);
            std::sort(begin, end);
            std::sort(expected.begin(), expected.end());
            if (!std::equal(begin, end, expected.begin(), expected.end()))
                throw std::runtime_error("device neighbor mismatch at local atom " +
                                         std::to_string(i));
        }
    }

    void read_prefix()
    {
        if (host_prefix.empty())
        {
            host_prefix.resize(size_t(owned) + 1);
            check(gpuMemcpy(host_prefix.data(), prefix.data, host_prefix.size() * sizeof(Offset),
                            gpuMemcpyDeviceToHost));
        }
    }

    void block(int first, int n, const int *&block_offsets, const int *&block_edges)
    {
        block_offsets = offsets.data;
        block_edges = edges.data;
        if (mode == MTPNeighborMode::Tiled)
            fill(first, n);
        else if (edge_count > INT_MAX)
        {
            rebase_offsets<<<(n + 128) / 128, 128>>>(prefix.data + first, n, offsets.data);
            check(gpuGetLastError());
            block_edges += host_prefix[first];
        }
        else
            block_offsets += first;
    }

    void plan(MTPNeighborMode requested, int max_centers, size_t per_center)
    {
        const size_t base = budget.bytes - (offsets.size + edges.size) * sizeof(int);
        const bool wide = edge_count > INT_MAX;
        if (wide && host_prefix.empty())
        {
            read_prefix();
            wide_chunk_limit = max_kernel_centers(host_prefix);
        }
        const size_t one = owned ? per_center : 0;
        const size_t resident_fixed = base + size_t(edge_count) * sizeof(int);
        const int minimum_offsets = wide ? std::min(owned, 1) : owned;
        const size_t resident = resident_fixed + (size_t(minimum_offsets) + 1) * sizeof(int) + one;
        if (requested != MTPNeighborMode::Resident && mode == MTPNeighborMode::Tiled && chunk &&
            chunk <= max_centers && budget.bytes + size_t(chunk) * per_center <= budget.limit)
            return;
        if (requested != MTPNeighborMode::Tiled && resident <= budget.limit)
        {
            try
            {
                chunk = max_centers;
                if (wide)
                    chunk = static_cast<int>(
                        std::min<size_t>(std::min(chunk, wide_chunk_limit),
                                         (budget.limit - resident_fixed - sizeof(int)) /
                                             (sizeof(int) + per_center)));
                offsets.resize(size_t(wide ? chunk : owned) + 1);
                edges.resize(edge_count);
                if (!filled)
                    fill(0, owned, wide);
                filled = true;
                mode = MTPNeighborMode::Resident;
                return;
            }
            catch (const AllocationFailure &)
            {
                if (requested != MTPNeighborMode::Auto)
                    throw;
                gpuGetLastError();
                offsets.clear();
                edges.clear();
            }
        }
        if (requested == MTPNeighborMode::Resident)
            budget.require(resident);
        mode = MTPNeighborMode::Tiled;
        filled = false;
        read_prefix();
        for (;;)
        {
            const Tile tile = plan_tile(host_prefix, max_centers, base, budget.limit, per_center);
            chunk = tile.centers;
            try
            {
                if (edges.size > tile.edges)
                    edges.clear();
                offsets.resize(size_t(chunk) + 1);
                edges.resize(tile.edges);
                return;
            }
            catch (const AllocationFailure &)
            {
                edges.clear();
                offsets.clear();
                gpuGetLastError();
                if (chunk <= 1)
                {
                    size_t free = 0, total_bytes = 0;
                    check(gpuMemGetInfo(&free, &total_bytes));
                    throw AllocationFailure(
                        "device neighbor row allocation requires " +
                        std::to_string((tile.edges + 2) * sizeof(int) + per_center) +
                        " bytes, available " + std::to_string(free));
                }
                max_centers = chunk / 2;
            }
        }
    }
};
} // namespace MLIPCore::GpuDirect::Neighbors
