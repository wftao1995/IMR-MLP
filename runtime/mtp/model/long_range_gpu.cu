#include "long_range_gpu.h"
#include "device_budget.h"
#include "../gpu-direct/gpu_runtime.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>

namespace MLIPCore::Family
{
namespace
{
using namespace MLIPCore::GpuDirect::Runtime;
constexpr int threads = 128;

void check(gpuError_t error)
{
    if (error != gpuSuccess)
        throw std::runtime_error(std::string("Native long-range GPU: ") + gpuGetErrorString(error));
}

void completed()
{
    check(gpuGetLastError());
    check(gpuStreamSynchronize(nullptr));
}

template <class T> struct Buffer
{
    T *data = nullptr;
    const DeviceBudget *budget = nullptr;

    std::size_t bytes() const
    {
        return capacity * sizeof(T);
    }

    std::size_t capacity = 0;

    ~Buffer()
    {
        if (data)
            gpuFree(data);
    }

    void resize(std::size_t count)
    {
        if (count <= capacity)
            return;
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::runtime_error("Native long-range GPU allocation size overflow");
        if (budget)
            budget->grow(bytes(), count * sizeof(T));
        if (budget && budget->limit && data)
        {
            check(gpuFree(data));
            data = nullptr;
            capacity = 0;
        }
        T *next = nullptr;
        check(gpuMalloc(reinterpret_cast<void **>(&next), count * sizeof(T)));
        if (data)
            gpuFree(data);
        data = next;
        capacity = count;
    }

    void upload(const T *source, std::size_t count)
    {
        resize(count);
        if (count)
            check(gpuMemcpy(data, source, count * sizeof(T), gpuMemcpyHostToDevice));
    }

    void download(T *target, std::size_t count) const
    {
        if (count)
            check(gpuMemcpy(target, data, count * sizeof(T), gpuMemcpyDeviceToHost));
    }

    void zero(std::size_t count)
    {
        resize(count);
        if (count)
            check(gpuMemset(data, 0, count * sizeof(T)));
    }
};

struct View
{
    int n, nk;
    const double *x, *q, *wave, *sf;
    double *e, *f, *w, *phi;
};

template <int Count> __device__ void reduce(double (&value)[Count], double *shared)
{
    const int t = threadIdx.x;
#pragma unroll
    for (int d = 0; d < Count; ++d)
        shared[d * threads + t] = value[d];
    __syncthreads();
    for (int stride = threads / 2; stride; stride /= 2)
    {
        if (t < stride)
        {
#pragma unroll
            for (int d = 0; d < Count; ++d)
                shared[d * threads + t] += shared[d * threads + t + stride];
        }
        __syncthreads();
    }
#pragma unroll
    for (int d = 0; d < Count; ++d)
        value[d] = shared[d * threads];
    __syncthreads();
}

// Transpose only O(N*channels) latent storage; no atom-by-wave cache.
__global__ void channel_values_kernel(int n, int channels, const double *source, double *target)
{
    const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < std::size_t(n) * channels)
    {
        const int c = index / n, i = index % n;
        target[index] = source[std::size_t(i) * channels + c];
    }
}

// Eight channels share each trigonometric evaluation; scratch is O(channels*K),
// independent of the product of the atom and wave counts.
template <int Tile> __global__ void channel_structure_kernel(View v, int channels, double *output)
{
    __shared__ double shared[2 * Tile * threads];
    const int k = blockIdx.x;
    const double *wave = v.wave + 3 * k;
    for (int begin = 0; begin < channels; begin += Tile)
    {
        double sum[2 * Tile] = {};
        for (int i = threadIdx.x; i < v.n; i += threads)
        {
            double sn, cs;
            sincos(wave[0] * v.x[3 * i] + wave[1] * v.x[3 * i + 1] + wave[2] * v.x[3 * i + 2], &sn,
                   &cs);
#pragma unroll
            for (int c = 0; c < Tile; ++c)
                if (begin + c < channels)
                {
                    double q = v.q[std::size_t(begin + c) * v.n + i];
                    sum[2 * c] += q * cs;
                    sum[2 * c + 1] += q * sn;
                }
        }
        reduce(sum, shared);
        if (threadIdx.x == 0)
        {
#pragma unroll
            for (int c = 0; c < Tile; ++c)
                if (begin + c < channels)
                {
                    output[2 * std::size_t(begin + c) * v.nk + k] = sum[2 * c];
                    output[(2 * std::size_t(begin + c) + 1) * v.nk + k] = sum[2 * c + 1];
                }
        }
    }
}

template <int Tile, bool ForceOnly>
__global__ void channel_reciprocal_kernel(View v, int channels, const double *kernels,
                                          const double *self, double prefactor)
{
    constexpr int outputs = ForceOnly ? 3 : 10;
    __shared__ double shared[(outputs + Tile) * threads];
    const int i = blockIdx.x, begin = blockIdx.y * Tile;
    double sum[outputs + Tile] = {};
    for (int k = threadIdx.x; k < v.nk; k += threads)
    {
        const double *wave = v.wave + 3 * k;
        double sn, cs;
        sincos(wave[0] * v.x[3 * i] + wave[1] * v.x[3 * i + 1] + wave[2] * v.x[3 * i + 2], &sn,
               &cs);
        double energy = 0., force = 0., virial = 0.;
#pragma unroll
        for (int lane = 0; lane < Tile; ++lane)
            if (begin + lane < channels)
            {
                const int c = begin + lane;
                const auto kc = 2 * std::size_t(c) * v.nk + k, ic = std::size_t(c) * v.n + i;
                const double q = v.q[ic], h = kernels[kc];
                const double re = cs * v.sf[kc] + sn * v.sf[kc + v.nk],
                             im = sn * v.sf[kc] - cs * v.sf[kc + v.nk];
                force += 2 * prefactor * h * q * im;
                sum[outputs + lane] += 2 * prefactor * h * re;
                if constexpr (!ForceOnly)
                {
                    energy += prefactor * h * q * re;
                    virial += 2 * prefactor * kernels[kc + v.nk] * q * re;
                }
            }
        if constexpr (ForceOnly)
        {
            for (int d = 0; d < 3; ++d)
                sum[d] += force * wave[d];
        }
        else
        {
            sum[0] += energy;
            for (int d = 0; d < 3; ++d)
            {
                sum[1 + d] += force * wave[d];
                sum[4 + d] += energy + virial * wave[d] * wave[d];
            }
            sum[7] += virial * wave[0] * wave[1];
            sum[8] += virial * wave[0] * wave[2];
            sum[9] += virial * wave[1] * wave[2];
        }
    }
    reduce(sum, shared);
    if (threadIdx.x == 0)
    {
#pragma unroll
        for (int lane = 0; lane < Tile; ++lane)
            if (begin + lane < channels)
            {
                int c = begin + lane;
                auto ic = std::size_t(i) * channels + c;
                const double q = v.q[std::size_t(c) * v.n + i];
                if constexpr (!ForceOnly)
                    sum[0] -= .5 * self[c] * q * q;
                v.phi[ic] += sum[outputs + lane] - self[c] * q;
            }
        constexpr int offset = ForceOnly ? 0 : 1;
        if (channels <= Tile)
        {
            for (int d = 0; d < 3; ++d)
                v.f[3 * i + d] += sum[offset + d];
            if constexpr (!ForceOnly)
            {
                v.e[i] += sum[0];
                for (int d = 0; d < 6; ++d)
                    v.w[6 * i + d] += sum[4 + d];
            }
        }
        else
        {
            for (int d = 0; d < 3; ++d)
                atomicAdd(v.f + 3 * i + d, sum[offset + d]);
            if constexpr (!ForceOnly)
            {
                atomicAdd(v.e + i, sum[0]);
                for (int d = 0; d < 6; ++d)
                    atomicAdd(v.w + 6 * i + d, sum[4 + d]);
            }
        }
    }
}

template <bool ForceOnly>
void launch_channels(View view, int channels, const double *kernels, const double *self,
                     double prefactor, int tile)
{
    if (tile == 1)
        channel_reciprocal_kernel<1, ForceOnly>
            <<<dim3(view.n, channels), threads>>>(view, channels, kernels, self, prefactor);
    else if (channels == 2)
        channel_reciprocal_kernel<2, ForceOnly>
            <<<view.n, threads>>>(view, channels, kernels, self, prefactor);
    else if (channels <= 4)
        channel_reciprocal_kernel<4, ForceOnly>
            <<<view.n, threads>>>(view, channels, kernels, self, prefactor);
    else
        channel_reciprocal_kernel<8, ForceOnly><<<dim3(view.n, (channels + 7) / 8), threads>>>(
            view, channels, kernels, self, prefactor);
}

} // namespace

struct LongRangeGpu::State
{
    int device, n = 0, nk = 0, channels = 1;
    bool force_only = false;
    std::size_t l2_bytes = 0;
    std::vector<double> channel_coefficients;
    const double *borrowed_x = nullptr, *borrowed_q = nullptr;
    Buffer<double> channel_q, wave, sf, e, f, w, phi, kernels, self;

    explicit State(int selected) : device(selected)
    {
        check(gpuSetDevice(device));
        gpuDeviceProp property{};
        check(gpuGetDeviceProperties(&property, device));
        l2_bytes = std::max(0, property.l2CacheSize);
    }

    int tile() const
    {
        // A wide channel tile can exceed the shared cache on small-cache DCUs.
        // In that regime stream one coalesced channel at a time, still resident.
        const std::size_t working = std::size_t(nk) * (3 + 4ull * channels) * sizeof(double);
        if (channels > 4 && l2_bytes && working > l2_bytes * 3 / 4)
            return 1;
        return channels == 1 ? 1 : channels == 2 ? 2 : channels <= 4 ? 4 : 8;
    }

    View channel_view()
    {
        auto v = view();
        v.q = channel_q.data;
        return v;
    }

    ~State()
    {
        gpuSetDevice(device);
    }

    void activate()
    {
        check(gpuSetDevice(device));
    }

    View view()
    {
        return {n,
                nk,
                borrowed_x,
                borrowed_q,
                wave.data,
                sf.data,
                e.data,
                f.data,
                w.data,
                phi.data};
    }

};

LongRangeGpu::LongRangeGpu(int device) : state_(std::make_unique<State>(device)) {}

LongRangeGpu::~LongRangeGpu() = default;

void LongRangeGpu::set_outputs(bool energy, bool virial)
{
    state_->force_only = !energy && !virial;
}

void LongRangeGpu::set_budget(const DeviceBudget *b)
{
    auto &s = *state_;
    s.channel_q.budget = s.wave.budget = s.sf.budget = s.e.budget = s.f.budget =
        s.w.budget = s.phi.budget = s.kernels.budget = s.self.budget = b;
}

std::size_t LongRangeGpu::allocated_bytes() const
{
    const auto &s = *state_;
    return s.channel_q.bytes() + s.wave.bytes() + s.sf.bytes() + s.e.bytes() + s.f.bytes() +
           s.w.bytes() + s.phi.bytes() + s.kernels.bytes() + s.self.bytes();
}

void LongRangeGpu::device_atoms(int owned, int total, const double *positions,
                                const double *charges, int channels)
{
    auto &s = *state_;
    s.activate();
    s.n = owned;
    s.channels = channels;
    if (owned < 0 || total < owned || channels < 1)
        throw std::runtime_error("invalid device long-range dimensions");
    s.borrowed_x = positions;
    s.borrowed_q = charges;
    s.e.zero(owned);
    s.f.zero(std::size_t(owned) * 3);
    s.w.zero(std::size_t(owned) * 6);
    s.phi.zero(std::size_t(owned) * channels);
}

LongRangeGpu::DeviceOutput LongRangeGpu::device_outputs()
{
    auto &s = *state_;
    return {s.e.data, s.f.data, s.w.data, s.phi.data};
}

void LongRangeGpu::channel_waves(int count, int channels, const double *waves,
                                 const double *kernels, const double *self)
{
    auto &s = *state_;
    s.activate();
    s.nk = count;
    s.wave.upload(waves, std::size_t(count) * 3);
    s.channels = channels;
    s.channel_coefficients.resize(2ull * count * channels);
    for (int c = 0; c < channels; ++c)
        for (int k = 0; k < count; ++k)
            for (int component = 0; component < 2; ++component)
                s.channel_coefficients[(2ull * c + component) * count + k] =
                    kernels[2ull * (std::size_t(k) * channels + c) + component];
    s.kernels.upload(s.channel_coefficients.data(), s.channel_coefficients.size());
    s.self.upload(self, channels);
    s.sf.resize(2ull * count * channels);
}

void LongRangeGpu::channel_structure(double *output)
{
    auto &s = *state_;
    s.activate();
    s.channel_q.resize(std::size_t(s.n) * s.channels);
    if (s.n)
        channel_values_kernel<<<(std::size_t(s.n) * s.channels + 127) / 128, 128>>>(
            s.n, s.channels, s.view().q, s.channel_q.data);
    if (s.nk)
    {
        if (s.tile() == 1)
            channel_structure_kernel<1><<<s.nk, threads>>>(s.channel_view(), s.channels, s.sf.data);
        else if (s.channels == 2)
            channel_structure_kernel<2><<<s.nk, threads>>>(s.channel_view(), s.channels, s.sf.data);
        else if (s.channels <= 4)
            channel_structure_kernel<4><<<s.nk, threads>>>(s.channel_view(), s.channels, s.sf.data);
        else
            channel_structure_kernel<8><<<s.nk, threads>>>(s.channel_view(), s.channels, s.sf.data);
        completed();
        if (output)
            s.sf.download(output, 2ull * s.nk * s.channels);
    }
}

void LongRangeGpu::channel_reciprocal(const double *global, double prefactor)
{
    auto &s = *state_;
    s.activate();
    if (global)
        s.sf.upload(global, 2ull * s.nk * s.channels);
    if (s.n)
    {
        if (s.force_only)
            launch_channels<true>(s.channel_view(), s.channels, s.kernels.data, s.self.data,
                                  prefactor, s.tile());
        else
            launch_channels<false>(s.channel_view(), s.channels, s.kernels.data, s.self.data,
                                   prefactor, s.tile());
        completed();
    }
}

} // namespace MLIPCore::Family
