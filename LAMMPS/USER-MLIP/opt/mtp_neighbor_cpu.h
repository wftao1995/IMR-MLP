#pragma once

#include <cstddef>
#include <type_traits>

namespace MLIPOptNeighborCPU
{
// One tile is [field][neighbor]. Coordinate powers retain the scalar convention:
// power 0 is zero and power 1 is one. A shared cache is an array of these tiles.
template <int M, int D> struct Layout
{
    static constexpr int inverse = 2 * M;
    static constexpr int distance = inverse + 1;
    static constexpr int coordinates = distance + D;
    static constexpr int fields = coordinates + 3 * (D + 1);

    static constexpr int coordinate(int axis, int power)
    {
        return coordinates + axis * (D + 1) + power;
    }

    template <int W> static std::size_t offset(int neighbor, int field)
    {
        return static_cast<std::size_t>(neighbor / W) * fields * W + field * W + neighbor % W;
    }
};

struct NoProfile
{
    void operator()(int) const {}
};

// Pack at load time. The channel stride is padded to a full AVX-512 FP64 vector;
// the padding is initialized, but never contributes to a basic moment.
template <int Kernel, int N = 8>
inline void pack_radial(const double *input, int channels, double *output)
{
    static_assert(N > 0 && (Kernel == 1 || Kernel == 2));
    const int stride = (channels + 7) / 8 * 8;
    for (int i = 0; i < N * stride; ++i)
        output[i] = 0;
    if constexpr (Kernel == 1)
    {
        for (int k = 0; k < N; ++k)
            for (int mu = 0; mu < channels; ++mu)
                output[k * stride + mu] = input[mu * N + k];
    }
    else
    {
        // Convert the model coefficients from T_k(x) to powers of normalized x.
        double chebyshev[N][N] = {{1}};
        if constexpr (N > 1)
            chebyshev[1][1] = 1;
        for (int k = 2; k < N; ++k)
            for (int p = 0; p <= k; ++p)
                chebyshev[k][p] = (p ? 2 * chebyshev[k - 1][p - 1] : 0) - chebyshev[k - 2][p];
        for (int p = 0; p < N; ++p)
            for (int mu = 0; mu < channels; ++mu)
                for (int k = p; k < N; ++k)
                    output[p * stride + mu] += input[mu * N + k] * chebyshev[k][p];
    }
}

// Caller has applied the original distance/exclusion checks. This kernel is only
// selected for a matching ordinary RBChebyshev basis, including ordered-pair parameters.
// Kernel 0 consumes the original coefficients; 1 and 2 consume pack_radial output.
template <int W, int M, int D, int Kernel = 0, int N = 8, class Basis, class Mark = NoProfile>
inline void evaluate(const Basis *const *bases, const double *const *coefficients, const double *r,
                     const double *radius, double *block, Mark mark = {})
{
    static_assert(N > 0 && Kernel >= 0 && Kernel <= 2);
    using L = Layout<M, D>;
    alignas(64) double values[N * W], derivatives[N * W], twice_x[W], twice_dx[W];
    if constexpr (Kernel != 2)
    {
#pragma omp simd
        for (int lane = 0; lane < W; ++lane)
        {
            const auto &b = *bases[lane];
            const double inverse_range =
                b.inverse_range != 0 ? b.inverse_range : 1 / (b.max_dist - b.min_dist);
            const double x = (2 * radius[lane] - b.min_dist - b.max_dist) * inverse_range;
            const double dx = 2 * inverse_range;
            const double delta = radius[lane] - b.max_dist;
            const double fc = delta * delta, dfc = 2 * delta;
            values[lane] = b.scaling * fc;
            derivatives[lane] = b.scaling * dfc;
            if constexpr (N > 1)
            {
                values[W + lane] = b.scaling * x * fc;
                derivatives[W + lane] = b.scaling * (dx * fc + x * dfc);
            }
            twice_x[lane] = 2 * x;
            twice_dx[lane] = 2 * dx;
        }
        for (int k = 2; k < N; ++k)
        {
#pragma omp simd
            for (int lane = 0; lane < W; ++lane)
            {
                values[k * W + lane] =
                    twice_x[lane] * values[(k - 1) * W + lane] - values[(k - 2) * W + lane];
                derivatives[k * W + lane] = twice_dx[lane] * values[(k - 1) * W + lane] +
                                            twice_x[lane] * derivatives[(k - 1) * W + lane] -
                                            derivatives[(k - 2) * W + lane];
            }
        }
        mark(1);
    }
    if constexpr (Kernel == 0)
    {
        for (int mu = 0; mu < M; ++mu)
        {
#pragma omp simd
            for (int lane = 0; lane < W; ++lane)
                block[mu * W + lane] = block[(M + mu) * W + lane] = 0.0;
            // Keep each neighbor's coefficient summation order. SIMD is across neighbors.
            for (int k = 0; k < N; ++k)
            {
#pragma omp simd
                for (int lane = 0; lane < W; ++lane)
                {
                    const double coefficient = coefficients[lane][mu * N + k];
                    block[mu * W + lane] += coefficient * values[k * W + lane];
                    block[(M + mu) * W + lane] += coefficient * derivatives[k * W + lane];
                }
            }
        }
    }
    else
    {
        constexpr int stride = (M + 7) / 8 * 8;
        for (int lane = 0; lane < W; ++lane)
        {
            alignas(64) double v[stride] = {}, d[stride] = {};
            const double *c = coefficients[lane];
            if constexpr (Kernel == 1)
            {
                for (int k = 0; k < N; ++k)
                {
#pragma omp simd
                    for (int mu = 0; mu < stride; ++mu)
                    {
                        v[mu] += c[k * stride + mu] * values[k * W + lane];
                        d[mu] += c[k * stride + mu] * derivatives[k * W + lane];
                    }
                }
            }
            else
            {
                const auto &b = *bases[lane];
                const double inv =
                    b.inverse_range != 0 ? b.inverse_range : 1 / (b.max_dist - b.min_dist);
                const double x = (2 * radius[lane] - b.min_dist - b.max_dist) * inv;
                const double dx = 2 * inv;
                const double delta = radius[lane] - b.max_dist;
                const double fc = b.scaling * delta * delta;
                const double dfc = b.scaling * 2 * delta;
#pragma omp simd
                for (int mu = 0; mu < stride; ++mu)
                    v[mu] = c[(N - 1) * stride + mu];
                for (int k = N - 2; k >= 0; --k)
                {
#pragma omp simd
                    for (int mu = 0; mu < stride; ++mu)
                    {
                        d[mu] = d[mu] * x + v[mu];
                        v[mu] = v[mu] * x + c[k * stride + mu];
                    }
                }
#pragma omp simd
                for (int mu = 0; mu < stride; ++mu)
                {
                    d[mu] = dfc * v[mu] + fc * dx * d[mu];
                    v[mu] *= fc;
                }
            }
            for (int mu = 0; mu < M; ++mu)
            {
                block[mu * W + lane] = v[mu];
                block[(M + mu) * W + lane] = d[mu];
            }
        }
    }
    mark(2);
#pragma omp simd
    for (int lane = 0; lane < W; ++lane)
    {
        block[L::inverse * W + lane] = 1.0 / radius[lane];
        block[L::distance * W + lane] = 1.0;
    }
    for (int k = 1; k < D; ++k)
    {
#pragma omp simd
        for (int lane = 0; lane < W; ++lane)
            block[(L::distance + k) * W + lane] =
                block[(L::distance + k - 1) * W + lane] * block[L::inverse * W + lane];
    }
    for (int axis = 0; axis < 3; ++axis)
    {
#pragma omp simd
        for (int lane = 0; lane < W; ++lane)
        {
            block[L::coordinate(axis, 0) * W + lane] = 0;
            block[L::coordinate(axis, 1) * W + lane] = 1;
        }
        for (int k = 2; k <= D; ++k)
        {
#pragma omp simd
            for (int lane = 0; lane < W; ++lane)
                block[L::coordinate(axis, k) * W + lane] =
                    block[L::coordinate(axis, k - 1) * W + lane] * r[axis * W + lane];
        }
    }
    mark(3);
}
} // namespace MLIPOptNeighborCPU
