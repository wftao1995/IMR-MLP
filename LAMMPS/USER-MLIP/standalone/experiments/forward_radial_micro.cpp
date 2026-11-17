// Kernel screen only: synthetic geometry, real radial coefficients/basic indices.
// Full-step adoption requires run_mtp_ablation and independent confirmation.
#include "mtp_neighbor_cpu.h"
#include "kernel.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

struct Basis
{
    double min_dist, max_dist, inverse_range, scaling;
};

constexpr int M = MLIPOptLab::neighbor_radial_count;
constexpr int D = MLIPOptLab::neighbor_degree_count;
constexpr int B = MLIPOptLab::forward_basic_count;
using Layout = MLIPOptNeighborCPU::Layout<M, D>;
volatile double sink;

template <int W> struct Fixture
{
    static constexpr int tiles = 7, stride = (M + 7) / 8 * 8;
    Basis basis;
    std::vector<double> original, packed, polynomial;
    double r[tiles][3 * W], radius[tiles][W];
    std::vector<double> cache;
    const Basis *bases[W];
    const double *coefficients[3][tiles][W];
    double moment[B], partial[B * W];

    Fixture(Basis b, const std::vector<double> &c, int pairs)
        : basis(b), original(c), packed(pairs * 8 * stride), polynomial(pairs * 8 * stride),
          cache(tiles * Layout::fields * W)
    {
        for (int pair = 0; pair < pairs; ++pair)
        {
            MLIPOptNeighborCPU::pack_radial<1>(original.data() + pair * 8 * M, M,
                                               packed.data() + pair * 8 * stride);
            MLIPOptNeighborCPU::pack_radial<2>(original.data() + pair * 8 * M, M,
                                               polynomial.data() + pair * 8 * stride);
        }
        for (int lane = 0; lane < W; ++lane)
            bases[lane] = &basis;
        for (int tile = 0; tile < tiles; ++tile)
            for (int lane = 0; lane < W; ++lane)
            {
                const int j = tile * W + lane, pair = (j * 7 + j / 3) % pairs;
                const double q = (j + .5) / (tiles * W),
                             rr = b.min_dist + (b.max_dist - b.min_dist) * q;
                // Include differing directions and both ends of the normalized interval.
                const double x = std::cos(j * .71), y = std::sin(j * .71),
                             z = .3 * std::sin(j * 1.3);
                const double scale = rr / std::sqrt(x * x + y * y + z * z);
                r[tile][lane] = x * scale;
                r[tile][W + lane] = y * scale;
                r[tile][2 * W + lane] = z * scale;
                radius[tile][lane] = rr;
                coefficients[0][tile][lane] = original.data() + pair * 8 * M;
                coefficients[1][tile][lane] = packed.data() + pair * 8 * stride;
                coefficients[2][tile][lane] = polynomial.data() + pair * 8 * stride;
            }
    }

    template <int Kernel, bool Accumulate> void execute()
    {
        std::fill_n(moment, B, 0.0);
        for (int tile = 0; tile < tiles; ++tile)
        {
            MLIPOptNeighborCPU::evaluate<W, M, D, Kernel>(bases, coefficients[Kernel][tile],
                                                          r[tile], radius[tile],
                                                          cache.data() + tile * Layout::fields * W);
            if constexpr (Accumulate)
            {
                if (tile == 0)
                    MLIPOptLab::forward_accumulate<W, true>(
                        cache.data() + tile * Layout::fields * W, partial);
                else
                    MLIPOptLab::forward_accumulate<W, false>(
                        cache.data() + tile * Layout::fields * W, partial);
            }
            else
                MLIPOptLab::forward_block<W>(cache.data() + tile * Layout::fields * W, moment);
        }
        if constexpr (Accumulate)
            MLIPOptLab::forward_finish<W>(partial, moment);
        sink = moment[0] + cache[(tiles - 1) * Layout::fields * W + W];
    }

    void run(int variant)
    {
        switch (variant)
        {
        case 0:
            execute<0, false>();
            break;
        case 1:
            execute<1, false>();
            break;
        case 2:
            execute<2, false>();
            break;
        case 3:
            execute<0, true>();
            break;
        case 4:
            execute<1, true>();
            break;
        case 5:
            execute<2, true>();
            break;
        }
    }
};

template <int W> void bench(Basis b, const std::vector<double> &c, int pairs)
{
    Fixture<W> f(b, c, pairs);
    f.run(0);
    const std::vector<double> expected(f.moment, f.moment + B);
    const auto expected_cache = f.cache;
    double errors[6] = {}, cache_errors[6] = {};
    for (int v = 1; v < 6; ++v)
    {
        f.run(v);
        for (int i = 0; i < B; ++i)
        {
            if (!std::isfinite(f.moment[i]))
                throw std::runtime_error("nonfinite moment");
            errors[v] = std::max(errors[v],
                                 std::abs(f.moment[i] - expected[i]) / (1 + std::abs(expected[i])));
        }
        const double *cache = f.cache.data();
        for (std::size_t i = 0; i < expected_cache.size(); ++i)
        {
            if (!std::isfinite(cache[i]))
                throw std::runtime_error("nonfinite radial value");
            cache_errors[v] = std::max(cache_errors[v], std::abs(cache[i] - expected_cache[i]) /
                                                            (1 + std::abs(expected_cache[i])));
        }
        if (!std::isfinite(errors[v]) || errors[v] > 1e-11 || cache_errors[v] > 1e-11)
            throw std::runtime_error("kernel numerical difference exceeds screening limit");
    }
    for (int repeat = 0; repeat < 5; ++repeat)
        for (int k = 0; k < 6; ++k)
        {
            const int variant = (repeat + k) % 6;
            for (int j = 0; j < 100; ++j)
                f.run(variant);
            const auto start = std::chrono::steady_clock::now();
            for (int j = 0; j < 10000; ++j)
                f.run(variant);
            const double seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() /
                10000;
            std::cout << std::setprecision(12) << "{\"width\":" << W << ",\"variant\":" << variant
                      << ",\"repeat\":" << repeat << ",\"seconds\":" << seconds
                      << ",\"moment_scaled_error\":" << errors[variant]
                      << ",\"cache_scaled_error\":" << cache_errors[variant] << "}\n";
        }
}

int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    std::ifstream in(argv[1]);
    int channels, pairs;
    Basis b;
    in >> channels >> pairs >> b.min_dist >> b.max_dist >> b.scaling;
    if (channels != M || pairs < 1 || pairs > 1024)
        return 3;
    b.inverse_range = 1 / (b.max_dist - b.min_dist);
    std::vector<double> c(pairs * M * 8);
    for (auto &v : c)
        in >> v;
    if (!in)
        return 4;
    bench<4>(b, c, pairs);
    bench<8>(b, c, pairs);
}
