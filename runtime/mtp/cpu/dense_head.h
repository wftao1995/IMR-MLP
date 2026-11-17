#pragma once
#include <algorithm>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define MTP_DENSE_X86 1
#endif

namespace MLIPCore::Cpu::DenseHead
{
// Column-major input-by-hidden weights. These small GEMV kernels use FP64
// throughout and require neither an external BLAS nor architecture-wide flags.
inline void forward_scalar(const double *a, const double *x, const double *bias, double *y,
                           int inputs, int hidden)
{
    for (int h = 0; h < hidden; ++h)
    {
        double value = bias[h];
#pragma omp simd reduction(+ : value)
        for (int p = 0; p < inputs; ++p)
            value += a[h * inputs + p] * x[p];
        y[h] = value;
    }
}

inline void reverse_scalar(const double *a, const double *x, double *y, int inputs, int hidden)
{
    std::fill_n(y, inputs, 0.);
    for (int h = 0; h < hidden; ++h)
    {
        const double value = x[h];
#pragma omp simd
        for (int p = 0; p < inputs; ++p)
            y[p] += a[h * inputs + p] * value;
    }
}
#ifdef MTP_DENSE_X86
__attribute__((target("avx2,fma"))) inline double sum256(__m256d v)
{
    const __m128d pair = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
}

// Four output accumulators amortize each input load in the forward pass.
// Reverse tiles write each input adjoint once instead of streaming it once
// for every hidden neuron.
#define MTP_DENSE_KERNEL(SUFFIX, ATTRIBUTE, VECTOR, WIDTH, ZERO, LOAD, STORE, BROADCAST, FMA, SUM) \
    __attribute__((target(ATTRIBUTE))) inline void forward_##SUFFIX(                               \
        const double *a, const double *x, const double *bias, double *y, int inputs, int hidden)   \
    {                                                                                              \
        int h = 0;                                                                                 \
        for (; h + 4 <= hidden; h += 4)                                                            \
        {                                                                                          \
            VECTOR s0 = ZERO(), s1 = ZERO(), s2 = ZERO(), s3 = ZERO();                             \
            int p = 0;                                                                             \
            for (; p + WIDTH <= inputs; p += WIDTH)                                                \
            {                                                                                      \
                const VECTOR v = LOAD(x + p);                                                      \
                s0 = FMA(LOAD(a + h * inputs + p), v, s0);                                         \
                s1 = FMA(LOAD(a + (h + 1) * inputs + p), v, s1);                                   \
                s2 = FMA(LOAD(a + (h + 2) * inputs + p), v, s2);                                   \
                s3 = FMA(LOAD(a + (h + 3) * inputs + p), v, s3);                                   \
            }                                                                                      \
            double b0 = bias[h] + SUM(s0), b1 = bias[h + 1] + SUM(s1), b2 = bias[h + 2] + SUM(s2), \
                   b3 = bias[h + 3] + SUM(s3);                                                     \
            for (; p < inputs; ++p)                                                                \
            {                                                                                      \
                const double v = x[p];                                                             \
                b0 += a[h * inputs + p] * v;                                                       \
                b1 += a[(h + 1) * inputs + p] * v;                                                 \
                b2 += a[(h + 2) * inputs + p] * v;                                                 \
                b3 += a[(h + 3) * inputs + p] * v;                                                 \
            }                                                                                      \
            y[h] = b0;                                                                             \
            y[h + 1] = b1;                                                                         \
            y[h + 2] = b2;                                                                         \
            y[h + 3] = b3;                                                                         \
        }                                                                                          \
        for (; h < hidden; ++h)                                                                    \
        {                                                                                          \
            VECTOR sum = ZERO();                                                                   \
            int p = 0;                                                                             \
            for (; p + WIDTH <= inputs; p += WIDTH)                                                \
                sum = FMA(LOAD(a + h * inputs + p), LOAD(x + p), sum);                             \
            double value = bias[h] + SUM(sum);                                                     \
            for (; p < inputs; ++p)                                                                \
                value += a[h * inputs + p] * x[p];                                                 \
            y[h] = value;                                                                          \
        }                                                                                          \
    }                                                                                              \
    __attribute__((target(ATTRIBUTE))) inline void reverse_##SUFFIX(                               \
        const double *a, const double *x, double *y, int inputs, int hidden)                       \
    {                                                                                              \
        int p = 0;                                                                                 \
        for (; p + 4 * WIDTH <= inputs; p += 4 * WIDTH)                                            \
        {                                                                                          \
            VECTOR s0 = ZERO(), s1 = ZERO(), s2 = ZERO(), s3 = ZERO();                             \
            for (int h = 0; h < hidden; ++h)                                                       \
            {                                                                                      \
                const VECTOR v = BROADCAST(x[h]);                                                  \
                const double *row = a + h * inputs + p;                                            \
                s0 = FMA(LOAD(row), v, s0);                                                        \
                s1 = FMA(LOAD(row + WIDTH), v, s1);                                                \
                s2 = FMA(LOAD(row + 2 * WIDTH), v, s2);                                            \
                s3 = FMA(LOAD(row + 3 * WIDTH), v, s3);                                            \
            }                                                                                      \
            STORE(y + p, s0);                                                                      \
            STORE(y + p + WIDTH, s1);                                                              \
            STORE(y + p + 2 * WIDTH, s2);                                                          \
            STORE(y + p + 3 * WIDTH, s3);                                                          \
        }                                                                                          \
        for (; p < inputs; ++p)                                                                    \
        {                                                                                          \
            double value = 0.;                                                                     \
            for (int h = 0; h < hidden; ++h)                                                       \
                value += a[h * inputs + p] * x[h];                                                 \
            y[p] = value;                                                                          \
        }                                                                                          \
    }
MTP_DENSE_KERNEL(avx2, "avx2,fma", __m256d, 4, _mm256_setzero_pd, _mm256_loadu_pd, _mm256_storeu_pd,
                 _mm256_set1_pd, _mm256_fmadd_pd, sum256)
MTP_DENSE_KERNEL(avx512, "avx512f,fma", __m512d, 8, _mm512_setzero_pd, _mm512_loadu_pd,
                 _mm512_storeu_pd, _mm512_set1_pd, _mm512_fmadd_pd, _mm512_reduce_add_pd)
#undef MTP_DENSE_KERNEL
#endif
struct Kernels
{
    using Forward = void (*)(const double *, const double *, const double *, double *, int, int);
    using Reverse = void (*)(const double *, const double *, double *, int, int);
    Forward forward = forward_scalar;
    Reverse reverse = reverse_scalar;

    Kernels()
    {
#ifdef MTP_DENSE_X86
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma"))
        {
            forward = forward_avx512;
            reverse = reverse_avx512;
        }
        else if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        {
            forward = forward_avx2;
            reverse = reverse_avx2;
        }
#endif
    }
};

inline void forward(const double *a, const double *x, const double *bias, double *y, int inputs,
                    int hidden)
{
    if (inputs < 32)
    {
        forward_scalar(a, x, bias, y, inputs, hidden);
        return;
    }
    static const Kernels kernels;
    kernels.forward(a, x, bias, y, inputs, hidden);
}

inline void reverse(const double *a, const double *x, double *y, int inputs, int hidden)
{
    if (inputs < 32)
    {
        reverse_scalar(a, x, y, inputs, hidden);
        return;
    }
    static const Kernels kernels;
    kernels.reverse(a, x, y, inputs, hidden);
}
}

#undef MTP_DENSE_X86
