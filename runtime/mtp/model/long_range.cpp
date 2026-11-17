#include "long_range.h"
#include <algorithm>
#include <cmath>
#include <exception>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace MLIPCore::Family
{
namespace
{
constexpr double pi = 3.141592653589793238462643383279502884;
constexpr double coulomb = 14.3996454784255;

void reset(std::vector<double> &v, std::size_t n)
{
    v.resize(n);
    std::fill(v.begin(), v.end(), 0.);
}

double norm2(const double *v)
{
    return v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
}

double dot(const double *a, const double *b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

int workers(const Frame &f, const LongRangeWorkspace &w, std::size_t columns)
{
#ifdef _OPENMP
    return f.owned >= 64 && std::size_t(f.owned) * columns >= 100000 ? std::max(1, w.threads) : 1;
#else
    return 1;
#endif
}

struct DirectAccumulator
{
    Result &out;
    const Request &requested;
    Request local;
    double energy = 0.;
    std::array<double, 6> virial{};

    DirectAccumulator(Result &out, const Request &r) : out(out), requested(r), local(r)
    {
        local.energy = local.virial = false;
    }

    void site(int i, double value, const Request &)
    {
        out.site(i, value, local);
        if (requested.energy)
            energy += value;
    }

    void direct(int i, double value, const double *force, const double *stress, const Request &)
    {
        out.direct(i, value, force, stress, local);
        if (requested.energy)
            energy += value;
        if (requested.virial)
            for (int d = 0; d < 6; ++d)
                virial[d] += stress[d];
    }
};

template <class Operation>
void parallel_atoms(int count, int threads, Result &out, const Request &req, Operation &&operation)
{
    if (threads == 1)
    {
        operation(0, count, out);
        return;
    }
    std::exception_ptr failure;
#pragma omp parallel num_threads(threads)
    {
        int id = 0, size = 1;
#ifdef _OPENMP
        id = omp_get_thread_num();
        size = omp_get_num_threads();
#endif
        DirectAccumulator local(out, req);
        try
        {
            operation(static_cast<int>(static_cast<long long>(count) * id / size),
                      static_cast<int>(static_cast<long long>(count) * (id + 1) / size), local);
        }
        catch (...)
        {
#pragma omp critical(standalone_long_range_failure)
            {
                if (!failure)
                    failure = std::current_exception();
            }
        }
#pragma omp critical(standalone_long_range_totals)
        {
            out.energy += local.energy;
            for (int d = 0; d < 6; ++d)
                out.virial[d] += local.virial[d];
        }
    }
    if (failure)
        std::rethrow_exception(failure);
}

struct Cell
{
    double volume;
    std::array<double, 9> reciprocal;

    explicit Cell(const Frame &f)
    {
        const auto &a = f.cell;
        volume = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) +
                 a[2] * (a[3] * a[7] - a[4] * a[6]);
        if (!(volume > 1e-12) || !std::isfinite(volume))
            throw std::runtime_error("long-range evaluation requires a finite right-handed cell");
        // Cofactor matrix is inverse(cell)^T. Cell vectors are rows.
        reciprocal = {
            a[4] * a[8] - a[5] * a[7], a[5] * a[6] - a[3] * a[8], a[3] * a[7] - a[4] * a[6],
            a[2] * a[7] - a[1] * a[8], a[0] * a[8] - a[2] * a[6], a[1] * a[6] - a[0] * a[7],
            a[1] * a[5] - a[2] * a[4], a[2] * a[3] - a[0] * a[5], a[0] * a[4] - a[1] * a[3]};
        for (double &v : reciprocal)
        {
            v *= 2 * pi / volume;
            if (!std::isfinite(v))
                throw std::runtime_error("invalid reciprocal cell");
        }
    }
};

void validate(const Frame &f)
{
    if (f.owned < 0 || f.total < f.owned)
        throw std::runtime_error("invalid long-range ownership");
    for (int i = 0; i < f.total; ++i)
        for (int d = 0; d < 3; ++d)
            if (!std::isfinite(f.positions[i][d]))
                throw std::runtime_error("nonfinite atom coordinates");
}

void grid(const Frame &f, const Cell &cell, double cutoff, bool smooth, double taper, bool zero,
          LongRangeWorkspace &w)
{
    if (w.valid && w.cell == f.cell && w.cutoff == cutoff && w.smooth == smooth &&
        w.taper == taper && w.zero == zero)
        return;
    w.valid = false;
    w.waves.clear();
    w.bounds = {0, 0, 0};
    int bound[3];
    for (int a = 0; a < 3; ++a)
    {
        double x = cutoff * std::sqrt(norm2(&f.cell[3 * a])) / (2 * pi);
        if (!std::isfinite(x) || x > 100000)
            throw std::runtime_error("long-range grid exceeds index range");
        bound[a] = std::max(1, int(taper < 0 || smooth ? std::ceil(x) : x));
    }
    if (zero)
        w.waves.push_back({{0., 0., 0.}, 0., 1., 0., 1., {0, 0, 0}});
    for (int a = -bound[0]; a <= bound[0]; ++a)
        for (int b = -bound[1]; b <= bound[1]; ++b)
            for (int c = -bound[2]; c <= bound[2]; ++c)
            {
                if (!(a ? a > 0 : (b ? b > 0 : c > 0)))
                    continue;
                std::array<double, 3> k;
                for (int d = 0; d < 3; ++d)
                    k[d] = a * cell.reciprocal[d] + b * cell.reciprocal[3 + d] +
                           c * cell.reciprocal[6 + d];
                const double k2 = norm2(k.data()), kmag = std::sqrt(k2);
                if (taper < 0 ? k2 > cutoff * cutoff * (1. + 1e-14)
                              : (smooth ? kmag >= cutoff : kmag > cutoff))
                    continue;
                double v = 1., derivative = 0.;
                if (smooth && kmag > (1. - taper) * cutoff)
                {
                    double width = taper * cutoff, x = (kmag - (1. - taper) * cutoff) / width;
                    double x2 = x * x, x3 = x2 * x, x4 = x3 * x, x5 = x4 * x;
                    v = 1. - 10. * x3 + 15. * x4 - 6. * x5;
                    derivative = (-30. * x2 + 60. * x3 - 30. * x4) / (width * 2. * kmag);
                }
                if (v != 0.)
                {
                    w.waves.push_back({k, k2, v, derivative, 2., {a, b, c}});
                    w.bounds[0] = std::max(w.bounds[0], std::abs(a));
                    w.bounds[1] = std::max(w.bounds[1], std::abs(b));
                    w.bounds[2] = std::max(w.bounds[2], std::abs(c));
                }
            }
    w.cell = f.cell;
    w.cutoff = cutoff;
    w.smooth = smooth;
    w.taper = taper;
    w.zero = zero;
    w.valid = true;
}

void structure(const Frame &f, const double *q, int channels, LongRangeWorkspace &w,
               bool recurrence = false)
{
    const Cell cell(f);
    std::array<std::array<double, 3>, 3> reciprocal;
    for (int a = 0; a < 3; ++a)
        for (int d = 0; d < 3; ++d)
            reciprocal[a][d] = cell.reciprocal[3 * a + d];
    w.phases.prepare(
        f.owned, w.bounds, reciprocal,
        [&](int i, int d)
        {
            return f.positions[i][d];
        },
        recurrence);
    const int threads = workers(f, w, w.waves.size());
    reset(w.structure, 2 * w.waves.size() * channels);
    w.cosine.resize(std::size_t(f.owned) * threads);
    w.sine.resize(std::size_t(f.owned) * threads);
#pragma omp parallel for num_threads(threads) schedule(static)
    for (std::size_t k = 0; k < w.waves.size(); ++k)
    {
        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif
        double *cosine = w.cosine.data() + std::size_t(thread) * f.owned,
               *sine = w.sine.data() + std::size_t(thread) * f.owned;
        w.phases.evaluate(w.waves[k].index, w.waves[k].k, cosine, sine);
        for (int c = 0; c < channels; ++c)
        {
            double real = 0., imaginary = 0.;
#pragma omp simd reduction(+ : real, imaginary)
            for (int i = 0; i < f.owned; ++i)
            {
                real += q[i * channels + c] * cosine[i];
                imaginary += q[i * channels + c] * sine[i];
            }
            const auto offset = 2 * (k * channels + c);
            w.structure[offset] = real;
            w.structure[offset + 1] = imaginary;
        }
    }
}

void reduce(const Collectives &c, std::vector<double> &v)
{
    constexpr std::size_t block = 131072;
    for (std::size_t i = 0; i < v.size(); i += block)
        c.allreduce(v.data() + i, std::min(block, v.size() - i));
}

template <class Output>
void add_mode(int i, double energy, double derivative, double force, const double *k,
              const Request &r, Output &out)
{
    double f[3] = {force * k[0], force * k[1], force * k[2]},
           v[6] = {energy + derivative * k[0] * k[0], energy + derivative * k[1] * k[1],
                   energy + derivative * k[2] * k[2], derivative * k[0] * k[1],
                   derivative * k[0] * k[2],          derivative * k[1] * k[2]};
    out.direct(i, energy, f, v, r);
}

} // namespace

double cell_volume(const Frame &f)
{
    return Cell(f).volume;
}

void prepare_les_grid(const LongRange &model, const Frame &f, LongRangeWorkspace &w)
{
    Cell cell(f);
    if (!model.cache)
        w.valid = false;
    grid(f, cell, 2 * pi / model.dl, model.smooth, model.taper, model.include_zero, w);
}

void les_kernel(const LongRange &model, const LongRangeWorkspace::Wave &wave, int c, double &h,
                double &hp)
{
    h = hp = 0.;
    if (model.kernel == LongRange::Kernel::Coulomb)
    {
        h = 4 * pi * coulomb * std::exp(-.5 * model.sigma * model.sigma * wave.k2) / wave.k2;
        hp = h * (-.5 * model.sigma * model.sigma - 1. / wave.k2);
    }
    else
    {
        const int terms = model.weights.size() / model.channels;
        for (int t = c * terms; t < (c + 1) * terms; ++t)
        {
            double inv = std::exp(-2 * model.log_bandwidths[t]),
                   term = model.weights[t] * std::exp(-wave.k2 * inv);
            h += term;
            hp -= inv * term;
        }
    }
    hp = wave.factor * (wave.taper * hp + wave.taper_derivative * h);
    h *= wave.factor * wave.taper;
}

double les_self(const LongRange &model, int c)
{
    if (!model.remove_self)
        return 0.;
    if (model.kernel == LongRange::Kernel::Coulomb)
        return 2 * coulomb / (model.sigma * std::sqrt(2 * pi));
    double self = 0.;
    const int terms = model.weights.size() / model.channels;
    for (int t = c * terms; t < (c + 1) * terms; ++t)
        self += model.weights[t] * std::exp(3 * model.log_bandwidths[t]) / (8 * std::pow(pi, 1.5));
    return self;
}

void evaluate_les(const LongRange &model, const Frame &f, const double *q, const Collectives &calls,
                  const Request &req, Result &out, LongRangeWorkspace &w)
{
    const int channels = model.channels;
    calls.stage(
        [&]
        {
            validate(f);
            if (f.periodic != std::array<int, 3>{1, 1, 1})
                throw std::runtime_error("LES/SOG requires full periodicity");
            if (channels < 1)
                throw std::runtime_error("invalid latent channel count");
            for (int i = 0; i < f.owned * channels; ++i)
                if (!std::isfinite(q[i]))
                    throw std::runtime_error("nonfinite latent value");
            reset(w.response, std::size_t(f.owned) * channels);
            prepare_les_grid(model, f, w);
            structure(f, q, channels, w, model.recurrence);
        });
    reduce(calls, w.structure);
    calls.stage(
        [&]
        {
            const double prefactor = .5 / Cell(f).volume;
            parallel_atoms(
                f.owned, workers(f, w, w.waves.size()), out, req,
                [&](int first, int last, auto &local)
                {
                    for (std::size_t k = 0; k < w.waves.size(); ++k)
                    {
                        const auto &wave = w.waves[k];
                        w.phases.evaluate_range(wave.index, wave.k, w.cosine.data(), w.sine.data(),
                                                first, last);
                        // Merge all channels in a bounded tile before updating force/virial.
                        // The phase and output traffic are independent of channel count.
                        for (int first_channel = 0; first_channel < channels; first_channel += 8)
                        {
                            const int count = std::min(8, channels - first_channel);
                            double h[8], hp[8], sr[8], si[8];
                            for (int c = 0; c < count; ++c)
                            {
                                les_kernel(model, wave, first_channel + c, h[c], hp[c]);
                                h[c] *= prefactor;
                                hp[c] *= 2 * prefactor;
                                sr[c] = w.structure[2 * (k * channels + first_channel + c)];
                                si[c] = w.structure[2 * (k * channels + first_channel + c) + 1];
                            }
                            for (int i = first; i < last; ++i)
                            {
                                double e = 0., derivative = 0., force = 0.;
                                for (int c = 0; c < count; ++c)
                                {
                                    const int index = i * channels + first_channel + c;
                                    const double re = w.cosine[i] * sr[c] + w.sine[i] * si[c],
                                                 im = w.sine[i] * sr[c] - w.cosine[i] * si[c],
                                                 qi = q[index];
                                    e += h[c] * qi * re;
                                    derivative += hp[c] * qi * re;
                                    force += 2 * h[c] * qi * im;
                                    w.response[index] += 2 * h[c] * re;
                                }
                                add_mode(i, e, derivative, force, wave.k.data(), req, local);
                            }
                        }
                    }
                    if (model.remove_self)
                        for (int c = 0; c < channels; ++c)
                        {
                            const double self = les_self(model, c);
                            for (int i = first; i < last; ++i)
                            {
                                double qi = q[i * channels + c];
                                local.site(i, -.5 * self * qi * qi, req);
                                w.response[i * channels + c] -= self * qi;
                            }
                        }
                });
        });
}

} // namespace MLIPCore::Family
