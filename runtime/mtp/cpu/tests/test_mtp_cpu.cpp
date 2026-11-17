#include "../mtp_cpu.h"
#include "../dense_head.h"
#include "../../model/long_range.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace
{
using namespace MLIPCore;
using namespace MLIPCore::Cpu;

void close(double actual, double expected, double tolerance, const char *what)
{
    if (!std::isfinite(actual) ||
        std::abs(actual - expected) > tolerance * (1.0 + std::abs(expected)))
        throw std::runtime_error(std::string(what) + ": " + std::to_string(actual) +
                                 " != " + std::to_string(expected));
}

struct Fixture
{
    mlip model{};
    std::array<alpha_basic_t, 4> basic{{{0, 0, 0, 0}, {1, 1, 0, 0}, {1, 0, 1, 0}, {1, 0, 0, 1}}};
    std::array<alpha_times_t, 5> products{
        {{1, 1, 1, 4}, {2, 2, 1, 4}, {3, 3, 1, 4}, {0, 4, 1, 5}, {0, 0, 1, 6}}};
    std::array<int, 5> scalar{{0, 4, 5, 6, 4}}; // Deliberately duplicate scalar 4.
    std::array<mlip::radial_basis_t, 4> radial;
    std::vector<double> radial_coefficients, species, projection, coefficients;

    explicit Fixture(mlip::site_model_type head, mlip::activation_type activation)
    {
        model.site_model = head;
        model.model_activation = activation;
        model.species_count = 2;
        model.descriptor_count =
            head == mlip::MODEL_MTPM_LI
                ? 1
                : (head == mlip::MODEL_MTPM_Q2 || head == mlip::MODEL_MTPM_FS ? 2 : 3);
        model.model_hidden1 =
            (head == mlip::MODEL_MTPM_NN1 || head == mlip::MODEL_MTPM_NN2) ? 4 : 0;
        model.model_hidden2 = head == mlip::MODEL_MTPM_NN2 ? 3 : 0;
        model.alpha_index_basic_count = 4;
        model.alpha_moments_count = 7;
        model.alpha_index_times_count = 5;
        model.alpha_scalar_moments = 5;
        model.alpha_index_basic = basic.data();
        model.alpha_index_times = products.data();
        model.alpha_moment_mapping = scalar.data();
        model.max_alpha_index_basic = 2;
        model.max_mu = 2;
        model.radial_func_count = 2;
        model.rb_size = 3;
        model.cutoff = 4.3;
        model.min_dist = 0.4;
        model.max_dist = 4.3;
        model.cutoffsq = 4.3 * 4.3;
        model.pair_radial_basis_count = 4;
        model.pair_radial_bases = radial.data();
        for (int pair = 0; pair < 4; ++pair)
        {
            radial[pair].rb = mlip::RB_CHEBYCONFIGURABLE;
            radial[pair].cutoff = mlip::RB_CUTOFF_NORMALIZED_QUADRATIC;
            radial[pair].transform = mlip::RB_TRANSFORM_LINEAR;
            radial[pair].size = 3;
            radial[pair].min_dist = 0.4;
            radial[pair].max_dist = 4.0 + 0.1 * pair;
            radial[pair].scaling = 0.7 + 0.1 * pair;
        }
        radial_coefficients.resize(4 * 2 * 3);
        for (std::size_t i = 0; i < radial_coefficients.size(); ++i)
            radial_coefficients[i] = 0.1 + 0.013 * static_cast<double>(i % 7);
        model.radial_coeffs = radial_coefficients.data();
        species.resize(2 * (model.descriptor_count + 1));
        for (std::size_t i = 0; i < species.size(); ++i)
            species[i] = 0.01 * (i + 1);
        model.species_coeffs = species.data();
        model.descriptor_species_coeffs = species.data() + 2;
        projection.resize(5 * model.descriptor_count);
        for (std::size_t i = 0; i < projection.size(); ++i)
            projection[i] = 0.03 * (static_cast<int>(i % 5) - 2);
        model.moment_coeffs = projection.data();
        model.descriptor_moment_coeffs = projection.data();
        const int q = model.descriptor_count, h1 = model.model_hidden1, h2 = model.model_hidden2;
        const int count =
            head == mlip::MODEL_MTPM_Q2
                ? 5
                : (head == mlip::MODEL_MTPM_FS
                       ? 1
                       : (head == mlip::MODEL_MTPM_NN1
                              ? q * h1 + 2 * h1
                              : (head == mlip::MODEL_MTPM_NN2 ? q * h1 + h1 + h1 * h2 + 2 * h2
                                                              : 0)));
        coefficients.resize(count);
        for (int i = 0; i < count; ++i)
            coefficients[i] = 0.05 + 0.003 * (i % 11);
        model.model_coeffs = coefficients.data();
        model.model_coeffs_count = count;
    }
};

using Coordinates = std::array<std::array<double, 3>, 5>;

struct Geometry
{
    Coordinates xyz{
        {{0.2, 0.3, 0.4}, {1.1, -0.2, 0.7}, {-0.5, 1.3, 0.2}, {0.4, 0.1, 1.8}, {1.2, 1.1, 0.9}}};
    std::array<const double *, 5> positions;
    std::array<int, 5> types{{1, 2, 1, 2, 2}};
    std::array<int, 3> mapping{{-1, 0, 1}};
    std::array<int, 4> neighbors{{1 | (1 << 30), 2, 3, 4}};

    Geometry()
    {
        for (int i = 0; i < 5; ++i)
            positions[i] = xyz[i].data();
    }

    double eval(const Executor &executor, Workspace &workspace, bool energy = true,
                bool derivatives = true, int n = 4)
    {
        return executor.evaluate_site(0, n, neighbors.data(), types.data(), positions.data(),
                                      mapping.data(), energy, derivatives, workspace);
    }
};

void test_head(mlip::site_model_type head, mlip::activation_type activation)
{
    Fixture fixture(head, activation);
    Executor executor(fixture.model);
    Workspace cached(fixture.model), recomputed(fixture.model);
    cached.reserve(fixture.model, 4, DerivativeMode::Cached);
    recomputed.reserve(fixture.model, 4, DerivativeMode::Recompute);
    Geometry geometry;
    const double energy = geometry.eval(executor, cached);
    close(geometry.eval(executor, recomputed), energy, 1e-14, "strategy energy");
    std::array<std::array<double, 3>, 4> gradients;
    for (int edge = 0; edge < 4; ++edge)
        for (int a = 0; a < 3; ++a)
        {
            gradients[edge][a] = cached.gradient(edge)[a];
            close(recomputed.gradient(edge)[a], gradients[edge][a], 1e-13, "strategy gradient");
        }
    const std::vector<double> moments(cached.moments(),
                                      cached.moments() + fixture.model.alpha_moments_count);
    for (auto *work : {&cached, &recomputed})
    {
        for (bool energies : {false, true})
        {
            const auto general = executor.evaluate_site(
                0, 4, geometry.neighbors.data(), geometry.types.data(), geometry.positions.data(),
                geometry.mapping.data(), energies, true, *work, 1.);
            close(general, energies ? energy : 0., 1e-14, "short/general energy");
            for (int edge = 0; edge < 4; ++edge)
                for (int a = 0; a < 3; ++a)
                    close(work->gradient(edge)[a], gradients[edge][a], 1e-13,
                          "short/general gradient");
        }
        const auto value =
            executor.evaluate_site(0, 4, geometry.neighbors.data(), geometry.types.data(),
                                   geometry.positions.data(), geometry.mapping.data(), true, true,
                                   *work, 1., nullptr, nullptr, 0, nullptr, moments.data());
        close(value, energy, 1e-14, "reused moment energy");
        for (int edge = 0; edge < 4; ++edge)
            for (int a = 0; a < 3; ++a)
                close(work->gradient(edge)[a], gradients[edge][a], 1e-13, "reused moment gradient");
    }
    close(geometry.eval(executor, cached, true, false), energy, 1e-14, "energy only");
    close(geometry.eval(executor, cached, false, true), 0.0, 0.0, "force-only energy output");
    for (int edge = 0; edge < 4; ++edge)
        for (int a = 0; a < 3; ++a)
            close(cached.gradient(edge)[a], gradients[edge][a], 1e-14, "force-only gradient");
    const auto bytes = cached.allocated_bytes();
    cached.reserve(fixture.model, 4, DerivativeMode::Cached);
    if (bytes != cached.allocated_bytes())
        throw std::runtime_error("Unnecessary workspace growth");
    constexpr double step = 2e-6;
    for (int atom = 0; atom < 5; ++atom)
        for (int a = 0; a < 3; ++a)
        {
            const double saved = geometry.xyz[atom][a];
            geometry.xyz[atom][a] = saved + step;
            const double plus = geometry.eval(executor, cached, true, false);
            geometry.xyz[atom][a] = saved - step;
            const double minus = geometry.eval(executor, cached, true, false);
            geometry.xyz[atom][a] = saved;
            double analytic = atom ? gradients[atom - 1][a] : 0.0;
            if (!atom)
                for (int edge = 0; edge < 4; ++edge)
                    analytic -= gradients[edge][a];
            close((plus - minus) / (2 * step), analytic, 2e-8, "coordinate derivative");
        }
    const std::array<std::array<int, 2>, 6> components{
        {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}}};
    const Coordinates original = geometry.xyz;
    for (auto component : components)
    {
        const int a = component[0], b = component[1];
        double derivative = 0.0;
        for (int edge = 0; edge < 4; ++edge)
        {
            const auto &r = original[edge + 1];
            const auto &x = original[0];
            derivative +=
                0.5 * ((r[a] - x[a]) * gradients[edge][b] + (r[b] - x[b]) * gradients[edge][a]);
        }
        auto deformed = [&](double strain)
        {
            geometry.xyz = original;
            for (int i = 0; i < 5; ++i)
            {
                geometry.xyz[i][a] += 0.5 * strain * original[i][b];
                geometry.xyz[i][b] += 0.5 * strain * original[i][a];
            }
            return geometry.eval(executor, cached, true, false);
        };
        const double plus = deformed(step), minus = deformed(-step);
        close((plus - minus) / (2 * step), derivative, 2e-8, "strain derivative");
    }
    geometry.xyz = original;
    std::reverse(geometry.neighbors.begin(), geometry.neighbors.end());
    close(geometry.eval(executor, cached), energy, 1e-13, "neighbor permutation energy");
    for (int edge = 0; edge < 4; ++edge)
        for (int a = 0; a < 3; ++a)
            close(cached.gradient(edge)[a], gradients[3 - edge][a], 1e-13,
                  "neighbor permutation force");
    const double isolated = geometry.eval(executor, cached, true, true, 0);
    close(geometry.eval(executor, recomputed, true, true, 0), isolated, 1e-14, "isolated center");
    if (cached.edge_count())
        throw std::runtime_error("Stale edge count for isolated center");
    const auto cached_bytes = cached.allocated_bytes();
    cached.reserve(fixture.model, 4, DerivativeMode::Recompute);
    if (cached.allocated_bytes() >= cached_bytes)
        throw std::runtime_error("Recompute did not release Jacobian");
#ifdef _OPENMP
    // The same immutable plan/model is intentionally shared by all workers.
    std::array<std::unique_ptr<Workspace>, 4> workers;
    std::array<double, 4> energies;
    for (auto &worker : workers)
    {
        worker = std::make_unique<Workspace>(fixture.model);
        worker->reserve(fixture.model, 4, DerivativeMode::Cached);
    }
#pragma omp parallel for num_threads(4)
    for (int thread = 0; thread < 4; ++thread)
    {
        Geometry local;
        energies[thread] = local.eval(executor, *workers[thread]);
    }
    for (int thread = 0; thread < 4; ++thread)
    {
        close(energies[thread], energy, 1e-14, "thread-local energy");
        for (int edge = 0; edge < 4; ++edge)
            for (int a = 0; a < 3; ++a)
                close(workers[thread]->gradient(edge)[a], gradients[edge][a], 1e-14,
                      "thread-local gradient");
    }
#endif
}
}

int main()
{
    try
    {
        namespace F = MLIPCore::Family;
        // Large enough to enter the parallel phase/response paths. Compare
        // atom outputs and reductions for Coulomb LES and a nine-channel SOG.
        for (auto kernel : {F::LongRange::Kernel::Coulomb, F::LongRange::Kernel::SOG})
        {
            const int n = 128, channels = kernel == F::LongRange::Kernel::SOG ? 9 : 1;
            std::vector<std::array<double, 3>> xyz(n);
            std::vector<const double *> positions(n);
            std::vector<double> values(n * channels);
            for (int i = 0; i < n; ++i)
            {
                xyz[i] = {.5 + 1.1 * (i % 8), .4 + 1.2 * ((i / 8) % 8), .3 + 1.3 * (i / 64)};
                positions[i] = xyz[i].data();
                for (int c = 0; c < channels; ++c)
                    values[i * channels + c] = .05 * std::cos(.09 * i + .14 * c);
            }
            F::Frame frame;
            frame.owned = frame.total = frame.centers_count = n;
            frame.positions = positions.data();
            frame.cell = {12, 0, 0, .3, 12.2, 0, -.2, .1, 12.4};
            F::LongRange model;
            model.kernel = kernel;
            model.include_zero = kernel == F::LongRange::Kernel::SOG;
            model.channels = channels;
            model.dl = 1.;
            model.remove_self = true;
            model.weights.assign(channels, .07);
            model.log_bandwidths.assign(channels, -.2);
            F::Collectives calls;
            for (int output = 0; output < 3; ++output)
            {
                F::Request req;
                if (output == 1)
                {
                    req.energy = req.site_energy = req.virial = req.site_virial = false;
                }
                if (output == 2)
                {
                    req.energy = req.virial = req.forces = false;
                }
                F::LongRangeWorkspace serial;
                F::Result expected;
                expected.reset(n, channels, req);
                auto evaluate = [&](F::Result &out, F::LongRangeWorkspace &work)
                {
                    F::evaluate_les(model, frame, values.data(), calls, req, out, work);
                };
                evaluate(expected, serial);
                for (int threads : {4, 12})
                {
                    F::LongRangeWorkspace work;
                    work.threads = threads;
                    F::Result got;
                    got.reset(n, channels, req);
                    evaluate(got, work);
                    close(got.energy, expected.energy, 2e-10, "parallel long-range energy");
                    for (int d = 0; d < 6; ++d)
                        close(got.virial[d], expected.virial[d], 2e-10,
                              "parallel long-range virial");
                    auto compare = [&](const auto &a, const auto &b)
                    {
                        if (a.size() != b.size())
                            throw std::runtime_error("parallel output shape");
                        for (std::size_t i = 0; i < a.size(); ++i)
                            close(a[i], b[i], 2e-10, "parallel long-range atom/response");
                    };
                    compare(got.forces, expected.forces);
                    compare(got.site_energy, expected.site_energy);
                    compare(got.site_virial, expected.site_virial);
                    compare(work.response, serial.response);
                }
            }
        }
        for (int inputs : {1, 7, 31, 32, 33, 255, 257, 1897})
            for (int hidden : {1, 3, 5, 16, 32})
            {
                std::vector<double> weights(inputs * hidden), x(inputs), bias(hidden),
                    response(hidden), a(hidden), b(hidden), da(inputs), db(inputs);
                for (std::size_t i = 0; i < weights.size(); ++i)
                    weights[i] = .013 * std::cos(.37 * (i + 1));
                for (int i = 0; i < inputs; ++i)
                    x[i] = .2 * std::sin(.17 * i);
                for (int i = 0; i < hidden; ++i)
                {
                    bias[i] = .03 * i;
                    response[i] = .1 * std::cos(i);
                }
                DenseHead::forward_scalar(weights.data(), x.data(), bias.data(), a.data(), inputs,
                                          hidden);
                DenseHead::forward(weights.data(), x.data(), bias.data(), b.data(), inputs, hidden);
                DenseHead::reverse_scalar(weights.data(), response.data(), da.data(), inputs,
                                          hidden);
                DenseHead::reverse(weights.data(), response.data(), db.data(), inputs, hidden);
                for (int i = 0; i < hidden; ++i)
                    close(b[i], a[i], 2e-12, "FP64 dense forward tile/tail");
                for (int i = 0; i < inputs; ++i)
                    close(db[i], da[i], 2e-12, "FP64 dense reverse tile/tail");
            }
        for (auto head : {mlip::MODEL_MTPM_LI, mlip::MODEL_MTPM_Q2, mlip::MODEL_MTPM_FS,
                          mlip::MODEL_MTPM_NN1, mlip::MODEL_MTPM_NN2})
            for (auto activation : {mlip::ACTIVATION_TANH, mlip::ACTIVATION_RELU,
                                    mlip::ACTIVATION_SIGMOID, mlip::ACTIVATION_LINEAR})
            {
                if (head == mlip::MODEL_MTPM_NN2 && activation == mlip::ACTIVATION_LINEAR)
                    continue;
                test_head(head, activation);
            }
        std::cout
            << "MTP_M CPU: all heads, activations, duplicate scalars, cached/recompute, flags and finite differences passed\n";
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
