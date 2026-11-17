#include "potential_mtp.h"
#include "mtp_directional_jet.h"
#include "analyse/gpu_analytic_hvp.h"
#include <exception>

namespace Potentials
{
bool PotMTP::supports_analytical_hvp_parameter_gradient() const
{
    if (typeid(*this) != typeid(PotMTP) || radial_mode != 0 || hc_correction || rR_correction ||
        add_efs)
        return false;
    try
    {
        HessianGpu::validate_analytic_radial_bases(*this);
        return true;
    }
    catch (const std::exception &)
    {
        return false;
    }
}

void PotMTP::AccumulateHVPParameterGradient(Atoms &atom, AnyNeighborhoods &nbhs,
                                            const Eigen::VectorXd &direction,
                                            const Eigen::VectorXd &cotangent,
                                            std::span<double> gradient)
{
    using namespace MTPDirectional;
    if (!supports_analytical_hvp_parameter_gradient_for(atom))
        GPERROR(
            "Analytical HVP parameter gradients require ordinary radial_mode=0 MTP without corrections and supported radial bases");
    if (!atom.cartesian || nbhs.size() != atom.size() || direction.size() != 3 * atom.size() ||
        cotangent.size() != direction.size() || !direction.allFinite() || !cotangent.allFinite() ||
        gradient.size() != size_t(get_NL_coeffs_count()))
        GPERROR("Invalid analytical HVP parameter gradient geometry, seeds or accumulator");
    // Validate before entering OpenMP; exceptions inside a team are collected.
    for (int center = 0; center < nbhs.size(); ++center)
    {
        const auto &n = nbhs[center];
        if (n.centertype < 0 || n.centertype >= species_count || n.nbhcount_ < 0 ||
            n.indices_.size() != size_t(n.nbhcount_) || n.pos_.size() != size_t(n.nbhcount_) ||
            n.chemmap_.size() != size_t(n.nbhcount_) || n.distances_.size() != size_t(n.nbhcount_))
            GPERROR("Invalid analytical HVP parameter neighborhood");
        for (int j = 0; j < n.nbhcount_; ++j)
            if (n.indices_[j] < 0 || n.indices_[j] >= atom.size() || n.chemmap_[j] < 0 ||
                n.chemmap_[j] >= species_count || !n.pos_[j].allFinite() ||
                !std::isfinite(n.distances_[j]) || n.distances_[j] <= 0.)
                GPERROR("Invalid analytical HVP parameter neighbor");
    }
    if (cotangent.isZero(0.) || direction.isZero(0.))
        return;
    omp_init();
    int threads = 1;
#ifdef USE_OMP
    threads = std::max(1, std::min(int(omp_buffers_list.size()), int(nbhs.size())));
#endif
    std::vector<Eigen::VectorXd> partial(threads, Eigen::VectorXd::Zero(gradient.size()));
    std::vector<std::exception_ptr> errors(threads);
#ifdef USE_OMP
#pragma omp parallel num_threads(threads)
#endif
    {
        int tid = 0, team = 1;
#ifdef USE_OMP
        tid = omp_get_thread_num();
        team = omp_get_num_threads();
#endif
        try
        {
            auto &buffer = omp_buffers_list[tid];
            std::vector<Jet> moments(alpha_moments_count), adjoints(alpha_moments_count);
            auto &g = partial[tid];
            // Fixed round-robin assignment and ordered final reduction.
            for (int center = tid; center < nbhs.size(); center += team)
            {
                const auto &n = nbhs[center];
                std::fill(moments.begin(), moments.end(), Jet{});
                std::fill(adjoints.begin(), adjoints.end(), Jet{});
                auto edges = [&](bool reverse)
                {
                    for (int j = 0; j < n.nbhcount_; ++j)
                    {
                        const int type = n.chemmap_[j];
                        const double r = n.distances_[j];
                        if (r > cutoffs(n.centertype, type))
                            continue;
                        const Eigen::Vector3d v = direction.segment<3>(3 * n.indices_[j]) -
                                                  direction.segment<3>(3 * center);
                        const Eigen::Vector3d u = cotangent.segment<3>(3 * n.indices_[j]) -
                                                  cotangent.segment<3>(3 * center);
                        rb_calcderder_omp(n.centertype, type, r, buffer);
                        const int pair =
                            (n.centertype * species_count + type) * radial_func_count * rb_size;
                        for (int i = 0; i < alpha_index_basic_count; ++i)
                        {
                            const int offset = pair + alpha_index_basic(i, 0) * rb_size;
                            const int ax = alpha_index_basic(i, 1), ay = alpha_index_basic(i, 2),
                                      az = alpha_index_basic(i, 3);
                            for (int xi = 0; xi < rb_size; ++xi)
                            {
                                const Jet basis = basic(n.pos_[j].data(), v.data(), u.data(), r, ax,
                                                        ay, az, buffer.rb_vals[xi],
                                                        buffer.rb_ders[xi], buffer.rb_derders[xi]);
                                if (reverse)
                                    g[offset + xi] += dot(adjoints[i], basis);
                                else
                                    moments[i] += radial_coeffs[offset + xi] * basis;
                            }
                        }
                    }
                };
                edges(false);
                for (int k = 0; k < alpha_index_times_count; ++k)
                    moments[alpha_index_times(k, 3)] +=
                        double(alpha_index_times(k, 2)) *
                        (moments[alpha_index_times(k, 0)] * moments[alpha_index_times(k, 1)]);
                for (int k = 0; k < alpha_scalar_moments; ++k)
                {
                    const int index = alpha_moment_mapping[k];
                    g[radial_coeff_size + species_count + k] += moments[index].uv;
                    adjoints[index].uv += moment_coeffs[k];
                }
                for (int k = alpha_index_times_count - 1; k >= 0; --k)
                {
                    const int a = alpha_index_times(k, 0), b = alpha_index_times(k, 1),
                              z = alpha_index_times(k, 3);
                    const Jet seed = double(alpha_index_times(k, 2)) * adjoints[z];
                    adjoints[a] += pullback(seed, moments[b]);
                    adjoints[b] += pullback(seed, moments[a]);
                }
                edges(true);
            }
        }
        catch (...)
        {
            errors[tid] = std::current_exception();
        }
    }
    for (const auto &error : errors)
        if (error)
            std::rethrow_exception(error);
    Eigen::Map<Eigen::VectorXd> output(gradient.data(), gradient.size());
    Eigen::VectorXd pending = output;
    for (const auto &g : partial)
        pending += g;
    if (!pending.allFinite())
        GPERROR("Non-finite analytical HVP parameter gradient");
    output = pending;
}
} // namespace Potentials
