#pragma once

#include "mtp_linear_efs.h"
#include "train/hvp_fit.h"
#include <algorithm>
#include <iomanip>

namespace GpuHVPTrainingFixture
{
inline constexpr const char *version = "gpu-hvp-training-v1";
inline constexpr double loss_atol = 1e-8, loss_rtol = 1e-7;
inline constexpr double gradient_atol = 2e-7, gradient_rtol = 2e-7;

inline std::string number(double x)
{
    std::ostringstream out;
    out << std::setprecision(17) << x;
    return out.str();
}

inline void load(Potentials::PotMTP &model)
{
    MTPLinearEFSFixture::load(model, 1);
    model.train_init();
    model.set_inited();
}

inline Atoms frame(int probes = 2, int index = 0)
{
    Atoms a;
    a.cell_ = 20. * Eigen::Matrix3d::Identity();
    a.pbc_ = {false, false, false};
    a.pos_ = {{1.1, 1.3, 1.5}, {3.2 + .02 * index, 1.6, 1.8}, {1.7, 3.8, 2.1}, {3.7, 3.3, 3.5}};
    a.chemmap_ = {0, 1, 0, 1};
    a.id = index;
    a.fitness = 1.3;
    a.atomic_fitness = {.2, .7, 1.3, .9};
    a.hvp_directions_.resize(12, probes);
    a.hvp_targets_.resize(12, probes);
    for (int k = 0; k < probes; ++k)
        for (int i = 0; i < 12; ++i)
        {
            const double v = std::sin(.37 * (i + 1) + .41 * k) + .2 * std::cos(.61 * (i + 2));
            a.hvp_directions_(i, k) = v;
            // Targets are fixed before either spatial or parameter differences.
            a.hvp_targets_(i, k) = .7 * v + .03 * std::cos(.19 * (i + 1) * (k + 1));
        }
    return a;
}

inline std::vector<double> coefficients(const Potentials::AnyPotential &model)
{
    std::vector<double> x(model.get_NL_coeffs_count());
    model.nl_get_coeffs(x.data());
    return x;
}

inline GPSettings settings(const std::string &device = "cpu", double step = 1e-4)
{
    GPSettings s;
    s.Modify("device", device);
    s.Modify("gpu_id", "0");
    for (const char *key : {"energy_weight", "force_weight", "stress_weight", "penalty_weight",
                            "weight_L1", "weight_L2"})
        s.Modify(key, "0");
    s.Modify("hvp_weight", ".7");
    s.Modify("hvp_pow", ".5");
    s.Modify("hvp_fd_step", number(step));
    s.Modify("parameter_scaling", "none");
    s.Modify("skip_preinit", "true");
    s.Modify("gpu_device_loss", "true");
    s.Modify("gpu_batch_atoms", "8");
    s.Modify("gpu_batch_structures", "2");
    s.Modify("gpu_hvp_memory_mib", "64");
    s.Modify("gpu_hvp_host_memory_mib", "16");
    return s;
}

struct Oracle
{
    Training::HVPFitResult metrics;
    Eigen::VectorXd gradient;
};

inline Oracle oracle(Potentials::PotMTP &model, const Atoms &a, double step = 1e-4,
                     double normalization = 1., double weight = .7, double power = .5)
{
    Oracle r;
    r.gradient = Eigen::VectorXd::Zero(model.get_NL_coeffs_count());
    Eigen::Matrix3d stress = Eigen::Matrix3d::Zero();
    r.metrics = Training::finite_difference_hvp_loss(
        model, a, {weight, power, step}, normalization,
        [&](Atoms &p, Neighborhoods &n, Eigen::Matrix<double, -1, 3> &fw)
        {
            model.AccumulateEFSCombinationGard(p, n, 0., fw, stress, r.gradient.data());
        });
    return r;
}

struct Pair
{
    Atoms plus, minus;
    Neighborhoods plus_neighbors, minus_neighbors;
    double epsilon;

    Pair(const Atoms &a, int probe, double step, double cutoff) : plus(a), minus(a)
    {
        double maximum = 0.;
        for (int i = 0; i < a.size(); ++i)
            maximum =
                std::max(maximum, a.hvp_directions_.col(probe).segment<3>(3 * i).stableNorm());
        epsilon = step / maximum;
        for (int i = 0; i < a.size(); ++i)
        {
            const Eigen::RowVector3d delta =
                epsilon * a.hvp_directions_.col(probe).segment<3>(3 * i).transpose();
            plus.pos_[i] += delta;
            minus.pos_[i] -= delta;
        }
        plus.clear_hvp();
        minus.clear_hvp();
        plus_neighbors.init(plus, cutoff);
        minus_neighbors.init(minus, cutoff);
    }
};
} // namespace GpuHVPTrainingFixture
