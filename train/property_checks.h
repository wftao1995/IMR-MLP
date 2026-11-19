#pragma once

#include "property_problem.h"
#include <tuple>

namespace Training::Properties::Detail
{
inline double positive_volume(const Atoms &atoms)
{
    const double volume = atoms.get_volume();
    if (!std::isfinite(volume) || volume <= 1e-14)
        throw std::runtime_error("Property requires positive cell volume");
    return volume;
}

// Counts alone do not detect reordered parameter groups or affine blocks.
struct ParameterLayout
{
    int count;
    std::vector<std::tuple<std::string, int, int>> groups;
    std::vector<std::tuple<std::string, std::vector<int>, int>> blocks;

    explicit ParameterLayout(const Potentials::AnyPotential &potential)
        : count(potential.get_NL_coeffs_count())
    {
        for (const auto &g : potential.nl_parameter_groups())
            groups.emplace_back(g.name, g.begin, g.end);
        for (const auto &b : potential.conditional_linear_blocks(0.))
            blocks.emplace_back(b.name, b.indices, b.composition_count);
    }

    void check(const Potentials::AnyPotential &potential) const
    {
        const ParameterLayout now(potential);
        if (count != now.count || groups != now.groups || blocks != now.blocks)
            throw std::logic_error("Property parameter layout changed; reconstruct the model");
    }
};

// Scaling a squared RMSE constraint by max(bound/scale, tolerance) keeps it
// quadratic while ensuring accepted RMSE <= bound + tolerance * scale,
// including a zero bound. All optimization and verification paths use this.
inline double rmse_constraint_scale(const Observation &o, double bound, double tolerance)
{
    const double b = bound / o.scale;
    if (!std::isfinite(b))
        throw std::invalid_argument("Property RMSE bound/scale overflow");
    return std::max(b, tolerance);
}

inline double rmse_constraint(const Eigen::VectorXd &v, const Observation &o, double bound,
                              double tolerance)
{
    const double r = ((v - o.targets) / o.scale).stableNorm() / std::sqrt(double(v.size()));
    const double b = bound / o.scale;
    const double result = (r - b) * ((r + b) / rmse_constraint_scale(o, bound, tolerance));
    if (!std::isfinite(result))
        throw std::runtime_error("Nonfinite property RMSE constraint");
    return result;
}
}
