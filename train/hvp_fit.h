#pragma once

#include "potentials/potential.h"
#include <functional>

namespace Training
{
void validate_curvature_method(const std::string &method);
void validate_analytic_curvature(Potentials::AnyPotential &pot, const std::string &method);

struct HVPFitSettings
{
    double weight = 0.0;
    double power = 0.0;
    double step = 1e-4; // maximum per-atom displacement in Angstrom
    void validate() const;
    double observation_weight(const Atoms &atom, double normalization = 1.0) const;
};

struct HVPFitResult
{
    double loss = 0.0, squared_error = 0.0;
    int observations = 0;
};

// Shared training displacement convention. A zero direction is invalid.
double hvp_probe_epsilon(const Atoms &reference, int probe, double step);
// Ordinary-MTP GPU scratch: geometry only, with no observation/feature copies.
Atoms gpu_hvp_geometry_copy(const Atoms &reference);
Atoms curvature_geometry_copy(const Atoms &reference);

using ForcePullback = std::function<void(Atoms &, Neighborhoods &, Eigen::Matrix<double, -1, 3> &)>;

// The loss and pullback both use the same central force difference. The
// callback is invoked immediately after getEFS so stateful models can reuse
// their prediction cache. No coordinate Hessian or parameter Jacobian is built.
HVPFitResult finite_difference_hvp_loss(Potentials::AnyPotential &pot, const Atoms &reference,
                                        const HVPFitSettings &settings, double normalization = 1.0,
                                        const ForcePullback &pullback = {});

// Full-Hessian labels use the same displacement and force pullback convention,
// but sum every ordered matrix entry without averaging the 3N unit probes or
// symmetrizing the target. Label validation is separate so training init can
// reject malformed active labels even when the objective weight is zero.
void validate_hessian_fit_settings(const HVPFitSettings &settings);
void validate_hessian_fit_label(const Atoms &reference);
double hessian_observation_weight(const Atoms &reference, const HVPFitSettings &settings,
                                  double normalization = 1.0);
// Zero weight or no have_hessian flag returns an empty result after validating
// settings. Otherwise validate the label before applying fitness/normalization.
// Each column borrows its target and uses only two geometry copies plus O(N)
// force/residual workspace; no identity matrix or target copy is constructed.
HVPFitResult finite_difference_hessian_loss(Potentials::AnyPotential &pot, const Atoms &reference,
                                            const HVPFitSettings &settings,
                                            double normalization = 1.0,
                                            const ForcePullback &pullback = {});

// A single method controls prediction and parameter pullback. Analytic gradients
// use the complete native layout; FD continues to use the caller's force VJP.
HVPFitResult curvature_loss(Potentials::AnyPotential &, const Atoms &, const HVPFitSettings &,
                            bool hessian, const std::string &method, double normalization,
                            std::span<double> gradient = {}, const ForcePullback &pullback = {});
// Cotangents are column-major/probe-major, already weighted by the caller.
void curvature_vjp(Potentials::AnyPotential &, const Atoms &, double step, bool hessian,
                   const std::string &method, const Eigen::Ref<const Eigen::VectorXd> &cotangents,
                   std::span<double> gradient, const ForcePullback &pullback = {});

using ForceObservation = std::function<Eigen::MatrixXd(Atoms &, Neighborhoods &)>;
// Apply the same central-force difference to one or many force columns.
// Rows are probe-major, then atom/Cartesian component; no weights or probe
// averaging are applied. This also transforms exact affine force basis columns.
Eigen::MatrixXd finite_difference_hvp_observations(const Atoms &reference, double step,
                                                   double cutoff, const ForceObservation &forces);

// VJP of the unweighted central-force HVP predictions. cotangents has shape
// (3N, number of directions), with caller-supplied residual weights already
// applied. Each pullback runs immediately after the matching force prediction.
void finite_difference_hvp_vjp(Potentials::AnyPotential &pot, const Atoms &reference, double step,
                               const Eigen::MatrixXd &cotangents, const ForcePullback &pullback);
} // namespace Training
