#include "hvp_fit.h"
#include <cmath>
#include <limits>
#include <algorithm>

namespace Training
{
void HVPFitSettings::validate() const
{
    if (!std::isfinite(weight) || weight < 0 || !std::isfinite(power) || !std::isfinite(step) ||
        step <= 0)
        GPERROR("HVP requires finite hvp_weight >= 0, hvp_pow and hvp_fd_step > 0");
}

double HVPFitSettings::observation_weight(const Atoms &atom, double normalization) const
{
    validate();
    atom.validate_hvp();
    if (weight == 0 || !atom.has_hvp())
        return 0;
    const double result = weight * atom.fitness * normalization / std::pow(atom.size(), power) /
                          atom.hvp_directions_.cols();
    if (!std::isfinite(result) || result < 0)
        GPERROR("Invalid HVP observation weight");
    return result;
}

double hvp_probe_epsilon(const Atoms &reference, int k, double step)
{
    if (!std::isfinite(step) || step <= 0 || k < 0 || k >= reference.hvp_directions_.cols() ||
        reference.size() > std::numeric_limits<int>::max() / 3 ||
        reference.hvp_directions_.rows() != 3 * reference.size())
        GPERROR("Invalid HVP probe shape or step");
    const auto direction = reference.hvp_directions_.col(k);
    double max_norm = 0;
    for (int i = 0; i < reference.size(); ++i)
        max_norm = std::max(max_norm, direction.segment<3>(3 * i).stableNorm());
    const double epsilon = step / max_norm;
    if (!std::isfinite(epsilon) || epsilon <= 0)
        GPERROR("Invalid HVP displacement scale");
    return epsilon;
}

Atoms gpu_hvp_geometry_copy(const Atoms &reference)
{
    Atoms result;
    result.cell_ = reference.cell_;
    result.pos_ = reference.pos_;
    result.chemmap_ = reference.chemmap_;
    result.pbc_ = reference.pbc_;
    result.cartesian = reference.cartesian;
    result.id = 0;
#ifdef _ENABLE_FORCE_ONLY_PREDICTION_
    result.forces_.resize(reference.size(), Eigen::Vector3d::Zero());
#endif
    return result;
}

namespace
{
Atoms geometry_copy(const Atoms &a)
{
    Atoms out;
    out.cell_ = a.cell_;
    out.pos_ = a.pos_;
    out.chemmap_ = a.chemmap_;
    out.pbc_ = a.pbc_;
    out.cartesian = a.cartesian;
    out.id = 0; // Scratch geometries do not require a dataset index.
    out.charges_ = a.charges_;
    out.collinear_ = a.collinear_;
    out.magmom_scalar_ = a.magmom_scalar_;
    out.magmoms_ = a.magmoms_;
    out.global_attribs_d_ = a.global_attribs_d_;
    out.global_attribs_i_ = a.global_attribs_i_;
    out.global_attribs_v_ = a.global_attribs_v_;
    out.global_attribs_vi_ = a.global_attribs_vi_;
    out.features_ = a.features_;
    return out;
}

double displace_probe(const Atoms &reference, int k, double step, Atoms &plus, Atoms &minus)
{
    const auto direction = reference.hvp_directions_.col(k);
    const double epsilon = hvp_probe_epsilon(reference, k, step);
    for (int i = 0; i < reference.size(); ++i)
    {
        const Eigen::RowVector3d delta = epsilon * direction.segment<3>(3 * i).transpose();
        plus.pos_[i] += delta;
        minus.pos_[i] -= delta;
    }
    return epsilon;
}

void check_forces(const Atoms &a)
{
    if (a.forces_.size() != size_t(a.size()))
        GPERROR("HVP prediction did not return all forces");
    for (const auto &f : a.forces_)
        if (!f.allFinite())
            GPERROR("Non-finite force in HVP prediction");
}
}

HVPFitResult finite_difference_hvp_loss(Potentials::AnyPotential &pot, const Atoms &reference,
                                        const HVPFitSettings &settings, double normalization,
                                        const ForcePullback &pullback)
{
    HVPFitResult result;
    const double weight = settings.observation_weight(reference, normalization);
    if (weight == 0)
        return result;
    if (!reference.cartesian)
        GPERROR("HVP fitting requires Cartesian positions");
    for (int k = 0; k < reference.hvp_directions_.cols(); ++k)
    {
        Atoms plus = geometry_copy(reference), minus = geometry_copy(reference);
        const double epsilon = displace_probe(reference, k, settings.step, plus, minus);
        Neighborhoods plus_nbhs(plus, pot.cutoff), minus_nbhs(minus, pot.cutoff);
        minus.resetEFS();
        pot.getEFS(minus, minus_nbhs);
        check_forces(minus);
        plus.resetEFS();
        pot.getEFS(plus, plus_nbhs);
        check_forces(plus);
        Eigen::Matrix<double, -1, 3> residual(reference.size(), 3);
        for (int i = 0; i < reference.size(); ++i)
            residual.row(i) = (-(plus.forces_[i] - minus.forces_[i]) / (2 * epsilon) -
                               reference.hvp_targets_.col(k).segment<3>(3 * i))
                                  .transpose();
        const double error = residual.squaredNorm();
        if (!std::isfinite(error))
            GPERROR("Non-finite HVP residual");
        result.squared_error += error;
        result.loss += weight * error;
        result.observations += 3 * reference.size();
        if (pullback)
        {
            Eigen::Matrix<double, -1, 3> force_weight = -weight / epsilon * residual;
            pullback(plus, plus_nbhs, force_weight);
            // Refresh caches for the other geometry before its force pullback.
            minus.resetEFS();
            pot.getEFS(minus, minus_nbhs);
            check_forces(minus);
            force_weight = weight / epsilon * residual;
            pullback(minus, minus_nbhs, force_weight);
        }
    }
    return result;
}

void validate_hessian_fit_settings(const HVPFitSettings &settings)
{
    if (!std::isfinite(settings.weight) || settings.weight < 0. || !std::isfinite(settings.power) ||
        !std::isfinite(settings.step) || settings.step <= 0.)
        GPERROR(
            "Full Hessian fitting requires finite hessian_weight >= 0, hessian_pow and hessian_fd_step > 0");
}

void validate_hessian_fit_label(const Atoms &reference)
{
    if (!reference.have_hessian)
        return;
    // Atoms::size()/has_hessian() use int indexing. Check the actual owner size
    // first, including the full Frobenius observation count, before using them.
    const size_t atoms = reference.pos_.size();
    if (atoms == 0 || atoms > size_t(std::numeric_limits<int>::max()) / 3)
        GPERROR("Full Hessian label atom count exceeds integer indexing");
    const size_t ndof = 3 * atoms;
    if (ndof > std::numeric_limits<size_t>::max() / ndof ||
        ndof * ndof > size_t(std::numeric_limits<int>::max()))
        GPERROR("Full Hessian observation count exceeds integer indexing");
    if (reference.hessian_.rows() != static_cast<Eigen::Index>(ndof) ||
        reference.hessian_.cols() != static_cast<Eigen::Index>(ndof) ||
        !reference.hessian_.allFinite())
        GPERROR("Full Hessian labels require a finite Cartesian 3N by 3N matrix");
}

double hessian_observation_weight(const Atoms &reference, const HVPFitSettings &settings,
                                  double normalization)
{
    validate_hessian_fit_settings(settings);
    if (settings.weight == 0. || !reference.have_hessian)
        return 0.;
    validate_hessian_fit_label(reference);
    const double weight = settings.weight * reference.fitness * normalization /
                          std::pow(reference.pos_.size(), settings.power);
    if (!std::isfinite(weight) || weight < 0.)
        GPERROR("Invalid full Hessian observation weight");
    return weight;
}

HVPFitResult finite_difference_hessian_loss(Potentials::AnyPotential &pot, const Atoms &reference,
                                            const HVPFitSettings &settings, double normalization,
                                            const ForcePullback &pullback)
{
    HVPFitResult result;
    const double weight = hessian_observation_weight(reference, settings, normalization);
    if (weight == 0.)
        return result;
    if (!reference.cartesian)
        GPERROR("Full Hessian fitting requires Cartesian positions");
    for (const auto &position : reference.pos_)
        if (!position.allFinite())
            GPERROR("Non-finite position in full Hessian reference");
    const int atoms = static_cast<int>(reference.pos_.size());
    const int ndof = 3 * atoms; // label preflight also bounded ndof squared
    for (int column = 0; column < ndof; ++column)
    {
        Atoms plus = geometry_copy(reference), minus = geometry_copy(reference);
        plus.pos_[column / 3][column % 3] += settings.step;
        minus.pos_[column / 3][column % 3] -= settings.step;
        if (!plus.pos_[column / 3].allFinite() || !minus.pos_[column / 3].allFinite())
            GPERROR("Non-finite full Hessian displaced position");
        Neighborhoods plus_nbhs(plus, pot.cutoff), minus_nbhs(minus, pot.cutoff);
        minus.resetEFS();
        pot.getEFS(minus, minus_nbhs);
        check_forces(minus);
        plus.resetEFS();
        pot.getEFS(plus, plus_nbhs);
        check_forces(plus);
        const auto target = reference.hessian_.col(column);
        Eigen::Matrix<double, -1, 3> residual(atoms, 3);
        for (int i = 0; i < atoms; ++i)
            residual.row(i) = (-(plus.forces_[i] - minus.forces_[i]) / (2 * settings.step) -
                               target.segment<3>(3 * i))
                                  .transpose();
        const double error = residual.squaredNorm();
        if (!residual.allFinite() || !std::isfinite(error))
            GPERROR("Non-finite full Hessian residual");
        result.squared_error += error;
        result.loss += weight * error;
        result.observations += ndof;
        if (!std::isfinite(result.squared_error) || !std::isfinite(result.loss))
            GPERROR("Non-finite accumulated full Hessian loss");
        if (pullback)
        {
            Eigen::Matrix<double, -1, 3> force_weight = -weight / settings.step * residual;
            if (!force_weight.allFinite())
                GPERROR("Non-finite full Hessian force weight");
            pullback(plus, plus_nbhs, force_weight);
            // Stateful models need the minus cache refreshed after plus VJP.
            minus.resetEFS();
            pot.getEFS(minus, minus_nbhs);
            check_forces(minus);
            force_weight = weight / settings.step * residual;
            if (!force_weight.allFinite())
                GPERROR("Non-finite full Hessian force weight");
            pullback(minus, minus_nbhs, force_weight);
        }
    }
    return result;
}

Eigen::MatrixXd finite_difference_hvp_observations(const Atoms &reference, double step,
                                                   double cutoff, const ForceObservation &forces)
{
    HVPFitSettings{1., 0., step}.validate();
    reference.validate_hvp();
    if (!reference.cartesian || !reference.has_hvp() || !forces)
        GPERROR("HVP observations require Cartesian probes and a force evaluator");
    const int ndof = 3 * reference.size();
    Eigen::MatrixXd result;
    for (int k = 0; k < reference.hvp_directions_.cols(); ++k)
    {
        Atoms plus = geometry_copy(reference), minus = geometry_copy(reference);
        const double epsilon = displace_probe(reference, k, step, plus, minus);
        Neighborhoods plus_nbhs(plus, cutoff), minus_nbhs(minus, cutoff);
        const auto fp = forces(plus, plus_nbhs), fm = forces(minus, minus_nbhs);
        if (fp.rows() != ndof || fm.rows() != ndof || fp.cols() <= 0 || fm.cols() != fp.cols() ||
            !fp.allFinite() || !fm.allFinite())
            GPERROR("HVP force observations require finite matching 3N by columns matrices");
        if (k == 0)
            result.resize(ndof * reference.hvp_directions_.cols(), fp.cols());
        if (fp.cols() != result.cols())
            GPERROR("HVP force observation column count changed");
        result.middleRows(k * ndof, ndof) = -(fp - fm) / (2. * epsilon);
    }
    return result;
}

void finite_difference_hvp_vjp(Potentials::AnyPotential &pot, const Atoms &reference, double step,
                               const Eigen::MatrixXd &cotangents, const ForcePullback &pullback)
{
    HVPFitSettings{1., 0., step}.validate();
    reference.validate_hvp();
    if (!reference.cartesian || !reference.has_hvp() || cotangents.rows() != 3 * reference.size() ||
        cotangents.cols() != reference.hvp_directions_.cols() || !cotangents.allFinite() ||
        !pullback)
        GPERROR("HVP VJP requires Cartesian probes and finite matching output cotangents");
    for (int k = 0; k < cotangents.cols(); ++k)
    {
        Atoms plus = geometry_copy(reference), minus = geometry_copy(reference);
        const double epsilon = displace_probe(reference, k, step, plus, minus);
        Neighborhoods plus_nbhs(plus, pot.cutoff), minus_nbhs(minus, pot.cutoff);
        Eigen::Matrix<double, -1, 3> force_weights(reference.size(), 3);
        for (int i = 0; i < reference.size(); ++i)
            force_weights.row(i) =
                -cotangents.col(k).segment<3>(3 * i).transpose() / (2. * epsilon);
        plus.resetEFS();
        pot.getEFS(plus, plus_nbhs);
        check_forces(plus);
        pullback(plus, plus_nbhs, force_weights);
        force_weights *= -1.;
        minus.resetEFS();
        pot.getEFS(minus, minus_nbhs);
        check_forces(minus);
        pullback(minus, minus_nbhs, force_weights);
    }
}

Atoms curvature_geometry_copy(const Atoms &reference)
{
    return geometry_copy(reference);
}

void validate_curvature_method(const std::string &method)
{
    if (method != "finite_difference" && method != "analytic")
        GPERROR("curvature_method must be finite_difference or analytic");
}

void validate_analytic_curvature(Potentials::AnyPotential &pot, const std::string &method)
{
    validate_curvature_method(method);
    if (method == "analytic" && !pot.supports_analytical_hvp_parameter_gradient())
        GPERROR(
            "curvature_method=analytic requires analytical HVP prediction and parameter gradients");
}

HVPFitResult curvature_loss(Potentials::AnyPotential &pot, const Atoms &reference,
                            const HVPFitSettings &settings, bool hessian, const std::string &method,
                            double normalization, std::span<double> gradient,
                            const ForcePullback &pullback)
{
    validate_curvature_method(method);
    if (method == "finite_difference")
        return hessian
                   ? finite_difference_hessian_loss(pot, reference, settings, normalization,
                                                    pullback)
                   : finite_difference_hvp_loss(pot, reference, settings, normalization, pullback);
    HVPFitResult result;
    const double weight = hessian ? hessian_observation_weight(reference, settings, normalization)
                                  : settings.observation_weight(reference, normalization);
    if (weight == 0.)
        return result;
    validate_analytic_curvature(pot, method);
    if (!reference.cartesian || !pot.supports_analytical_hvp_parameter_gradient_for(reference))
        GPERROR("Analytical curvature fitting requires supported Cartesian geometry");
    if (!gradient.empty() && gradient.size() != size_t(pot.get_NL_coeffs_count()))
        GPERROR("Invalid analytical curvature accumulator size");
    Atoms work = geometry_copy(reference);
    Neighborhoods neighbors(work, pot.cutoff);
    const int dof = 3 * reference.size();
    const int columns = hessian ? dof : reference.hvp_directions_.cols();
    if (dof <= 0 || columns > std::numeric_limits<int>::max() / dof)
        GPERROR("Analytical curvature observation count exceeds integer indexing");
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(dof), product;
    Eigen::VectorXd pending = Eigen::VectorXd::Zero(gradient.size());
    for (int k = 0; k < columns; ++k)
    {
        if (hessian)
        {
            if (k)
                direction[k - 1] = 0.;
            direction[k] = 1.;
        }
        else
            direction = reference.hvp_directions_.col(k);
        pot.applyHessianVectorProduct(work, neighbors, direction, product);
        if (product.size() != dof || !product.allFinite())
            GPERROR("Invalid analytical curvature prediction");
        const Eigen::VectorXd residual =
            product - (hessian ? reference.hessian_.col(k) : reference.hvp_targets_.col(k));
        result.squared_error += residual.squaredNorm();
        result.loss += weight * residual.squaredNorm();
        result.observations += dof;
        if (!gradient.empty())
            pot.AccumulateHVPParameterGradient(work, neighbors, direction, 2. * weight * residual,
                                               {pending.data(), size_t(pending.size())});
    }
    if (!std::isfinite(result.loss) || !std::isfinite(result.squared_error))
        GPERROR("Non-finite analytical curvature loss");
    if (!gradient.empty())
    {
        Eigen::Map<Eigen::VectorXd> output(gradient.data(), gradient.size());
        pending += output;
        if (!pending.allFinite())
            GPERROR("Non-finite analytical curvature gradient");
        output = pending;
    }
    return result;
}

void curvature_vjp(Potentials::AnyPotential &pot, const Atoms &reference, double step, bool hessian,
                   const std::string &method, const Eigen::Ref<const Eigen::VectorXd> &cotangents,
                   std::span<double> gradient, const ForcePullback &pullback)
{
    validate_curvature_method(method);
    if (hessian)
        validate_hessian_fit_label(reference);
    else
        reference.validate_hvp();
    const int dof = 3 * reference.size();
    const int columns = hessian ? dof : reference.hvp_directions_.cols();
    if (cotangents.size() != Eigen::Index(dof) * columns || !cotangents.allFinite())
        GPERROR("Invalid curvature VJP cotangents");
    Atoms work = geometry_copy(reference);
    Neighborhoods neighbors(work, pot.cutoff);
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(dof);
    Eigen::VectorXd pending = Eigen::VectorXd::Zero(gradient.size());
    if (method == "analytic")
    {
        validate_analytic_curvature(pot, method);
        if (gradient.size() != size_t(pot.get_NL_coeffs_count()))
            GPERROR("Invalid analytical curvature VJP accumulator size");
    }
    for (int k = 0; k < columns; ++k)
    {
        if (hessian)
        {
            if (k)
                direction[k - 1] = 0.;
            direction[k] = 1.;
        }
        else
            direction = reference.hvp_directions_.col(k);
        if (method == "analytic")
            pot.AccumulateHVPParameterGradient(work, neighbors, direction,
                                               cotangents.segment(Eigen::Index(k) * dof, dof),
                                               {pending.data(), size_t(pending.size())});
        else
        {
            work.hvp_directions_ = direction;
            work.hvp_targets_ = Eigen::MatrixXd::Zero(dof, 1);
            Eigen::MatrixXd weights = cotangents.segment(Eigen::Index(k) * dof, dof);
            finite_difference_hvp_vjp(pot, work, step, weights, pullback);
        }
    }
    if (method == "analytic")
    {
        Eigen::Map<Eigen::VectorXd> output(gradient.data(), gradient.size());
        pending += output;
        if (!pending.allFinite())
            GPERROR("Non-finite analytical curvature VJP");
        output = pending;
    }
}

} // namespace Training
