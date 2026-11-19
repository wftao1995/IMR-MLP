#include "property_problem.h"
#include "property_checks.h"
#include "property_execution.h"
#include "property_workers.h"
#include "property_metrics.h"
#include "property_row_cache.h"
#include "property_sources.h"
#include "utils/potential_evaluation_counts.h"
#include "conditional_linear.h"
#include <chrono>
#include "mindriver/relax_new.h"
#include "analyse/compute_hessian.h"
#include "tools/constants.h"
#include "potentials/potential_mtp.h"
#include <Eigen/SVD>
#include <memory>
#include <set>
#include <tuple>

namespace Training::Properties
{
namespace
{
Eigen::MatrixXd kernel(const Eigen::MatrixXd &a, int columns, double reference_norm = 0)
{
    if (!a.rows())
        return Eigen::MatrixXd::Identity(columns, columns);
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(a, Eigen::ComputeFullV);
    svd.setThreshold(1e-10);
    // For a product A*R, cancellations can leave only floating-point noise.
    // Rank must then be measured against A, not against that tiny product.
    const int rank = reference_norm > 0
                         ? (svd.singularValues().array() > 1e-10 * reference_norm).count()
                         : svd.rank();
    return svd.matrixV().rightCols(columns - rank);
}

class PropertyCoordinates : public NonlinearCoordinates
{
    const State &state;
    Eigen::VectorXd origin;
    Eigen::MatrixXd basis;

  public:
    explicit PropertyCoordinates(const State &s) : state(s) {}

    void initialize(const Eigen::VectorXd &x) override
    {
        origin = x;
        const int n = x.size(), offset = state.mode == "volume"   ? 1
                                         : state.mode == "strain" ? 6
                                                                  : 0;
        Eigen::MatrixXd a = state.constraint_matrix;
        if (!a.size())
            a.resize(0, n);
        Eigen::VectorXd target = state.constraint_target;
        // Multiplying a constraint equation by a constant must not change its
        // admission tolerance or let gauge rows dominate its numerical rank.
        for (int row = 0; row < a.rows(); ++row)
        {
            const double norm = a.row(row).stableNorm();
            if (norm > 0)
            {
                a.row(row) /= norm;
                target[row] /= norm;
            }
        }
        if (a.rows() && (a * x - target).norm() > state.tolerance)
            throw std::invalid_argument(
                "Property linear constraints must hold at the initial geometry");
        if (state.restricts_motion())
        {
            std::set<int> allowed(state.movable.begin(), state.movable.end());
            for (int i = 0; i < n; ++i)
                if (!allowed.count(i))
                {
                    const int row = a.rows();
                    a.conservativeResize(row + 1, n);
                    a.row(row) = Eigen::VectorXd::Unit(n, i).transpose();
                }
        }
        // Fix only rigid gauge directions which are compatible with the user's constraints.
        // Cluster rotations use a fixed Eckart chart about the input structure.
        if (state.relax_atoms)
        {
            const bool rotation = state.atoms.is_nonperiodic() && !offset;
            Eigen::MatrixXd rigid = Eigen::MatrixXd::Zero(n, rotation ? 6 : 3);
            Eigen::RowVector3d center = Eigen::RowVector3d::Zero();
            for (const auto &p : state.atoms.pos_)
                center += p / double(state.atoms.size());
            for (int i = 0; i < state.atoms.size(); ++i)
            {
                rigid.block<3, 3>(offset + 3 * i, 0).setIdentity();
                if (rotation)
                    for (int j = 0; j < 3; ++j)
                        rigid.block<3, 1>(3 * i, 3 + j) = Eigen::Vector3d::Unit(j).cross(
                            (state.atoms.pos_[i] - center).transpose());
            }
            Eigen::JacobiSVD<Eigen::MatrixXd> rs(rigid, Eigen::ComputeThinU | Eigen::ComputeThinV);
            rs.setThreshold(1e-10);
            rigid = rs.matrixU().leftCols(rs.rank()).eval();
            auto compatible = (rigid * kernel(a * rigid, rigid.cols(), a.stableNorm())).eval();
            const int rows = a.rows();
            a.conservativeResize(rows + compatible.cols(), n);
            a.bottomRows(compatible.cols()) = compatible.transpose();
        }
        basis = kernel(a, n);
    }

    Eigen::VectorXd reduce(const Eigen::VectorXd &x) const override
    {
        return basis.transpose() * (x - origin);
    }

    Eigen::VectorXd lift(const Eigen::VectorXd &q) const override
    {
        return origin + basis * q;
    }

    Eigen::MatrixXd jacobian(const Eigen::VectorXd &) const override
    {
        return basis;
    }

    bool has_curvature() const override
    {
        return true;
    }

    Eigen::MatrixXd curvature(const Eigen::VectorXd &q, const Eigen::VectorXd &) const override
    {
        return Eigen::MatrixXd::Zero(q.size(), q.size());
    }
};

void predict(Potentials::AnyPotential &pot, Atoms &a)
{
    const Detail::ParameterLayout layout(pot);
    a.resetEFS();
    Neighborhoods n(a, pot.cutoff);
    Utils::count_potential_work(Utils::PotentialWork::Efs);
    pot.getEFS(a, n);
    layout.check(pot);
    if (!std::isfinite(a.energy_) || !a.stress_.allFinite() || a.forces_.size() != a.pos_.size())
        throw std::runtime_error("Nonfinite/incomplete property prediction");
    for (const auto &f : a.forces_)
        if (!f.allFinite())
            throw std::runtime_error("Nonfinite property forces");
}

double value(const Expression &e, const Atoms &a, double pressure)
{
    const auto &q = e.quantity;
    if (q == "energy")
        return a.energy_;
    if (q == "enthalpy")
        return a.energy_ + pressure / eVA3_to_GPa * a.get_volume();
    if (q == "force")
        return a.forces_[e.atom][e.component];
    if (q == "virial")
        return a.stress_(e.component / 3, e.component % 3);
    if (q == "natoms")
        return a.size();
    if (q == "position")
        return a.pos_[e.atom][e.component];
    if (q == "length")
        return a.cell_.row(e.component).norm();
    if (q == "area")
        return a.cell_.row((e.component + 1) % 3).cross(a.cell_.row((e.component + 2) % 3)).norm();
    if (q == "angle")
    {
        auto x = a.cell_.row((e.component + 1) % 3), y = a.cell_.row((e.component + 2) % 3);
        double c = x.dot(y) / (x.norm() * y.norm());
        if (!std::isfinite(c) || std::abs(c) >= 1)
            throw std::runtime_error("Singular lattice angle");
        return std::acos(c);
    }
    const double v = Detail::positive_volume(a);
    if (q == "volume")
        return v;
    if (q == "stress")
        return -a.stress_(e.component / 3, e.component % 3) / v;
    if (q == "pressure")
        return a.stress_.trace() / (3 * v);
    throw std::logic_error("Unknown property quantity");
}

Eigen::VectorXd parameter_gradient(Potentials::AnyPotential &pot, Atoms a, const Expression &e)
{
    const Detail::ParameterLayout layout(pot);
    Eigen::VectorXd g = Eigen::VectorXd::Zero(pot.get_NL_coeffs_count());
    double energy = 0;
    Eigen::Matrix<double, -1, 3> force = Eigen::Matrix<double, -1, 3>::Zero(a.size(), 3);
    Eigen::Matrix3d virial = Eigen::Matrix3d::Zero();
    if (e.quantity == "energy" || e.quantity == "enthalpy")
        energy = 1;
    else if (e.quantity == "force")
        force(e.atom, e.component) = 1;
    else if (e.quantity == "virial")
        virial(e.component / 3, e.component % 3) = 1;
    else if (e.quantity == "stress")
        virial(e.component / 3, e.component % 3) = -1 / Detail::positive_volume(a);
    else if (e.quantity == "pressure")
        virial.diagonal().setConstant(1 / (3 * Detail::positive_volume(a)));
    else
        return g;
    Neighborhoods n(a, pot.cutoff);
    a.resetEFS();
    Utils::count_potential_work(Utils::PotentialWork::Efs);
    pot.getEFS(a, n);
    layout.check(pot);
    Eigen::Matrix<double, -1, 3, Eigen::RowMajor> work;
    Utils::count_potential_work(Utils::PotentialWork::ParameterVjp);
    pot.AccumulateEFSCombinationGard(a, n, energy, force, virial, work, g.data());
    layout.check(pot);
    if (!g.allFinite())
        throw std::runtime_error("Nonfinite property parameter gradient");
    return g;
}

struct Scalar
{
    double value;
    Eigen::VectorXd gradient;
};

class StateContext
{
    Potentials::AnyPotential &pot;
    State state;
    std::unique_ptr<RelaxationDrvV2> driver;
    Eigen::VectorXd point;
    Eigen::MatrixXd hessian;
    Eigen::LDLT<Eigen::MatrixXd> factor;
    std::map<std::tuple<std::string, int, int>, Scalar> cache;
    int parameters;
    bool derivatives;
    bool stream_curvature = false, stability_verified = false;
    Detail::ParameterLayout layout;

    Eigen::VectorXd decode(const Eigen::VectorXd &q)
    {
        driver->x = q;
        driver->reverse_modifiers(driver->modifiers_list);
        driver->X2LatPos();
        Eigen::VectorXd raw(9 + 3 * geometry.size());
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                raw[3 * i + j] = driver->atom.cell_(i, j);
        for (int i = 0; i < geometry.size(); ++i)
            raw.segment<3>(9 + 3 * i) = driver->atom.pos_[i].transpose();
        return raw;
    }

    Eigen::MatrixXd analytical_cell_pullback()
    {
        // ComputeHessian explicitly converts native affine-cell blocks to raw
        // cell plus independent Cartesian positions. Pull that physical Hessian
        // through this driver's fixed chart, including the chart curvature.
        Atoms reference = geometry;
        ComputeHessian calculation;
        calculation.request_cell = true;
        calculation.request_fc = true;
        calculation.use_symmetry = false;
        calculation.method = ComputeHessian::HessianMethod::Analytic;
        Eigen::MatrixXd physical;
        calculation.compute(reference, physical, &pot);
        predict(pot, reference);
        const auto inverse = reference.cell_.inverse().eval();
        const double pv = state.pressure / eVA3_to_GPa * Detail::positive_volume(reference);
        Eigen::Matrix3d cell_gradient = -inverse.transpose() * reference.stress_.transpose();
        Eigen::VectorXd raw_gradient(physical.rows());
        for (int i = 0; i < reference.size(); ++i)
        {
            const Eigen::Vector3d f = reference.forces_[i];
            const Eigen::RowVector3d fractional = reference.pos_[i] * inverse;
            cell_gradient.noalias() += fractional.transpose() * f.transpose();
            raw_gradient.segment<3>(9 + 3 * i) = -f;
        }
        cell_gradient += pv * inverse.transpose();
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
            {
                raw_gradient[3 * a + b] = cell_gradient(a, b);
                for (int c = 0; c < 3; ++c)
                    for (int d = 0; d < 3; ++d)
                        physical(3 * a + b, 3 * c + d) +=
                            pv * (inverse(b, a) * inverse(d, c) - inverse(b, c) * inverse(d, a));
            }
        const int n = point.size();
        const auto origin = decode(point);
        Eigen::MatrixXd jacobian(physical.rows(), n), curvature = Eigen::MatrixXd::Zero(n, n);
        Eigen::VectorXd steps(n);
        for (int k = 0; k < n; ++k)
        {
            steps[k] = state.step * std::max(1., std::abs(point[k]));
            Eigen::VectorXd q = point;
            q[k] += steps[k];
            const auto plus = decode(q);
            q[k] -= 2 * steps[k];
            const auto minus = decode(q);
            jacobian.col(k) = (plus - minus) / (2 * steps[k]);
            curvature(k, k) =
                raw_gradient.dot((plus - origin) + (minus - origin)) / (steps[k] * steps[k]);
            for (int j = 0; j < k; ++j)
            {
                q = point;
                q[k] += steps[k];
                q[j] += steps[j];
                const auto pp = decode(q);
                q[j] -= 2 * steps[j];
                const auto pm = decode(q);
                q[k] -= 2 * steps[k];
                const auto mm = decode(q);
                q[j] += 2 * steps[j];
                const auto mp = decode(q);
                curvature(k, j) = curvature(j, k) =
                    raw_gradient.dot((pp - pm) + (mm - mp)) / (4 * steps[k] * steps[j]);
            }
        }
        at(point);
        return jacobian.transpose() * physical * jacobian + curvature;
    }

    // Fourth-order centered differences keep small responses reliable when a
    // direct derivative and its equilibrium correction nearly cancel.
    template <class Evaluate> auto directional(const Eigen::VectorXd &direction, Evaluate evaluate)
    {
        const double norm = direction.cwiseAbs().maxCoeff();
        const double h = state.step / norm;
        at(point + h * direction);
        auto plus = evaluate();
        at(point - h * direction);
        auto minus = evaluate();
        at(point + 2 * h * direction);
        auto plus2 = evaluate();
        at(point - 2 * h * direction);
        auto minus2 = evaluate();
        return ((8 * (plus - minus) - (plus2 - minus2)) / (12 * h)).eval();
    }

    void mixed_weights(const Eigen::VectorXd &direction, Eigen::Matrix<double, -1, 3> &force,
                       Eigen::Matrix3d &virial)
    {
        // Differentiate the physical energy gradient through the frozen chart.
        // Pressure has no explicit parameter derivative. The EFS combination
        // evaluates U_{theta,q} direction without subtracting parameter gradients.
        const double h = state.step / direction.cwiseAbs().maxCoeff();
        const Eigen::VectorXd plus = decode(point + h * direction);
        const Eigen::VectorXd minus = decode(point - h * direction);
        const Eigen::VectorXd plus2 = decode(point + 2 * h * direction);
        const Eigen::VectorXd minus2 = decode(point - 2 * h * direction);
        const Eigen::VectorXd tangent = (8 * (plus - minus) - (plus2 - minus2)) / (12 * h);
        decode(point);
        Eigen::Matrix3d cell;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                cell(i, j) = tangent[3 * i + j];
        const auto inverse = geometry.cell_.inverse().eval();
        virial = -(inverse * cell).transpose();
        force.resize(geometry.size(), 3);
        for (int i = 0; i < geometry.size(); ++i)
            force.row(i) =
                geometry.pos_[i] * inverse * cell - tangent.segment<3>(9 + 3 * i).transpose();
    }

    Eigen::VectorXd mixed_gradient(const Eigen::VectorXd &direction)
    {
        Eigen::Matrix<double, -1, 3> force;
        Eigen::Matrix3d virial;
        mixed_weights(direction, force, virial);
        Atoms scratch = geometry;
        Neighborhoods neighbors(scratch, pot.cutoff);
        scratch.resetEFS();
        Utils::count_potential_work(Utils::PotentialWork::Efs);
        pot.getEFS(scratch, neighbors);
        layout.check(pot);
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(parameters);
        Eigen::Matrix<double, -1, 3, Eigen::RowMajor> work;
        Utils::count_potential_work(Utils::PotentialWork::ParameterVjp);
        pot.AccumulateEFSCombinationGard(scratch, neighbors, 0, force, virial, work,
                                         gradient.data());
        layout.check(pot);
        return gradient;
    }

    void at(const Eigen::VectorXd &q)
    {
        layout.check(pot);
        driver->x = q;
        driver->eval();
        layout.check(pot);
        if (!std::isfinite(driver->f) || !driver->g.allFinite() || !driver->atom.cell_.allFinite())
            throw std::runtime_error("Nonfinite relaxed property state/gradient");
    }

  public:
    Atoms geometry;
    std::string status = "fixed";
    double stationarity = 0;

    bool streaming_response() const
    {
        return stream_curvature && bool(driver) && !stability_verified;
    }

    StateContext(Potentials::AnyPotential &p, const State &s, const Options &options, bool grad,
                 bool defer_curvature = false)
        : pot(p), state(s), parameters(p.get_NL_coeffs_count()), derivatives(grad), layout(p),
          geometry(s.atoms)
    {
        if (!state.atoms.cartesian)
        {
            state.atoms.to_cartesian();
            geometry = state.atoms;
        }
        if (s.fixed_geometry())
        {
            predict(pot, geometry);
            return;
        }
        const int full = (s.relax_atoms ? 3 * s.atoms.size() : 0) + (s.mode == "volume"   ? 1
                                                                     : s.mode == "strain" ? 6
                                                                                          : 0);
        if (full > options.max_relax_dofs ||
            8. * full * full * 8 > double(options.memory_mib) * (1 << 20))
            throw std::runtime_error("Property relaxation curvature exceeds configured workspace");
        driver = std::make_unique<RelaxationDrvV2>();
        auto &d = *driver;
        d.quiet = options.threads > 1;
        d.flags.cartesian = s.mode == "atoms";
        d.flags.atomic_force_recast = false;
        d.flags.dprecond = false;
        d.flags.relax_atom = s.relax_atoms;
        d.flags.fix_shape = s.mode == "volume";
        d.flags.relax_cell = s.mode == "strain";
        d.flags.write_traj = false;
        d.control.trajfile = "";
        d.control.pressure = s.pressure / eVA3_to_GPa;
        d.tol.gtol = s.tolerance;
        d.control.max_iter = s.iterations;
        d.coordinate_map = std::make_shared<PropertyCoordinates>(state);
        d.init(&pot, geometry);
        Utils::count_potential_work(Utils::PotentialWork::Relaxation);
        d.run();
        layout.check(pot);
        if (!d.state_vars.converged)
            throw std::runtime_error("Property state " + s.id + " did not relax: " + d.stop_reason);
        point = d.x;
        at(point);
        geometry = d.atom;
        stationarity = d.g.size() ? d.g.cwiseAbs().maxCoeff() : 0;
        if (!std::isfinite(stationarity) || stationarity > s.tolerance * 1.01)
            throw std::runtime_error("Property state fails stationary-gradient check");
        status = "relaxed";
        curvature_dof_limit = options.max_relax_dofs;
        stream_curvature = options.solver == "alm_lbfgs" && !grad;
        if (!defer_curvature)
            prepare_curvature();
        if (stream_curvature)
            release_curvature();
    }

    int curvature_dof_limit = 0;

    void release_curvature()
    {
        hessian.resize(0, 0);
        factor = Eigen::LDLT<Eigen::MatrixXd>();
    }

    void prepare_curvature()
    {
        if (!driver || hessian.size())
            return;
        auto &d = *driver;
        const int n = point.size();
        if (!n)
            return;
        Utils::count_potential_work(Utils::PotentialWork::Curvature);
        hessian.resize(n, n);
        if (state.mode == "atoms" && (pot.supports_analytical_hessian_for(geometry) ||
                                      pot.supports_analytical_hessian_vector_product_for(geometry)))
        {
            // Honor geometry-dependent capability declarations as well as the
            // global flags; never substitute a positive-definite preconditioner.
            Eigen::MatrixXd raw;
            if (pot.supports_analytical_hessian_for(geometry))
            {
                ComputeHessian calculation;
                calculation.method = ComputeHessian::HessianMethod::Analytic;
                calculation.use_symmetry = false;
                Atoms reference = geometry;
                calculation.compute(reference, raw, &pot);
            }
            else
            {
                const int count = 3 * geometry.size();
                raw.resize(count, count);
                Atoms reference = geometry;
                Neighborhoods neighbors(reference, pot.cutoff);
                for (int k = 0; k < count; ++k)
                {
                    Eigen::VectorXd product;
                    pot.applyHessianVectorProduct(reference, neighbors,
                                                  Eigen::VectorXd::Unit(count, k), product);
                    if (product.size() != count || !product.allFinite())
                        throw std::runtime_error("Invalid property native HVP");
                    raw.col(k) = product;
                }
            }
            const auto j = d.coordinate_jacobian();
            hessian = j.transpose() * raw * j;
        }
        else if ((state.mode == "volume" || state.mode == "strain") &&
                 9 + 3 * geometry.size() <= curvature_dof_limit &&
                 pot.supports_analytical_cell_hessian_for(geometry))
            hessian = analytical_cell_pullback();
        else
            for (int k = 0; k < n; ++k)
            {
                hessian.col(k) = directional(Eigen::VectorXd::Unit(n, k),
                                             [&]
                                             {
                                                 return Eigen::VectorXd(d.g);
                                             });
            }
        at(point);
        if (!hessian.allFinite() ||
            (hessian - hessian.transpose()).norm() > 1e-3 * std::max(1., hessian.norm()))
            throw std::runtime_error(
                "Property curvature is nonfinite or asymmetric; check coordinate difference step");
        hessian = (.5 * (hessian + hessian.transpose())).eval();
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(hessian, Eigen::EigenvaluesOnly);
        if (eig.info() != Eigen::Success ||
            eig.eigenvalues().minCoeff() <=
                1e-9 * std::max(1., eig.eigenvalues().cwiseAbs().maxCoeff()))
            throw std::runtime_error(
                "Property state has an additional zero mode or negative curvature: " + state.id);
        factor.compute(hessian);
        if (factor.info() != Eigen::Success)
            throw std::runtime_error("Property adjoint factorization failed");
        stability_verified = true;
    }

    Scalar quantity(const Expression &e)
    {
        auto key = std::make_tuple(e.quantity, e.atom, e.component);
        if (auto it = cache.find(key); it != cache.end())
            return it->second;
        Scalar out{value(e, geometry, state.pressure),
                   Eigen::VectorXd::Zero(derivatives ? parameters : 0)};
        if (derivatives)
        {
            out.gradient = parameter_gradient(pot, geometry, e);
            if (driver && point.size())
            {
                Eigen::VectorXd dq(point.size());
                for (int k = 0; k < point.size(); ++k)
                {
                    dq[k] = directional(Eigen::VectorXd::Unit(point.size(), k),
                                        [&]
                                        {
                                            Eigen::VectorXd result(1);
                                            result[0] = value(e, driver->atom, state.pressure);
                                            return result;
                                        })[0];
                }
                const Eigen::VectorXd lambda = factor.solve(dq);
                if (!lambda.allFinite() ||
                    (hessian * lambda - dq).norm() > 1e-7 * std::max(1., dq.norm()))
                    throw std::runtime_error("Property adjoint residual failed");
                if (lambda.norm() > 0)
                    out.gradient -= mixed_gradient(lambda);
                at(point);
            }
        }
        if (!std::isfinite(out.value) || !out.gradient.allFinite())
            throw std::runtime_error("Nonfinite property value/gradient");
        cache.emplace(key, out);
        return out;
    }

    // Combine primitive cotangents before asking the potential for a gradient.
    // Weights are held fixed while differentiating geometry (the reverse-mode
    // chain rule already differentiated the expression which produced them).
    Eigen::VectorXd pullback(const std::vector<std::pair<const Expression *, double>> &terms,
                             double extra_energy = 0,
                             const Eigen::Matrix<double, -1, 3> &extra_force = {},
                             const Eigen::Matrix3d &extra_virial = Eigen::Matrix3d::Zero())
    {
        prepare_curvature();

        struct Release
        {
            StateContext &state;

            ~Release()
            {
                if (state.stream_curvature)
                    state.release_curvature();
            }
        } release{*this};

        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(parameters);
        double energy = extra_energy;
        Eigen::Matrix<double, -1, 3> force = Eigen::Matrix<double, -1, 3>::Zero(geometry.size(), 3);
        if (extra_force.size())
            force = extra_force;
        Eigen::Matrix3d virial = extra_virial;
        bool direct = energy != 0 || extra_force.size() || extra_virial.squaredNorm() != 0;
        for (const auto &[expression, weight] : terms)
        {
            if (weight == 0)
                continue;
            const auto &e = *expression;
            if (e.quantity == "energy" || e.quantity == "enthalpy")
                energy += weight;
            else if (e.quantity == "force")
                force(e.atom, e.component) += weight;
            else if (e.quantity == "virial")
                virial(e.component / 3, e.component % 3) += weight;
            else if (e.quantity == "stress")
                virial(e.component / 3, e.component % 3) -=
                    weight / Detail::positive_volume(geometry);
            else if (e.quantity == "pressure")
                virial.diagonal().array() += weight / (3 * Detail::positive_volume(geometry));
            else
                continue;
            direct = true;
        }
        if (driver && point.size())
        {
            Eigen::VectorXd dq = Eigen::VectorXd::Zero(point.size());
            for (int k = 0; k < point.size(); ++k)
            {
                const Eigen::VectorXd derivatives =
                    directional(Eigen::VectorXd::Unit(point.size(), k),
                                [&]
                                {
                                    Eigen::VectorXd values(terms.size());
                                    for (size_t j = 0; j < terms.size(); ++j)
                                        values[j] =
                                            value(*terms[j].first, driver->atom, state.pressure);
                                    return values;
                                });
                for (size_t j = 0; j < terms.size(); ++j)
                    dq[k] += terms[j].second * derivatives[j];
            }
            const Eigen::VectorXd lambda = factor.solve(dq);
            if (!lambda.allFinite() ||
                (hessian * lambda - dq).norm() > 1e-7 * std::max(1., dq.norm()))
                throw std::runtime_error("Property adjoint residual failed");
            if (lambda.norm() > 0)
            {
                Eigen::Matrix<double, -1, 3> mixed_force;
                Eigen::Matrix3d mixed_virial;
                mixed_weights(lambda, mixed_force, mixed_virial);
                force -= mixed_force;
                virial -= mixed_virial;
                direct = true;
            }
            at(point);
        }
        if (direct)
        {
            Atoms scratch = geometry;
            Neighborhoods neighbors(scratch, pot.cutoff);
            scratch.resetEFS();
            Utils::count_potential_work(Utils::PotentialWork::Efs);
            pot.getEFS(scratch, neighbors);
            layout.check(pot);
            Eigen::Matrix<double, -1, 3, Eigen::RowMajor> work;
            Utils::count_potential_work(Utils::PotentialWork::ParameterVjp);
            pot.AccumulateEFSCombinationGard(scratch, neighbors, energy, force, virial, work,
                                             gradient.data());
            layout.check(pot);
        }
        if (!gradient.allFinite())
            throw std::runtime_error("Nonfinite property pullback");
        return gradient;
    }
};
}

Evaluation evaluate_properties(Potentials::AnyPotential &pot, const PropertyProblem &p,
                               bool gradients, bool include_test)
{
    if (mpi.size > 1 && !Detail::property_parallel_active())
    {
        Evaluation result;
        Detail::property_parallel_run(pot,
                                      [&]
                                      {
                                          result =
                                              evaluate_properties(pot, p, gradients, include_test);
                                      });
        return result;
    }
    if (!gradients || mpi.size > 1 || p.options.threads > 1 || p.options.solver == "alm_lbfgs" ||
        p.options.solver == "subspace_cached" ||
        std::any_of(p.observations.begin(), p.observations.end(),
                    [](const auto &o)
                    {
                        return !o.efs_blocks.empty();
                    }))
    {
        PropertyEvaluation evaluation(pot, p, include_test);
        Evaluation result = evaluation.result();
        if (gradients)
        {
            std::vector<int> indices(pot.get_NL_coeffs_count());
            std::iota(indices.begin(), indices.end(), 0);
            double bytes = 0;
            for (const auto &v : result.predictions)
                bytes += double(v.size()) * indices.size() * sizeof(double);
            if (bytes + result.execution.at("managed_workspace_bytes_max") >
                double(p.options.memory_mib) * (1 << 20))
                throw std::runtime_error("Explicit property Jacobian exceeds memory_mib");
            for (size_t i = 0; i < result.predictions.size(); ++i)
                result.jacobians[i].resize(result.predictions[i].size(), indices.size());
            evaluation.visit_rows(
                indices,
                [&](size_t i, int k, const Eigen::VectorXd &row)
                {
                    result.jacobians[i].row(k) = row.transpose();
                },
                bytes);
            result.execution = evaluation.result().execution;
        }
        return result;
    }
    p.validate();
    const Detail::ParameterLayout layout(pot);
    const int n = pot.get_NL_coeffs_count();
    if (gradients && n <= 0)
        throw std::invalid_argument("Potential has no trainable parameters");
    for (const auto &state : p.state_list())
        for (int species : state.atoms.chemmap_)
            if (species < 0 || (pot.species_count > 0 && species >= pot.species_count))
                throw std::invalid_argument("Property state has an invalid model species index");
    std::size_t rows = 0;
    std::set<std::tuple<std::string, std::string, int, int>> primitives;
    std::set<std::string> used_states;
    std::function<void(const Expression &)> collect = [&](const Expression &e)
    {
        if (e.kind == Expression::Quantity)
        {
            primitives.emplace(e.state, e.quantity, e.atom, e.component);
            used_states.insert(e.state);
        }
        for (const auto &child : e.children)
            collect(child);
    };
    for (const auto &o : p.observations)
    {
        if (o.role == "test" && !include_test)
            continue;
        rows += o.components.size();
        for (const auto &e : o.components)
            collect(e);
    }
    // Include cached primitive derivatives and all retained state factorizations,
    // not just the largest individual Jacobian or Hessian.
    double workspace = gradients ? (double(rows) + primitives.size()) * n * 8 : 0;
    for (const auto &s : p.state_list())
        if (used_states.count(s.id) && !s.fixed_geometry())
        {
            double full = (s.relax_atoms ? 3. * s.atom_count() : 0) + (s.mode == "volume"   ? 1
                                                                       : s.mode == "strain" ? 6
                                                                                            : 0);
            if (s.mode != "atoms" && 9 + 3 * s.atom_count() <= p.options.max_relax_dofs)
                full = std::max(full, 9. + 3 * s.atom_count());
            workspace += 8 * full * full * 8;
        }
    if (workspace > double(p.options.memory_mib) * (1 << 20))
        throw std::runtime_error("Property evaluation exceeds configured workspace");
    std::map<std::string, size_t> ids;
    for (size_t i = 0; i < p.state_list().size(); ++i)
        ids[p.state_list()[i].id] = i;
    std::vector<std::unique_ptr<StateContext>> states(p.state_list().size());
    std::function<Scalar(const Expression &)> eval = [&](const Expression &e) -> Scalar
    {
        if (e.kind == Expression::Constant)
            return {e.constant, Eigen::VectorXd::Zero(gradients ? n : 0)};
        if (e.kind == Expression::Quantity)
        {
            auto i = ids.at(e.state);
            if (!states[i])
                states[i] =
                    std::make_unique<StateContext>(pot, p.state_list()[i], p.options, gradients);
            return states[i]->quantity(e);
        }
        if (e.kind == Expression::Sum)
        {
            Scalar result{0, Eigen::VectorXd::Zero(gradients ? n : 0)};
            for (size_t i = 0; i < e.children.size(); ++i)
            {
                auto c = eval(e.children[i]);
                result.value += e.coefficients[i] * c.value;
                result.gradient += e.coefficients[i] * c.gradient;
            }
            return result;
        }
        if (e.kind == Expression::Maximum || e.kind == Expression::Minimum)
        {
            std::vector<Scalar> candidates;
            for (const auto &child : e.children)
                candidates.push_back(eval(child));
            size_t active = 0;
            const double sign = e.kind == Expression::Maximum ? 1 : -1;
            for (size_t i = 0; i < candidates.size(); ++i)
            {
                if (!std::isfinite(candidates[i].value) || !candidates[i].gradient.allFinite())
                    throw std::runtime_error("Nonfinite property extremum input");
                if (sign * candidates[i].value > sign * candidates[active].value)
                    active = i;
            }
            const auto &result = candidates[active];
            if (gradients)
                for (const auto &c : candidates)
                    if (std::abs(c.value - result.value) <=
                            1e-12 * std::max(1., std::abs(result.value)) &&
                        (c.gradient - result.gradient).norm() >
                            1e-10 * std::max(1., result.gradient.norm()))
                        throw std::runtime_error(
                            "Nondifferentiable property extremum: tied active values");
            return result;
        }
        auto numerator = eval(e.children[0]), denominator = eval(e.children[1]);
        if (!std::isfinite(denominator.value) || denominator.value == 0)
            throw std::runtime_error("Property denominator is zero/nonfinite");
        double v = numerator.value / denominator.value;
        return {v, (numerator.gradient - v * denominator.gradient) / denominator.value};
    };
    Evaluation r;
    r.predictions.resize(p.observations.size());
    r.jacobians.resize(p.observations.size());
    for (size_t i = 0; i < p.observations.size(); ++i)
    {
        const auto &o = p.observations[i];
        if (o.role == "test" && !include_test)
            continue;
        auto &v = r.predictions[i];
        auto &j = r.jacobians[i];
        v.resize(o.components.size());
        if (gradients)
            j.resize(v.size(), n);
        for (int k = 0; k < v.size(); ++k)
        {
            auto s = eval(o.components[k]);
            v[k] = s.value;
            if (gradients)
                j.row(k) = s.gradient.transpose();
        }
        if (!v.allFinite() || !j.allFinite())
            throw std::runtime_error("Nonfinite composed property");
        if (o.role == "fit" && o.weight > 0)
            r.loss += o.weight * ((v - o.targets) / o.scale).squaredNorm() / v.size();
    }
    if (!std::isfinite(r.loss))
        throw std::runtime_error("Nonfinite property loss; check error scales and targets");
    for (size_t i = 0; i < states.size(); ++i)
    {
        r.geometries.push_back(states[i] ? states[i]->geometry : p.state_list()[i].atoms);
        r.state_status.push_back(states[i] ? states[i]->status : "not_evaluated");
        r.stationarity.push_back(states[i] ? states[i]->stationarity : 0);
    }
    layout.check(pot);
    return r;
}

struct PropertyEvaluation::Impl
{
    Potentials::AnyPotential &potential;
    const PropertyProblem &problem;
    Detail::ParameterLayout layout;
    Eigen::VectorXd parameters;
    Evaluation evaluation;
    std::map<std::string, size_t> ids;
    std::shared_ptr<Detail::PropertyWorkers> workers;
    std::vector<std::unique_ptr<StateContext>> states;
    std::map<const Expression *, double> values;
    std::set<const Expression *> checked_extrema;

    struct FeatureCache
    {
        size_t state = std::numeric_limits<size_t>::max();
        Eigen::MatrixXd features;
    };

    std::vector<FeatureCache> feature_caches;
    std::vector<int> state_worker;
    std::vector<std::vector<size_t>> worker_states;
    double workspace_bytes = 0, external_workspace_bytes = 0, feature_budget_bytes = 0;
    double graph_bytes = 0, geometry_bytes = 0, adjoint_bytes = 0, communication_bytes = 0;
    using Key = std::tuple<std::string, std::string, int, int>;
    using Terms = std::map<Key, std::pair<const Expression *, double>>;
    std::vector<int> owners;
    std::map<Key, double> primitive_values;
    std::unique_ptr<Detail::PropertyRowCache> affine_cache;
    std::vector<int> affine_parameters;
    std::vector<Eigen::VectorXd> affine_anchor;
    std::unique_ptr<Detail::PropertyRowCache> projected_cache;
    Eigen::MatrixXd cached_basis;
    Eigen::VectorXd cached_scales;
    std::vector<Eigen::MatrixXd> cached_grams;
    size_t cache_budget_bytes = 0;
    double reported_cache_read = 0, reported_cache_write = 0, reported_cache_io = 0;
    double projection_read_bytes = 0, projection_write_bytes = 0, projection_io_seconds = 0;

    void retire_projection()
    {
        if (projected_cache)
        {
            projection_read_bytes += projected_cache->read_bytes;
            projection_write_bytes += projected_cache->write_bytes;
            projection_io_seconds += projected_cache->io_seconds;
            projected_cache.reset();
        }
    }

    std::uint64_t cache_identity = 0;
    std::string cache_model_identity;

    std::uint64_t identity() const
    {
        std::uint64_t hash = 14695981039346656037ULL;
        const auto mix = [&](std::uint64_t value)
        {
            hash = (hash ^ value) * 1099511628211ULL;
        };
        const auto text = [&](const std::string &value)
        {
            for (unsigned char c : value)
                mix(c);
            mix(value.size());
        };
        const auto real = [&](double value)
        {
            mix(std::bit_cast<std::uint64_t>(value));
        };
        text(typeid(potential).name());
        real(potential.cutoff);
        mix(potential.species_count);
        std::set<std::string> files;
        for (const auto &state : problem.state_list())
        {
            text(state.id);
            text(state.mode);
            mix(state.atom_count());
            mix(Detail::property_geometry_identity(state.atoms));
            text(state.source_file);
            mix(state.source_frame);
            mix(state.source_identity);
            if (!state.source_file.empty() && files.insert(state.source_file).second)
            {
                mix(std::filesystem::file_size(state.source_file));
                mix(std::filesystem::last_write_time(state.source_file).time_since_epoch().count());
            }
        }
        std::function<void(const Expression &)> expression = [&](const Expression &e)
        {
            mix(e.kind);
            real(e.constant);
            text(e.state);
            text(e.quantity);
            mix(e.atom);
            mix(e.component);
            for (double c : e.coefficients)
                real(c);
            for (const auto &child : e.children)
                expression(child);
        };
        for (const auto &o : problem.observations)
        {
            text(o.id);
            text(o.role);
            real(o.scale);
            real(o.weight);
            for (double target : o.targets)
                real(target);
            for (const auto &e : o.components)
                expression(e);
            for (const auto &b : o.efs_blocks)
            {
                text(b.state);
                text(b.channel);
                mix(b.begin);
                mix(b.count);
                mix(b.atoms);
            }
        }
        return hash;
    }

    void affine_current() const
    {
        layout.check(potential);
        if (identity() != cache_identity)
            throw std::logic_error(
                "Property geometry, expressions or model structure changed; rebuild affine cache");
        Eigen::VectorXd now(parameters.size());
        potential.nl_get_coeffs(now.data());
        if (!now.allFinite())
            throw std::logic_error("Nonfinite cached property parameters");
        const Eigen::VectorXd live = now;
        for (int index : affine_parameters)
            now[index] = parameters[index];
        if (!now.allFinite() || (now.array() != parameters.array()).any())
            throw std::logic_error("Frozen property parameters changed; rebuild affine cache");
        // Normalize only selected coefficients when checking the complete physical
        // model. This also covers frozen children and basis metadata not in the
        // packed training vector. No old response is reused across parameter points.
        const bool changed = (live.array() != parameters.array()).any();
        std::string signature;
        try
        {
            if (changed)
                potential.nl_set_coeffs(parameters.data());
            signature = Detail::property_model_fingerprint(potential);
        }
        catch (...)
        {
            if (changed)
                potential.nl_set_coeffs(live.data());
            throw;
        }
        if (changed)
            potential.nl_set_coeffs(live.data());
        if (signature != cache_model_identity)
            throw std::logic_error("Frozen model structure changed; rebuild affine cache");
    }

    void cache_metrics()
    {
        if (!affine_cache)
            return;
        auto &m = evaluation.execution;
        m["affine_cache_memory_bytes_local"] = affine_cache->memory_bytes();
        m["affine_cache_disk_bytes_local"] = affine_cache->disk_bytes();
        m["affine_cache_read_bytes_local"] = affine_cache->read_bytes;
        m["affine_cache_write_bytes_local"] = affine_cache->write_bytes;
        m["affine_cache_io_seconds_local"] = affine_cache->io_seconds;
        if (projected_cache)
        {
            m["affine_projection_cache_memory_bytes_local"] = projected_cache->memory_bytes();
            m["affine_projection_cache_disk_bytes_local"] = projected_cache->disk_bytes();
            m["affine_projection_cache_read_bytes_local"] =
                projection_read_bytes + projected_cache->read_bytes;
            m["affine_projection_cache_write_bytes_local"] =
                projection_write_bytes + projected_cache->write_bytes;
            m["affine_projection_cache_io_seconds_local"] =
                projection_io_seconds + projected_cache->io_seconds;
        }
        external_workspace_bytes =
            affine_cache->memory_bytes() + (projected_cache ? projected_cache->memory_bytes() : 0);
        const double read = affine_cache->read_bytes + projection_read_bytes +
                            (projected_cache ? projected_cache->read_bytes : 0);
        const double write = affine_cache->write_bytes + projection_write_bytes +
                             (projected_cache ? projected_cache->write_bytes : 0);
        const double io = affine_cache->io_seconds + projection_io_seconds +
                          (projected_cache ? projected_cache->io_seconds : 0);
        Detail::record(Detail::Metric::CacheReadBytes, read - reported_cache_read);
        Detail::record(Detail::Metric::CacheWriteBytes, write - reported_cache_write);
        Detail::record(Detail::Metric::CacheIoSeconds, io - reported_cache_io);
        Detail::record(Detail::Metric::CacheMemoryPeak, external_workspace_bytes);
        Detail::record(Detail::Metric::CacheDiskPeak,
                       affine_cache->disk_bytes() +
                           (projected_cache ? projected_cache->disk_bytes() : 0));
        reported_cache_read = read;
        reported_cache_write = write;
        reported_cache_io = io;
        for (const auto &gram : cached_grams)
            external_workspace_bytes += gram.size() * sizeof(double);
    }

    Impl(Potentials::AnyPotential &pot, const PropertyProblem &p, bool include_test,
         bool retain_geometry)
        : potential(pot), problem(p), layout(pot), parameters(pot.get_NL_coeffs_count()),
          states(p.state_list().size())
    {
        const auto start = std::chrono::steady_clock::now();
        const bool defer_curvature = !retain_geometry && p.options.solver == "alm_lbfgs";
        // Training needs the stability check even when no geometry report is requested.
        retain_geometry = retain_geometry && !Detail::property_uses_training_partition();
        double state_seconds = 0, relax_seconds = 0;
        std::set<std::string> used;
        std::map<Key, const Expression *> required;
        Detail::property_collective(
            [&]
            {
                p.validate();
                if (parameters.size())
                    pot.nl_get_coeffs(parameters.data());
                if (!parameters.allFinite())
                    throw std::runtime_error("Nonfinite property parameters");
                size_t nodes = 0, rows = 0;
                std::function<void(const Expression &)> collect = [&](const Expression &e)
                {
                    ++nodes;
                    if (e.kind == Expression::Quantity)
                    {
                        used.insert(e.state);
                        required.emplace(Key{e.state, e.quantity, e.atom, e.component}, &e);
                    }
                    for (const auto &child : e.children)
                        collect(child);
                };
                for (const auto &o : p.observations)
                    if (include_test || o.role != "test")
                    {
                        rows += o.size();
                        for (const auto &e : o.components)
                            collect(e);
                        for (const auto &block : o.efs_blocks)
                        {
                            used.insert(block.state);
                            ++nodes;
                        }
                    }
                // Account for the graph, cotangents, parameter scratch and all retained
                // state Hessians. There is deliberately no rows * parameters allocation.
                graph_bytes = double(nodes) * 192 + double(rows) * 64;
                double bytes = graph_bytes + parameters.size() * 64.;
                communication_bytes = (required.size() + 2. * p.observations.size()) * 8;
                owners = Detail::property_state_owners(p, include_test);
                for (size_t i = 0; i < p.state_list().size(); ++i)
                {
                    const auto &s = p.state_list()[i];
                    ids.emplace(s.id, i);
                    if (!used.count(s.id))
                        continue;
                    for (int species : s.atoms.chemmap_)
                        if (species < 0 || (pot.species_count > 0 && species >= pot.species_count))
                            throw std::invalid_argument(
                                "Property state has an invalid model species index");
                    if (owners[i] == mpi.rank || retain_geometry)
                        geometry_bytes += double(s.atom_count()) * 512;
                    if (mpi.size > 1)
                        communication_bytes = std::max(
                            communication_bytes, (20. + 6. * s.atom_count()) * sizeof(double));
                    if (!s.fixed_geometry() && owners[i] == mpi.rank)
                    {
                        double n =
                            (s.relax_atoms ? 3. * s.atom_count() : 0) + (s.mode == "volume"   ? 1
                                                                         : s.mode == "strain" ? 6
                                                                                              : 0);
                        if (s.mode != "atoms" && 9 + 3 * s.atom_count() <= p.options.max_relax_dofs)
                            n = std::max(n, 9. + 3 * s.atom_count());
                        if (p.options.solver == "alm_lbfgs")
                            adjoint_bytes = std::max(adjoint_bytes, 64 * n * n * p.options.threads);
                        else
                            adjoint_bytes += 64 * n * n;
                    }
                }
                bytes += geometry_bytes + adjoint_bytes + communication_bytes;
                if (bytes > double(p.options.memory_mib) * (1 << 20))
                    throw std::runtime_error("Property pullback workspace exceeds memory_mib");
                workspace_bytes = bytes;
                evaluation.predictions.resize(p.observations.size());
                evaluation.jacobians.resize(p.observations.size());
                workers = Detail::property_workers(
                    pot, p.options.threads, double(p.options.memory_mib) * (1 << 20) - bytes);
                workspace_bytes += workers->model_bytes;
                // One full gradient per worker, without an observations-by-parameters array.
                workspace_bytes += workers->size() * parameters.size() * sizeof(double);
                if (workspace_bytes > double(p.options.memory_mib) * (1 << 20))
                    throw std::runtime_error("Property worker gradient buffers exceed memory_mib");
                worker_states.resize(workers->size());
                feature_caches.resize(workers->size());
                state_worker.assign(p.state_list().size(), -1);
                std::vector<double> costs(workers->size(), 0);
                std::vector<size_t> local;
                for (size_t i = 0; i < p.state_list().size(); ++i)
                    if (used.count(p.state_list()[i].id) && owners[i] == mpi.rank)
                        local.push_back(i);
                auto cost = [&](size_t i)
                {
                    const double n = p.state_list()[i].atom_count();
                    return p.state_list()[i].fixed_geometry() ? n : n * n * n + 100 * n;
                };
                std::stable_sort(local.begin(), local.end(),
                                 [&](size_t a, size_t b)
                                 {
                                     return cost(a) == cost(b)
                                                ? p.state_list()[a].id < p.state_list()[b].id
                                                : cost(a) > cost(b);
                                 });
                for (size_t i : local)
                {
                    const int worker = std::min_element(costs.begin(), costs.end()) - costs.begin();
                    state_worker[i] = worker;
                    worker_states[worker].push_back(i);
                    costs[worker] += cost(i);
                }
                if (typeid(pot) == typeid(Potentials::PotMTP))
                {
                    const auto &mtp = static_cast<const Potentials::PotMTP &>(pot);
                    for (const auto &partition : worker_states)
                    {
                        double largest = 0;
                        for (size_t i : partition)
                            largest = std::max(largest,
                                               16. * (1 + 3 * p.state_list()[i].atom_count() + 9) *
                                                   mtp.lin_coeff_size);
                        feature_budget_bytes += largest;
                    }
                }
                std::vector<double> elapsed(workers->size()), relaxed_elapsed(workers->size());
                workers->run(
                    [&](int worker)
                    {
                        Detail::PropertySources sources;
                        auto order = worker_states[worker];
                        std::stable_sort(order.begin(), order.end(),
                                         [&](size_t a, size_t b)
                                         {
                                             const auto &x = p.state_list()[a],
                                                        &y = p.state_list()[b];
                                             return std::tie(x.source_file, x.source_frame) <
                                                    std::tie(y.source_file, y.source_frame);
                                         });
                        for (size_t i : order)
                        {
                            const auto state_start = std::chrono::steady_clock::now();
                            State source = p.state_list()[i];
                            if (p.training_frames && p.training_frames->contains(i))
                                source.atoms = p.training_frames->at(i);
                            else if (!source.source_file.empty())
                                source.atoms = sources.read(source);
                            for (int species : source.atoms.chemmap_)
                                if (species < 0 ||
                                    (pot.species_count > 0 && species >= pot.species_count))
                                    throw std::invalid_argument(
                                        "Property source has invalid model species");
                            states[i] = std::make_unique<StateContext>(
                                workers->model(worker), source, p.options, false, defer_curvature);
                            const double seconds =
                                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                              state_start)
                                    .count();
                            elapsed[worker] += seconds;
                            if (!p.state_list()[i].fixed_geometry())
                                relaxed_elapsed[worker] += seconds;
                        }
                    });
                state_seconds = *std::max_element(elapsed.begin(), elapsed.end());
                relax_seconds = *std::max_element(relaxed_elapsed.begin(), relaxed_elapsed.end());
            });
        Eigen::VectorXd primitive;
        Detail::property_collective(
            [&]
            {
                primitive = Eigen::VectorXd::Zero(required.size());
                size_t row = 0;
                for (const auto &[key, e] : required)
                {
                    const size_t state = ids.at(e->state);
                    if (owners[state] == mpi.rank)
                        primitive[row] = states[state]->quantity(*e).value;
                    ++row;
                }
            });
        Detail::property_sum(primitive.data(), primitive.size());
        Detail::property_collective(
            [&]
            {
                for (size_t i = 0; i < p.observations.size(); ++i)
                {
                    const auto &o = p.observations[i];
                    if (o.efs_blocks.empty() || (!include_test && o.role == "test"))
                        continue;
                    auto &v = evaluation.predictions[i];
                    v = Eigen::VectorXd::Zero(o.size());
                    for (const auto &block : o.efs_blocks)
                    {
                        const size_t state = ids.at(block.state);
                        if (owners[state] != mpi.rank)
                            continue;
                        const auto &a = states[state]->geometry;
                        if (block.channel == "energy_per_atom")
                            v[block.begin] = a.energy_ / block.atoms;
                        else if (block.channel == "force")
                            for (int k = 0; k < block.count; ++k)
                                v[block.begin + k] = a.forces_[k / 3][k % 3];
                        else
                            for (int k = 0; k < 9; ++k)
                                v[block.begin + k] =
                                    -a.stress_(k / 3, k % 3) / Detail::positive_volume(a);
                    }
                }
            });
        for (size_t i = 0; i < p.observations.size(); ++i)
            if (!p.observations[i].efs_blocks.empty())
                Detail::property_sum(evaluation.predictions[i].data(),
                                     evaluation.predictions[i].size());
        Detail::property_collective(
            [&]
            {
                size_t row = 0;
                for (const auto &[key, e] : required)
                    primitive_values.emplace(key, primitive[row++]);
                for (size_t i = 0; i < p.observations.size(); ++i)
                {
                    const auto &o = p.observations[i];
                    if (!include_test && o.role == "test")
                        continue;
                    auto &v = evaluation.predictions[i];
                    if (o.efs_blocks.empty())
                    {
                        v.resize(o.components.size());
                        for (int k = 0; k < v.size(); ++k)
                            v[k] = forward(o.components[k]);
                    }
                    if (o.role == "fit" && o.weight > 0 && !o.global_components)
                        evaluation.loss +=
                            o.weight * ((v - o.targets) / o.scale).squaredNorm() / v.size();
                }
                if (!std::isfinite(evaluation.loss))
                    throw std::runtime_error(
                        "Nonfinite property loss; check error scales and targets");
                for (size_t i = 0; i < states.size(); ++i)
                {
                    if (retain_geometry)
                        evaluation.geometries.push_back(states[i] ? states[i]->geometry
                                                                  : p.state_list()[i].atoms);
                    evaluation.state_status.push_back(
                        used.count(p.state_list()[i].id)
                            ? (p.state_list()[i].fixed_geometry() ? "fixed" : "relaxed")
                            : "not_evaluated");
                    evaluation.stationarity.push_back(states[i] ? states[i]->stationarity : 0);
                }
                current();
            });
#ifdef IMRMLP_MPI
        if (retain_geometry && mpi.size > 1)
            for (size_t i = 0; i < states.size(); ++i)
            {
                if (!used.count(p.state_list()[i].id))
                    continue;
                const int n = p.state_list()[i].atom_count();
                Eigen::VectorXd transport;
                Detail::property_collective(
                    [&]
                    {
                        if (n > (std::numeric_limits<int>::max() - 20) / 7 ||
                            double(20 + 7 * n) * sizeof(double) >
                                double(p.options.memory_mib) * (1 << 20))
                            throw std::runtime_error("Property geometry report exceeds memory_mib");
                        transport.resize(20 + 7 * n);
                        if (mpi.rank == owners[i])
                        {
                            const auto &a = states[i]->geometry;
                            transport.head(9) =
                                Eigen::Map<const Eigen::VectorXd>(a.cell_.data(), 9);
                            for (int j = 0; j < n; ++j)
                            {
                                transport.segment<3>(9 + 3 * j) = a.pos_[j].transpose();
                                transport.segment<3>(9 + 3 * n + 3 * j) = a.forces_[j];
                                transport[20 + 6 * n + j] = a.chemmap_[j];
                            }
                            transport[9 + 6 * n] = a.energy_;
                            transport.segment(10 + 6 * n, 9) =
                                Eigen::Map<const Eigen::VectorXd>(a.stress_.data(), 9);
                            transport[19 + 6 * n] = states[i]->stationarity;
                        }
                    });
                {
                    Detail::MetricTimer communication(Detail::Metric::Communication);
                    MPI_Bcast(transport.data(), transport.size(), MPI_DOUBLE, owners[i], mpi.comm);
                }
                Detail::property_collective(
                    [&]
                    {
                        evaluation.stationarity[i] = transport[19 + 6 * n];
                        if (mpi.rank == 0)
                        {
                            auto &a = evaluation.geometries[i];
                            a.cell_ = Eigen::Map<const Eigen::Matrix3d>(transport.data());
                            a.pos_.resize(n);
                            a.forces_.resize(n);
                            a.chemmap_.resize(n);
                            for (int j = 0; j < n; ++j)
                            {
                                a.pos_[j] = transport.segment<3>(9 + 3 * j).transpose();
                                a.forces_[j] = transport.segment<3>(9 + 3 * n + 3 * j);
                                a.chemmap_[j] = int(transport[20 + 6 * n + j]);
                            }
                            a.energy_ = transport[9 + 6 * n];
                            a.stress_ =
                                Eigen::Map<const Eigen::Matrix3d>(transport.data() + 10 + 6 * n);
                            a.cartesian = true;
                        }
                    });
            }
#endif
        Eigen::MatrixXd totals = Eigen::MatrixXd::Zero(p.observations.size(), 2);
        std::function<int(const Expression &)> residual_owner = [&](const Expression &e)
        {
            int owner = e.kind == Expression::Quantity ? owners[ids.at(e.state)] : mpi.size;
            for (const auto &child : e.children)
                owner = std::min(owner, residual_owner(child));
            return owner;
        };
        Detail::property_collective(
            [&]
            {
                for (size_t i = 0; i < p.observations.size(); ++i)
                    for (int k = 0; k < evaluation.predictions[i].size(); ++k)
                    {
                        int owner = residual_owner(p.observations[i].component(k));
                        if (owner == mpi.size)
                            owner = 0;
                        if (owner == mpi.rank)
                        {
                            double residual =
                                evaluation.predictions[i][k] - p.observations[i].target(k);
                            totals(i, 0) += residual * residual;
                            totals(i, 1) += 1.;
                        }
                    }
            });
        Detail::property_sum(totals.data(), totals.size());
        evaluation.squared_errors = totals.col(0);
        evaluation.component_counts = totals.col(1);
        evaluation.loss = 0;
        for (size_t i = 0; i < p.observations.size(); ++i)
            if (p.observations[i].role == "fit" && p.observations[i].weight > 0 && totals(i, 1) > 0)
                evaluation.loss +=
                    p.observations[i].weight * totals(i, 0) /
                    (totals(i, 1) * p.observations[i].scale * p.observations[i].scale);
        double metrics[] = {state_seconds, relax_seconds, workspace_bytes,
                            double(std::count(owners.begin(), owners.end(), mpi.rank))};
#ifdef IMRMLP_MPI
        if (mpi.size > 1)
        {
            Detail::MetricTimer communication(Detail::Metric::Communication);
            MPI_Allreduce(MPI_IN_PLACE, metrics, 4, MPI_DOUBLE, MPI_MAX, mpi.comm);
        }
#endif
        evaluation.execution = {
            {"ranks", mpi.size},
            {"threads_per_rank", workers->size()},
            {"model_copy_bytes_estimate", workers->model_bytes},
            {"worker_construction_seconds", workers->construction_seconds},
            {"state_seconds_max", metrics[0]},
            {"relax_seconds_max", metrics[1]},
            {"managed_workspace_bytes_max", metrics[2]},
            {"owned_states_max", metrics[3]},
            {"memory_mib_per_rank", double(p.options.memory_mib)},
            {"graph_workspace_bytes_estimate_local", graph_bytes},
            {"geometry_workspace_bytes_estimate_local", geometry_bytes},
            {"adjoint_workspace_bytes_estimate_local", adjoint_bytes},
            {"communication_buffer_bytes_estimate_local", communication_bytes},
            {"feature_cache_bytes_estimate_local", 0},
            {"forward_seconds",
             std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()}};
        Detail::record(Detail::Metric::Forward, evaluation.execution.at("forward_seconds"));
        Detail::record(Detail::Metric::States, metrics[0]);
        Detail::record(Detail::Metric::Relaxation, metrics[1]);
        Detail::record(Detail::Metric::ManagedPeak, metrics[2]);
        Detail::record(Detail::Metric::ModelCopyPeak, workers->model_bytes);
        Detail::record(Detail::Metric::GraphPeak, graph_bytes);
        Detail::record(Detail::Metric::AdjointPeak, adjoint_bytes);
        Detail::record(Detail::Metric::CommunicationPeak, communication_bytes);
        Detail::record(Detail::Metric::WorkerConstruction, workers->construction_seconds);
        Detail::record(Detail::Metric::Evaluations, 1);
    }

    void current() const
    {
        layout.check(potential);
        Eigen::VectorXd now(parameters.size());
        if (now.size())
            potential.nl_get_coeffs(now.data());
        if (!now.allFinite() || (now.array() != parameters.array()).any())
            throw std::logic_error(
                "Property evaluation parameters changed; create a fresh evaluation");
    }

    void report_workspace()
    {
        double feature = 0;
        if (std::any_of(feature_caches.begin(), feature_caches.end(),
                        [](const auto &cache)
                        {
                            return cache.features.size() != 0;
                        }))
            feature = feature_budget_bytes;
        evaluation.execution["feature_cache_bytes_estimate_local"] = feature;
        double peak = workspace_bytes + external_workspace_bytes + feature;
#ifdef IMRMLP_MPI
        if (mpi.size > 1)
        {
            Detail::MetricTimer communication(Detail::Metric::Communication);
            MPI_Allreduce(MPI_IN_PLACE, &peak, 1, MPI_DOUBLE, MPI_MAX, mpi.comm);
        }
#endif
        auto &reported = evaluation.execution["managed_workspace_bytes_max"];
        reported = std::max(reported, peak);
        Detail::record(Detail::Metric::ManagedPeak, peak);
        Detail::record(Detail::Metric::FeaturePeak, feature);
    }

    double forward(const Expression &e)
    {
        if (auto it = values.find(&e); it != values.end())
            return it->second;
        double result = 0;
        if (e.kind == Expression::Constant)
            result = e.constant;
        else if (e.kind == Expression::Quantity)
            result = primitive_values.at({e.state, e.quantity, e.atom, e.component});
        else if (e.kind == Expression::Sum)
            for (size_t i = 0; i < e.children.size(); ++i)
                result += e.coefficients[i] * forward(e.children[i]);
        else if (e.kind == Expression::Ratio)
        {
            const double a = forward(e.children[0]), b = forward(e.children[1]);
            if (b == 0 || !std::isfinite(b))
                throw std::runtime_error("Property denominator is zero/nonfinite");
            result = a / b;
        }
        else
        {
            result = forward(e.children.front());
            for (const auto &child : e.children)
            {
                const double v = forward(child);
                result = e.kind == Expression::Maximum ? std::max(result, v) : std::min(result, v);
            }
        }
        if (!std::isfinite(result))
            throw std::runtime_error("Nonfinite composed property");
        values.emplace(&e, result);
        return result;
    }

    Eigen::VectorXd pullback(const Terms &terms, bool sum = true,
                             const std::vector<Eigen::VectorXd> *compact_weights = nullptr)
    {
        Eigen::VectorXd gradient;
        const auto accumulate = [&]
        {
            std::vector<std::vector<std::pair<const Expression *, double>>> local(states.size());
            std::vector<double> energy(states.size(), 0);
            std::vector<Eigen::Matrix<double, -1, 3>> forces(states.size());
            std::vector<Eigen::Matrix3d> virials(states.size(), Eigen::Matrix3d::Zero());
            std::vector<bool> active_state(states.size(), false);
            for (const auto &[key, term] : terms)
                if (term.second != 0 && owners[ids.at(term.first->state)] == mpi.rank)
                    local[ids.at(term.first->state)].push_back(term);
            for (size_t i = 0; i < local.size(); ++i)
                active_state[i] =
                    !local[i].empty() || (states[i] && states[i]->streaming_response());
            if (compact_weights)
                for (size_t i = 0; i < problem.observations.size(); ++i)
                    for (const auto &block : problem.observations[i].efs_blocks)
                    {
                        const size_t state = ids.at(block.state);
                        if (owners[state] != mpi.rank || !(*compact_weights)[i].size())
                            continue;
                        const auto weights =
                            (*compact_weights)[i].segment(block.begin, block.count);
                        if (weights.isZero(0))
                            continue;
                        active_state[state] = true;
                        if (block.channel == "energy_per_atom")
                            energy[state] += weights[0] / block.atoms;
                        else if (block.channel == "force")
                        {
                            if (!forces[state].size())
                                forces[state] = Eigen::Matrix<double, -1, 3>::Zero(block.atoms, 3);
                            for (int k = 0; k < block.count; ++k)
                                forces[state](k / 3, k % 3) += weights[k];
                        }
                        else
                            for (int k = 0; k < 9; ++k)
                                virials[state](k / 3, k % 3) -=
                                    weights[k] / Detail::positive_volume(states[state]->geometry);
                    }
            gradient = Eigen::VectorXd::Zero(parameters.size());
            const auto active = std::count(active_state.begin(), active_state.end(), true);
            if (workers->size() == 1 || active <= 1)
            {
                Detail::property_serial_compute(
                    [&]
                    {
                        for (size_t i = 0; i < states.size(); ++i)
                            if (active_state[i])
                                gradient +=
                                    states[i]->pullback(local[i], energy[i], forces[i], virials[i]);
                    });
            }
            else
            {
                std::vector<Eigen::VectorXd> partial(workers->size(),
                                                     Eigen::VectorXd::Zero(parameters.size()));
                workers->run(
                    [&](int worker)
                    {
                        for (size_t i : worker_states[worker])
                            if (active_state[i])
                                partial[worker] +=
                                    states[i]->pullback(local[i], energy[i], forces[i], virials[i]);
                    });
                for (const auto &part : partial)
                    gradient += part;
            }
            if (!gradient.allFinite())
                throw std::runtime_error("Nonfinite composed property pullback");
        };
        if (sum)
            Detail::property_collective(accumulate);
        else
            accumulate();
        if (sum)
            Detail::property_sum(gradient.data(), gradient.size());
        return gradient;
    }

    void reverse(const Expression &e, double weight, Terms &terms)
    {
        if (weight == 0 || e.kind == Expression::Constant)
            return;
        if (!std::isfinite(weight))
            throw std::runtime_error("Nonfinite expression cotangent");
        if (e.kind == Expression::Quantity)
        {
            auto &term = terms[{e.state, e.quantity, e.atom, e.component}];
            term.first = &e;
            term.second += weight;
        }
        else if (e.kind == Expression::Sum)
            for (size_t i = 0; i < e.children.size(); ++i)
                reverse(e.children[i], weight * e.coefficients[i], terms);
        else if (e.kind == Expression::Ratio)
        {
            const double denominator = forward(e.children[1]);
            reverse(e.children[0], weight / denominator, terms);
            reverse(e.children[1], -weight * forward(e) / denominator, terms);
        }
        else
        {
            size_t active = 0;
            const double sign = e.kind == Expression::Maximum ? 1 : -1;
            for (size_t i = 1; i < e.children.size(); ++i)
                if (sign * forward(e.children[i]) > sign * forward(e.children[active]))
                    active = i;
            if (!checked_extrema.count(&e))
            {
                // A tie is differentiable only when the parameter pullbacks agree.
                // This uncommon branch computes vectors, never a dense Jacobian.
                Terms reference;
                reverse(e.children[active], 1., reference);
                std::optional<Eigen::VectorXd> reference_gradient;
                for (size_t i = 0; i < e.children.size(); ++i)
                    if (i != active && std::abs(forward(e.children[i]) - forward(e)) <=
                                           1e-12 * std::max(1., std::abs(forward(e))))
                    {
                        if (!reference_gradient)
                            reference_gradient = pullback(reference);
                        Terms other;
                        reverse(e.children[i], 1., other);
                        if ((pullback(other) - *reference_gradient).norm() >
                            1e-10 * std::max(1., reference_gradient->norm()))
                            throw std::runtime_error(
                                "Nondifferentiable property extremum: tied active values");
                    }
                checked_extrema.insert(&e);
            }
            reverse(e.children[active], weight, terms);
        }
    }

    Eigen::VectorXd vjp(const std::vector<Eigen::VectorXd> &weights)
    {
        Terms terms;
        Detail::property_collective(
            [&]
            {
                if (affine_cache)
                    affine_current();
                else
                    current();
                if (!parameters.size())
                    throw std::invalid_argument("Potential has no trainable parameters");
                if (weights.size() != problem.observations.size())
                    throw std::invalid_argument("Property cotangent observation count mismatch");
                for (size_t i = 0; i < weights.size(); ++i)
                {
                    if (weights[i].size() != evaluation.predictions[i].size() ||
                        !weights[i].allFinite())
                        throw std::invalid_argument("Invalid property cotangent");
                }
            });
        if (affine_cache)
        {
            Eigen::VectorXd selected = Eigen::VectorXd::Zero(affine_parameters.size());
            Detail::property_collective(
                [&]
                {
                    affine_cache->visit(
                        [&](size_t i, int k, const auto &row)
                        {
                            selected.noalias() += weights[i][k] * row;
                        });
                });
            Detail::property_sum(selected.data(), selected.size());
            Eigen::VectorXd full = Eigen::VectorXd::Zero(parameters.size());
            for (size_t j = 0; j < affine_parameters.size(); ++j)
                full[affine_parameters[j]] = selected[j];
            cache_metrics();
            return full;
        }
        for (size_t i = 0; i < weights.size(); ++i)
        {
            if (!problem.observations[i].efs_blocks.empty())
                continue;
            for (int k = 0; k < weights[i].size(); ++k)
                reverse(problem.observations[i].components[k], weights[i][k], terms);
        }
        auto gradient = pullback(terms, true, &weights);
        Detail::property_collective(
            [&]
            {
                current();
            });
        return gradient;
    }

    Eigen::VectorXd selected_pullback(const Terms &terms, const std::vector<int> &selected)
    {
        auto *mtp = typeid(potential) == typeid(Potentials::PotMTP)
                        ? static_cast<Potentials::PotMTP *>(&potential)
                        : nullptr;
        bool native = mtp && mtp->radial_mode == 0;
        for (int index : selected)
            native &= mtp && index >= mtp->radial_coeff_size && index < mtp->reg_coeff_size;
        for (const auto &[key, term] : terms)
        {
            const auto &s = problem.state_list()[ids.at(term.first->state)];
            native &= s.fixed_geometry();
            if (mtp)
                native &= workspace_bytes + external_workspace_bytes + feature_budget_bytes <=
                          double(problem.options.memory_mib) * (1 << 20);
        }
        Eigen::VectorXd row = Eigen::VectorXd::Zero(selected.size());
        if (!native)
        {
            const auto full = pullback(terms, false);
            for (size_t i = 0; i < selected.size(); ++i)
                row[i] = full[selected[i]];
            return row;
        }
        for (const auto &[key, term] : terms)
        {
            const auto &[expression, weight] = term;
            if (weight == 0)
                continue;
            const auto &e = *expression;
            const size_t state = ids.at(e.state);
            if (owners[state] != mpi.rank)
                continue;
            const auto &geometry = states[state]->geometry;
            const bool efs = e.quantity == "energy" || e.quantity == "enthalpy" ||
                             e.quantity == "force" || e.quantity == "virial" ||
                             e.quantity == "stress" || e.quantity == "pressure";
            if (!efs)
                continue;
            auto &cache = feature_caches[state_worker[state]];
            auto &features = cache.features;
            if (cache.state != state)
            {
                // Bounded one-state feature cache, shared by all its components.
                features.resize(0, 0);
                Atoms scratch = geometry;
                Neighborhoods neighbors(scratch, potential.cutoff);
                std::vector<double> energy;
                Eigen::Tensor<double, 3, Eigen::RowMajor> force, virial;
                auto &worker_mtp =
                    static_cast<Potentials::PotMTP &>(workers->model(state_worker[state]));
                Detail::property_serial_compute(
                    [&]
                    {
                        Utils::count_potential_work(Utils::PotentialWork::Features);
                        worker_mtp.CalcEFSCmpt_R(scratch, neighbors, energy, force, virial);
                    });
                features.resize(1 + 3 * scratch.size() + 9, mtp->lin_coeff_size);
                for (int j = 0; j < mtp->lin_coeff_size; ++j)
                {
                    features(0, j) = energy[j];
                    for (int k = 0; k < 3 * scratch.size(); ++k)
                        features(1 + k, j) = force(k / 3, k % 3, j);
                    for (int k = 0; k < 9; ++k)
                        features(1 + 3 * scratch.size() + k, j) = virial(k / 3, k % 3, j);
                }
                if (!features.allFinite())
                    throw std::runtime_error("Nonfinite MTP property features");
                cache.state = state;
            }
            const int stress_row = 1 + 3 * geometry.size();
            for (size_t i = 0; i < selected.size(); ++i)
            {
                const int j = selected[i] - mtp->radial_coeff_size;
                if (e.quantity == "energy" || e.quantity == "enthalpy")
                    row[i] += weight * features(0, j);
                else if (e.quantity == "force")
                    row[i] += weight * features(1 + 3 * e.atom + e.component, j);
                else if (e.quantity == "pressure")
                    row[i] += weight / (3 * Detail::positive_volume(geometry)) *
                              (features(stress_row, j) + features(stress_row + 4, j) +
                               features(stress_row + 8, j));
                else
                    row[i] += weight * features(stress_row + e.component, j) *
                              (e.quantity == "stress" ? -1 / Detail::positive_volume(geometry) : 1);
            }
        }
        return row;
    }
};

PropertyEvaluation::PropertyEvaluation(Potentials::AnyPotential &potential,
                                       const PropertyProblem &problem, bool include_test,
                                       bool retain_geometry)
{
    remote_id_ = Detail::property_remote_open(potential, problem, include_test, retain_geometry);
    try
    {
        impl_ = std::make_unique<Impl>(potential, problem, include_test, retain_geometry);
    }
    catch (...)
    {
        Detail::property_remote_close(remote_id_);
        throw;
    }
}

PropertyEvaluation::~PropertyEvaluation()
{
    Detail::property_remote_close(remote_id_);
}

PropertyEvaluation::PropertyEvaluation(PropertyEvaluation &&other) noexcept
    : impl_(std::move(other.impl_)), remote_id_(std::exchange(other.remote_id_, -1))
{
}

const Evaluation &PropertyEvaluation::result() const
{
    return impl_->evaluation;
}

Eigen::VectorXd PropertyEvaluation::vjp(const std::vector<Eigen::VectorXd> &cotangents)
{
    Detail::property_remote_vjp(remote_id_, &cotangents);
    return apply_vjp(cotangents);
}

Eigen::VectorXd PropertyEvaluation::apply_vjp(const std::vector<Eigen::VectorXd> &cotangents)
{
    const auto start = std::chrono::steady_clock::now();
    auto gradient = impl_->vjp(cotangents);
    impl_->evaluation.execution["vjp_seconds"] +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    impl_->evaluation.execution["vjp_calls"] += 1;
    Detail::record(Detail::Metric::Vjp,
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    Detail::record(Detail::Metric::Vjps, 1);
    return gradient;
}

Eigen::VectorXd PropertyEvaluation::loss_gradient()
{
    Detail::property_remote_vjp(remote_id_, nullptr);
    std::vector<Eigen::VectorXd> weights;
    Detail::property_collective(
        [&]
        {
            for (size_t i = 0; i < impl_->problem.observations.size(); ++i)
            {
                const auto &o = impl_->problem.observations[i];
                const auto &v = impl_->evaluation.predictions[i];
                weights.push_back(Eigen::VectorXd::Zero(v.size()));
                if (o.role == "fit" && o.weight > 0 && v.size())
                {
                    const double factor = 2 * o.weight / (v.size() * o.scale * o.scale);
                    if (!o.global_components)
                        weights.back() = factor * (v - o.targets);
                    else
                        for (const auto &block : o.efs_blocks)
                            if (block.local_target >= 0)
                                weights.back().segment(block.begin, block.count) =
                                    factor * (v.segment(block.begin, block.count) -
                                              o.targets.segment(block.local_target, block.count));
                }
            }
        });
    return apply_vjp(weights);
}

Eigen::VectorXd PropertyEvaluation::prepare_affine_cache(const std::vector<int> &parameters)
{
    Detail::property_remote_cache(remote_id_, 0, parameters, {}, {});
    const auto start = std::chrono::steady_clock::now();

    struct Row
    {
        size_t group;
        int component;
        size_t state;
        int owner;
    };

    std::vector<Row> local, cross;
    std::map<size_t, std::vector<std::pair<size_t, Impl::Terms>>> cross_terms;
    std::vector<Eigen::VectorXd> cross_values;
    Eigen::VectorXd diagonal = Eigen::VectorXd::Zero(parameters.size());
    const auto &problem = impl_->problem;
    Detail::property_collective(
        [&]
        {
            impl_->current();
            if (impl_->affine_cache || parameters.empty() || problem.options.blocks.empty() ||
                problem.options.cache_mode == "off")
                throw std::invalid_argument("Invalid affine cache preparation");
            ConditionalLinearAdapter adapter(impl_->potential, problem.options.blocks, 0.);
            std::set<int> unique;
            for (int index : parameters)
                if (!unique.insert(index).second ||
                    std::find(adapter.indices.begin(), adapter.indices.end(), index) ==
                        adapter.indices.end())
                    throw std::invalid_argument(
                        "Cache parameters must belong to advertised affine blocks");
            impl_->affine_parameters = parameters;
            impl_->cache_identity = impl_->identity();
            impl_->cache_model_identity = Detail::property_model_fingerprint(impl_->potential);
            impl_->affine_anchor = impl_->evaluation.predictions;
            for (size_t i = 0; i < problem.observations.size(); ++i)
                for (int k = 0; k < impl_->evaluation.predictions[i].size(); ++k)
                {
                    const auto &e = problem.observations[i].component(k);
                    if (!affine_expression(e, problem))
                        throw std::invalid_argument("Cache requires fixed affine observations");
                    std::set<int> ranks;
                    std::set<size_t> states;
                    size_t first = problem.state_list().size();
                    std::function<void(const Expression &)> dependencies =
                        [&](const Expression &value)
                    {
                        if (value.kind == Expression::Quantity)
                        {
                            const size_t state = impl_->ids.at(value.state);
                            ranks.insert(impl_->owners[state]);
                            states.insert(state);
                            first = std::min(first, state);
                        }
                        for (const auto &child : value.children)
                            dependencies(child);
                    };
                    dependencies(e);
                    const int owner = ranks.empty() ? 0 : *ranks.begin();
                    Row row{i, k, first, owner};
                    if (states.size() > 1)
                    {
                        Impl::Terms terms;
                        Expression scratch;
                        impl_->reverse(problem.observations[i].component(k, scratch), 1., terms);
                        for (size_t state : states)
                            if (impl_->owners[state] == mpi.rank)
                            {
                                Impl::Terms part;
                                for (const auto &[key, term] : terms)
                                    if (impl_->ids.at(term.first->state) == state)
                                        part.emplace(key, term);
                                cross_terms[state].emplace_back(cross.size(), std::move(part));
                            }
                        cross.push_back(row);
                    }
                    else if (owner == mpi.rank)
                        local.push_back(row);
                }
            std::stable_sort(local.begin(), local.end(),
                             [](const Row &a, const Row &b)
                             {
                                 return a.state < b.state;
                             });
            const size_t count = local.size() + std::count_if(cross.begin(), cross.end(),
                                                              [](const Row &row)
                                                              {
                                                                  return row.owner == mpi.rank;
                                                              });
            const double limit = double(problem.options.memory_mib) * (1 << 20);
            const size_t requested = problem.options.cache_mib
                                         ? problem.options.cache_mib * size_t(1 << 20)
                                         : size_t(std::min(256. * (1 << 20), limit / 4));
            const double available = limit - impl_->workspace_bytes - impl_->feature_budget_bytes -
                                     (local.capacity() + cross.capacity()) * sizeof(Row) -
                                     double(cross.size()) * parameters.size() * sizeof(double);
            if (available <= 0)
                throw std::runtime_error("No workspace available for property cache");
            for (size_t i = 0; i < cross.size(); ++i)
                cross_values.push_back(Eigen::VectorXd::Zero(parameters.size()));
            impl_->cache_budget_bytes = std::min(requested, size_t(available));
            const size_t reserve = problem.options.solver == "alm_lbfgs"
                                       ? 0
                                       : std::min({impl_->cache_budget_bytes / 2, size_t(16 << 20),
                                                   count * size_t(2 * 258 * sizeof(double))});
            impl_->affine_cache = std::make_unique<Detail::PropertyRowCache>(
                parameters.size(), count, impl_->cache_budget_bytes - reserve, problem.options);
            impl_->external_workspace_bytes = impl_->affine_cache->memory_bytes();
        });
    const auto make_row = [&](const Row &r) -> Eigen::VectorXd
    {
        Impl::Terms terms;
        Expression scratch;
        const auto &expression = problem.observations[r.group].component(r.component, scratch);
        impl_->reverse(expression, 1., terms);
        return impl_->selected_pullback(terms, parameters);
    };
    const auto append = [&](const Row &r, const Eigen::VectorXd &row)
    {
        impl_->affine_cache->append(r.group, r.component, row);
        const auto &o = problem.observations[r.group];
        diagonal.array() +=
            row.array().square() * (std::max(o.weight, 1.) / (o.size() * o.scale * o.scale));
    };
    Detail::property_collective(
        [&]
        {
            size_t next = 0;
            for (size_t state = 0; state <= problem.state_list().size(); ++state)
            {
                while (next < local.size() && local[next].state == state)
                {
                    append(local[next], make_row(local[next]));
                    ++next;
                }
                if (const auto found = cross_terms.find(state); found != cross_terms.end())
                    for (const auto &[index, terms] : found->second)
                        cross_values[index] += impl_->selected_pullback(terms, parameters);
            }
        });
    for (size_t index = 0; index < cross.size(); ++index)
    {
        const auto &r = cross[index];
        auto &row = cross_values[index];
        Detail::property_sum(row.data(), row.size());
        Detail::property_collective(
            [&]
            {
                if (r.owner == mpi.rank)
                    append(r, row);
            });
    }
    Detail::property_collective(
        [&]
        {
            impl_->affine_cache->finish();
            // Cache operations no longer require the expensive forward state contexts.
            impl_->states.clear();
            impl_->evaluation.geometries.clear();
            for (auto &cache : impl_->feature_caches)
            {
                cache.features.resize(0, 0);
                cache.state = std::numeric_limits<size_t>::max();
            }
            impl_->feature_budget_bytes = 0;
            impl_->cache_metrics();
        });
    Detail::property_sum(diagonal.data(), diagonal.size());
    impl_->evaluation.execution["affine_cache_build_seconds"] =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    impl_->report_workspace();
    return diagonal;
}

void PropertyEvaluation::affine_predict(const Eigen::VectorXd &delta)
{
    Detail::property_remote_cache(remote_id_, 1, {}, delta, {});
    Detail::property_collective(
        [&]
        {
            impl_->affine_current();
            if (!impl_->affine_cache || delta.size() != impl_->affine_parameters.size() ||
                !delta.allFinite())
                throw std::invalid_argument("Invalid affine prediction direction");
            impl_->evaluation.squared_errors.setZero();
            impl_->evaluation.component_counts.setZero();
            for (auto &v : impl_->evaluation.predictions)
                v.setZero();
            impl_->affine_cache->visit(
                [&](size_t i, int k, const auto &row)
                {
                    const double change = row.dot(delta);
                    impl_->evaluation.predictions[i][k] = change;
                    const double residual = impl_->affine_anchor[i][k] + change -
                                            impl_->problem.observations[i].target(k);
                    impl_->evaluation.squared_errors[i] += residual * residual;
                    impl_->evaluation.component_counts[i] += 1;
                });
        });
    for (auto &v : impl_->evaluation.predictions)
        Detail::property_sum(v.data(), v.size());
    Detail::property_sum(impl_->evaluation.squared_errors.data(),
                         impl_->evaluation.squared_errors.size());
    Detail::property_sum(impl_->evaluation.component_counts.data(),
                         impl_->evaluation.component_counts.size());
    Detail::property_collective(
        [&]
        {
            auto &r = impl_->evaluation;
            r.loss = 0;
            for (size_t i = 0; i < r.predictions.size(); ++i)
            {
                r.predictions[i] += impl_->affine_anchor[i];
                const auto &o = impl_->problem.observations[i];
                if (o.role == "fit" && o.weight > 0 && r.predictions[i].size())
                    r.loss += o.weight * r.squared_errors[i] / (o.size() * o.scale * o.scale);
            }
            if (!std::isfinite(r.loss))
                throw std::runtime_error("Nonfinite cached property loss");
            impl_->cache_metrics();
        });
}

PropertyAffineStatistics PropertyEvaluation::affine_statistics(const Eigen::VectorXd &delta,
                                                               const std::vector<int> &components,
                                                               const Eigen::MatrixXd &penalties)
{
    Detail::property_remote_cache(remote_id_, 3, components, delta, penalties);
    Detail::MetricTimer timer(Detail::Metric::Vjp);
    PropertyAffineStatistics result;
    std::map<std::pair<size_t, int>, std::vector<size_t>> requested;
    Detail::property_collective(
        [&]
        {
            impl_->affine_current();
            if (!impl_->affine_cache || delta.size() != impl_->affine_parameters.size() ||
                !delta.allFinite() || components.size() % 2 ||
                (penalties.size() && (penalties.rows() != components.size() / 2 ||
                                      penalties.cols() != 5 || !penalties.allFinite())))
                throw std::invalid_argument("Invalid affine statistics request");
            const double extra = sizeof(double) * double(delta.size()) *
                                 (impl_->problem.observations.size() +
                                  (penalties.size() ? 1 : components.size() / 2));
            if (extra + impl_->workspace_bytes + impl_->external_workspace_bytes >
                double(impl_->problem.options.memory_mib) * (1 << 20))
                throw std::runtime_error("Affine statistics exceed memory_mib");
            for (size_t j = 0; j < components.size(); j += 2)
            {
                const int i = components[j], k = components[j + 1];
                if (i < 0 || i >= int(impl_->problem.observations.size()) || k < 0 ||
                    k >= impl_->evaluation.predictions[i].size())
                    throw std::invalid_argument("Invalid affine statistics component");
                requested[{size_t(i), k}].push_back(j / 2);
                if (!penalties.size())
                    result.component_gradients.push_back(Eigen::VectorXd::Zero(delta.size()));
            }
            if (penalties.size())
                result.component_gradients.push_back(Eigen::VectorXd::Zero(delta.size()));
            impl_->evaluation.squared_errors.setZero();
            impl_->evaluation.component_counts.setZero();
            for (auto &v : impl_->evaluation.predictions)
            {
                v.setZero();
                result.residual_gradients.push_back(Eigen::VectorXd::Zero(delta.size()));
            }
            impl_->affine_cache->visit(
                [&](size_t i, int k, const auto &row)
                {
                    const double prediction = impl_->affine_anchor[i][k] + row.dot(delta);
                    impl_->evaluation.predictions[i][k] = prediction;
                    const double residual = prediction - impl_->problem.observations[i].target(k);
                    result.residual_gradients[i].noalias() += residual * row;
                    impl_->evaluation.squared_errors[i] += residual * residual;
                    impl_->evaluation.component_counts[i] += 1;
                    if (const auto found = requested.find({i, k}); found != requested.end())
                        for (size_t j : found->second)
                        {
                            if (!penalties.size())
                                result.component_gradients[j] = row;
                            else
                            {
                                const double sign_scale = penalties(j, 2) / penalties(j, 4);
                                const double g = sign_scale * (prediction - penalties(j, 3));
                                const double w =
                                    std::max(0., penalties(j, 0) + penalties(j, 1) * g);
                                result.component_gradients[0].noalias() += (w * sign_scale) * row;
                            }
                        }
                });
        });
    for (auto &v : impl_->evaluation.predictions)
        Detail::property_sum(v.data(), v.size());
    Detail::property_sum(impl_->evaluation.squared_errors.data(),
                         impl_->evaluation.squared_errors.size());
    Detail::property_sum(impl_->evaluation.component_counts.data(),
                         impl_->evaluation.component_counts.size());
    for (auto &g : result.residual_gradients)
        Detail::property_result_sum(g.data(), g.size());
    for (auto &g : result.component_gradients)
        Detail::property_result_sum(g.data(), g.size());
    Detail::property_collective(
        [&]
        {
            auto &evaluation = impl_->evaluation;
            evaluation.loss = 0;
            for (size_t i = 0; i < evaluation.predictions.size(); ++i)
            {
                const auto &o = impl_->problem.observations[i];
                const auto &v = evaluation.predictions[i];
                if (o.role == "fit" && o.weight > 0 && v.size())
                    evaluation.loss +=
                        o.weight * evaluation.squared_errors[i] / (v.size() * o.scale * o.scale);
            }
            if (!std::isfinite(evaluation.loss))
                throw std::runtime_error("Nonfinite cached property statistics");
            impl_->cache_metrics();
        });
    Detail::record(Detail::Metric::Vjps, 1);
    return result;
}

void PropertyEvaluation::prepare_affine_projection(const Eigen::VectorXd &scales,
                                                   const Eigen::MatrixXd &projection)
{
    Detail::property_collective(
        [&]
        {
            impl_->affine_current();
            if (!impl_->affine_cache || scales.size() != impl_->affine_parameters.size() ||
                projection.rows() != scales.size() || !scales.allFinite() ||
                (scales.array() <= 0).any() || !projection.allFinite())
                throw std::invalid_argument("Invalid cached moment projection");
            const int n = projection.cols();
            int old = impl_->cached_basis.cols();
            const bool same_scale = impl_->cached_scales.size() == scales.size() &&
                                    (impl_->cached_scales.array() == scales.array()).all();
            if (!same_scale || n < old || impl_->cached_basis.rows() != projection.rows() ||
                (old && (impl_->cached_basis.array() != projection.leftCols(old).array()).any()))
            {
                old = 0;
                impl_->retire_projection();
                impl_->cached_grams.clear();
            }
            const double bytes =
                double(impl_->problem.observations.size()) * (2. * n * n + 2 * n) * sizeof(double);
            if (bytes + impl_->workspace_bytes + impl_->cache_budget_bytes >
                double(impl_->problem.options.memory_mib) * (1 << 20))
                throw std::runtime_error("Cached property projection exceeds memory_mib");
            if (impl_->cached_grams.empty())
                impl_->cached_grams.resize(impl_->problem.observations.size());
            if (n > old)
                for (auto &gram : impl_->cached_grams)
                {
                    Eigen::MatrixXd next = Eigen::MatrixXd::Zero(n, n);
                    if (old)
                        next.topLeftCorner(old, old) = gram;
                    gram = std::move(next);
                }
            if (n > old)
            {
                auto next = std::make_unique<Detail::PropertyRowCache>(
                    n, impl_->affine_cache->rows(),
                    (impl_->cache_budget_bytes - impl_->affine_cache->memory_bytes()) / 2,
                    impl_->problem.options);
                if (impl_->projected_cache)
                    impl_->projected_cache->rewind();
                Eigen::VectorXd previous;
                impl_->affine_cache->visit(
                    [&](size_t i, int k, const auto &row)
                    {
                        Eigen::VectorXd projected(n);
                        if (old)
                        {
                            impl_->projected_cache->next(i, k, previous);
                            projected.head(old) = previous;
                        }
                        projected.tail(n - old).noalias() =
                            projection.rightCols(n - old).transpose() * row.cwiseQuotient(scales);
                        next->append(i, k, projected);
                        auto &gram = impl_->cached_grams[i];
                        gram.bottomRightCorner(n - old, n - old).noalias() +=
                            projected.tail(n - old) * projected.tail(n - old).transpose();
                        if (old)
                        {
                            gram.topRightCorner(old, n - old).noalias() +=
                                projected.head(old) * projected.tail(n - old).transpose();
                        }
                    });
                next->finish();
                const double disk =
                    impl_->affine_cache->disk_bytes() + next->disk_bytes() +
                    (impl_->projected_cache ? impl_->projected_cache->disk_bytes() : 0);
                auto &peak = impl_->evaluation.execution["affine_cache_disk_bytes_peak_local"];
                peak = std::max(peak, disk);
                Detail::record(Detail::Metric::CacheDiskPeak, disk);
                Detail::record(
                    Detail::Metric::CacheMemoryPeak,
                    impl_->affine_cache->memory_bytes() + next->memory_bytes() +
                        (impl_->projected_cache ? impl_->projected_cache->memory_bytes() : 0));
                impl_->retire_projection();
                impl_->projected_cache = std::move(next);
                for (auto &gram : impl_->cached_grams)
                    if (old)
                        gram.bottomLeftCorner(n - old, old) =
                            gram.topRightCorner(old, n - old).transpose();
            }
            impl_->cached_basis = projection;
            impl_->cached_scales = scales;
            impl_->cache_metrics();
        });
}

PropertyRowMoments PropertyEvaluation::affine_moments(const Eigen::VectorXd &scales,
                                                      const Eigen::MatrixXd &projection)
{
    Detail::property_remote_cache(remote_id_, 2, {}, scales, projection);
    prepare_affine_projection(scales, projection);
    PropertyRowMoments result;
    Detail::property_collective(
        [&]
        {
            const int n = projection.cols();
            result.gram = impl_->cached_grams;
            for (const auto &o : impl_->problem.observations)
            {
                result.rhs.push_back(Eigen::VectorXd::Zero(n));
                result.diagonal.push_back(Eigen::VectorXd::Zero(n));
            }
            if (impl_->projected_cache)
                impl_->projected_cache->visit(
                    [&](size_t i, int k, const auto &row)
                    {
                        result.rhs[i].noalias() += row * (impl_->evaluation.predictions[i][k] -
                                                          impl_->problem.observations[i].target(k));
                    });
            impl_->cache_metrics();
        });
    for (size_t i = 0; i < result.gram.size(); ++i)
    {
        Detail::property_result_sum(result.gram[i].data(), result.gram[i].size());
        Detail::property_result_sum(result.rhs[i].data(), result.rhs[i].size());
        result.diagonal[i] = result.gram[i].diagonal();
    }
    impl_->report_workspace();
    return result;
}

void PropertyEvaluation::visit_affine_grams(
    const Eigen::VectorXd &scales, const Eigen::MatrixXd &projection,
    const std::function<void(size_t, const Eigen::MatrixXd &)> &consume)
{
    Detail::property_remote_cache(remote_id_, 4, {}, scales, projection);
    prepare_affine_projection(scales, projection);
    Eigen::MatrixXd gram;
    if (mpi.size > 1)
        Detail::property_collective(
            [&]
            {
                gram.resize(projection.cols(), projection.cols());
            });
    for (size_t i = 0; i < impl_->cached_grams.size(); ++i)
    {
        if (mpi.size == 1)
            Detail::property_collective(
                [&]
                {
                    consume(i, impl_->cached_grams[i]);
                });
        else
        {
            // Preserve owner-local blocks for the next incremental expansion;
            // reuse one preallocated temporary for all global sums.
            gram = impl_->cached_grams[i];
            Detail::property_result_sum(gram.data(), gram.size());
            Detail::property_collective(
                [&]
                {
                    consume(i, gram);
                });
        }
    }
    impl_->report_workspace();
}

void PropertyEvaluation::visit_rows(
    const std::vector<int> &parameters,
    const std::function<void(size_t, int, const Eigen::VectorXd &)> &consume, double retained_bytes)
{
    Detail::MetricTimer assembly(Detail::Metric::Assembly);
    Detail::record(Detail::Metric::Assemblies, 1);
    Detail::property_remote_rows(remote_id_, parameters);

    struct RestoreWorkspace
    {
        Impl &impl;
        double previous;

        ~RestoreWorkspace()
        {
            impl.external_workspace_bytes = previous;
        }
    } restore{*impl_, impl_->external_workspace_bytes};

    Detail::property_collective(
        [&]
        {
            impl_->current();
            if (!std::isfinite(retained_bytes) || retained_bytes < 0 ||
                impl_->workspace_bytes + retained_bytes >
                    double(impl_->problem.options.memory_mib) * (1 << 20))
                throw std::runtime_error("Retained property rows exceed memory_mib");
            impl_->external_workspace_bytes = retained_bytes;
            if (impl_->workspace_bytes + retained_bytes + impl_->feature_budget_bytes >
                double(impl_->problem.options.memory_mib) * (1 << 20))
                for (auto &cache : impl_->feature_caches)
                {
                    cache.features.resize(0, 0);
                    cache.state = std::numeric_limits<size_t>::max();
                }
            if (!consume)
                throw std::invalid_argument("Property row visitor requires a consumer");
            for (int index : parameters)
                if (index < 0 || index >= impl_->parameters.size())
                    throw std::invalid_argument("Invalid property parameter index");
        });
    for (size_t i = 0; i < impl_->problem.observations.size(); ++i)
        for (int k = 0; k < impl_->evaluation.predictions[i].size(); ++k)
        {
            Impl::Terms terms;
            Expression scratch;
            const auto &expression = impl_->problem.observations[i].component(k, scratch);
            impl_->reverse(expression, 1., terms);
            Eigen::VectorXd row;
            Detail::property_collective(
                [&]
                {
                    row = impl_->selected_pullback(terms, parameters);
                    if (!row.allFinite())
                        throw std::runtime_error("Nonfinite property observation row");
                });
            Detail::property_sum(row.data(), row.size());
            Detail::property_collective(
                [&]
                {
                    consume(i, k, row);
                });
        }
    Detail::property_collective(
        [&]
        {
            impl_->current();
        });
    impl_->report_workspace();
}

PropertyRowMoments PropertyEvaluation::row_moments(const std::vector<int> &parameters,
                                                   const Eigen::VectorXd &scales,
                                                   const Eigen::MatrixXd &projection, bool diagonal,
                                                   int only_group)
{
    Detail::property_remote_moments(remote_id_, parameters, scales, projection, diagonal,
                                    only_group);
    const int n = projection.cols() ? projection.cols() : parameters.size();
    PropertyRowMoments result;
    const auto assembly_start = std::chrono::steady_clock::now();

    struct WorkspaceScope
    {
        Impl &impl;
        double previous;

        ~WorkspaceScope()
        {
            impl.external_workspace_bytes = previous;
        }
    } workspace{*impl_, impl_->external_workspace_bytes};

    std::vector<std::pair<size_t, int>> cross;
    const auto &problem = impl_->problem;
    std::function<void(const Expression &, std::set<int> &)> dependencies =
        [&](const Expression &e, std::set<int> &ranks)
    {
        if (e.kind == Expression::Quantity)
            ranks.insert(impl_->owners[impl_->ids.at(e.state)]);
        for (const auto &child : e.children)
            dependencies(child, ranks);
    };
    const auto accumulate = [&](size_t i, int k, const Eigen::VectorXd &row)
    {
        result.diagonal[i].array() += row.array().square();
        result.rhs[i].noalias() +=
            row * (impl_->evaluation.predictions[i][k] - problem.observations[i].target(k));
        if (!diagonal)
            result.gram[i].noalias() += row * row.transpose();
    };
    const auto make_row = [&](size_t i, int k) -> Eigen::VectorXd
    {
        Impl::Terms terms;
        Expression scratch;
        const auto &expression = problem.observations[i].component(k, scratch);
        impl_->reverse(expression, 1., terms);
        const Eigen::VectorXd row =
            impl_->selected_pullback(terms, parameters).cwiseQuotient(scales);
        return projection.cols() ? (projection.transpose() * row).eval() : row;
    };
    Detail::property_collective(
        [&]
        {
            impl_->current();
            if (scales.size() != parameters.size() || !scales.allFinite() ||
                (scales.array() <= 0).any() ||
                (projection.cols() && projection.rows() != parameters.size()) ||
                !projection.allFinite())
                throw std::invalid_argument("Invalid property moment projection/scales");
            for (int index : parameters)
                if (index < 0 || index >= impl_->parameters.size())
                    throw std::invalid_argument("Invalid property parameter index");
            if (only_group < -1 || only_group >= int(problem.observations.size()))
                throw std::invalid_argument("Invalid property moment group");
            const double extra = (double(only_group < 0 ? problem.observations.size() : 1) +
                                  impl_->workers->size()) *
                                 (diagonal ? 2. * n : double(n) * n + 2 * n) * sizeof(double);
            const double bytes = impl_->workspace_bytes + extra;
            impl_->external_workspace_bytes = extra;
            if (bytes + impl_->feature_budget_bytes >
                double(problem.options.memory_mib) * (1 << 20))
                for (auto &cache : impl_->feature_caches)
                {
                    cache.features.resize(0, 0);
                    cache.state = std::numeric_limits<size_t>::max();
                }
            if (bytes > double(problem.options.memory_mib) * (1 << 20))
                throw std::runtime_error("Property row moments exceed memory_mib");
            for (const auto &o : problem.observations)
            {
                o.visit_dependencies(
                    [&](const Expression &e)
                    {
                        if (!affine_expression(e, problem))
                            throw std::invalid_argument(
                                "Property moments require fixed affine expressions");
                    });
                const bool active = only_group < 0 || only_group == int(result.gram.size());
                result.diagonal.push_back(Eigen::VectorXd::Zero(active ? n : 0));
                result.rhs.push_back(Eigen::VectorXd::Zero(active ? n : 0));
                result.gram.push_back(diagonal || !active ? Eigen::MatrixXd()
                                                          : Eigen::MatrixXd::Zero(n, n));
            }
            // Process one group at a time: extra dense storage scales with
            // workers, never with all observation rows. A model/feature cache
            // is accessed by only its assigned worker.
            for (size_t i = 0; i < problem.observations.size(); ++i)
            {
                if (only_group >= 0 && int(i) != only_group)
                    continue;
                std::vector<std::vector<int>> rows(impl_->workers->size());
                std::vector<int> local_cross;
                std::function<void(const Expression &, std::set<size_t> &)> states =
                    [&](const Expression &e, std::set<size_t> &ids)
                {
                    if (e.kind == Expression::Quantity)
                        ids.insert(impl_->ids.at(e.state));
                    for (const auto &child : e.children)
                        states(child, ids);
                };
                for (int k = 0; k < impl_->evaluation.predictions[i].size(); ++k)
                {
                    std::set<int> ranks;
                    dependencies(problem.observations[i].component(k), ranks);
                    if (ranks.size() > 1)
                        cross.emplace_back(i, k);
                    else if (!ranks.empty() && *ranks.begin() == mpi.rank)
                    {
                        std::set<size_t> ids;
                        states(problem.observations[i].component(k), ids);
                        if (ids.size() == 1)
                            rows[impl_->state_worker[*ids.begin()]].push_back(k);
                        else
                            local_cross.push_back(k);
                    }
                }
                std::vector<Eigen::MatrixXd> gram(impl_->workers->size());
                std::vector<Eigen::VectorXd> diag(impl_->workers->size()),
                    rhs(impl_->workers->size());
                impl_->workers->run(
                    [&](int worker)
                    {
                        diag[worker] = Eigen::VectorXd::Zero(n);
                        rhs[worker] = Eigen::VectorXd::Zero(n);
                        if (!diagonal)
                            gram[worker] = Eigen::MatrixXd::Zero(n, n);
                        for (int k : rows[worker])
                        {
                            const auto row = make_row(i, k);
                            diag[worker].array() += row.array().square();
                            rhs[worker].noalias() += row * (impl_->evaluation.predictions[i][k] -
                                                            problem.observations[i].target(k));
                            if (!diagonal)
                                gram[worker].noalias() += row * row.transpose();
                        }
                    });
                for (int worker = 0; worker < impl_->workers->size(); ++worker)
                {
                    result.diagonal[i] += diag[worker];
                    result.rhs[i] += rhs[worker];
                    if (!diagonal)
                        result.gram[i] += gram[worker];
                }
                for (int k : local_cross)
                    accumulate(i, k, make_row(i, k));
            }
        });
    for (const auto &[i, k] : cross)
    {
        Eigen::VectorXd row;
        Detail::property_collective(
            [&]
            {
                row = make_row(i, k);
            });
        Detail::property_sum(row.data(), row.size());
        Detail::property_collective(
            [&]
            {
                if (mpi.rank == 0)
                    accumulate(i, k, row);
            });
    }
    for (size_t i = 0; i < result.diagonal.size(); ++i)
    {
        Detail::property_result_sum(result.diagonal[i].data(), result.diagonal[i].size());
        Detail::property_result_sum(result.rhs[i].data(), result.rhs[i].size());
        Detail::property_result_sum(result.gram[i].data(), result.gram[i].size());
    }
    Detail::property_collective(
        [&]
        {
            impl_->current();
        });
    impl_->evaluation.execution["assembly_seconds"] +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - assembly_start).count();
    impl_->evaluation.execution["assembly_calls"] += 1;
    Detail::record(
        Detail::Metric::Assembly,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - assembly_start).count());
    Detail::record(Detail::Metric::Assemblies, 1);
    impl_->report_workspace();
    return result;
}

std::vector<Eigen::VectorXd> PropertyEvaluation::jvp(const std::vector<int> &parameters,
                                                     const Eigen::VectorXd &direction)
{
    Detail::property_remote_jvp(remote_id_, parameters, direction);
    if (impl_->affine_cache)
    {
        std::vector<Eigen::VectorXd> result;
        Detail::property_collective(
            [&]
            {
                impl_->affine_current();
                if (direction.size() != parameters.size() || !direction.allFinite())
                    throw std::invalid_argument("Invalid cached property tangent");
                Eigen::VectorXd selected = Eigen::VectorXd::Zero(impl_->affine_parameters.size());
                for (size_t j = 0; j < parameters.size(); ++j)
                {
                    const auto found = std::find(impl_->affine_parameters.begin(),
                                                 impl_->affine_parameters.end(), parameters[j]);
                    if (found == impl_->affine_parameters.end())
                        throw std::invalid_argument(
                            "Cached tangent must use the selected affine parameters");
                    selected[found - impl_->affine_parameters.begin()] += direction[j];
                }
                for (const auto &v : impl_->evaluation.predictions)
                    result.push_back(Eigen::VectorXd::Zero(v.size()));
                impl_->affine_cache->visit(
                    [&](size_t i, int k, const auto &row)
                    {
                        result[i][k] = row.dot(selected);
                    });
                impl_->cache_metrics();
            });
        for (auto &v : result)
            Detail::property_sum(v.data(), v.size());
        return result;
    }
    std::vector<Eigen::VectorXd> result;
    bool affine = true;
    Detail::property_collective(
        [&]
        {
            impl_->current();
            if (direction.size() != parameters.size() || !direction.allFinite())
                throw std::invalid_argument("Invalid property tangent");
            for (int index : parameters)
                if (index < 0 || index >= impl_->parameters.size())
                    throw std::invalid_argument("Invalid property parameter index");
            for (size_t i = 0; i < impl_->problem.observations.size(); ++i)
            {
                result.push_back(Eigen::VectorXd::Zero(impl_->evaluation.predictions[i].size()));
                impl_->problem.observations[i].visit_dependencies(
                    [&](const Expression &e)
                    {
                        affine &= affine_expression(e, impl_->problem);
                    });
            }
        });
    const auto row = [&](size_t i, int k)
    {
        Impl::Terms terms;
        Expression scratch;
        const auto &expression = impl_->problem.observations[i].component(k, scratch);
        impl_->reverse(expression, 1., terms);
        result[i][k] = impl_->selected_pullback(terms, parameters).dot(direction);
    };
    if (affine)
        Detail::property_collective(
            [&]
            {
                for (size_t i = 0; i < result.size(); ++i)
                    for (int k = 0; k < result[i].size(); ++k)
                        row(i, k);
            });
    else
        for (size_t i = 0; i < result.size(); ++i)
            for (int k = 0; k < result[i].size(); ++k)
            {
                Impl::Terms terms;
                Expression scratch;
                const auto &expression = impl_->problem.observations[i].component(k, scratch);
                impl_->reverse(expression, 1., terms);
                Detail::property_collective(
                    [&]
                    {
                        result[i][k] = impl_->selected_pullback(terms, parameters).dot(direction);
                    });
            }
    for (auto &values : result)
        Detail::property_sum(values.data(), values.size());
    Detail::property_collective(
        [&]
        {
            impl_->current();
        });
    return result;
}

Eigen::VectorXd property_vjp(Potentials::AnyPotential &potential, const PropertyProblem &problem,
                             const std::vector<Eigen::VectorXd> &cotangents)
{
    return PropertyEvaluation(potential, problem).vjp(cotangents);
}
} // namespace Training::Properties
