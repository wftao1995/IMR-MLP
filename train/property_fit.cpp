#include "property_problem.h"
#include "property_checks.h"
#include "property_workers.h"
#include "property_execution.h"
#include "property_metrics.h"
#include "conditional_linear.h"
#include "conditional_physical_state.h"
#include "potentials/model_bundle.h"
#include "utils/temporary_directory.h"
#include "libalglib/optimization.h"
#include <filesystem>
#include <numeric>
#include <set>

namespace Training::Properties
{
namespace
{
struct Quadratic
{
    Eigen::MatrixXd h;
    Eigen::VectorXd b;
    double c = 0;

    double value(const Eigen::VectorXd &z) const
    {
        return (h.size() ? z.dot(h * z) : 0.) + 2 * b.dot(z) + c;
    }

    Eigen::VectorXd gradient(const Eigen::VectorXd &z) const
    {
        Eigen::VectorXd result = 2 * b;
        if (h.size())
            result.noalias() += 2 * h * z;
        return result;
    }
};

struct Constraint
{
    size_t observation;
    int component = -1;
    double bound = 0;
    bool lower = false;
};

struct Sample
{
    Evaluation evaluation;
    double objective = 0;
    Eigen::VectorXd gradient, constraints;
    Eigen::MatrixXd constraint_jacobian;

    void check() const
    {
        if (!std::isfinite(objective) || !gradient.allFinite() || !constraints.allFinite() ||
            !constraint_jacobian.allFinite())
            throw std::runtime_error(
                "Nonfinite property objective/constraints; check scales and bounds");
    }
};

class Engine
{
  public:
    Potentials::AnyPotential &pot;
    const PropertyProblem &problem;
    PropertyProblem training;
    std::vector<int> original_observations, indices;
    std::unique_ptr<ConditionalLinearAdapter> adapter;
    std::unique_ptr<PropertyEvaluation> cached, current_evaluation;
    Eigen::VectorXd current_point;
    Eigen::VectorXd full, anchor, scales;
    std::vector<Constraint> constraints;
    std::vector<double> limits;
    bool affine = false, subspace = false, alm = false;
    bool use_cache = false;
    Quadratic objective;
    std::vector<Quadratic> quadratics;
    std::map<std::string, double> solver_metrics;
    int evaluations = 0;
    std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
    std::vector<std::array<double, 4>> progress;
    Detail::ParameterLayout layout;

    Engine(Potentials::AnyPotential &model, const PropertyProblem &p)
        : pot(model), problem(p), training(p.observation_view()), layout(model)
    {
        if (!pot.inited() || pot.get_NL_coeffs_count() <= 0)
            throw std::invalid_argument("Property fitting requires an initialized trainable model");
        pot.train_init();
        layout.check(pot);
        full.resize(pot.get_NL_coeffs_count());
        pot.nl_get_coeffs(full.data());
        if (!full.allFinite())
            throw std::invalid_argument("Nonfinite initial parameters");
        if (!p.options.blocks.empty())
            adapter = std::make_unique<ConditionalLinearAdapter>(pot, p.options.blocks, 0.);
        if (adapter)
            indices = adapter->indices;
        else if (!p.options.groups.empty())
        {
            std::set<std::string> pending(p.options.groups.begin(), p.options.groups.end());
            if (pending.size() != p.options.groups.size())
                throw std::invalid_argument("Duplicate parameter groups");
            for (const auto &g : pot.nl_parameter_groups())
                if (pending.erase(g.name))
                {
                    if (g.begin < 0 || g.end > full.size() || g.end < g.begin)
                        throw std::invalid_argument("Invalid parameter group metadata");
                    for (int i = g.begin; i < g.end; ++i)
                        indices.push_back(i);
                }
            if (!pending.empty())
                throw std::invalid_argument("Unknown property parameter group");
            std::sort(indices.begin(), indices.end());
            indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
        }
        else
        {
            indices.resize(full.size());
            std::iota(indices.begin(), indices.end(), 0);
        }
        if (indices.empty())
            throw std::invalid_argument("No selected parameters");
        subspace = p.options.solver == "subspace" || p.options.solver == "subspace_cached";
        alm = p.options.solver == "alm_lbfgs";
        if (!subspace && !alm &&
            8. * indices.size() * indices.size() * 8 > double(p.options.memory_mib) * (1 << 20))
            throw std::runtime_error("Property optimizer exceeds configured dense workspace");
        anchor.resize(indices.size());
        for (size_t i = 0; i < indices.size(); ++i)
            anchor[i] = full[indices[i]];
        scales = Eigen::VectorXd::Ones(anchor.size());
        training.observations.clear();
        bool fit = false;
        for (size_t i = 0; i < p.observations.size(); ++i)
        {
            const auto &o = p.observations[i];
            if (o.role == "guard" || (o.role == "fit" && (o.weight > 0 || o.lower || o.upper ||
                                                          o.rmse_max || o.relative_increase)))
            {
                training.observations.push_back(p.observations[i]);
                original_observations.push_back(i);
                fit |= p.observations[i].role == "fit" && p.observations[i].weight > 0;
            }
        }
        if (!fit)
            throw std::invalid_argument("Property fitting needs a positive-weight fit observation");
        affine = bool(adapter);
        for (const auto &o : training.observations)
            o.visit_dependencies(
                [&](const Expression &e)
                {
                    affine &= affine_expression(e, p);
                });
        if ((p.options.solver == "convex" || subspace) && !affine)
            throw std::invalid_argument(
                "Convex property solver requires advertised affine blocks and fixed affine observations");
        affine &= p.options.solver != "sqp";
        use_cache = affine && (p.options.solver == "subspace_cached" || alm) &&
                    p.options.cache_mode != "off";
    }

    void set(const Eigen::VectorXd &z)
    {
        layout.check(pot);
        Eigen::VectorXd selected = anchor + z.cwiseQuotient(scales);
        if (adapter)
            adapter->set(selected);
        else
        {
            auto x = full;
            for (size_t j = 0; j < indices.size(); ++j)
                x[indices[j]] = selected[j];
            pot.nl_set_coeffs(x.data());
        }
        layout.check(pot);
    }

    Eigen::MatrixXd selected_jacobian(const Eigen::MatrixXd &j) const
    {
        Eigen::MatrixXd b(j.rows(), indices.size());
        for (size_t k = 0; k < indices.size(); ++k)
            b.col(k) = j.col(indices[k]) / scales[k];
        return b;
    }

    void initialize(PropertyEvaluation &evaluation)
    {
        const auto &before = evaluation.result();
        const int n = indices.size();
        Eigen::VectorXd diagonal = Eigen::VectorXd::Zero(n);
        if (use_cache)
            diagonal = evaluation.prepare_affine_cache(indices);
        else if (affine)
        {
            const auto moments =
                evaluation.row_moments(indices, Eigen::VectorXd::Ones(n), {}, true);
            for (size_t i = 0; i < training.observations.size(); ++i)
            {
                const auto &o = training.observations[i];
                diagonal += moments.diagonal[i] *
                            (std::max(o.weight, 1.) / (o.targets.size() * o.scale * o.scale));
            }
        }
        else
            evaluation.visit_rows(indices,
                                  [&](size_t i, int, const Eigen::VectorXd &row)
                                  {
                                      const auto &o = training.observations[i];
                                      diagonal.array() += row.array().square() *
                                                          (std::max(o.weight, 1.) /
                                                           (o.targets.size() * o.scale * o.scale));
                                  });
        double floor = std::max(1e-24, diagonal.maxCoeff() * 1e-12);
        scales = diagonal.cwiseMax(floor).cwiseSqrt();
        limits.assign(problem.observations.size(), std::numeric_limits<double>::infinity());
        for (size_t i = 0; i < training.observations.size(); ++i)
        {
            const auto &o = training.observations[i];
            double limit = o.rmse_max.value_or(std::numeric_limits<double>::infinity());
            if (o.relative_increase)
            {
                const double relative =
                    (1 + *o.relative_increase) * ((before.predictions[i] - o.targets).stableNorm() /
                                                  std::sqrt(double(o.targets.size())));
                if (!std::isfinite(relative))
                    throw std::invalid_argument("Property relative RMSE bound overflow");
                limit = std::min(limit, relative);
            }
            limits[original_observations[i]] = limit;
            if (std::isfinite(limit))
                constraints.push_back({i, -1, limit, false});
            for (int k = 0; k < o.targets.size(); ++k)
            {
                if (o.lower)
                    constraints.push_back({i, k, *o.lower, true});
                if (o.upper)
                    constraints.push_back({i, k, *o.upper, false});
            }
        }
        const double k = std::min<double>(n, use_cache ? 128 : 256);
        // Dense affine constraints retain coefficients and dense Jacobian work arrays.
        const double constraint_vectors = 4. * sizeof(double) * n * constraints.size();
        const double bytes =
            alm        ? sizeof(double) * (40. * n + 4. * constraints.size())
            : subspace ? sizeof(double) * (n * k * 4 + 3. * n * (constraints.size() + 1) +
                                           (constraints.size() + 4) * k * k * 3)
            : !affine  ? 64. * n * n + 24. * n * constraints.size()
                       : double(n) * n * 8 *
                                 (std::count_if(constraints.begin(), constraints.end(),
                                                [](const auto &c)
                                                {
                                                   return c.component < 0;
                                                }) +
                                  5) +
                             constraint_vectors;
        const double total_bytes =
            bytes + evaluation.result().execution.at("managed_workspace_bytes_max");
        Detail::record(Detail::Metric::ManagedPeak, total_bytes);
        if (total_bytes > double(problem.options.memory_mib) * (1 << 20))
            throw std::runtime_error("Property quadratic/subspace workspace exceeds memory_mib");
        if (subspace || !affine || alm)
            return;
        objective = {Eigen::MatrixXd::Identity(n, n) * problem.options.regularization,
                     Eigen::VectorXd::Zero(n), 0};
        for (const auto &c : constraints)
        {
            const auto &o = training.observations[c.observation];
            const auto &v = before.predictions[c.observation];
            const double value =
                c.component < 0 ? Detail::rmse_constraint(v, o, c.bound, problem.options.tolerance)
                                : (c.lower ? -1 : 1) * (v[c.component] - c.bound) / o.scale;
            quadratics.push_back({{}, Eigen::VectorXd::Zero(n), value});
        }
        objective.c = before.loss;
        // Keep one temporary Gram at a time. Only RMSE constraints retain a Hessian;
        // affine component bounds consist solely of a vector and a constant.
        for (size_t i = 0; i < training.observations.size(); ++i)
        {
            const auto &o = training.observations[i];
            const auto moments = evaluation.row_moments(indices, scales, {}, false, int(i));
            if (o.role == "fit")
            {
                const double w = o.weight / (o.targets.size() * o.scale * o.scale);
                objective.h += w * moments.gram[i];
                objective.b += w * moments.rhs[i];
            }
            for (size_t j = 0; j < constraints.size(); ++j)
                if (constraints[j].observation == i && constraints[j].component < 0)
                {
                    const double w = 1. / (o.targets.size() * o.scale * o.scale *
                                           Detail::rmse_constraint_scale(
                                               o, constraints[j].bound, problem.options.tolerance));
                    quadratics[j].h = w * moments.gram[i];
                    quadratics[j].b = w * moments.rhs[i];
                }
        }
        std::vector<Eigen::VectorXd> weights;
        for (const auto &o : training.observations)
            weights.push_back(Eigen::VectorXd::Zero(o.targets.size()));
        for (size_t j = 0; j < constraints.size(); ++j)
        {
            const auto &c = constraints[j];
            const auto &o = training.observations[c.observation];
            auto &q = quadratics[j];
            if (c.component >= 0)
            {
                weights[c.observation][c.component] = (c.lower ? -.5 : .5) / o.scale;
                const auto full_gradient = evaluation.vjp(weights);
                for (size_t k = 0; k < indices.size(); ++k)
                    q.b[k] = full_gradient[indices[k]] / scales[k];
                weights[c.observation].setZero();
            }
        }
    }

    Sample evaluate_cached(const Eigen::VectorXd &z, const Eigen::VectorXd &multipliers, double rho,
                           double &merit, bool jacobian)
    {
        ++evaluations;
        set(z);
        std::vector<int> components;
        for (const auto &c : constraints)
            if (c.component >= 0)
            {
                components.push_back(c.observation);
                components.push_back(c.component);
            }
        Eigen::MatrixXd penalties;
        if (!jacobian && !components.empty())
        {
            penalties.resize(components.size() / 2, 5);
            int row = 0;
            for (size_t k = 0; k < constraints.size(); ++k)
            {
                const auto &c = constraints[k];
                if (c.component >= 0)
                    penalties.row(row++) << (multipliers.size() ? multipliers[k] : 0.), rho,
                        (c.lower ? -1. : 1.), c.bound, training.observations[c.observation].scale;
            }
        }
        const auto stats =
            cached->affine_statistics(z.cwiseQuotient(scales), components, penalties);
        Sample s;
        s.evaluation.predictions = cached->result().predictions;
        s.evaluation.loss = cached->result().loss;
        s.objective = s.evaluation.loss + problem.options.regularization * z.squaredNorm();
        s.gradient = 2 * problem.options.regularization * z;
        for (size_t i = 0; i < training.observations.size(); ++i)
        {
            const auto &o = training.observations[i];
            if (o.role == "fit" && o.weight > 0)
                s.gradient.noalias() += (2 * o.weight / (o.targets.size() * o.scale * o.scale)) *
                                        stats.residual_gradients[i].cwiseQuotient(scales);
        }
        if (penalties.size())
            s.gradient += stats.component_gradients[0].cwiseQuotient(scales);
        merit = s.objective;
        s.constraints.resize(constraints.size());
        if (jacobian)
            s.constraint_jacobian.resize(constraints.size(), z.size());
        size_t component = 0;
        for (size_t k = 0; k < constraints.size(); ++k)
        {
            const auto &c = constraints[k];
            const auto &o = training.observations[c.observation];
            const auto &v = s.evaluation.predictions[c.observation];
            Eigen::VectorXd gradient;
            double g;
            if (c.component < 0)
            {
                g = Detail::rmse_constraint(v, o, c.bound, problem.options.tolerance);
                gradient =
                    (2. / (v.size() * o.scale * o.scale *
                           Detail::rmse_constraint_scale(o, c.bound, problem.options.tolerance))) *
                    stats.residual_gradients[c.observation].cwiseQuotient(scales);
            }
            else
            {
                const double sign = c.lower ? -1. : 1.;
                g = sign * (v[c.component] - c.bound) / o.scale;
                if (jacobian)
                    gradient = (sign / o.scale) *
                               stats.component_gradients[component++].cwiseQuotient(scales);
            }
            s.constraints[k] = g;
            if (jacobian)
                s.constraint_jacobian.row(k) = gradient.transpose();
            const double lambda = multipliers.size() ? multipliers[k] : 0.;
            const double weight = std::max(0., lambda + rho * g);
            merit += rho == 0 ? lambda * g
                              : (weight > 0 ? lambda * g + .5 * rho * g * g
                                            : -.5 * lambda * lambda / rho);
            if (gradient.size())
                s.gradient.noalias() += weight * gradient;
        }
        s.check();
        if (!std::isfinite(merit))
            throw std::runtime_error("Nonfinite cached augmented Lagrangian");
        return s;
    }

    Sample evaluate_merit(const Eigen::VectorXd &z, const Eigen::VectorXd &multipliers, double rho,
                          double &merit)
    {
        if (cached)
            return evaluate_cached(z, multipliers, rho, merit, false);
        ++evaluations;
        set(z);
        if (!current_evaluation || current_point.size() != z.size() ||
            (current_point.array() != z.array()).any())
        {
            current_evaluation.reset();
            current_evaluation = std::make_unique<PropertyEvaluation>(pot, training, false, false);
            current_point = z;
        }
        auto &evaluation = *current_evaluation;
        Sample s;
        // Trial points need predictions, not an additional copy of every geometry.
        s.evaluation.predictions = evaluation.result().predictions;
        s.evaluation.loss = evaluation.result().loss;
        s.objective = s.evaluation.loss + problem.options.regularization * z.squaredNorm();
        merit = s.objective;
        s.constraints.resize(constraints.size());
        std::vector<Eigen::VectorXd> weights;
        for (size_t i = 0; i < training.observations.size(); ++i)
        {
            const auto &o = training.observations[i];
            const auto &v = s.evaluation.predictions[i];
            weights.push_back(Eigen::VectorXd::Zero(v.size()));
            if (o.role == "fit" && o.weight > 0)
                weights.back() = 2 * o.weight / (v.size() * o.scale * o.scale) * (v - o.targets);
        }
        for (size_t k = 0; k < constraints.size(); ++k)
        {
            const auto &c = constraints[k];
            const auto &o = training.observations[c.observation];
            const auto &v = s.evaluation.predictions[c.observation];
            const double g = c.component < 0
                                 ? Detail::rmse_constraint(v, o, c.bound, problem.options.tolerance)
                                 : (c.lower ? -1 : 1) * (v[c.component] - c.bound) / o.scale;
            s.constraints[k] = g;
            const double lambda = multipliers.size() ? multipliers[k] : 0.;
            const double weight = std::max(0., lambda + rho * g);
            // This form avoids subtracting two nearly equal squared multipliers.
            merit += rho == 0 ? lambda * g
                              : (weight > 0 ? lambda * g + .5 * rho * g * g
                                            : -.5 * lambda * lambda / rho);
            if (c.component < 0)
                weights[c.observation].noalias() +=
                    (2 * weight /
                     (v.size() * o.scale * o.scale *
                      Detail::rmse_constraint_scale(o, c.bound, problem.options.tolerance))) *
                    (v - o.targets);
            else
                weights[c.observation][c.component] += weight * (c.lower ? -1 : 1) / o.scale;
        }
        const auto full_gradient = evaluation.vjp(weights);
        s.gradient = 2 * problem.options.regularization * z;
        for (size_t j = 0; j < indices.size(); ++j)
            s.gradient[j] += full_gradient[indices[j]] / scales[j];
        s.check();
        if (!std::isfinite(merit))
            throw std::runtime_error("Nonfinite property augmented Lagrangian");
        return s;
    }

    Sample evaluate(const Eigen::VectorXd &z)
    {
        if (alm)
        {
            double ignored;
            return evaluate_merit(z, {}, 0, ignored);
        }
        if (cached)
        {
            double ignored;
            return evaluate_cached(z, {}, 0, ignored, true);
        }
        ++evaluations;
        Sample s;
        s.constraints.resize(constraints.size());
        s.constraint_jacobian.resize(constraints.size(), z.size());
        if (affine && !subspace)
        {
            s.objective = objective.value(z);
            s.gradient = objective.gradient(z);
            for (size_t i = 0; i < quadratics.size(); ++i)
            {
                s.constraints[i] = quadratics[i].value(z);
                s.constraint_jacobian.row(i) = quadratics[i].gradient(z).transpose();
            }
            s.check();
            return s;
        }
        set(z);
        std::unique_ptr<PropertyEvaluation> fresh;
        if (cached)
            cached->affine_predict(z.cwiseQuotient(scales));
        else
            fresh = std::make_unique<PropertyEvaluation>(pot, training, false, false);
        auto &evaluation = cached ? *cached : *fresh;
        s.evaluation.predictions = evaluation.result().predictions;
        s.evaluation.loss = evaluation.result().loss;
        s.objective = s.evaluation.loss + problem.options.regularization * z.squaredNorm();
        s.gradient = 2 * problem.options.regularization * z;
        const auto select = [&](const Eigen::VectorXd &full_gradient)
        {
            Eigen::VectorXd selected(indices.size());
            for (size_t i = 0; i < indices.size(); ++i)
                selected[i] = full_gradient[indices[i]] / scales[i];
            return selected;
        };
        s.gradient += select(evaluation.loss_gradient());
        std::vector<Eigen::VectorXd> weights;
        for (const auto &o : training.observations)
            weights.push_back(Eigen::VectorXd::Zero(o.targets.size()));
        for (size_t k = 0; k < constraints.size(); ++k)
        {
            const auto &c = constraints[k];
            const auto &o = training.observations[c.observation];
            const auto &v = s.evaluation.predictions[c.observation];
            if (c.component < 0)
            {
                Eigen::VectorXd r = (v - o.targets) / o.scale;
                const double divisor =
                    Detail::rmse_constraint_scale(o, c.bound, problem.options.tolerance);
                s.constraints[k] =
                    Detail::rmse_constraint(v, o, c.bound, problem.options.tolerance);
                weights[c.observation] = 2. / (r.size() * o.scale * divisor) * r;
            }
            else
            {
                double sign = c.lower ? -1 : 1;
                s.constraints[k] = sign * (v[c.component] - c.bound) / o.scale;
                weights[c.observation][c.component] = sign / o.scale;
            }
            s.constraint_jacobian.row(k) = select(evaluation.vjp(weights)).transpose();
            weights[c.observation].setZero();
        }
        s.check();
        return s;
    }
};

double violation(const Eigen::VectorXd &g)
{
    return g.size() ? std::max(0., g.maxCoeff()) : 0;
}

struct Certificate
{
    Eigen::VectorXd residual;
    double stationarity = 0, complementarity = 0;
};

// Fit nonnegative multipliers to the FULL selected-parameter gradient. Cyclic
// coordinate descent needs only a residual and multiplier vector, not a normal
// matrix. An incomplete multiplier solve can only reject a certificate: the
// actual stationarity and complementarity are always checked afterwards.
Certificate certify(const Sample &s)
{
    const double scale = std::max(1., s.gradient.stableNorm());
    Eigen::VectorXd lambda = Eigen::VectorXd::Zero(s.constraints.size());
    Certificate c{s.gradient / scale};
    const Eigen::VectorXd norms = s.constraint_jacobian.rowwise().squaredNorm() / (scale * scale);
    for (int sweep = 0; sweep < 512; ++sweep)
    {
        double change = 0;
        for (int j = 0; j < lambda.size(); ++j)
        {
            const double slack = s.constraints[j];
            const double diagonal = norms[j] + slack * slack;
            if (!(diagonal > 0))
                continue;
            const double derivative =
                s.constraint_jacobian.row(j).dot(c.residual) / scale + slack * slack * lambda[j];
            const double delta = std::max(0., lambda[j] - derivative / diagonal) - lambda[j];
            lambda[j] += delta;
            c.residual.noalias() += (delta / scale) * s.constraint_jacobian.row(j).transpose();
            change = std::max(change, std::abs(delta) * std::sqrt(diagonal));
        }
        if (change < 1e-12)
            break;
    }
    c.residual = (s.gradient + s.constraint_jacobian.transpose() * lambda) / scale;
    c.stationarity = c.residual.norm();
    if (lambda.size())
        c.complementarity = (lambda.array() * s.constraints.array()).abs().maxCoeff();
    return c;
}

bool record_certificate(Engine &engine, const Sample &s, const Certificate &c, FitResult &result)
{
    engine.solver_metrics["subspace_full_stationarity"] = c.stationarity;
    engine.solver_metrics["subspace_complementarity"] = c.complementarity;
    result.optimality = std::max(c.stationarity, c.complementarity);
    result.converged = violation(s.constraints) <= engine.problem.options.tolerance &&
                       result.optimality <= 10 * engine.problem.options.tolerance;
    return result.converged;
}

struct SQPContext
{
    Engine &engine;
    bool restore = false;
    Eigen::VectorXd best;
    double best_objective = std::numeric_limits<double>::infinity();
    Eigen::VectorXd selected;
    double selected_score = std::numeric_limits<double>::infinity();
    double objective_ceiling = std::numeric_limits<double>::infinity();

    void select(const Eigen::VectorXd &z, const Sample &s)
    {
        if (violation(s.constraints) > engine.problem.options.tolerance ||
            s.objective > objective_ceiling + engine.problem.options.tolerance)
            return;
        PropertyProblem validation = engine.problem.observation_view();
        validation.observations.clear();
        for (const auto &o : engine.problem.observations)
            if (o.role == "validation" && o.weight > 0)
                validation.observations.push_back(o);
        double score = s.objective;
        if (!validation.observations.empty())
        {
            engine.set(z);
            const auto r = evaluate_properties(engine.pot, validation, false, false);
            score = 0;
            for (size_t i = 0; i < validation.observations.size(); ++i)
            {
                const auto &o = validation.observations[i];
                score += o.weight * ((r.predictions[i] - o.targets) / o.scale).squaredNorm() /
                         o.targets.size();
            }
            if (!std::isfinite(score))
                throw std::invalid_argument(
                    "Nonfinite property validation score; check targets and scales");
        }
        if (score < selected_score)
        {
            selected = z;
            selected_score = score;
        }
    }

    void record(const Eigen::VectorXd &z, const Sample &s)
    {
        if (violation(s.constraints) <= engine.problem.options.tolerance &&
            s.objective < best_objective)
        {
            best = z;
            best_objective = s.objective;
            engine.progress.push_back(
                {std::chrono::duration<double>(std::chrono::steady_clock::now() - engine.started)
                     .count(),
                 s.objective, s.objective - engine.problem.options.regularization * z.squaredNorm(),
                 violation(s.constraints)});
        }
    }
};

void sqp_callback(const alglib::real_1d_array &x, alglib::real_1d_array &f,
                  alglib::real_2d_array &j, void *data)
{
    auto &c = *static_cast<SQPContext *>(data);
    const int n = c.engine.indices.size();
    Eigen::VectorXd z = Eigen::Map<const Eigen::VectorXd>(x.getcontent(), n);
    auto s = c.engine.evaluate(z);
    c.record(z, s);
    const int m = s.constraints.size();
    f[0] = c.restore ? x[n] + 1e-12 * z.squaredNorm() : s.objective;
    for (int k = 0; k < n; ++k)
        j[0][k] = c.restore ? 2e-12 * z[k] : s.gradient[k];
    if (c.restore)
        j[0][n] = 1;
    for (int i = 0; i < m; ++i)
    {
        f[i + 1] = s.constraints[i] - (c.restore ? x[n] : 0);
        for (int k = 0; k < n; ++k)
            j[i + 1][k] = s.constraint_jacobian(i, k);
        if (c.restore)
            j[i + 1][n] = -1;
    }
}

struct ALMContext
{
    SQPContext &selection;
    Eigen::VectorXd multipliers;
    double rho = 1;
};

void alm_callback(const alglib::real_1d_array &x, double &f, alglib::real_1d_array &g, void *data)
{
    auto &context = *static_cast<ALMContext *>(data);
    Eigen::Map<const Eigen::VectorXd> z(x.getcontent(), x.length());
    auto sample = context.selection.engine.evaluate_merit(z, context.multipliers, context.rho, f);
    context.selection.record(z, sample);
    for (int i = 0; i < x.length(); ++i)
        g[i] = sample.gradient[i];
}

void solve_alm(SQPContext &context, Eigen::VectorXd &z, FitResult &result)
{
    auto &engine = context.engine;
    const auto &options = engine.problem.options;
    ALMContext alm{context, Eigen::VectorXd::Zero(engine.constraints.size())};
    auto accepted = engine.evaluate(z);
    double previous_violation = violation(accepted.constraints), radius = options.trust_radius;
    int retries = 0;
    while (result.iterations < options.iterations)
    {
        engine.solver_metrics["alm_outer_iterations"] += 1;
        engine.solver_metrics["alm_penalty"] = alm.rho;
        alglib::real_1d_array x;
        x.setcontent(z.size(), z.data());
        alglib::minlbfgsstate solver;
        alglib::minlbfgscreate(std::min<int>(10, z.size()), x, solver);
        alglib::minlbfgssetstpmax(solver, radius);
        alglib::minlbfgssetcond(solver, std::max(options.tolerance, 1e-10), 0, 1e-12,
                                std::min(50, options.iterations - result.iterations));
        try
        {
            alglib::minlbfgsoptimize(solver, alm_callback, nullptr, &alm);
            alglib::minlbfgsreport report;
            alglib::minlbfgsresults(solver, x, report);
            result.iterations += std::max(1, int(report.iterationscount));
            Eigen::VectorXd candidate =
                Eigen::Map<const Eigen::VectorXd>(x.getcontent(), x.length());
            auto sample = engine.evaluate(candidate);
            z = candidate;
            accepted = std::move(sample);
            context.record(z, accepted);
            context.select(z, accepted);
            alm.multipliers = (alm.multipliers + alm.rho * accepted.constraints).cwiseMax(0.);
            double ignored;
            const auto lagrangian = engine.evaluate_merit(z, alm.multipliers, 0, ignored);
            const double feasibility = violation(accepted.constraints);
            const double complementarity =
                alm.multipliers.size()
                    ? (alm.multipliers.array() * accepted.constraints.array()).abs().maxCoeff()
                    : 0.;
            const double stationarity =
                lagrangian.gradient.norm() / std::max(1., accepted.gradient.norm());
            engine.solver_metrics["alm_feasibility"] = feasibility;
            engine.solver_metrics["alm_lagrangian_stationarity"] = stationarity;
            engine.solver_metrics["alm_complementarity"] = complementarity;
            result.optimality = std::max(stationarity, complementarity);
            if (feasibility <= options.tolerance && result.optimality <= 10 * options.tolerance)
            {
                result.converged = true;
                result.stopping_reason = "kkt_satisfied";
                break;
            }
            if (feasibility > std::max(options.tolerance, .5 * previous_violation))
            {
                if (alm.rho >= 1e8)
                {
                    result.stopping_reason = "penalty_limit";
                    break;
                }
                alm.rho *= 10;
            }
            previous_violation = feasibility;
            radius = std::min(1e6, radius * 2);
        }
        catch (const std::runtime_error &)
        {
            ++result.iterations;
            ++retries;
            radius *= .5;
            engine.set(z);
            if (retries > options.retries || radius < 1e-12)
            {
                result.stopping_reason = "trial_failure_limit";
                break;
            }
        }
    }
}

struct DualContext
{
    Engine &engine;
    Eigen::VectorXd z, multipliers;
};

void dual_callback(const alglib::real_1d_array &input, double &f, alglib::real_1d_array &g,
                   void *data)
{
    auto &d = *static_cast<DualContext *>(data);
    const auto &e = d.engine;
    auto h = e.objective.h;
    auto b = e.objective.b;
    double c = 0;
    d.multipliers = Eigen::Map<const Eigen::VectorXd>(input.getcontent(), input.length());
    for (int i = 0; i < input.length(); ++i)
    {
        if (e.quadratics[i].h.size())
            h.noalias() += input[i] * e.quadratics[i].h;
        b += input[i] * e.quadratics[i].b;
        c += input[i] * e.quadratics[i].c;
    }
    Eigen::LLT<Eigen::MatrixXd> factor(h);
    if (factor.info() != Eigen::Success)
        throw std::runtime_error("Property dual factorization failed");
    d.z = -factor.solve(b);
    if (!d.z.allFinite())
        throw std::runtime_error("Property dual produced nonfinite coefficients");
    f = -b.dot(d.z) - c;
    for (int i = 0; i < input.length(); ++i)
        g[i] = -e.quadratics[i].value(d.z);
}

struct ReducedContext
{
    const ReducedQuadratic &objective;
    const std::vector<ReducedQuadratic> &constraints;
    double feasible_tolerance;
    Eigen::VectorXd best;
    double best_value = std::numeric_limits<double>::infinity();
};

double reduced_value(const ReducedQuadratic &q, const Eigen::VectorXd &x)
{
    return x.dot(q.h * x) + 2 * q.b.dot(x) + q.c;
}

void reduced_callback(const alglib::real_1d_array &input, alglib::real_1d_array &f,
                      alglib::real_2d_array &jac, void *data)
{
    auto &ctx = *static_cast<ReducedContext *>(data);
    Eigen::Map<const Eigen::VectorXd> x(input.getcontent(), input.length());
    double worst = 0;
    for (size_t i = 0; i <= ctx.constraints.size(); ++i)
    {
        const auto &q = i ? ctx.constraints[i - 1] : ctx.objective;
        f[i] = reduced_value(q, x);
        Eigen::VectorXd g = 2 * (q.h * x + q.b);
        for (int j = 0; j < x.size(); ++j)
            jac[i][j] = g[j];
        if (i)
            worst = std::max(worst, f[i]);
    }
    if (worst <= ctx.feasible_tolerance && std::isfinite(f[0]) && f[0] < ctx.best_value)
    {
        ctx.best = x;
        ctx.best_value = f[0];
    }
}

ReducedSolution native_reduced_optimizer(const ReducedQuadratic &objective,
                                         const std::vector<ReducedQuadratic> &constraints,
                                         int iterations, double tolerance,
                                         const Eigen::VectorXd &initial = {})
{
    const int n = objective.b.size();
    if (constraints.empty())
    {
        Eigen::LDLT<Eigen::MatrixXd> factor(objective.h);
        if (factor.info() != Eigen::Success || !factor.isPositive())
            throw std::runtime_error("Property reduced normal system factorization failed");
        Eigen::VectorXd x = -factor.solve(objective.b);
        return {x, x, 1};
    }
    ReducedContext ctx{objective, constraints, tolerance};
    alglib::real_1d_array x, lo, hi;
    x.setlength(n);
    lo.setlength(constraints.size());
    hi.setlength(constraints.size());
    for (int i = 0; i < n; ++i)
        x[i] = initial.size() ? initial[i] : 0;
    for (size_t i = 0; i < constraints.size(); ++i)
    {
        lo[i] = -std::numeric_limits<double>::infinity();
        hi[i] = 0;
    }
    alglib::minnlcstate solver;
    alglib::minnlccreate(x, solver);
    alglib::minnlcsetalgogipm2(solver);
    alglib::minnlcsetnlc2(solver, lo, hi);
    alglib::minnlcsetcond(solver, std::min(1e-9, tolerance * .1), iterations);
    alglib::minnlcoptimize(solver, reduced_callback, nullptr, &ctx);
    alglib::minnlcreport report;
    alglib::minnlcresults(solver, x, report);
    Eigen::VectorXd terminal = Eigen::Map<const Eigen::VectorXd>(x.getcontent(), n);
    return {ctx.best, terminal, int(report.iterationscount)};
}

Eigen::MatrixXd extend_basis(const Eigen::MatrixXd &basis, const Sample &sample, int maximum,
                             double active_tolerance = std::numeric_limits<double>::infinity())
{
    const int n = sample.gradient.size(), m = sample.constraints.size();
    if (basis.cols() >= maximum)
        return basis;
    Eigen::MatrixXd candidates(n, m + 1);
    candidates.col(0) = sample.gradient;
    candidates.rightCols(m) = sample.constraint_jacobian.transpose();
    for (int j = 0; j < m; ++j)
        if (sample.constraints[j] < -active_tolerance)
            candidates.col(j + 1).setZero();
    for (int j = 0; j < candidates.cols(); ++j)
    {
        double norm = candidates.col(j).stableNorm();
        if (norm > 1e-15)
            candidates.col(j) /= norm;
        else
            candidates.col(j).setZero();
    }
    if (basis.cols())
    {
        candidates.noalias() -= basis * (basis.transpose() * candidates).eval();
        candidates.noalias() -= basis * (basis.transpose() * candidates).eval();
    }
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(candidates, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const int available = (svd.singularValues().array() > 1e-7).count();
    const int added = std::min(maximum - int(basis.cols()), available);
    Eigen::MatrixXd result(n, basis.cols() + added);
    result.leftCols(basis.cols()) = basis;
    result.rightCols(added) = svd.matrixU().leftCols(added);
    return result;
}

std::pair<ReducedQuadratic, std::vector<ReducedQuadratic>>
reduce_problem(Engine &engine, const Sample &sample, const Eigen::MatrixXd &basis)
{
    const int k = basis.cols();
    ReducedQuadratic objective{engine.problem.options.regularization * basis.transpose() * basis,
                               .5 * basis.transpose() * sample.gradient, sample.objective};
    std::vector<ReducedQuadratic> constraints;
    for (size_t i = 0; i < engine.constraints.size(); ++i)
        constraints.push_back(
            {Eigen::MatrixXd::Zero(k, k),
             .5 * basis.transpose() * sample.constraint_jacobian.row(i).transpose(),
             sample.constraints[i]});
    std::unique_ptr<PropertyEvaluation> fresh;
    if (!engine.cached)
        fresh = std::make_unique<PropertyEvaluation>(engine.pot, engine.training, false);
    // Only the projected Gram matrices are needed here; sample already carries
    // the objective and constraint gradients at the accepted parameter point.
    if (engine.cached)
    {
        engine.cached->visit_affine_grams(
            engine.scales, basis,
            [&](size_t i, const Eigen::MatrixXd &gram)
            {
                const auto &o = engine.training.observations[i];
                if (o.role == "fit")
                    objective.h += o.weight / (o.targets.size() * o.scale * o.scale) * gram;
                for (size_t j = 0; j < engine.constraints.size(); ++j)
                {
                    const auto &c = engine.constraints[j];
                    if (c.observation == i && c.component < 0)
                        constraints[j].h =
                            gram / (o.targets.size() * o.scale * o.scale *
                                    Detail::rmse_constraint_scale(
                                        o, c.bound, engine.problem.options.tolerance));
                }
            });
        return {std::move(objective), std::move(constraints)};
    }
    const auto moments = fresh->row_moments(engine.indices, engine.scales, basis);
    for (size_t i = 0; i < engine.training.observations.size(); ++i)
    {
        const auto &o = engine.training.observations[i];
        if (o.role == "fit")
            objective.h += o.weight / (o.targets.size() * o.scale * o.scale) * moments.gram[i];
    }
    for (size_t j = 0; j < engine.constraints.size(); ++j)
    {
        const auto &c = engine.constraints[j];
        const auto &o = engine.training.observations[c.observation];
        if (c.component < 0)
            constraints[j].h =
                moments.gram[c.observation] /
                (o.targets.size() * o.scale * o.scale *
                 Detail::rmse_constraint_scale(o, c.bound, engine.problem.options.tolerance));
    }
    return {std::move(objective), std::move(constraints)};
}

bool same_predictions(const PropertyProblem &p, const Evaluation &a, const Evaluation &b)
{
    if (a.predictions.size() != b.predictions.size())
        return false;
    for (size_t i = 0; i < a.predictions.size(); ++i)
    {
        if (a.predictions[i].size() != b.predictions[i].size() || !a.predictions[i].allFinite() ||
            !b.predictions[i].allFinite())
            return false;
        for (int k = 0; k < a.predictions[i].size(); ++k)
        {
            const double roundoff =
                64 * std::numeric_limits<double>::epsilon() *
                std::max(std::abs(a.predictions[i][k]), std::abs(b.predictions[i][k]));
            if (std::abs(a.predictions[i][k] - b.predictions[i][k]) >
                1e-7 * p.observations[i].scale + roundoff)
                return false;
        }
    }
    return true;
}

double independent_violation(const PropertyProblem &p, const Evaluation &r,
                             const std::vector<double> &limits)
{
    double worst = 0;
    for (size_t i = 0; i < p.observations.size(); ++i)
    {
        const auto &o = p.observations[i];
        if (o.role != "fit" && o.role != "guard")
            continue;
        const auto &v = r.predictions[i];
        if (std::isfinite(limits[i]))
            worst = std::max(worst, Detail::rmse_constraint(v, o, limits[i], p.options.tolerance));
        if (o.lower)
            worst = std::max(worst, (*o.lower - v.minCoeff()) / o.scale);
        if (o.upper)
            worst = std::max(worst, (v.maxCoeff() - *o.upper) / o.scale);
    }
    if (!std::isfinite(worst))
        throw std::runtime_error("Nonfinite independent property constraint");
    return worst;
}

void same_relaxed_states(const Evaluation &a, const Evaluation &b)
{
    if (a.state_status != b.state_status || a.geometries.size() != b.geometries.size())
        throw std::runtime_error("Property model roundtrip state mismatch");
    for (size_t i = 0; i < a.geometries.size(); ++i)
    {
        if (a.state_status[i] != "relaxed")
            continue;
        const auto &x = a.geometries[i], &y = b.geometries[i];
        if (x.size() != y.size() || !x.cell_.isApprox(y.cell_, 1e-7))
            throw std::runtime_error("Property model roundtrip relaxed cell mismatch");
        for (int j = 0; j < x.size(); ++j)
            if ((x.pos_[j] - y.pos_[j]).norm() > 1e-7 * std::max(1., x.pos_[j].norm()))
                throw std::runtime_error("Property model roundtrip relaxed position mismatch");
    }
}
}

AffinePropertyRows property_affine_rows(Potentials::AnyPotential &potential,
                                        const PropertyProblem &problem,
                                        const std::vector<std::string> &blocks)
{
    problem.validate();
    for (const auto &o : problem.observations)
        o.visit_dependencies(
            [&](const Expression &e)
            {
                if (!affine_expression(e, problem))
                    throw std::invalid_argument("Non-affine property requested as linear rows");
            });
    ConditionalLinearAdapter adapter(potential, blocks, 0.);
    PropertyEvaluation evaluation(potential, problem);
    AffinePropertyRows result;
    result.parameter_indices = adapter.indices;
    double bytes = 0;
    for (const auto &o : problem.observations)
        bytes += double(o.targets.size()) * (adapter.size() + 1) * sizeof(double);
    if (bytes + evaluation.result().execution.at("managed_workspace_bytes_max") >
        double(problem.options.memory_mib) * (1 << 20))
        throw std::runtime_error("Explicit affine property rows exceed memory_mib");
    for (size_t i = 0; i < problem.observations.size(); ++i)
        result.rows.emplace_back(evaluation.result().predictions[i].size(), adapter.size());
    evaluation.visit_rows(
        adapter.indices,
        [&](size_t i, int k, const Eigen::VectorXd &row)
        {
            result.rows[i].row(k) = row.transpose();
        },
        bytes);
    for (size_t i = 0; i < result.rows.size(); ++i)
        result.offsets.push_back(evaluation.result().predictions[i] -
                                 result.rows[i] * adapter.get());
    return result;
}

FitResult fit_properties(Potentials::AnyPotential &pot, const PropertyProblem &p,
                         const std::string &output)
{
    return fit_properties(pot, p, output, {});
}

FitResult fit_properties(Potentials::AnyPotential &pot, const PropertyProblem &p,
                         const std::string &output,
                         const ReducedPropertyOptimizer &reduced_optimizer)
{
    Detail::ExecutionMetrics metrics;
    Detail::MetricScope metric_scope(metrics);
    const auto fit_start = std::chrono::steady_clock::now();
    double solver_seconds = -1;
    auto report_execution = [&](FitResult &result)
    {
        Detail::property_remote_metrics_snapshot(metrics);
        metrics.report(result.after.execution, "total_");
        if (solver_seconds >= 0)
            result.after.execution["solver_driver_seconds_including_callbacks"] = solver_seconds;
        result.after.execution["fit_wall_seconds"] =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - fit_start).count();
    };
    if (mpi.size > 1 && !Detail::property_parallel_active())
    {
        FitResult result;
        Detail::property_parallel_run(pot,
                                      [&]
                                      {
                                          result =
                                              fit_properties(pot, p, output, reduced_optimizer);
                                      });
#ifdef IMRMLP_MPI
        // Physical work and cache traffic sum across owners. Logical evaluations,
        // durations and per-rank workspace peaks retain the original max convention.
        constexpr size_t first = size_t(Detail::Metric::EfsCalls);
        constexpr size_t count = size_t(Detail::Metric::CacheWriteBytes) - first + 1;
        std::array<double, count> work;
        std::copy_n(metrics.values.data() + first, count, work.data());
        MPI_Allreduce(MPI_IN_PLACE, work.data(), count, MPI_DOUBLE, MPI_SUM, mpi.comm);
        MPI_Allreduce(MPI_IN_PLACE, metrics.values.data(), metrics.values.size(), MPI_DOUBLE,
                      MPI_MAX, mpi.comm);
        std::copy(work.begin(), work.end(), metrics.values.data() + first);
#endif
        if (mpi.rank == 0)
            report_execution(result);
        return result;
    }
    Detail::property_remote_metrics_reset();
    Detail::PropertyWorkerSession worker_session(pot);
    p.validate();
    namespace fs = std::filesystem;
    // Never overwrite an input, existing checkpoint, or one member of a native bundle.
    if (!output.empty() && (fs::exists(output) || fs::is_symlink(output)))
        throw std::invalid_argument("Property output must be a new path");
    if (!output.empty() && !GPM::extension(output))
        throw std::invalid_argument("Property output uses the verified .gpm inference container");
    auto restore = conditional_physical_restore(pot);
    const Detail::ParameterLayout initial_layout(pot);
    auto run = [&]() -> FitResult
    {
        Engine engine(pot, p);
        engine.started = fit_start;
        FitResult result;
        result.before = evaluate_properties(pot, p, false, false);
        Evaluation initial;
        {
            auto evaluation =
                std::make_unique<PropertyEvaluation>(pot, engine.training, false, false);
            engine.initialize(*evaluation);
            initial.predictions = evaluation->result().predictions;
            initial.loss = evaluation->result().loss;
            if (engine.use_cache)
                engine.cached = std::move(evaluation);
        }
        result.frozen_rmse_limits = engine.limits;
        result.solver = engine.alm ? "alm_lbfgs"
                        : engine.subspace
                            ? (reduced_optimizer ? (p.options.solver == "subspace_cached"
                                                        ? "subspace-cached-python"
                                                        : "subspace-python")
                                                 : p.options.solver)
                        : engine.affine ? "convex-dual"
                                        : "sqp";
        if (reduced_optimizer && !engine.subspace)
            throw std::invalid_argument("External reduced optimizer requires solver=subspace");
        const int n = engine.indices.size();
        Eigen::VectorXd z = Eigen::VectorXd::Zero(n);
        auto start = engine.evaluate(z);
        const double initial_violation = violation(start.constraints);
        SQPContext context{engine, false, {}, std::numeric_limits<double>::infinity()};
        context.objective_ceiling = violation(start.constraints) <= p.options.tolerance
                                        ? start.objective
                                        : std::numeric_limits<double>::infinity();
        context.record(z, start);
        context.select(z, start);
        const double tol = p.options.tolerance;
        const auto solver_start = std::chrono::steady_clock::now();
        result.stopping_reason =
            engine.subspace || engine.alm ? "iteration_limit" : "solver_stopped";
        if (engine.alm)
            solve_alm(context, z, result);
        else if (engine.subspace &&
                 (violation(start.constraints) <= tol || p.options.solver == "subspace_cached"))
        {
            const double safe = .5 * (tol + std::min(tol, violation(start.constraints)));
            // Cached rows and their reduced quadratic use different summation
            // orders. Allow their floating-point roundoff at the internal margin,
            // while never exceeding the original hard protection tolerance.
            const double acceptance =
                engine.cached ? std::min(tol, safe + 128 * std::numeric_limits<double>::epsilon() *
                                                         std::max(1., std::abs(safe)))
                              : safe;
            Sample cached_current;
            if (engine.cached)
                cached_current = std::move(start);
            Eigen::MatrixXd basis(n, 0);
            const int maximum_basis = std::min(n, engine.cached ? 128 : 256);
            for (int cycle = 0; result.iterations < p.options.iterations; ++cycle)
            {
                // The accepted sample already contains the exact full residual
                // statistics and derivatives at z. Reusing it avoids scanning
                // the potentially disk-backed affine rows again on every cycle.
                auto current = engine.cached ? std::move(cached_current) : engine.evaluate(z);
                if (engine.cached)
                    engine.set(z);
                engine.solver_metrics["subspace_cycles"] = cycle + 1;
                const auto certificate = certify(current);
                if (record_certificate(engine, current, certificate, result))
                    break;
                if (basis.cols() == maximum_basis && maximum_basis < n)
                {
                    basis.resize(n, 0);
                    engine.solver_metrics["subspace_restarts"] += 1;
                }
                // Inactive guards need no basis directions, but stay in the QCQP.
                auto next_basis = extend_basis(
                    basis, current, maximum_basis,
                    engine.cached ? std::sqrt(tol) : std::numeric_limits<double>::infinity());
                if (!next_basis.cols())
                {
                    result.stopping_reason = "no_search_direction";
                    break;
                }
                basis = std::move(next_basis);
                engine.solver_metrics["subspace_basis_peak"] =
                    std::max(engine.solver_metrics["subspace_basis_peak"], double(basis.cols()));
                auto [objective, constraints] = reduce_problem(engine, current, basis);
                const int budget = std::min(1000, p.options.iterations - result.iterations);
                if (violation(current.constraints) > tol)
                {
                    const int k = basis.cols();
                    ReducedQuadratic restoration{Eigen::MatrixXd::Identity(k + 1, k + 1) * 1e-12,
                                                 Eigen::VectorXd::Zero(k + 1), 0};
                    restoration.b[k] = .5;
                    std::vector<ReducedQuadratic> relaxed;
                    for (const auto &q : constraints)
                    {
                        ReducedQuadratic next{Eigen::MatrixXd::Zero(k + 1, k + 1),
                                              Eigen::VectorXd::Zero(k + 1), q.c};
                        next.h.topLeftCorner(k, k) = q.h;
                        next.b.head(k) = q.b;
                        next.b[k] = -.5;
                        relaxed.push_back(std::move(next));
                    }
                    ReducedQuadratic nonnegative{Eigen::MatrixXd::Zero(k + 1, k + 1),
                                                 Eigen::VectorXd::Zero(k + 1), 0};
                    nonnegative.b[k] = -.5;
                    relaxed.push_back(std::move(nonnegative));
                    Eigen::VectorXd initial_slack = Eigen::VectorXd::Zero(k + 1);
                    initial_slack[k] = violation(current.constraints) + tol;
                    const auto solution = native_reduced_optimizer(restoration, relaxed, budget,
                                                                   .5 * tol, initial_slack);
                    result.iterations += std::max(1, solution.iterations);
                    Eigen::VectorXd next = z;
                    double best_violation = violation(current.constraints);
                    Sample best_sample;
                    for (const auto *y : {&solution.best, &solution.terminal})
                        if (y->size() == k + 1 && y->allFinite())
                        {
                            Eigen::VectorXd candidate = z + basis * y->head(k);
                            auto sample = engine.evaluate(candidate);
                            if (violation(sample.constraints) < best_violation)
                            {
                                best_violation = violation(sample.constraints);
                                next = std::move(candidate);
                                if (engine.cached)
                                    best_sample = std::move(sample);
                            }
                        }
                    if (best_violation >= violation(current.constraints))
                    {
                        result.stopping_reason = "restoration_stalled";
                        break;
                    }
                    z = std::move(next);
                    auto restored = engine.cached ? std::move(best_sample) : engine.evaluate(z);
                    context.record(z, restored);
                    context.select(z, restored);
                    if (engine.cached)
                        cached_current = std::move(restored);
                    continue;
                }
                auto solution =
                    reduced_optimizer
                        ? reduced_optimizer(objective, constraints, budget, safe)
                        : native_reduced_optimizer(objective, constraints, budget, safe);
                if (solution.iterations < 0 || solution.iterations > budget)
                    throw std::runtime_error("Invalid reduced optimizer iteration count");
                result.iterations += std::max(1, solution.iterations);
                auto check_vector = [&](const Eigen::VectorXd &v)
                {
                    if (v.size() && (v.size() != basis.cols() || !v.allFinite()))
                        throw std::runtime_error("Invalid reduced optimizer result");
                };
                check_vector(solution.best);
                check_vector(solution.terminal);
                Eigen::VectorXd best = z;
                double best_value = current.objective;
                Eigen::VectorXd last_y;
                Sample best_sample;
                auto consider = [&](const Eigen::VectorXd &y)
                {
                    if (!y.size())
                        return;
                    if (engine.cached && last_y.size() == y.size() &&
                        (last_y.array() == y.array()).all())
                        return;
                    if (engine.cached)
                        last_y = y;
                    const Eigen::VectorXd candidate = z + basis * y;
                    auto trial = engine.evaluate(candidate);
                    if (violation(trial.constraints) <= acceptance && trial.objective < best_value)
                    {
                        best = candidate;
                        best_value = trial.objective;
                        if (engine.cached)
                            best_sample = std::move(trial);
                    }
                };
                consider(solution.best);
                if (solution.terminal.size())
                {
                    // A convex segment from the latest feasible point to a trial
                    // remains feasible up to its first constraint intersection.
                    double lo = 0, hi = 1;
                    for (int i = 0; i < 64; ++i)
                    {
                        const double mid = .5 * (lo + hi);
                        Eigen::VectorXd y = mid * solution.terminal;
                        bool feasible = true;
                        for (const auto &q : constraints)
                            feasible &= reduced_value(q, y) <= safe;
                        if (feasible)
                            lo = mid;
                        else
                            hi = mid;
                    }
                    consider(lo * solution.terminal);
                }
                const bool stalled =
                    current.objective - best_value <= 1e-12 * std::max(1., current.objective);
                if (best_value < current.objective)
                {
                    z = std::move(best);
                    auto accepted = engine.cached ? std::move(best_sample) : engine.evaluate(z);
                    context.record(z, accepted);
                    context.select(z, accepted);
                    if (engine.cached)
                        cached_current = std::move(accepted);
                }
                if (stalled)
                {
                    result.stopping_reason = "objective_stalled";
                    break;
                }
            }
            // The final selected point is certified below, including when a
            // held-out validation observation selects an earlier candidate.
        }
        else if (engine.affine && violation(start.constraints) <= tol)
        {
            if (engine.quadratics.empty())
            {
                Eigen::LLT<Eigen::MatrixXd> factor(engine.objective.h);
                if (factor.info() != Eigen::Success)
                    throw std::runtime_error("Property normal system factorization failed");
                z = -factor.solve(engine.objective.b);
                result.optimality = engine.objective.gradient(z).norm();
                result.converged = result.optimality <= 10 * tol;
            }
            else
            {
                DualContext dual{engine, {}, {}};
                alglib::real_1d_array multipliers, lo, hi;
                int m = engine.quadratics.size();
                multipliers.setlength(m);
                lo.setlength(m);
                hi.setlength(m);
                for (int i = 0; i < m; ++i)
                {
                    multipliers[i] = 0;
                    lo[i] = 0;
                    hi[i] = std::numeric_limits<double>::infinity();
                }
                alglib::minbleicstate solver;
                alglib::minbleiccreate(multipliers, solver);
                alglib::minbleicsetbc(solver, lo, hi);
                alglib::minbleicsetcond(solver, tol * .1, 0, 1e-12, p.options.iterations);
                alglib::minbleicoptimize(solver, dual_callback, nullptr, &dual);
                alglib::minbleicreport report;
                alglib::minbleicresults(solver, multipliers, report);
                double ignored;
                alglib::real_1d_array grad;
                grad.setlength(m);
                dual_callback(multipliers, ignored, grad, &dual);
                z = dual.z;
                result.iterations = report.iterationscount;
                auto check = engine.evaluate(z);
                Eigen::VectorXd stationarity =
                    check.gradient + check.constraint_jacobian.transpose() * dual.multipliers;
                double complementarity =
                    (dual.multipliers.array() * check.constraints.array()).abs().maxCoeff();
                result.optimality = std::max(
                    stationarity.norm() / std::max(1., check.gradient.norm()), complementarity);
                result.converged = report.terminationtype > 0 &&
                                   violation(check.constraints) <= tol &&
                                   result.optimality <= 10 * tol;
            }
            // A finite dual budget can stop just outside an active constraint.
            // Convexity makes the segment from the feasible initial model safe to
            // bisect; retain its best feasible endpoint, without claiming convergence.
            // Reserve half the available feasibility tolerance for roundoff between
            // the expanded quadratic and fresh EFS predictions. Bisecting exactly
            // onto tol can otherwise fail the independent forward certificate.
            const double repair_tolerance = .5 * (tol + violation(start.constraints));
            if (violation(engine.evaluate(z).constraints) > repair_tolerance)
            {
                double lo = 0, hi = 1;
                for (int i = 0; i < 64; ++i)
                {
                    const double mid = .5 * (lo + hi);
                    if (violation(engine.evaluate(mid * z).constraints) <= repair_tolerance)
                        lo = mid;
                    else
                        hi = mid;
                }
                z *= lo;
                result.converged = false;
                result.optimality = std::numeric_limits<double>::quiet_NaN();
            }
            context.record(z, engine.evaluate(z));
        }
        else
        {
            // Phase I minimizes an explicit nonnegative common slack. A failure is
            // "no feasible point found", never a claim that the problem is infeasible.
            if (engine.affine)
                result.solver = "convex-sqp-restoration";
            bool restoration = violation(start.constraints) > tol;
            double radius = p.options.trust_radius;
            int retries = 0;
            while (result.iterations < p.options.iterations && retries <= p.options.retries)
            {
                context.restore = restoration;
                auto current = engine.evaluate(z);
                const int dim = n + (restoration ? 1 : 0), m = engine.constraints.size();
                alglib::real_1d_array x, lo, hi, clo, chi;
                x.setlength(dim);
                lo.setlength(dim);
                hi.setlength(dim);
                // Bounds on scaled coordinates, not an ignored SQP StpMax setter.
                for (int i = 0; i < n; ++i)
                {
                    x[i] = z[i];
                    lo[i] = z[i] - radius;
                    hi[i] = z[i] + radius;
                }
                if (restoration)
                {
                    x[n] = violation(current.constraints) + tol;
                    lo[n] = 0;
                    hi[n] = std::numeric_limits<double>::infinity();
                }
                clo.setlength(m);
                chi.setlength(m);
                for (int i = 0; i < m; ++i)
                {
                    clo[i] = -std::numeric_limits<double>::infinity();
                    chi[i] = 0;
                }
                alglib::minnlcstate solver;
                alglib::minnlccreate(x, solver);
                alglib::minnlcsetalgosqp(solver);
                alglib::minnlcsetbc(solver, lo, hi);
                alglib::minnlcsetnlc2(solver, clo, chi);
                alglib::minnlcsetcond(solver, tol,
                                      std::min(20, p.options.iterations - result.iterations));
                try
                {
                    alglib::minnlcoptimize(solver, sqp_callback, nullptr, &context);
                    alglib::minnlcreport report;
                    alglib::minnlcresults(solver, x, report);
                    result.iterations += std::max(1, int(report.iterationscount));
                    Eigen::VectorXd next = Eigen::Map<const Eigen::VectorXd>(x.getcontent(), n);
                    auto candidate = engine.evaluate(next);
                    context.record(next, candidate);
                    if (!restoration)
                        context.select(next, candidate);
                    if (!restoration && report.lagnlc.length() == candidate.constraints.size())
                    {
                        const Eigen::VectorXd multipliers = Eigen::Map<const Eigen::VectorXd>(
                            report.lagnlc.getcontent(), report.lagnlc.length());
                        result.optimality =
                            (candidate.gradient +
                             candidate.constraint_jacobian.transpose() * multipliers)
                                .norm() /
                            std::max(1., candidate.gradient.norm());
                        if (multipliers.size())
                            result.optimality =
                                std::max(result.optimality,
                                         (multipliers.array() * candidate.constraints.array())
                                             .abs()
                                             .maxCoeff());
                    }
                    bool on_boundary = (next - z).cwiseAbs().maxCoeff() >= radius * .99;
                    z = next;
                    if (restoration && violation(candidate.constraints) <= tol)
                    {
                        restoration = false;
                        radius = p.options.trust_radius;
                        continue;
                    }
                    if (!restoration && report.terminationtype > 0 && report.terminationtype != 5 &&
                        !on_boundary && violation(candidate.constraints) <= tol &&
                        result.optimality <= 10 * tol)
                    {
                        result.converged = true;
                        break;
                    }
                    if (on_boundary)
                        radius *= 2;
                    else if (restoration)
                        break;
                }
                catch (const std::runtime_error &)
                {
                    ++result.iterations;
                    ++retries;
                    radius *= .5;
                    if (context.best.size())
                        z = context.best;
                    engine.set(z);
                    if (radius < 1e-12)
                        break;
                }
            }
        }
        solver_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - solver_start).count();
        result.progress = engine.progress;
        if (!context.best.size())
        {
            result.after = result.before;
            result.status = "no_feasible_point_found";
            result.maximum_violation = initial_violation;
            return result;
        }
        try
        {
            context.select(context.best, engine.evaluate(context.best));
        }
        catch (const std::runtime_error &)
        {
            // A training-feasible point can fail a held-out relaxation. Keep
            // the previously validated candidate instead of losing it here.
            if (!context.selected.size())
                throw;
        }
        const auto solver_point = z;
        z = context.selected.size() ? context.selected : context.best;
        if ((z - solver_point).norm() > 1e-10 * std::max(1., z.norm()))
        {
            result.converged = false;
            result.optimality = std::numeric_limits<double>::quiet_NaN();
        }
        auto final = engine.evaluate(z);
        if (engine.subspace)
        {
            record_certificate(engine, final, certify(final), result);
            if (result.converged)
                result.stopping_reason = "full_space_kkt_satisfied";
            else if (result.iterations >= p.options.iterations)
                result.stopping_reason = "iteration_limit";
        }
        result.maximum_violation = violation(final.constraints);
        result.feasible = result.maximum_violation <= tol;
        if (!result.feasible || final.objective > context.objective_ceiling + tol)
        {
            result.after = result.before;
            result.status = "no_feasible_improvement";
            return result;
        }
        engine.current_evaluation.reset();
        engine.set(z);
        const auto validation_start = std::chrono::steady_clock::now();
        result.after = evaluate_properties(pot, p, false, true);
        // Certify the actual forward calculation, not just the quadratic surrogate
        // or the last SQP callback. A bad affine claim/gradient must not publish.
        Evaluation actual_training;
        Evaluation expected = final.evaluation;
        if (engine.cached)
        {
            // The cached tangent is the optimizer's own affine prediction.
            // Compare it with the fresh full forward evaluation above, then
            // independently recompute again after model save/reload below.
            expected = initial;
            const auto delta = engine.cached->jvp(engine.indices, z.cwiseQuotient(engine.scales));
            for (size_t i = 0; i < expected.predictions.size(); ++i)
                expected.predictions[i] += delta[i];
        }
        else if (engine.affine)
        {
            expected = initial;
            engine.set(Eigen::VectorXd::Zero(n));
            PropertyEvaluation anchor_evaluation(pot, engine.training, false);
            const auto delta =
                anchor_evaluation.jvp(engine.indices, z.cwiseQuotient(engine.scales));
            for (size_t i = 0; i < expected.predictions.size(); ++i)
                expected.predictions[i] += delta[i];
            engine.set(z);
        }
        for (int i : engine.original_observations)
            actual_training.predictions.push_back(result.after.predictions[i]);
        if (!same_predictions(engine.training, expected, actual_training))
            throw std::runtime_error("Independent property prediction disagrees with optimizer");
        const double penalty = p.options.regularization * z.squaredNorm();
        const double actual_objective = result.after.loss + penalty;
        if (!std::isfinite(actual_objective) ||
            actual_objective > context.objective_ceiling + tol ||
            std::abs(actual_objective - final.objective) >
                1e-7 * std::max(1., std::abs(final.objective)))
            throw std::runtime_error("Independent property objective verification failed");
        result.maximum_violation = independent_violation(p, result.after, engine.limits);
        if (result.maximum_violation > tol)
            throw std::runtime_error("Independent property guard verification failed");
        // Freeze relative limits into an independent evaluation problem before reload.
        PropertyProblem verified = p.observation_view();
        verified.observations = p.observations;
        for (size_t i = 0; i < verified.observations.size(); ++i)
            if (std::isfinite(engine.limits[i]))
            {
                verified.observations[i].rmse_max = engine.limits[i];
                verified.observations[i].relative_increase.reset();
            }
        Utils::TemporaryDirectory stage(output.empty() ? fs::temp_directory_path()
                                                       : fs::absolute(output).parent_path());
        const auto path = (stage.path / "candidate.gpm").string();
        Potentials::ModelBundle::save_potential(pot, path,
                                                Potentials::ModelBundle::Profile::Inference);
        auto reloaded = Potentials::ModelBundle::load(path);
        engine.layout.check(pot);
        engine.layout.check(reloaded->potential());
        Eigen::VectorXd source_parameters(engine.full.size()),
            loaded_parameters(engine.full.size());
        pot.nl_get_coeffs(source_parameters.data());
        reloaded->potential().nl_get_coeffs(loaded_parameters.data());
        if (!source_parameters.allFinite() || !loaded_parameters.allFinite() ||
            (source_parameters - loaded_parameters).norm() >
                1e-12 * std::max(1., source_parameters.norm()))
            throw std::runtime_error("Property model roundtrip parameter mismatch");
        auto independent = evaluate_properties(reloaded->potential(), verified, false, true);
        if (!same_predictions(p, result.after, independent))
            throw std::runtime_error("Property model roundtrip verification mismatch");
        same_relaxed_states(result.after, independent);
        result.maximum_violation = independent_violation(p, independent, engine.limits);
        if (result.maximum_violation > tol ||
            independent.loss + penalty > context.objective_ceiling + tol)
            throw std::runtime_error("Reloaded property objective/guard verification failed");
        result.after = std::move(independent);
        result.after.execution["regularized_objective"] = result.after.loss + penalty;
        result.after.execution["optimizer_evaluations"] = engine.evaluations;
        for (const auto &[key, value] : engine.solver_metrics)
            result.after.execution[key] = value;
        if (engine.cached)
            for (const auto &[key, value] : engine.cached->result().execution)
                if (key.starts_with("affine_"))
                    result.after.execution[key] = value;
        result.after.execution["independent_validation_seconds"] =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - validation_start)
                .count();
        result.verified = true;
        result.status = result.converged ? "converged_verified" : "feasible_verified_unconverged";
        if (!output.empty())
            fs::create_hard_link(path, output);
        return result;
    };
    try
    {
        auto result = run();
        report_execution(result);
        if (!result.verified)
        {
            initial_layout.check(pot);
            restore();
        }
        return result;
    }
    catch (...)
    {
        auto failure = std::current_exception();
        // Never throw from a destructor while unwinding (std::terminate).
        // A changed layout cannot safely accept the old packed coefficients.
        try
        {
            initial_layout.check(pot);
            restore();
        }
        catch (const std::exception &error)
        {
            throw std::runtime_error(
                std::string("Property rollback failed; discard and reload the model: ") +
                error.what());
        }
        std::rethrow_exception(failure);
    }
}
} // namespace Training::Properties
