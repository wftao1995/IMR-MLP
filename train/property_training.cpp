#include "property_training.h"
#include "property_workers.h"
#include "property_execution.h"
#include "property_checks.h"
#include "collective_error.h"
#include "fixed_core.h"
#include "potentials/model_bundle.h"
#include "tools/picojson.h"
#include "utils/temporary_directory.h"
#include <fstream>
#include <filesystem>
#include <set>
#include <sstream>

namespace Training
{
using namespace Properties;

namespace
{
void soft_only(const PropertyProblem &p)
{
    p.validate();
    for (const auto &o : p.observations)
        if (o.role == "guard" || o.lower || o.upper || o.rmse_max || o.relative_increase)
            throw std::invalid_argument(
                "Regular training accepts soft properties only; use fit_properties for guards/hard bounds");
}

void broadcast(double &value, Eigen::VectorXd *gradient)
{
#ifdef IMRMLP_MPI
    MPI_Bcast(&value, 1, MPI_DOUBLE, 0, mpi.comm);
    if (gradient)
        MPI_Bcast(gradient->data(), gradient->size(), MPI_DOUBLE, 0, mpi.comm);
#endif
}
}

void PropertyTrainingObjective::set_fixed_core(Potentials::AnyPotential &residual,
                                               Potentials::AnyPotential &core)
{
    collective_try(
        [&]
        {
            Utils::TemporaryDirectory stage;
            const auto path = (stage.path / "complete.gpm").string();
            save_fixed_core_hybrid(residual, core, path);
            full_model_ = Potentials::ModelBundle::load(path);
            full_model_->potential().train_init();
            prediction_model(residual);
        });
}

Potentials::AnyPotential &
PropertyTrainingObjective::prediction_model(Potentials::AnyPotential &residual) const
{
    if (!full_model_ || &residual == &full_model_->potential())
        return residual;
    auto &full = full_model_->potential();
    if (full.get_NL_coeffs_count() != residual.get_NL_coeffs_count())
        throw std::runtime_error("Fixed-core property parameter layout changed");
    Eigen::VectorXd parameters(residual.get_NL_coeffs_count());
    residual.nl_get_coeffs(parameters.data());
    full.nl_set_coeffs(parameters.data());
    return full;
}

Potentials::AnyPotential &
PropertyTrainingObjective::collective_prediction(Potentials::AnyPotential &residual) const
{
    Potentials::AnyPotential *result = nullptr;
    collective_try(
        [&]
        {
            result = &prediction_model(residual);
        });
    return *result;
}

void PropertyTrainingObjective::validate_output(const std::string &destination) const
{
    if (!destination.empty() && !GPM::extension(destination))
        throw std::invalid_argument("Property training output must use .gpm");
    const auto target = destination.empty() ? std::filesystem::path{}
                                            : std::filesystem::weakly_canonical(destination);
    for (const auto &input : protected_inputs)
        if (!input.empty() && target == std::filesystem::weakly_canonical(input))
            throw std::invalid_argument("Property training cannot overwrite its input model");
    if (!report.empty())
    {
        const auto report_path = std::filesystem::weakly_canonical(report);
        if (report_path == target)
            throw std::invalid_argument("Property report and model need distinct paths");
        for (const auto &input : protected_inputs)
            if (!input.empty() && report_path == std::filesystem::weakly_canonical(input))
                throw std::invalid_argument("Property report cannot overwrite its input model");
    }
}

void PropertyTrainingObjective::set_problem(PropertyProblem p)
{
    soft_only(p);
    fit_.reset();
    active_ = configured_ = false;
    supplied_ = std::move(p);
    problem_.reset();
}

void PropertyTrainingObjective::initialize(Potentials::AnyPotential &potential,
                                           const std::string &device)
{
    int requested = supplied_.has_value() || !file.empty();
#ifdef IMRMLP_MPI
    MPI_Allreduce(MPI_IN_PLACE, &requested, 1, MPI_INT, MPI_MAX, mpi.comm);
#endif
    validation_.reset();
    execution = {};
    last_report.clear();
    evaluations = 0;
    last_valid_.resize(0);
    best_validation = std::numeric_limits<double>::infinity();
    best_validation_parameters.resize(0);
    validation_evaluations = 0;
    trial_failed_ = retry_exhausted = relaxed_ = false;
    trial_step_max = 0;
    if (!requested && selects_validation())
        throw std::invalid_argument(
            "Property validation requires fit:properties or PropertyProblem");
    if (!requested)
    {
        // Preserve initialization of models whose parameters do not exist yet.
        configured_ = active_ = false;
        problem_.reset();
        fit_.reset();
        return;
    }
    Detail::property_parallel_run(
        potential,
        [&]
        {
            if ((sampling != "full" && sampling != "groups") || groups_per_update < 1 ||
                retries < 0)
                throw std::invalid_argument(
                    "Invalid property_sampling/property_groups_per_update/property_retries");
            sampling_engine.seed(sampling_seed);
            sampled_updates = retry_count = 0;
            sgd_step_scale = 1.;
            if (!std::isfinite(weight) || weight < 0)
                throw std::invalid_argument("fit:property_weight must be finite and nonnegative");
            if (supplied_ && !file.empty())
                throw std::invalid_argument(
                    "Specify either properties=PropertyProblem or fit:properties, not both");
            if (supplied_)
            {
                problem_ = supplied_->observation_view();
                problem_->observations = supplied_->observations;
            }
            else if (!file.empty() && (!problem_ || loaded_file_ != file))
            {
                std::ifstream input(file);
                if (!input)
                    throw std::invalid_argument("Cannot read fit:properties: " + file);
                std::string json{std::istreambuf_iterator<char>(input),
                                 std::istreambuf_iterator<char>()};
                problem_ = PropertyProblem::from_json(
                    json, std::filesystem::absolute(file).parent_path().string());
                loaded_file_ = file;
            }
            configured_ = problem_.has_value();
            active_ = false;
            fit_.reset();
            if (!configured_)
                return;
            soft_only(*problem_);
            if (validation_mode != "efs" && validation_mode != "properties" &&
                validation_mode != "joint")
                throw std::invalid_argument(
                    "validation_objective must be efs, properties or joint");
            if (validation_mode == "joint" &&
                (!(validation_efs_scale > 0) || !std::isfinite(validation_efs_scale) ||
                 validation_efs_weight < 0 || validation_property_weight < 0 ||
                 !std::isfinite(validation_efs_weight + validation_property_weight) ||
                 validation_efs_weight + validation_property_weight <= 0))
                throw std::invalid_argument(
                    "Joint validation requires explicit validation_efs_scale, validation_efs_weight and validation_property_weight");
            if (selects_validation())
            {
                validation_ = problem_->observation_view();
                for (const auto &o : problem_->observations)
                    if (o.role == "validation" && o.weight > 0)
                    {
                        validation_->observations.push_back(o);
                        validation_->observations.back().role = "fit";
                    }
                if (validation_->observations.empty())
                    throw std::invalid_argument(
                        "Property validation requires positive-weight validation observations");
            }
            best_validation = std::numeric_limits<double>::infinity();
            best_validation_parameters.resize(0);
            validation_evaluations = 0;
            if (device != "cpu")
                throw std::invalid_argument("Property training currently requires fit:device=cpu");
            fit_ = problem_->observation_view();
            fit_->observations = problem_->observations;
            std::erase_if(fit_->observations,
                          [](const Observation &o)
                          {
                              return o.role != "fit" || o.weight == 0;
                          });
            active_ = weight > 0 && !fit_->observations.empty();
            if (active_)
            {
                std::set<std::string> used;
                std::function<void(const Expression &)> visit = [&](const Expression &e)
                {
                    if (e.kind == Expression::Quantity)
                        used.insert(e.state);
                    for (const auto &child : e.children)
                        visit(child);
                };
                for (const auto &o : fit_->observations)
                    o.visit_dependencies(visit);
                for (const auto &s : fit_->state_list())
                    if (used.count(s.id) && !s.fixed_geometry())
                        relaxed_ = true;
            }
        });
#ifdef IMRMLP_MPI
    int flags[] = {configured_, active_, relaxed_};
    MPI_Bcast(flags, 3, MPI_INT, 0, mpi.comm);
    configured_ = flags[0];
    active_ = flags[1];
    relaxed_ = flags[2];
#endif
    Detail::MetricScope metrics(execution);
    if (active_)
        Detail::distribute_training_properties(fit_);
    if (selects_validation())
        Detail::distribute_training_properties(validation_);
}

bool PropertyTrainingObjective::relaxed(Potentials::AnyPotential &) const
{
    return active_ && relaxed_;
}

void PropertyTrainingObjective::require_affine(Potentials::AnyPotential &residual,
                                               const std::vector<int> &indices) const
{
    auto &potential = collective_prediction(residual);
    if (!active_)
        return;
    Detail::property_parallel_run(
        potential,
        [&]
        {
            for (const auto &o : fit_->observations)
                o.visit_dependencies(
                    [&](const Expression &e)
                    {
                        if (!affine_expression(e, *fit_))
                            throw std::invalid_argument(
                                "Nonaffine/relaxed properties cannot use linear fitting or refits: use trainnlpot linear_refit=off; for trainmtp set skip_preinit=true, bfgs_rescale=false, linear_fit_bfgs=false, final_linear_refit=false and disable --linear-fit/--do-rescale");
                    });
            std::set<int> advertised;
            for (const auto &block : potential.conditional_linear_blocks(0.))
                advertised.insert(block.indices.begin(), block.indices.end());
            for (int i : indices)
                if (!advertised.count(i))
                    throw std::invalid_argument(
                        "Property linear fit requires model-advertised affine parameters");
        });
}

double PropertyTrainingObjective::evaluate(Potentials::AnyPotential &residual,
                                           Eigen::VectorXd *gradient)
{
    Detail::MetricScope metrics(execution);
    auto &potential = collective_prediction(residual);
    if (gradient)
        gradient->setZero(potential.get_NL_coeffs_count());
    last_loss = 0;
    if (!active_)
        return 0;
    double loss = 0;
    trial_failed_ = false;
    try
    {
        Detail::property_parallel_run(
            potential,
            [&]
            {
                const bool check_stability =
                    !gradient && relaxed_ && fit_->options.solver == "alm_lbfgs";
                PropertyEvaluation context(potential, *fit_, false, check_stability);
                loss = weight * context.result().loss;
                if (gradient)
                    *gradient = weight * context.loss_gradient();
            },
            &*fit_);
    }
    catch (...)
    {
        trial_failed_ = true;
        if (last_valid_.size() == potential.get_NL_coeffs_count())
        {
            Eigen::VectorXd trial(last_valid_.size());
            potential.nl_get_coeffs(trial.data());
            failed_distance_ = (trial - last_valid_).norm();
        }
        throw;
    }
    broadcast(loss, gradient);
    ++evaluations;
    last_loss = loss;
    collective_try(
        [&]
        {
            last_valid_.resize(potential.get_NL_coeffs_count());
            potential.nl_get_coeffs(last_valid_.data());
        });
    return loss;
}

void PropertyTrainingObjective::restore_valid(Potentials::AnyPotential &potential) const
{
    if (!retry_exhausted || !last_valid_.size())
        return;
    if (last_valid_.size() != potential.get_NL_coeffs_count())
        throw std::runtime_error("Cannot restore property state after a parameter layout change");
    potential.nl_set_coeffs(last_valid_.data());
}

void PropertyTrainingObjective::optimize(Potentials::AnyPotential &potential,
                                         const std::function<void()> &operation,
                                         const std::function<void(double)> &set_step)
{
    const Detail::ParameterLayout layout(potential);

    struct Scope
    {
        bool &flag;
        double &bound;

        ~Scope()
        {
            flag = false;
            bound = 0;
        }
    } scope{retrying_, trial_step_max};

    retrying_ = true;
    retry_exhausted = false;
    trial_step_max = 0;
    // A failed initial state is an input failure, not a line-search probe.
    evaluate(potential);
    for (int attempt = 0;; ++attempt)
    {
        try
        {
            operation();
            evaluate(potential);
            return;
        }
        catch (const std::exception &error)
        {
            if (!trial_failed_)
                throw;
            collective_try(
                [&]
                {
                    layout.check(potential);
                    potential.nl_set_coeffs(last_valid_.data());
                });
            if (attempt >= retries)
            {
                retry_exhausted = true;
                throw std::runtime_error(
                    std::string(
                        "Property optimizer retry budget exhausted; last valid parameters restored: ") +
                    error.what());
            }
            ++retry_count;
            const double bound = std::max(1e-12, .5 * failed_distance_);
            trial_step_max = trial_step_max > 0 ? std::min(trial_step_max * .5, bound) : bound;
            if (set_step)
                set_step(trial_step_max);
        }
    }
}

Eigen::Index PropertyTrainingObjective::local_residual_count() const
{
    Eigen::Index count = 0;
    if (active_ && mpi.rank == 0)
        for (const auto &o : fit_->observations)
            count += o.targets.size();
    return count;
}

Eigen::VectorXd PropertyTrainingObjective::local_residual_vjp(Potentials::AnyPotential &residual,
                                                              const Eigen::VectorXd &cotangents)
{
    auto &potential = prediction_model(residual);
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(potential.get_NL_coeffs_count());
    if (cotangents.size() != local_residual_count())
        throw std::invalid_argument("Property residual cotangent count mismatch");
    if (!active_ || mpi.rank != 0)
        return gradient;
    // Residual probes are rank-local in the existing GN estimator. Assign the
    // complete property residual block to root and preserve this convention;
    // the ordinary loss/VJP path remains distributed by state.
#ifdef IMRMLP_MPI
    struct CommunicatorScope
    {
        MPI_Comm previous = mpi.comm;

        CommunicatorScope()
        {
            mpi.InitComm(MPI_COMM_SELF);
        }

        ~CommunicatorScope()
        {
            mpi.InitComm(previous);
        }
    } scope;
#endif
    PropertyEvaluation context(potential, *fit_, false);
    std::vector<Eigen::VectorXd> weights;
    Eigen::Index offset = 0;
    for (const auto &o : fit_->observations)
    {
        const auto count = o.targets.size();
        weights.push_back(cotangents.segment(offset, count) *
                          (std::sqrt(weight * o.weight / count) / o.scale));
        offset += count;
    }
    return context.vjp(weights);
}

void PropertyTrainingObjective::visit_rows(
    Potentials::AnyPotential &residual, const std::vector<int> &indices,
    const std::function<void(const Eigen::VectorXd &, double)> &consume)
{
    Detail::MetricScope metrics(execution);
    auto &potential = collective_prediction(residual);
    if (!active_)
        return;
    require_affine(potential, indices);
    Detail::property_parallel_run(
        potential,
        [&]
        {
            PropertyEvaluation context(potential, *fit_, false, false);
            context.visit_rows(
                indices,
                [&](size_t i, int k, const Eigen::VectorXd &row)
                {
                    const auto &o = fit_->observations[i];
                    const double scale = std::sqrt(weight * o.weight / o.targets.size()) / o.scale;
                    consume(scale * row,
                            scale * (o.targets[k] - context.result().predictions[i][k]));
                });
        },
        &*fit_);
}

ReducedQuadratic PropertyTrainingObjective::quadratic(Potentials::AnyPotential &residual,
                                                      const std::vector<int> &indices)
{
    Detail::MetricScope metrics(execution);
    auto &potential = collective_prediction(residual);
    ReducedQuadratic result;
    if (!active_)
        return result;
    require_affine(potential, indices);
    Detail::property_parallel_run(
        potential,
        [&]
        {
            PropertyEvaluation context(potential, *fit_, false, false);
            const Eigen::Index n = indices.size();
            const double retained = sizeof(double) * double(n) * (n + 1);
            if (retained > double(fit_->options.memory_mib) * (1 << 20))
                throw std::runtime_error("Property training quadratic exceeds memory_mib");
            result.h = Eigen::MatrixXd::Zero(n, n);
            result.b = Eigen::VectorXd::Zero(n);
            result.c = weight * context.result().loss;
            const auto component_weight = [&](size_t i)
            {
                const auto &o = fit_->observations[i];
                return weight * o.weight / (o.targets.size() * o.scale * o.scale);
            };
            // For few observations, reducing their rows costs less than distributing Grams.
            // Accumulate the complete row before forming its cross-state products.
            if (local_residual_count() <= n)
            {
                context.visit_rows(
                    indices,
                    [&](size_t i, int k, const Eigen::VectorXd &row)
                    {
                        const double w = component_weight(i);
                        result.h.noalias() += w * row * row.transpose();
                        result.b.noalias() +=
                            w *
                            (context.result().predictions[i][k] - fit_->observations[i].target(k)) *
                            row;
                    },
                    retained);
                return;
            }
            const auto rows = context.row_moments(indices, Eigen::VectorXd::Ones(n));
            for (size_t i = 0; i < fit_->observations.size(); ++i)
            {
                const double w = component_weight(i);
                result.h.noalias() += w * rows.gram[i];
                result.b.noalias() += w * rows.rhs[i];
            }
        },
        &*fit_);
    return result; // Only root consumes linear sufficient statistics.
}

void PropertyTrainingObjective::verify_local(Potentials::AnyPotential &potential,
                                             const std::string &destination)
{
    if (!configured_ || mpi.rank != 0)
        return;
#ifdef IMRMLP_MPI
    struct CommunicatorScope
    {
        MPI_Comm previous = mpi.comm;

        CommunicatorScope()
        {
            mpi.InitComm(MPI_COMM_SELF);
        }

        ~CommunicatorScope()
        {
            mpi.InitComm(previous);
        }
    } scope;
#endif
    verify(potential, destination, false);
}

void PropertyTrainingObjective::verify(Potentials::AnyPotential &residual,
                                       const std::string &destination, bool final_report,
                                       const std::vector<Atoms> *test)
{
    auto &potential = collective_prediction(residual);
    const auto validation_start = std::chrono::steady_clock::now();
    if (!configured_)
        return;
    // Validate the exact serialized candidate on every rank's independently
    // owned EFS geometries before entering the property worker protocol.
    std::unique_ptr<Utils::TemporaryDirectory> stage;
    std::shared_ptr<Potentials::ModelBundle> loaded;
    std::string path, bytes;
    collective_try(
        [&]
        {
            validate_output(destination);
            stage = std::make_unique<Utils::TemporaryDirectory>();
            path = (stage->path / "candidate.gpm").string();
            if (mpi.rank == 0)
            {
                Detail::save_property_model(potential, path);
                std::ifstream input(path, std::ios::binary);
                bytes.assign(std::istreambuf_iterator<char>(input), {});
                if (!input.eof() && input.fail())
                    throw std::runtime_error("Cannot read candidate model");
            }
        });
#ifdef IMRMLP_MPI
    unsigned long long size = bytes.size();
    unsigned long long budget = mpi.rank == 0 ? problem_->options.memory_mib * (1ULL << 20) : 0;
    MPI_Bcast(&size, 1, MPI_UNSIGNED_LONG_LONG, 0, mpi.comm);
    MPI_Bcast(&budget, 1, MPI_UNSIGNED_LONG_LONG, 0, mpi.comm);
    collective_try(
        [&]
        {
            if (size > budget)
                throw std::runtime_error("Candidate reload buffer exceeds memory_mib");
            bytes.resize(size);
        });
    for (size_t offset = 0; offset < bytes.size();)
    {
        int count = std::min<size_t>(bytes.size() - offset, 1 << 20);
        MPI_Bcast(bytes.data() + offset, count, MPI_CHAR, 0, mpi.comm);
        offset += count;
    }
#endif
    double differences[3] = {};
    unsigned long long frames = 0;
    collective_try(
        [&]
        {
            if (mpi.rank != 0)
            {
                std::ofstream output(path, std::ios::binary);
                output.write(bytes.data(), bytes.size());
                output.close();
                if (!output)
                    throw std::runtime_error("Cannot stage candidate model");
            }
            loaded = Potentials::ModelBundle::load(path);
            for (const auto *dataset :
                 {training_data_, validation_data_, final_report ? test : nullptr})
            {
                if (!dataset)
                    continue;
                for (const auto &reference : *dataset)
                {
                    if (!reference.size())
                        continue;
                    auto expected = reference, actual = reference;
                    if (!expected.cartesian)
                        expected.to_cartesian();
                    if (!actual.cartesian)
                        actual.to_cartesian();
                    expected.resetEFS();
                    actual.resetEFS();
                    potential.getEFS(expected);
                    loaded->potential().getEFS(actual);
                    auto check = [&](int channel, double difference, double scale)
                    {
                        if (!std::isfinite(difference) || !std::isfinite(scale) ||
                            difference > 1e-8 * std::max(1., scale))
                            throw std::runtime_error(
                                "Candidate failed independent EFS reload verification");
                        differences[channel] = std::max(differences[channel], difference);
                    };
                    check(0, std::abs(expected.energy_ - actual.energy_),
                          std::abs(expected.energy_));
                    check(2, (expected.stress_ - actual.stress_).norm(), expected.stress_.norm());
                    if (expected.forces_.size() != actual.forces_.size())
                        throw std::runtime_error("Candidate reload changed force count");
                    for (size_t i = 0; i < expected.forces_.size(); ++i)
                        check(1, (expected.forces_[i] - actual.forces_[i]).norm(),
                              expected.forces_[i].norm());
                    ++frames;
                }
            }
        });
#ifdef IMRMLP_MPI
    MPI_Allreduce(MPI_IN_PLACE, &frames, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, mpi.comm);
    MPI_Allreduce(MPI_IN_PLACE, differences, 3, MPI_DOUBLE, MPI_MAX, mpi.comm);
#endif
    Detail::property_parallel_run(
        potential,
        [&]
        {
            const auto expected = evaluate_properties(potential, *problem_, false, final_report);
            const auto actual =
                evaluate_properties(loaded->potential(), *problem_, false, final_report);
            for (size_t i = 0; i < problem_->observations.size(); ++i)
                if ((actual.predictions[i] - expected.predictions[i]).norm() >
                    1e-8 * std::max(1., expected.predictions[i].norm()))
                    throw std::runtime_error(
                        "Property training candidate failed independent reload verification");
            picojson::value document;
            picojson::parse(document, evaluation_json(*problem_, actual));
            auto &object = document.get<picojson::object>();
            object["verified"] = picojson::value(true);
            object["independent_validation_seconds"] = picojson::value(
                std::chrono::duration<double>(std::chrono::steady_clock::now() - validation_start)
                    .count());
            picojson::object efs;
            efs["frames"] = picojson::value(double(frames));
            efs["max_energy_difference_eV"] = picojson::value(differences[0]);
            efs["max_force_vector_difference_eV_per_Angstrom"] = picojson::value(differences[1]);
            efs["max_virial_frobenius_difference_eV"] = picojson::value(differences[2]);
            efs["verified"] = picojson::value(true);
            object["efs_reload"] = picojson::value(efs);
            object["status"] =
                picojson::value(final_report ? "soft_objective_verified" : "checkpoint_verified");
            object["property_weight"] = picojson::value(weight);
            std::map<std::string, double> totals;
            execution.report(totals);
            picojson::object timing;
            for (const auto &[key, value] : totals)
                timing[key] = picojson::value(value);
            object["training_execution"] = picojson::value(timing);
            object["property_evaluations"] = picojson::value(double(evaluations));
            object["property_sampled_updates"] = picojson::value(double(sampled_updates));
            object["property_sampling_seed"] = picojson::value(double(sampling_seed));
            object["property_retries"] = picojson::value(double(retry_count));
            object["property_sgd_step_scale"] = picojson::value(sgd_step_scale);
            std::ostringstream random_state;
            random_state << sampling_engine;
            object["property_sampling_state"] = picojson::value(random_state.str());
            if (validation_mode != "efs")
            {
                picojson::object selection;
                selection["stage"] =
                    picojson::value(validation_refit ? "before_efs_refit" : "training");
                selection["mode"] = picojson::value(validation_mode);
                selection["evaluations"] = picojson::value(double(validation_evaluations));
                if (std::isfinite(best_validation))
                    selection["score"] = picojson::value(best_validation);
                object["validation_selection"] = picojson::value(selection);
            }
            const auto verified_report = document.serialize(true);
            struct Publication
            {
                std::filesystem::path target;
                std::unique_ptr<Utils::TemporaryDirectory> stage;
                bool backed_up = false, published = false;
            };
            std::vector<Publication> outputs;
            auto prepare = [&](const std::string &name)
            {
                Publication output;
                output.target = std::filesystem::absolute(name);
                const auto status = std::filesystem::symlink_status(output.target);
                if (std::filesystem::exists(status) && !std::filesystem::is_regular_file(status))
                    throw std::runtime_error("Property output must be a regular file: " + name);
                output.stage =
                    std::make_unique<Utils::TemporaryDirectory>(output.target.parent_path());
                outputs.push_back(std::move(output));
                return outputs.back().stage->path / "new";
            };
            if (!destination.empty())
                std::filesystem::copy_file(path, prepare(destination));
            if (final_report && !report.empty())
            {
                std::ofstream output(prepare(report));
                output << verified_report << '\n';
                output.close();
                if (!output)
                    throw std::runtime_error("Cannot stage fit:property_report: " + report);
            }
            try
            {
                // Roll back already published artifacts if a later rename fails.
                for (auto &output : outputs)
                {
                    if (std::filesystem::exists(output.target))
                    {
                        std::filesystem::rename(output.target, output.stage->path / "previous");
                        output.backed_up = true;
                    }
                    std::filesystem::rename(output.stage->path / "new", output.target);
                    output.published = true;
                }
            }
            catch (...)
            {
                for (auto it = outputs.rbegin(); it != outputs.rend(); ++it)
                {
                    if (it->published)
                        std::filesystem::remove(it->target);
                    if (it->backed_up)
                        std::filesystem::rename(it->stage->path / "previous", it->target);
                }
                throw;
            }
            last_report = verified_report;
        });
}
}
