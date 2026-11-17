#include "nonlinear_workflow.h"
#include "train_nonlinear_potential.h"
#include "collective_error.h"
#include "gpu_validation_storage.h"
#include "potentials/potential_mtp.h"
#include "utils/comm.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <typeinfo>

namespace Training
{
WorkflowResult::WorkflowResult() = default;
WorkflowResult::~WorkflowResult() = default;
WorkflowResult::WorkflowResult(WorkflowResult &&) noexcept = default;
WorkflowResult &WorkflowResult::operator=(WorkflowResult &&) noexcept = default;

namespace
{
std::array<double, 6> global_sums(std::array<double, 6> local)
{
#ifdef IMRMLP_MPI
    std::array<double, 6> total{};
    MPI_Allreduce(local.data(), total.data(), 6, MPI_DOUBLE, MPI_SUM, mpi.comm);
    return total;
#else
    return local;
#endif
}

std::optional<double> metric(const DatasetMetrics &metrics, const std::string &name)
{
    if (name == "energy")
        return metrics.energy;
    if (name == "force")
        return metrics.force;
    if (name == "stress")
        return metrics.stress;
    throw std::runtime_error("Workflow validation_metric must be energy, force or stress");
}

std::vector<double> coefficients(Potentials::AnyPotential &potential)
{
    std::vector<double> values(potential.get_NL_coeffs_count());
    potential.nl_get_coeffs(values.data());
    return values;
}

std::string real(double value)
{
    std::ostringstream stream;
    stream << std::setprecision(17) << value;
    return stream.str();
}

std::string session_suffix()
{
    unsigned long long stamp = std::chrono::system_clock::now().time_since_epoch().count();
#ifdef IMRMLP_MPI
    MPI_Bcast(&stamp, 1, MPI_UNSIGNED_LONG_LONG, 0, mpi.comm);
#endif
    return ".workflow-" + std::to_string(stamp);
}

GPSettings settings_for_run(const GPSettings &original, const std::string &suffix)
{
    auto settings = original;
    settings.Modify("random_init", "false");
    settings.Modify("force_random", "false");
    settings.Modify("apply_disp", "false");
    // Reports and intermediate checkpoints must belong to this run alone.
    for (const std::string key : {"save_to", "varpro_report", "objective-report"})
        if (!settings[key].empty())
            settings.Modify(key, settings[key] + suffix);
    return settings;
}

std::unique_ptr<TrainNonlinear> make_trainer(const GPSettings &settings, std::vector<Atoms> data,
                                             std::vector<Neighborhoods> neighborhoods,
                                             Potentials::AnyPotential &potential,
                                             const std::vector<Atoms> *valid,
                                             const std::vector<Neighborhoods> *valid_neighborhoods,
                                             const PropertyTrainingObjective &properties)
{
    auto trainer = std::make_unique<TrainNonlinear>(settings);
    *trainer->properties = properties;
    trainer->init(data, neighborhoods, &potential);
    if (valid)
    {
        auto labels = *valid;
        auto nbhs = *valid_neighborhoods;
        trainer->init_valid(labels, nbhs);
    }
    return trainer;
}
}

DatasetMetrics evaluate_dataset_metrics(Potentials::AnyPotential &potential,
                                        const std::vector<Atoms> &data)
{
    std::array<double, 6> sums{};
    const bool previous_add = potential.add_efs;
    potential.add_efs = false;
    try
    {
        collective_try(
            [&]
            {
                for (const auto &reference : data)
                {
                    if (reference.size() == 0)
                        continue;
                    if (!reference.has_energy() && !reference.has_forces() &&
                        !reference.has_stresses())
                        continue;
                    auto prediction = reference;
                    if (!prediction.cartesian)
                        prediction.to_cartesian();
                    potential.getEFS(prediction);
                    if (reference.has_energy())
                    {
                        const double error =
                            (prediction.energy_ - reference.energy_) / reference.size();
                        sums[0] += error * error;
                        sums[3] += 1;
                    }
                    if (reference.has_forces())
                    {
                        if (prediction.forces_.size() != reference.forces_.size())
                            throw std::runtime_error("Workflow force prediction count mismatch");
                        for (int i = 0; i < reference.size(); ++i)
                            sums[1] += (prediction.forces_[i] - reference.forces_[i]).squaredNorm();
                        sums[4] += 3 * reference.size();
                    }
                    if (reference.has_stresses())
                    {
                        const double volume = std::abs(reference.cell_.determinant());
                        if (!(volume > 0.) || !std::isfinite(volume))
                            throw std::runtime_error(
                                "Workflow stress metrics require finite nonzero cell volume");
                        sums[2] += (prediction.stress_ - reference.stress_).squaredNorm() *
                                   std::pow(160.21766208 / volume, 2);
                        sums[5] += 9;
                    }
                }
                for (double value : sums)
                    if (!std::isfinite(value))
                        throw std::runtime_error("Nonfinite workflow EFS metrics");
            });
    }
    catch (...)
    {
        potential.add_efs = previous_add;
        throw;
    }
    potential.add_efs = previous_add;
    sums = global_sums(sums);
    for (double value : sums)
        if (!std::isfinite(value))
            throw std::runtime_error("Nonfinite global workflow EFS metrics");
    DatasetMetrics result;
    result.energy_count = static_cast<size_t>(sums[3]);
    result.force_count = static_cast<size_t>(sums[4]);
    result.stress_count = static_cast<size_t>(sums[5]);
    if (sums[3])
        result.energy = std::sqrt(sums[0] / sums[3]);
    if (sums[4])
        result.force = std::sqrt(sums[1] / sums[4]);
    if (sums[5])
        result.stress = std::sqrt(sums[2] / sums[5]);
    return result;
}

namespace
{
constexpr size_t metric_inline_bytes = sizeof(Atoms) + sizeof(Neighborhoods) +
                                       2 * sizeof(std::array<double, 6>) + sizeof(DatasetMetrics);

Potentials::PotMTP &bounded_metric_model(Potentials::AnyPotential &potential, size_t budget,
                                         bool require_initialized)
{
    if (typeid(potential) != typeid(Potentials::PotMTP))
        throw std::invalid_argument("Bounded workflow metrics require an ordinary PotMTP");
    auto &model = static_cast<Potentials::PotMTP &>(potential);
    // Use the same virtual initialization state as TrainNonlinear; PotMTP's
    // const convenience overload instead reports its separate `empty` flag.
    if ((require_initialized && !potential.inited()) || model.radial_mode != 0 ||
        model.hc_correction || model.rR_correction || model.add_efs ||
        !std::isfinite(model.cutoff) || model.cutoff <= 0.)
        throw std::invalid_argument(
            "Bounded workflow metrics require initialized radial_mode=0 MTP without corrections or additive EFS");
    if (mpi.size != 1)
        throw std::invalid_argument("Bounded workflow metrics require a single MPI rank");
    if (!budget)
        throw std::invalid_argument(
            "Bounded workflow metrics require a positive host scratch budget");
    return model;
}

bool metric_frame_used(const Atoms &reference)
{
    return !reference.pos_.empty() &&
           (reference.has_energy() || reference.has_forces() || reference.has_stresses());
}

// Approve the geometry allocation first, then use only that bounded copy to
// check Cartesian periodic-image/BOXED storage. No neighborhood or EFS work is
// allocated here; output force/site-energy storage is reserved in the bound.
size_t prepare_metric_geometry(const Potentials::PotMTP &model, const Atoms &reference,
                               size_t budget, Atoms &prediction)
{
    const size_t n = reference.pos_.size();
    if (n > size_t(std::numeric_limits<int>::max() / 3) || reference.chemmap_.size() != n ||
        reference.have_ghost || reference.nghost_ != 0 || !reference.map_ghost_.empty() ||
        (reference.nlocal_ != 0 && size_t(reference.nlocal_) != n) || !reference.cell_.allFinite())
        throw std::invalid_argument(
            "Bounded workflow metrics require complete finite structures without ghosts");
    for (size_t i = 0; i < n; ++i)
        if (!reference.pos_[i].allFinite() || reference.chemmap_[i] < 0 ||
            reference.chemmap_[i] >= model.species_count)
            throw std::invalid_argument("Invalid bounded workflow position or species");
    const double volume = std::abs(reference.cell_.determinant());
    if ((!reference.is_nonperiodic() || reference.has_stresses()) &&
        (!(volume > 0.) || !std::isfinite(volume)))
        throw std::invalid_argument(
            "Workflow stress/periodic metrics require finite nonzero cell volume");
    if (reference.has_energy() && !std::isfinite(reference.energy_))
        throw std::invalid_argument("Nonfinite workflow energy label");
    if (reference.has_forces())
    {
        if (reference.forces_.size() != n)
            throw std::invalid_argument("Workflow force label count mismatch");
        for (const auto &force : reference.forces_)
            if (!force.allFinite())
                throw std::invalid_argument("Nonfinite workflow force label");
    }
    if (reference.has_stresses() && !reference.stress_.allFinite())
        throw std::invalid_argument("Nonfinite workflow stress label");
    if (reference.has_stresses() && !std::isfinite(std::pow(160.21766208 / volume, 2)))
        throw std::invalid_argument("Nonfinite workflow stress unit conversion");
    const size_t output_bytes =
        gpu_validation_checked_mul(n, sizeof(Eigen::Vector3d) + sizeof(double));
    const size_t payload = gpu_validation_checked_add(
        output_bytes, gpu_validation_checked_mul(n, sizeof(Eigen::RowVector3d) + sizeof(int)));
    if (gpu_validation_checked_add(metric_inline_bytes, payload) >= budget)
        throw std::length_error("Bounded workflow metrics exceed the host scratch budget");
    prediction.cell_ = reference.cell_;
    prediction.pbc_ = reference.pbc_;
    prediction.cartesian = reference.cartesian;
    prediction.id = 0;
    prediction.pos_ = reference.pos_;
    prediction.chemmap_ = reference.chemmap_;
    if (!prediction.cartesian)
        prediction.to_cartesian();
    const size_t geometry_bytes = gpu_validation_checked_add(
        metric_inline_bytes,
        gpu_validation_checked_add(
            GpuValidationStorageDetail::atom_dynamic_bytes(prediction, false), output_bytes));
    if (geometry_bytes >= budget)
        throw std::length_error("Bounded workflow metrics have no neighborhood scratch budget");
    const size_t neighborhood_bound =
        Neighborhoods::construction_memory_bound(prediction, model.cutoff, budget - geometry_bytes);
    return gpu_validation_checked_add(geometry_bytes, neighborhood_bound);
}
}

size_t dataset_metrics_workspace_bound(Potentials::AnyPotential &potential,
                                       const std::vector<Atoms> &data, size_t host_budget_bytes)
{
    const auto &model = bounded_metric_model(potential, host_budget_bytes, false);
    size_t peak = 0;
    for (const auto &reference : data)
    {
        if (!metric_frame_used(reference))
            continue;
        Atoms geometry;
        peak =
            std::max(peak, prepare_metric_geometry(model, reference, host_budget_bytes, geometry));
    }
    return peak;
}

DatasetMetrics evaluate_dataset_metrics_bounded(Potentials::AnyPotential &potential,
                                                const std::vector<Atoms> &data,
                                                size_t host_budget_bytes, size_t *peak_bytes)
{
    if (peak_bytes)
        *peak_bytes = 0;
    // All deterministic label/geometry/budget checks precede the first EFS
    // evaluation, including an invalid later frame in the held-out dataset.
    const size_t bound = dataset_metrics_workspace_bound(potential, data, host_budget_bytes);
    // No EFS-bearing frames means no model evaluation, as in the CPU helper.
    // A loaded but not yet initialized model is sufficient for preflight.
    if (!bound)
        return {};
    auto &model = bounded_metric_model(potential, host_budget_bytes, true);
    if (peak_bytes)
        *peak_bytes = bound;

    // Symmetry reuse is a CPU optimization with additional geometry scratch.
    // Use ordinary EFS here and restore the setting on every exit. Model-owned
    // radial/moment evaluation workspaces are outside this scratch cap.
    struct Restore
    {
        Potentials::PotMTP &model;
        bool additive, symmetry;

        ~Restore()
        {
            model.add_efs = additive;
            model.full_symmetry_reuse = symmetry;
        }
    } restore{model, model.add_efs, model.full_symmetry_reuse};

    model.add_efs = false;
    model.full_symmetry_reuse = false;
    std::array<double, 6> sums{};
    for (const auto &reference : data)
    {
        // Match existing held-out EFS semantics, including curvature-only data.
        if (!metric_frame_used(reference))
            continue;
        const size_t n = reference.pos_.size();
        Atoms prediction;
        const size_t frame_bound =
            prepare_metric_geometry(model, reference, host_budget_bytes, prediction);
        prediction.forces_.resize(n);
        prediction.site_energies_.resize(n);
        const size_t geometry_bytes = gpu_validation_checked_add(
            metric_inline_bytes, GpuValidationStorageDetail::atom_dynamic_bytes(prediction, false));
        if (geometry_bytes > frame_bound)
            throw std::length_error(
                "Bounded workflow output capacities exceeded their reservation");
        Neighborhoods neighborhoods(prediction, model.cutoff);
        const size_t neighborhood_bytes =
            neighborhoods.owned_memory_bytes() - sizeof(Neighborhoods);
        if (gpu_validation_checked_add(geometry_bytes, neighborhood_bytes) > frame_bound)
            throw std::length_error(
                "Bounded workflow neighborhood exceeded its construction bound");
        model.getEFS(prediction, neighborhoods);
        if (gpu_validation_checked_add(
                metric_inline_bytes,
                gpu_validation_checked_add(
                    GpuValidationStorageDetail::atom_dynamic_bytes(prediction, false),
                    neighborhood_bytes)) > frame_bound)
            throw std::length_error("Bounded workflow EFS storage exceeded its reservation");
        if (!std::isfinite(prediction.energy_) || !prediction.stress_.allFinite() ||
            prediction.forces_.size() != n)
            throw std::runtime_error("Nonfinite or malformed bounded workflow EFS prediction");
        for (const auto &force : prediction.forces_)
            if (!force.allFinite())
                throw std::runtime_error("Nonfinite bounded workflow force prediction");
        if (reference.has_energy())
        {
            const double error = (prediction.energy_ - reference.energy_) / n;
            sums[0] += error * error;
            sums[3] += 1;
        }
        if (reference.has_forces())
        {
            for (size_t i = 0; i < n; ++i)
                sums[1] += (prediction.forces_[i] - reference.forces_[i]).squaredNorm();
            sums[4] += 3 * n;
        }
        if (reference.has_stresses())
        {
            const double volume = std::abs(reference.cell_.determinant());
            sums[2] += (prediction.stress_ - reference.stress_).squaredNorm() *
                       std::pow(160.21766208 / volume, 2);
            sums[5] += 9;
        }
        for (double value : sums)
            if (!std::isfinite(value))
                throw std::runtime_error("Nonfinite workflow EFS metrics");
    }
    DatasetMetrics result;
    result.energy_count = static_cast<size_t>(sums[3]);
    result.force_count = static_cast<size_t>(sums[4]);
    result.stress_count = static_cast<size_t>(sums[5]);
    if (sums[3])
        result.energy = std::sqrt(sums[0] / sums[3]);
    if (sums[4])
        result.force = std::sqrt(sums[1] / sums[4]);
    if (sums[5])
        result.stress = std::sqrt(sums[2] / sums[5]);
    return result;
}

WorkflowResult run_nonlinear_workflow(TrainNonlinear &initialized, const std::vector<Atoms> &test,
                                      const WorkflowOptions &options,
                                      const std::function<void(TrainNonlinear &)> &run,
                                      const DatasetMetricsEvaluator &evaluate_test)
{
    if (!initialized.p_pot)
        throw std::runtime_error("Workflow requires an initialized trainer");
    auto &potential = *initialized.p_pot;
    const auto initial = coefficients(potential);
    const auto initial_rng = RNG.mtd;
    const auto initial_fast_rng = RNG.fastrng;
    WorkflowResult result;
    try
    {
        if (!options.regularization_search && !options.refit_train_valid)
        {
            run(initialized);
            result.test = evaluate_test ? evaluate_test(potential, test)
                                        : evaluate_dataset_metrics(potential, test);
            return result;
        }
        const auto settings = initialized.CurrentSettings();
        const bool special = options.regularization_search || options.refit_train_valid;
        collective_try(
            [&]
            {
                if (!run)
                    throw std::runtime_error("Workflow requires a training callback");
                if (special && settings["training_schedule"] != "single")
                    throw std::runtime_error(
                        "Search/refit currently requires training_schedule=single");
                if (special && settings["device"] != "cpu")
                    throw std::runtime_error("Search/refit currently requires device=cpu");
                if (special && !settings["shlbfgs_randomperb"].empty() &&
                    std::stod(settings["shlbfgs_randomperb"]) != 0.)
                    throw std::runtime_error(
                        "Search/refit does not support stochastic ShLBFGS perturbations");
                if (special && !potential.inited())
                    throw std::runtime_error(
                        "Search/refit requires initialized potential coefficients");
                if (options.regularization_search)
                {
                    metric({}, options.validation_metric);
                    if (options.regularization_multipliers.empty())
                        throw std::runtime_error(
                            "Regularization search requires candidate multipliers");
                    for (double multiplier : options.regularization_multipliers)
                        if (!(multiplier > 0.) || !std::isfinite(multiplier))
                            throw std::runtime_error(
                                "Regularization multipliers must be finite and positive");
                }
            });
        auto counts = global_sums({0, 0, 0, double(initialized.valid_set_.size()), 0, 0});
        if (special && !counts[3] &&
            (options.refit_train_valid || initialized.properties->validation_mode != "properties"))
            throw std::runtime_error("Search/refit requires a validation set");
        GPSettings selected_settings = settings;
        const auto suffix = special ? session_suffix() : std::string();
        if (options.regularization_search)
        {
            std::array<double, 6> labels{};
            for (const auto &a : initialized.valid_set_)
            {
                if (!a.size())
                    continue;
                labels[0] += a.has_energy();
                labels[1] += a.has_forces();
                labels[2] += a.has_stresses();
            }
            labels = global_sums(labels);
            const int label = options.validation_metric == "energy"  ? 0
                              : options.validation_metric == "force" ? 1
                                                                     : 2;
            if (!labels[label] && initialized.properties->validation_mode != "properties")
                throw std::runtime_error(
                    "Validation set has no labels for workflow selection metric");
            const std::string baseline =
                !settings["weight_L2"].empty() ? settings["weight_L2"] : settings["weight_reg"];
            const double l2 = baseline.empty() ? 1e-10 : std::stod(baseline);
            if (!(l2 > 0.) || !std::isfinite(l2))
                throw std::runtime_error(
                    "Regularization search requires a finite positive base weight_L2");
            double best = std::numeric_limits<double>::infinity();
            std::vector<double> best_coefficients;
            for (size_t i = 0; i < options.regularization_multipliers.size(); ++i)
            {
                const double multiplier = options.regularization_multipliers[i];
                const double candidate_l2 = l2 * multiplier;
                if (!std::isfinite(candidate_l2))
                    throw std::runtime_error("Regularization candidate weight overflows");
                potential.nl_set_coeffs(initial.data());
                RNG.mtd = initial_rng;
                RNG.fastrng = initial_fast_rng;
                auto candidate_settings =
                    settings_for_run(settings, suffix + ".candidate-" + std::to_string(i));
                candidate_settings.Modify("weight_L2", real(candidate_l2));
                candidate_settings.Modify("weight_reg", real(candidate_l2));
                auto candidate = make_trainer(
                    candidate_settings, initialized.training_set_, initialized.trainint_set_nbhs_,
                    potential, &initialized.valid_set_, &initialized.valid_set_nbhs_,
                    *initialized.properties);
                run(*candidate);
                auto validation = evaluate_dataset_metrics(potential, initialized.valid_set_);
                const double score = candidate->properties->validation_score(
                    potential, metric(validation, options.validation_metric)
                                   .value_or(std::numeric_limits<double>::quiet_NaN()));
                result.candidates.push_back({multiplier, score, validation});
                if (score < best)
                {
                    best = score;
                    best_coefficients = coefficients(potential);
                    selected_settings = candidate_settings;
                    result.selected_multiplier = multiplier;
                    result.validation = validation;
                    result.final_trainer = std::move(candidate);
                }
            }
            potential.nl_set_coeffs(best_coefficients.data());
        }
        else
        {
            run(initialized);
            result.validation = evaluate_dataset_metrics(potential, initialized.valid_set_);
        }
        if (options.refit_train_valid)
        {
            auto combined = initialized.training_set_;
            combined.insert(combined.end(), initialized.valid_set_.begin(),
                            initialized.valid_set_.end());
            auto neighborhoods = initialized.trainint_set_nbhs_;
            neighborhoods.insert(neighborhoods.end(), initialized.valid_set_nbhs_.begin(),
                                 initialized.valid_set_nbhs_.end());
            auto refit = make_trainer(settings_for_run(selected_settings, suffix + ".refit"),
                                      std::move(combined), std::move(neighborhoods), potential,
                                      nullptr, nullptr, *initialized.properties);
            refit->properties->validation_refit = true;
            const auto &selection =
                result.final_trainer ? *result.final_trainer->properties : *initialized.properties;
            refit->properties->best_validation = selection.best_validation;
            refit->properties->validation_evaluations = selection.validation_evaluations;
            refit->properties->best_validation_parameters = selection.best_validation_parameters;
            run(*refit);
            result.final_trainer = std::move(refit);
        }
        const auto &final_training =
            result.final_trainer ? result.final_trainer->training_set_ : initialized.training_set_;
        result.training = evaluate_dataset_metrics(potential, final_training);
        result.test = evaluate_dataset_metrics(potential, test);
        if (!settings["save_to"].empty() && initialized.properties->configured())
            result.final_trainer->properties->verify(potential, settings["save_to"], true, &test);
        else if (!settings["save_to"].empty())
            collective_try(
                [&]
                {
                    result.final_trainer->save_current(settings["save_to"]);
                });
        return result;
    }
    catch (...)
    {
        potential.nl_set_coeffs(initial.data());
        if (result.final_trainer)
            result.final_trainer->properties->restore_valid(potential);
        else
            initialized.properties->restore_valid(potential);
        RNG.mtd = initial_rng;
        RNG.fastrng = initial_fast_rng;
        throw;
    }
}
}
