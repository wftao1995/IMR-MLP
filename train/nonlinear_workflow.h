#pragma once

#include "base/structures.h"
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

class TrainNonlinear;

namespace Potentials
{
class AnyPotential;
}

namespace Training
{
struct WorkflowOptions
{
    bool refit_train_valid = false;
    bool regularization_search = false;
    std::vector<double> regularization_multipliers{.1, 1., 10.};
    std::string validation_metric = "force";
};

struct DatasetMetrics
{
    std::optional<double> energy, force, stress;
    // Number of labeled structures, force components and tensor components.
    size_t energy_count = 0, force_count = 0, stress_count = 0;
};

using DatasetMetricsEvaluator =
    std::function<DatasetMetrics(Potentials::AnyPotential &, const std::vector<Atoms> &)>;

struct RegularizationCandidate
{
    double multiplier = 1., score = 0.;
    DatasetMetrics validation;
};

struct WorkflowResult
{
    // Null retains the original trainer, including its optimizer completion state.
    std::unique_ptr<TrainNonlinear> final_trainer;
    DatasetMetrics training, validation, test;
    std::vector<RegularizationCandidate> candidates;
    std::optional<double> selected_multiplier;
    WorkflowResult();
    ~WorkflowResult();
    WorkflowResult(WorkflowResult &&) noexcept;
    WorkflowResult &operator=(WorkflowResult &&) noexcept;
};

DatasetMetrics evaluate_dataset_metrics(Potentials::AnyPotential &potential,
                                        const std::vector<Atoms> &data);
// Preflight all EFS-bearing frames without evaluating the model or building
// neighborhoods. It uses one budgeted geometry-only copy for Cartesian
// conversion; references/labels are never copied. Returns the largest scratch
// bound, or zero when every frame is skipped. A structurally loaded model need
// not have initialized coefficients for preflight. Requires a single rank.
size_t dataset_metrics_workspace_bound(Potentials::AnyPotential &potential,
                                       const std::vector<Atoms> &data, size_t host_budget_bytes);
// CPU held-out EFS metrics for the bounded ordinary-MTP workflow. References
// remain borrowed from the caller's independently owned snapshot. The caller
// deducts its live reference/model/trainer accounting before supplying this
// scratch budget. No reference labels or metadata are copied. The optional
// peak records approved scratch bounds, including construction temporaries;
// it is not process RSS or model-owned evaluation storage. It starts at zero;
// after successful dataset preflight it retains that bound on later failure.
DatasetMetrics evaluate_dataset_metrics_bounded(Potentials::AnyPotential &potential,
                                                const std::vector<Atoms> &data,
                                                size_t host_budget_bytes,
                                                size_t *peak_bytes = nullptr);
WorkflowResult run_nonlinear_workflow(TrainNonlinear &initialized, const std::vector<Atoms> &test,
                                      const WorkflowOptions &options,
                                      const std::function<void(TrainNonlinear &)> &run,
                                      const DatasetMetricsEvaluator &evaluate_test = {});
}
