#include "property_training.h"
#include "property_execution.h"
#include "nonlinear_workflow.h"
#include "collective_error.h"

namespace Training
{
using namespace Properties;

double PropertyTrainingObjective::validation_score(Potentials::AnyPotential &residual,
                                                   double efs_score)
{
    Detail::MetricScope metrics(execution);
    auto &potential = collective_prediction(residual);
    if (!selects_validation())
        return efs_score;
    double score = 0;
    Detail::property_parallel_run(
        potential,
        [&]
        {
            auto validation = problem_->observation_view();
            validation.observations = problem_->observations;
            std::erase_if(validation.observations,
                          [](const Observation &o)
                          {
                              return o.role != "validation" || o.weight == 0;
                          });
            for (auto &o : validation.observations)
                o.role = "fit";
            PropertyEvaluation context(potential, validation, false);
            score = context.result().loss;
            if (validation_mode == "joint")
            {
                if (!std::isfinite(efs_score) || efs_score < 0)
                    throw std::runtime_error(
                        "Joint validation requires labeled EFS validation data for validation_metric");
                score = validation_efs_weight * std::pow(efs_score / validation_efs_scale, 2) +
                        validation_property_weight * score;
            }
        });
#ifdef IMRMLP_MPI
    MPI_Bcast(&score, 1, MPI_DOUBLE, 0, mpi.comm);
#endif
    ++validation_evaluations;
    return score;
}

void PropertyTrainingObjective::consider_validation(Potentials::AnyPotential &potential,
                                                    const std::vector<Atoms> &references,
                                                    const std::string &metric)
{
    if (!selects_validation())
        return;
    double efs_score = std::numeric_limits<double>::quiet_NaN();
    if (validation_mode == "joint")
    {
        const auto errors = evaluate_dataset_metrics(potential, references);
        const auto selected = metric == "energy"   ? errors.energy
                              : metric == "force"  ? errors.force
                              : metric == "stress" ? errors.stress
                                                   : std::optional<double>{};
        if (selected)
            efs_score = *selected;
    }
    const double score = validation_score(potential, efs_score);
    if (score < best_validation)
        collective_try(
            [&]
            {
                best_validation_parameters.resize(potential.get_NL_coeffs_count());
                potential.nl_get_coeffs(best_validation_parameters.data());
                best_validation = score;
            });
}

void PropertyTrainingObjective::apply_selection(Potentials::AnyPotential &potential) const
{
    if (!selects_validation())
        return;
    collective_try(
        [&]
        {
            if (best_validation_parameters.size() != potential.get_NL_coeffs_count() ||
                !std::isfinite(best_validation))
                throw std::runtime_error("No valid property-validation candidate was recorded");
            potential.nl_set_coeffs(best_validation_parameters.data());
        });
}
}
