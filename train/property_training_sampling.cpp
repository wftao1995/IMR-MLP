#include "property_training.h"
#include "property_execution.h"
#include "collective_error.h"
#include <set>

namespace Training
{
using namespace Properties;

double PropertyTrainingObjective::evaluate_sampled(Potentials::AnyPotential &residual,
                                                   Eigen::VectorXd *gradient)
{
    Detail::MetricScope metrics(execution);
    auto &potential = collective_prediction(residual);
    if (sampling == "full" || !active_)
        return evaluate(potential, gradient);
    double loss = 0;
    if (gradient)
        gradient->setZero(potential.get_NL_coeffs_count());
    Detail::property_parallel_run(
        potential,
        [&]
        {
            const size_t groups = fit_->observations.size();
            std::vector<int> multiplicities(groups);
            std::uniform_int_distribution<size_t> choose(0, groups - 1);
            for (int draw = 0; draw < groups_per_update; ++draw)
                ++multiplicities[choose(sampling_engine)];
            PropertyProblem sampled = fit_->observation_view();
            for (size_t i = 0; i < groups; ++i)
                if (multiplicities[i])
                {
                    auto observation = fit_->observations[i];
                    // K draws from p(g)=1/G: (1/K) sum L_g / p(g).
                    observation.weight *= double(multiplicities[i]) * groups / groups_per_update;
                    sampled.observations.push_back(std::move(observation));
                }
            const bool check_stability =
                !gradient && relaxed_ && sampled.options.solver == "alm_lbfgs";
            PropertyEvaluation context(potential, sampled, false, check_stability);
            loss = weight * context.result().loss;
            if (gradient)
                *gradient = weight * context.loss_gradient();
        },
        &*fit_);
#ifdef IMRMLP_MPI
    MPI_Bcast(&loss, 1, MPI_DOUBLE, 0, mpi.comm);
    if (gradient)
        MPI_Bcast(gradient->data(), gradient->size(), MPI_DOUBLE, 0, mpi.comm);
#endif
    ++evaluations;
    ++sampled_updates;
    last_loss = loss;
    return loss;
}

double PropertyTrainingObjective::backtrack(Potentials::AnyPotential &potential,
                                            const Eigen::VectorXd &initial,
                                            const Eigen::VectorXd &proposed)
{
    if (!active_)
        return 1.;
    if (initial.size() != proposed.size() || initial.size() != potential.get_NL_coeffs_count())
        throw std::runtime_error("Property SGD parameter layout changed");
    double fraction = 1.;
    for (int attempt = 0;; ++attempt)
    {
        try
        {
            const Eigen::VectorXd trial = initial + fraction * (proposed - initial);
            collective_try(
                [&]
                {
                    if (!trial.allFinite())
                        throw std::runtime_error("Nonfinite property SGD trial");
                    potential.nl_set_coeffs(trial.data());
                });
            // All groups are checked, even when the update used sampled groups.
            evaluate(potential);
            return fraction;
        }
        catch (const std::exception &error)
        {
            collective_try(
                [&]
                {
                    potential.nl_set_coeffs(initial.data());
                });
            if (attempt >= retries)
            {
                retry_exhausted = true;
                throw std::runtime_error(
                    std::string(
                        "Property SGD retry budget exhausted; last valid parameters restored: ") +
                    error.what());
            }
            ++retry_count;
            fraction *= .5;
        }
    }
}

}
