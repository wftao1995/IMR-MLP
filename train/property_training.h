#pragma once

#include "property_problem.h"
#include "property_metrics.h"
#include <random>

namespace Potentials
{
class ModelBundle;
}

namespace Training
{
// Shared soft objective for the existing trainers. Solver/block/regularization
// choices in the property problem never alter the owning trainer's settings.
class PropertyTrainingObjective
{
    std::optional<Properties::PropertyProblem> supplied_, problem_, fit_, validation_;
    bool configured_ = false, active_ = false, relaxed_ = false, retrying_ = false;
    bool trial_failed_ = false;
    double failed_distance_ = 0;
    Eigen::VectorXd last_valid_;
    std::string loaded_file_;
    std::shared_ptr<Potentials::ModelBundle> full_model_;
    const std::vector<Atoms> *training_data_ = nullptr, *validation_data_ = nullptr;
    Potentials::AnyPotential &prediction_model(Potentials::AnyPotential &) const;
    Potentials::AnyPotential &collective_prediction(Potentials::AnyPotential &) const;

  public:
    std::string file, report;
    std::vector<std::string> protected_inputs;
    void validate_output(const std::string &destination) const;
    double weight = 1., last_loss = 0., sgd_step_scale = 1.;
    std::string validation_mode = "efs";
    bool validation_refit = false;
    double validation_efs_scale = -1, validation_efs_weight = -1, validation_property_weight = -1;
    double best_validation = std::numeric_limits<double>::infinity();
    size_t validation_evaluations = 0;
    Eigen::VectorXd best_validation_parameters;

    bool selects_validation() const
    {
        return validation_mode != "efs" && !validation_refit;
    }

    double validation_score(Potentials::AnyPotential &, double efs_score);
    void consider_validation(Potentials::AnyPotential &, const std::vector<Atoms> &,
                             const std::string &metric = "force");
    void apply_selection(Potentials::AnyPotential &) const;
    std::string sampling = "full";
    int groups_per_update = 1, sampling_seed = 1729, retries = 12;
    size_t sampled_updates = 0, retry_count = 0;
    std::mt19937_64 sampling_engine{1729};
    double evaluate_sampled(Potentials::AnyPotential &, Eigen::VectorXd *gradient = nullptr);
    // Return the accepted fraction of a proposed SGD update, restoring the
    // original parameters before propagating an exhausted retry failure.
    double backtrack(Potentials::AnyPotential &, const Eigen::VectorXd &initial,
                     const Eigen::VectorXd &proposed);
    bool retry_exhausted = false;
    double trial_step_max = 0;

    bool needs_recovery() const
    {
        return active_ && relaxed_ && !retrying_;
    }

    void optimize(Potentials::AnyPotential &, const std::function<void()> &,
                  const std::function<void(double)> &set_step = {});
    void restore_valid(Potentials::AnyPotential &) const;
    std::string last_report;
    size_t evaluations = 0;
    Properties::Detail::ExecutionMetrics execution;

    void set_fixed_core(Potentials::AnyPotential &, Potentials::AnyPotential &);

    void verification_data(const std::vector<Atoms> &training, const std::vector<Atoms> &validation)
    {
        training_data_ = &training;
        validation_data_ = &validation;
    }

    void set_problem(Properties::PropertyProblem problem);
    void initialize(Potentials::AnyPotential &, const std::string &device);

    bool configured() const
    {
        return configured_;
    }

    bool active() const
    {
        return active_;
    }

    bool relaxed(Potentials::AnyPotential &) const;
    void require_affine(Potentials::AnyPotential &, const std::vector<int> &) const;
    double evaluate(Potentials::AnyPotential &, Eigen::VectorXd *gradient = nullptr);
    Eigen::Index local_residual_count() const;
    Eigen::VectorXd local_residual_vjp(Potentials::AnyPotential &, const Eigen::VectorXd &);
    // Consumer receives sqrt(weight)-scaled derivative and target-minus-anchor.
    // It runs on root only. These rows already use property group means.
    void visit_rows(Potentials::AnyPotential &, const std::vector<int> &,
                    const std::function<void(const Eigen::VectorXd &, double)> &);
    Properties::ReducedQuadratic quadratic(Potentials::AnyPotential &, const std::vector<int> &);
    // Always serializes and reloads independently, including in-memory training.
    // Optional destination is staged until verification succeeds.
    void verify(Potentials::AnyPotential &, const std::string &destination = "",
                bool final_report = true, const std::vector<Atoms> *test = nullptr);
    // Existing checkpoint callbacks execute only on root. They use a fresh
    // serial communicator; their caller propagates publication exceptions.
    void verify_local(Potentials::AnyPotential &, const std::string &destination);
};
}
