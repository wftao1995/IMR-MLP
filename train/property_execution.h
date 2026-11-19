#pragma once

#include "property_problem.h"
#include "collective_error.h"

namespace Training::Properties::Detail
{
struct ExecutionMetrics;
// Root runs the optimizer; other ranks service evaluation commands until the
// root finishes, including when it throws. Outside this region evaluators are
// ordinary collective calls, usable inside the existing MPI trainers.
bool property_parallel_active();
bool property_uses_training_partition();
void property_parallel_run(Potentials::AnyPotential &, const std::function<void()> &root,
                           const PropertyProblem *training_partition = nullptr);
void distribute_training_properties(std::optional<PropertyProblem> &fit);
void property_remote_metrics_reset();
void property_remote_metrics_snapshot(ExecutionMetrics &);
int property_remote_open(Potentials::AnyPotential &, const PropertyProblem &, bool include_test,
                         bool retain_geometry);
void property_remote_close(int id);
// A null cotangent requests the standard loss gradient from the local labels.
void property_remote_vjp(int id, const std::vector<Eigen::VectorXd> *weights);
void property_remote_rows(int id, const std::vector<int> &indices);
void property_remote_moments(int id, const std::vector<int> &, const Eigen::VectorXd &,
                             const Eigen::MatrixXd &, bool, int);
void property_remote_jvp(int id, const std::vector<int> &, const Eigen::VectorXd &);
void property_remote_cache(int id, int operation, const std::vector<int> &, const Eigen::VectorXd &,
                           const Eigen::MatrixXd &);

template <class F> void property_collective(F &&operation)
{
    if (mpi.size > 1)
        Training::collective_try(std::forward<F>(operation));
    else
        operation();
}

void property_sum(double *values, size_t count);
// Root-only optimizer results; collective public calls retain Allreduce semantics.
void property_result_sum(double *values, size_t count);
std::vector<int> property_state_owners(const PropertyProblem &, bool include_test = true);
}
