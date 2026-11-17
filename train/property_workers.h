#pragma once
#include "potentials/potential.h"
#include <functional>
#include <memory>
#include <vector>

namespace Training::Properties::Detail
{
// Legacy MTP's empty flag controls pretraining, even after numerical coefficients
// exist. Snapshot them without changing that training policy on the live model.
std::string property_model_fingerprint(Potentials::AnyPotential &);
void save_property_model(Potentials::AnyPotential &, const std::string &path);
void initialize_property_model(Potentials::AnyPotential &);
void property_serial_compute(const std::function<void()> &);

// Worker threads make no MPI calls. Each owns its complete mutable model.
class PropertyWorkers
{
    Potentials::AnyPotential &original_;
    std::vector<std::unique_ptr<Potentials::AnyPotential>> copies_;

  public:
    double model_bytes = 0, construction_seconds = 0;
    PropertyWorkers(Potentials::AnyPotential &, int threads, double available_bytes);
    void synchronize();

    int size() const
    {
        return copies_.empty() ? 1 : copies_.size();
    }

    Potentials::AnyPotential &model(int worker)
    {
        return copies_.empty() ? original_ : *copies_.at(worker);
    }

    // Executes once per worker and joins every worker before rethrowing errors.
    void run(const std::function<void(int)> &) const;
};

// An explicit fit session retains idle model copies; evaluation graphs, geometry
// responses and derivative caches still belong to a single parameter point.
class PropertyWorkerSession
{
    PropertyWorkerSession *previous_;
    Potentials::AnyPotential &model_;
    std::vector<std::shared_ptr<PropertyWorkers>> pools_;
    friend std::shared_ptr<PropertyWorkers> property_workers(Potentials::AnyPotential &, int,
                                                             double);

  public:
    explicit PropertyWorkerSession(Potentials::AnyPotential &);
    ~PropertyWorkerSession();
};

std::shared_ptr<PropertyWorkers> property_workers(Potentials::AnyPotential &, int, double);
}
