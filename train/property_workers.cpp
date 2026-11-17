#include "property_workers.h"
#include "property_metrics.h"
#include "utils/potential_evaluation_counts.h"
#include "potentials/model_bundle.h"
#include "potentials/potential_mtp.h"
#include "potentials/potential_hybrid.h"
#include "potentials/potential_hybrid_scale.h"
#include "potentials/potential_zbl.h"
#include "utils/temporary_directory.h"
#include <chrono>
#include <exception>
#include <thread>
#ifdef USE_OMP
#include <omp.h>
#endif
#ifdef EIGEN_USE_MKL_ALL
#include <mkl.h>
#endif

namespace Training::Properties::Detail
{
namespace
{
thread_local int work_depth = 0;

void record_work(const Utils::PotentialWorkCounts &counts)
{
    for (size_t i = 0; i < counts.size(); ++i)
        record(static_cast<Metric>(size_t(Metric::EfsCalls) + i), counts[i]);
}

struct WorkScope
{
    bool outer = work_depth++ == 0;
    Utils::PotentialWorkCounts before = Utils::potential_work_counts;

    ~WorkScope()
    {
        --work_depth;
        if (outer)
            record_work(Utils::potential_work_since(before));
    }
};

class SnapshotFlags
{
    std::vector<Potentials::PotMTP *> marked;

  public:
    void visit(Potentials::AnyPotential &model)
    {
        using namespace Potentials;
        if (typeid(model) == typeid(PotMTP))
        {
            auto &mtp = static_cast<PotMTP &>(model);
            if (!mtp.inited())
            {
                Eigen::VectorXd coefficients(mtp.get_NL_coeffs_count());
                mtp.nl_get_coeffs(coefficients.data());
                if (coefficients.size() == 0 || !coefficients.allFinite())
                    throw std::runtime_error("Cannot snapshot invalid MTP template coefficients");
                marked.push_back(&mtp);
                mtp.set_empty_flag();
            }
        }
        else if (typeid(model) == typeid(PotentialHybrid))
            for (auto &child : static_cast<PotentialHybrid &>(model).ppots)
                visit(*child);
        else if (typeid(model) == typeid(PotentialHybridScale))
            for (auto *child : static_cast<PotentialHybridScale &>(model).children())
                visit(*const_cast<AnyPotential *>(child));
    }

    ~SnapshotFlags()
    {
        for (auto *model : marked)
            model->set_empty_flag();
    }
};

class TrainingWeights
{
    struct Entry
    {
        Potentials::AnyPotential *model;
        std::vector<double> l1, l2;
    };

    std::vector<Entry> entries;

  public:
    void retain(Potentials::AnyPotential &model, bool clear)
    {
        using namespace Potentials;
        entries.push_back({&model, model.reg_L1_vector, model.reg_L2_vector});
        if (clear)
        {
            model.reg_L1_vector.clear();
            model.reg_L2_vector.clear();
        }
        if (typeid(model) == typeid(PotentialHybrid))
            for (auto &child : static_cast<PotentialHybrid &>(model).ppots)
                retain(*child, clear);
        else if (typeid(model) == typeid(PotentialHybridScale))
            for (auto *child : static_cast<PotentialHybridScale &>(model).children())
                retain(*const_cast<AnyPotential *>(child), clear);
    }

    ~TrainingWeights()
    {
        for (auto &entry : entries)
        {
            entry.model->reg_L1_vector.swap(entry.l1);
            entry.model->reg_L2_vector.swap(entry.l2);
        }
    }
};

// Restrict explicit threading to independently serialized implementations
// exercised by the forward, gradient, frozen-core and relaxed-response tests.
double gradient_workspace(const Potentials::AnyPotential &model)
{
    using namespace Potentials;
    if (typeid(model) == typeid(PotMTP))
    {
        const auto &p = static_cast<const PotMTP &>(model);
        return 16. * p.alpha_index_basic_count * p.species_count * p.radial_func_count * p.rb_size +
               32. * p.alpha_moments_count + 64. * p.get_NL_coeffs_count();
    }
    if (typeid(model) == typeid(PotentialZBL))
        return 64. * model.get_NL_coeffs_count();
    double bytes = 0;
    if (typeid(model) == typeid(PotentialHybrid))
    {
        for (const auto &child : static_cast<const PotentialHybrid &>(model).ppots)
            bytes += gradient_workspace(*child);
        return bytes;
    }
    if (typeid(model) == typeid(PotentialHybridScale))
    {
        for (const auto *child : static_cast<const PotentialHybridScale &>(model).children())
            bytes += gradient_workspace(*child);
        return bytes;
    }
    throw std::invalid_argument(
        "Explicit property threads require a verified independent model copy (MTP, Hybrid or HybridScale); use threads=1 with MPI for this model");
}

struct ThreadLimits
{
#ifdef USE_OMP
    int previous_omp = omp_get_max_threads();
    int previous_levels = omp_get_max_active_levels();
#endif
#ifdef EIGEN_USE_MKL_ALL
    int previous_mkl = mkl_set_num_threads_local(1);
#endif
    ThreadLimits()
    {
#ifdef USE_OMP
        omp_set_num_threads(1);
        omp_set_max_active_levels(1);
#endif
    }

    ~ThreadLimits()
    {
#ifdef USE_OMP
        omp_set_num_threads(previous_omp);
        omp_set_max_active_levels(previous_levels);
#endif
#ifdef EIGEN_USE_MKL_ALL
        mkl_set_num_threads_local(previous_mkl);
#endif
    }
};
}

std::string property_model_fingerprint(Potentials::AnyPotential &model)
{
    SnapshotFlags flags;
    flags.visit(model);
    // Penalties belong to the optimizer, not to the physical E/F/virial model.
    // A root-controlled fitter may initialize them without touching worker metadata.
    TrainingWeights weights;
    weights.retain(model, true);
    return Potentials::ModelBundle::fingerprint(model);
}

void property_serial_compute(const std::function<void()> &operation)
{
    WorkScope work;
    ThreadLimits limits;
    operation();
}

void save_property_model(Potentials::AnyPotential &model, const std::string &path)
{
    SnapshotFlags flags;
    flags.visit(model);
    Potentials::ModelBundle::save_potential(model, path,
                                            Potentials::ModelBundle::Profile::Inference);
}

void initialize_property_model(Potentials::AnyPotential &model)
{
    TrainingWeights weights;
    weights.retain(model, false);
    // train_init prepares mutable derivative scratch but also resets penalty
    // vectors. The evaluation copy must preserve the trainer's model metadata.
    model.train_init();
}

PropertyWorkers::PropertyWorkers(Potentials::AnyPotential &model, int threads,
                                 double available_bytes)
    : original_(model)
{
    if (threads == 1)
    {
        ThreadLimits limits;
        initialize_property_model(model);
        return;
    }
    if (threads < 1)
        throw std::invalid_argument("Property threads must be positive");
#ifdef IMRMLP_MPI
    int support = 0, main_thread = 0;
    MPI_Query_thread(&support);
    MPI_Is_thread_main(&main_thread);
    if (support < MPI_THREAD_FUNNELED || !main_thread)
        throw std::runtime_error(
            "Property threads require MPI_THREAD_FUNNELED and the main thread");
#endif
    ThreadLimits limits;
    const auto start = std::chrono::steady_clock::now();
    const double gradient_bytes = gradient_workspace(model);
    Utils::TemporaryDirectory directory;
    const auto path = (directory.path / "worker.gpm").string();
    save_property_model(model, path);
    // Include both decoded storage and the retained portable representation;
    // model-internal evaluation allocations are still not a process RSS bound.
    model_bytes = threads * (8. * std::filesystem::file_size(path) + gradient_bytes);
    if (!std::isfinite(model_bytes) || model_bytes > available_bytes)
        throw std::runtime_error("Property model copies exceed memory_mib");
    const auto fingerprint = property_model_fingerprint(model);
    for (int i = 0; i < threads; ++i)
    {
        auto bundle = Potentials::ModelBundle::load(path);
        initialize_property_model(bundle->potential());
        if (property_model_fingerprint(bundle->potential()) != fingerprint)
            throw std::runtime_error("Property worker initialization changed the model");
        copies_.push_back(bundle->release_potential());
    }
    construction_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void PropertyWorkers::run(const std::function<void(int)> &operation) const
{
    if (copies_.empty())
    {
        property_serial_compute(
            [&]
            {
                operation(0);
            });
        return;
    }
    std::vector<Utils::PotentialWorkCounts> counts(size());
    std::vector<std::exception_ptr> errors(size());
    {
        // jthread also joins already started workers if creating a later thread fails.
        std::vector<std::jthread> threads;
        for (int i = 0; i < size(); ++i)
            threads.emplace_back(
                [&, i]
                {
                    const auto before = Utils::potential_work_counts;
                    ++work_depth;
                    try
                    {
                        ThreadLimits limits;
                        operation(i);
                    }
                    catch (...)
                    {
                        errors[i] = std::current_exception();
                    }
                    --work_depth;
                    counts[i] = Utils::potential_work_since(before);
                });
    }
    for (const auto &work : counts)
        record_work(work);
    for (const auto &error : errors)
        if (error)
            std::rethrow_exception(error);
}

void PropertyWorkers::synchronize()
{
    if (copies_.empty())
        initialize_property_model(original_);
    Eigen::VectorXd coefficients(original_.get_NL_coeffs_count());
    original_.nl_get_coeffs(coefficients.data());
    if (!coefficients.allFinite())
        throw std::runtime_error("Invalid property worker coefficients");
    for (auto &copy : copies_)
    {
        if (copy->get_NL_coeffs_count() != coefficients.size())
            throw std::runtime_error("Property worker parameter layout changed");
        copy->nl_set_coeffs(coefficients.data());
        initialize_property_model(*copy);
    }
    construction_seconds = 0;
}

namespace
{
thread_local PropertyWorkerSession *worker_session = nullptr;
}

PropertyWorkerSession::PropertyWorkerSession(Potentials::AnyPotential &model)
    : previous_(worker_session), model_(model)
{
    worker_session = this;
}

PropertyWorkerSession::~PropertyWorkerSession()
{
    worker_session = previous_;
}

std::shared_ptr<PropertyWorkers> property_workers(Potentials::AnyPotential &model, int threads,
                                                  double available_bytes)
{
    if (worker_session && &worker_session->model_ == &model)
    {
        for (auto &pool : worker_session->pools_)
            if (pool.use_count() == 1 && pool->size() == threads)
            {
                if (pool->model_bytes > available_bytes)
                    throw std::runtime_error("Property model copies exceed memory_mib");
                pool->synchronize();
                return pool;
            }
        auto pool = std::make_shared<PropertyWorkers>(model, threads, available_bytes);
        worker_session->pools_.push_back(pool);
        return pool;
    }
    return std::make_shared<PropertyWorkers>(model, threads, available_bytes);
}
}
