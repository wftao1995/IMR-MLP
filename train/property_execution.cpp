#include "property_execution.h"
#include "property_metrics.h"
#include "property_workers.h"
#include "property_sources.h"
#include "potentials/model_bundle.h"
#include "utils/temporary_directory.h"
#include <cstring>
#include <fstream>
#include <limits>
#include <type_traits>
#include <numeric>
#include <set>

namespace Training::Properties::Detail
{
namespace
{
// Internal homogeneous-job wire representation. It preserves the canonical
// doubles exactly and is never used to parse external or persistent inputs.
struct Wire
{
    std::string bytes;
    size_t offset = 0;
    bool reading = false;
    bool compact_labels = false;

    template <class T>
        requires std::is_arithmetic_v<T>
    void io(T &value)
    {
        if (reading)
        {
            if (bytes.size() - offset < sizeof(T))
                throw std::runtime_error("Truncated property worker message");
            std::memcpy(&value, bytes.data() + offset, sizeof(T));
            offset += sizeof(T);
        }
        else
            bytes.append(reinterpret_cast<const char *>(&value), sizeof(T));
    }

    void io(std::string &value)
    {
        size_t size = value.size();
        io(size);
        if (reading)
        {
            if (size > bytes.size() - offset)
                throw std::runtime_error("Invalid property worker string size");
            value.assign(bytes.data() + offset, size);
            offset += size;
        }
        else
            bytes.append(value);
    }

    template <class T> void io(std::vector<T> &values)
    {
        size_t size = values.size();
        io(size);
        if (reading)
        {
            if (size > bytes.size() - offset)
                throw std::runtime_error("Invalid property worker vector size");
            values.resize(size);
        }
        for (auto &value : values)
            io(value);
    }

    template <class T, int R, int C, int O, int MR, int MC>
    void io(Eigen::Matrix<T, R, C, O, MR, MC> &values)
    {
        size_t rows = values.rows(), cols = values.cols();
        io(rows);
        io(cols);
        if (reading)
        {
            if (cols && rows > (bytes.size() - offset) / sizeof(T) / cols)
                throw std::runtime_error("Invalid property worker matrix size");
            if ((R != Eigen::Dynamic && rows != R) || (C != Eigen::Dynamic && cols != C))
                throw std::runtime_error("Invalid property worker matrix shape");
            values.resize(rows, cols);
        }
        for (Eigen::Index i = 0; i < values.size(); ++i)
            io(values.data()[i]);
    }

    void io(std::optional<double> &value)
    {
        bool present = value.has_value();
        io(present);
        double number = value.value_or(0.);
        if (present)
            io(number);
        if (reading)
            value = present ? std::optional<double>(number) : std::nullopt;
    }

    void io(Expression &e)
    {
        int kind = e.kind;
        io(kind);
        if (reading)
            e.kind = static_cast<Expression::Kind>(kind);
        io(e.constant);
        io(e.dimension.energy);
        io(e.dimension.length);
        io(e.dimension.angle);
        io(e.state);
        io(e.quantity);
        io(e.atom);
        io(e.component);
        io(e.coefficients);
        io(e.children);
    }

    void io(State &s)
    {
        io(s.id);
        io(s.mode);
        io(s.atoms.cell_);
        int count = s.atom_count();
        io(count);
        if (reading)
            s.global_atoms = count;
        io(s.atoms.cartesian);
        for (auto &periodic : s.atoms.pbc_)
            io(periodic);
        io(s.relax_atoms);
        io(s.pressure);
        io(s.tolerance);
        io(s.step);
        io(s.iterations);
        io(s.constraint_matrix);
        io(s.constraint_target);
        io(s.movable);
        io(s.movable_specified);
    }

    void io(Observation &o)
    {
        io(o.id);
        io(o.role);
        io(o.unit);
        io(o.components);
        io(o.efs_blocks);
        if (compact_labels && !o.efs_blocks.empty())
        {
            int count = o.size();
            io(count);
            if (reading)
                o.global_components = count;
        }
        else
            io(o.targets);
        io(o.scale);
        io(o.weight);
        io(o.unit_factor);
        io(o.lower);
        io(o.upper);
        io(o.rmse_max);
        io(o.relative_increase);
    }

    void io(Observation::EfsBlock &block)
    {
        io(block.state);
        io(block.channel);
        io(block.begin);
        io(block.count);
        io(block.atoms);
    }

    void io(PropertyProblem &p)
    {
        compact_labels |= p.options.solver == "subspace_cached" || p.options.solver == "alm_lbfgs";
        io(compact_labels);
        if (reading)
            io(p.states);
        else
            put(p.state_list());
        io(p.observations);
        auto &o = p.options;
        io(o.solver);
        io(o.device);
        io(o.blocks);
        io(o.groups);
        io(o.regularization);
        io(o.tolerance);
        io(o.trust_radius);
        io(o.iterations);
        io(o.retries);
        io(o.max_relax_dofs);
        io(o.memory_mib);
        io(o.cache_mode);
        io(o.cache_mib);
        io(o.cache_directory);
        io(o.threads);
    }

    template <class T> void put(const T &value)
    {
        if (reading)
            throw std::logic_error("Cannot write a property wire reader");
        // The output archive reads fields only; traversal is shared with decode.
        io(const_cast<T &>(value));
    }

    void complete() const
    {
        if (reading && offset != bytes.size())
            throw std::runtime_error("Extra property worker message data");
    }
};

void broadcast(std::string &bytes)
{
#ifdef IMRMLP_MPI
    unsigned long long size = bytes.size();
    {
        MetricTimer communication(Metric::Communication);
        MPI_Bcast(&size, 1, MPI_UNSIGNED_LONG_LONG, 0, mpi.comm);
    }
    property_collective(
        [&]
        {
            bytes.resize(size);
        });
    if (mpi.rank == 0)
        record(Metric::BroadcastBytes, double(size) * (mpi.size - 1));
    for (size_t offset = 0; offset < bytes.size();)
    {
        const int count = std::min<size_t>(bytes.size() - offset, 1 << 26);
        {
            MetricTimer communication(Metric::Communication);
            MPI_Bcast(bytes.data() + offset, count, MPI_CHAR, 0, mpi.comm);
        }
        offset += count;
    }
#endif
}

enum Command
{
    Stop,
    Open,
    Close,
    Vjp,
    LossGradient,
    Rows,
    Moments,
    Jvp,
    Cache,
    ResetMetrics,
    GatherMetrics
};

struct Remote
{
    std::unique_ptr<PropertyProblem> problem;
    std::shared_ptr<Potentials::ModelBundle> bundle;
    std::unique_ptr<PropertyEvaluation> evaluation;
};

struct Runtime
{
    Potentials::AnyPotential &model;
    const PropertyProblem *training_partition;
    int next_id = 0;
    std::map<int, Remote> evaluations;
    ExecutionMetrics metrics;
};

thread_local Runtime *runtime = nullptr;

void reduce_metrics(ExecutionMetrics &metrics)
{
#ifdef IMRMLP_MPI
    constexpr size_t first = size_t(Metric::EfsCalls);
    constexpr size_t count = size_t(Metric::CacheWriteBytes) - first + 1;
    std::array<double, count> work;
    std::copy_n(metrics.values.data() + first, count, work.data());
    MPI_Reduce(mpi.rank == 0 ? MPI_IN_PLACE : work.data(), work.data(), count, MPI_DOUBLE, MPI_SUM,
               0, mpi.comm);
    MPI_Reduce(mpi.rank == 0 ? MPI_IN_PLACE : metrics.values.data(), metrics.values.data(),
               metrics.values.size(), MPI_DOUBLE, MPI_MAX, 0, mpi.comm);
    if (mpi.rank == 0)
        std::copy(work.begin(), work.end(), metrics.values.data() + first);
#endif
}

void command(Command kind, int id)
{
    int values[2] = {kind, id};
    {
        MetricTimer communication(Metric::Communication);
        MPI_Bcast(values, 2, MPI_INT, 0, mpi.comm);
    }
}

std::string model_bytes(Potentials::AnyPotential &model)
{
    Utils::TemporaryDirectory stage;
    const auto path = (stage.path / "worker.gpm").string();
    save_property_model(model, path);
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw std::runtime_error("Cannot read staged property worker model");
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

void transfer_geometry(const PropertyProblem *source, PropertyProblem *destination,
                       bool include_test, std::map<size_t, Atoms> *retain = nullptr)
{
#ifdef IMRMLP_MPI
    const auto &problem = source ? *source : *destination;
    PropertySources sources;
    const auto owners = property_state_owners(problem, include_test);
    std::vector<int> counts(mpi.size), offsets(mpi.size, 0);
    for (size_t i = 0; i < problem.state_list().size(); ++i)
    {
        const int owner = owners[i], n = problem.state_list()[i].atom_count();
        if (destination)
            destination->states[i].owner_rank = owner;
        if (owner < 0)
            continue;
        std::vector<double> send, receive;
        property_collective(
            [&]
            {
                if (n > std::numeric_limits<int>::max() / 4 ||
                    4. * n * sizeof(double) > double(problem.options.memory_mib) * (1 << 20))
                    throw std::runtime_error(
                        "Property state transport exceeds memory_mib/MPI count");
                if (source)
                {
                    const auto &state = source->state_list()[i];
                    auto a = sources.read(state);
                    if (a.size() != n || a.chemmap_.size() != size_t(n))
                        throw std::runtime_error("Property source geometry is incomplete");
                    send.resize(4 * n);
                    for (int j = 0; j < n; ++j)
                    {
                        for (int k = 0; k < 3; ++k)
                            send[4 * j + k] = a.pos_[j][k];
                        send[4 * j + 3] = a.chemmap_[j];
                    }
                    if (retain && owner == 0 && !state.source_file.empty())
                        retain->emplace(i, std::move(a));
                }
                if (mpi.rank == owner)
                    receive.resize(4 * n);
            });
        if (source && owner != 0)
            record(Metric::TrainingInputBytes, double(4) * n * sizeof(double));
        std::fill(counts.begin(), counts.end(), 0);
        counts[owner] = 4 * n;
        {
            MetricTimer communication(Metric::Communication);
            MPI_Scatterv(send.data(), counts.data(), offsets.data(), MPI_DOUBLE, receive.data(),
                         receive.size(), MPI_DOUBLE, 0, mpi.comm);
        }
        property_collective(
            [&]
            {
                if (destination && mpi.rank == owner)
                {
                    auto &a = destination->states[i].atoms;
                    a.pos_.resize(n);
                    a.chemmap_.resize(n);
                    for (int j = 0; j < n; ++j)
                    {
                        for (int k = 0; k < 3; ++k)
                            a.pos_[j][k] = receive[4 * j + k];
                        a.chemmap_[j] = int(receive[4 * j + 3]);
                    }
                }
            });
    }
#endif
}

void transfer_labels(const PropertyProblem *source, PropertyProblem *destination, bool include_test,
                     bool training = false)
{
#ifdef IMRMLP_MPI
    const auto &problem = source ? *source : *destination;
    if (!training && problem.options.solver != "subspace_cached" &&
        problem.options.solver != "alm_lbfgs")
        return;
    const auto owners = property_state_owners(problem, include_test);
    std::map<std::string, int> states;
    for (size_t i = 0; i < problem.state_list().size(); ++i)
        states.emplace(problem.state_list()[i].id, i);
    for (size_t i = 0; i < problem.observations.size(); ++i)
    {
        const auto &observation = problem.observations[i];
        if (observation.efs_blocks.empty())
            continue;
        std::vector<int> counts(mpi.size), offsets(mpi.size);
        Eigen::VectorXd send, receive;
        property_collective(
            [&]
            {
                for (const auto &block : observation.efs_blocks)
                {
                    const int owner = owners[states.at(block.state)];
                    if (owner >= 0)
                    {
                        if (block.count > std::numeric_limits<int>::max() - counts[owner])
                            throw std::runtime_error("Property label shard exceeds MPI count");
                        counts[owner] += block.count;
                    }
                }
                for (int rank = 1; rank < mpi.size; ++rank)
                    offsets[rank] = offsets[rank - 1] + counts[rank - 1];
                if (source)
                {
                    send.resize(offsets.back() + counts.back());
                    auto cursor = offsets;
                    for (const auto &block : observation.efs_blocks)
                    {
                        const int owner = owners[states.at(block.state)];
                        if (owner >= 0)
                        {
                            send.segment(cursor[owner], block.count) =
                                observation.targets.segment(block.begin, block.count);
                            cursor[owner] += block.count;
                        }
                    }
                }
                if (destination)
                    receive.resize(counts[mpi.rank]);
            });
        {
            MetricTimer communication(Metric::Communication);
            if (source)
                record(Metric::TrainingInputBytes,
                       double(send.size() - counts[0]) * sizeof(double));
            MPI_Scatterv(send.data(), counts.data(), offsets.data(), MPI_DOUBLE,
                         mpi.rank == 0 ? MPI_IN_PLACE : receive.data(), counts[mpi.rank],
                         MPI_DOUBLE, 0, mpi.comm);
        }
        property_collective(
            [&]
            {
                if (destination)
                {
                    auto &local = destination->observations[i];
                    local.targets = std::move(receive);
                    int offset = 0;
                    for (auto &block : local.efs_blocks)
                        if (owners[states.at(block.state)] == mpi.rank)
                        {
                            block.local_target = offset;
                            offset += block.count;
                        }
                    if (offset != local.targets.size())
                        throw std::runtime_error("Invalid property label shard");
                }
            });
    }
#endif
}

void workers()
{
    PropertyWorkerSession worker_session(runtime->model);
    for (;;)
    {
        int values[2] = {};
        MPI_Bcast(values, 2, MPI_INT, 0, mpi.comm);
        const int id = values[1];
        if (values[0] == Stop)
            return;
        if (values[0] == Close)
        {
            runtime->evaluations.erase(id);
            continue;
        }
        if (values[0] == ResetMetrics)
        {
            runtime->metrics = {};
            continue;
        }
        if (values[0] == GatherMetrics)
        {
            auto snapshot = runtime->metrics;
            reduce_metrics(snapshot);
            continue;
        }
        std::string bytes;
        if (values[0] != LossGradient)
            broadcast(bytes);
        Wire packet{std::move(bytes), 0, true};
        try
        {
            if (values[0] == Open)
            {
                Remote remote;
                Potentials::AnyPotential *model = &runtime->model;
                bool include_test = false, retain_geometry = true;
                const PropertyProblem *problem = runtime->training_partition;
                property_collective(
                    [&]
                    {
                        if (!problem)
                        {
                            remote.problem = std::make_unique<PropertyProblem>();
                            packet.io(*remote.problem);
                            problem = remote.problem.get();
                        }
                        else
                        {
                            bool subset = false;
                            packet.io(subset);
                            if (subset)
                            {
                                remote.problem =
                                    std::make_unique<PropertyProblem>(problem->observation_view());
                                std::vector<int> indices;
                                std::vector<double> weights;
                                packet.io(indices);
                                packet.io(weights);
                                for (size_t i = 0; i < indices.size(); ++i)
                                {
                                    auto group = problem->observations.at(indices[i]);
                                    group.weight = weights.at(i);
                                    remote.problem->observations.push_back(std::move(group));
                                }
                                problem = remote.problem.get();
                            }
                        }
                        packet.io(include_test);
                        packet.io(retain_geometry);
                        Eigen::VectorXd coefficients;
                        packet.io(coefficients);
                        std::string serialized, type, fingerprint;
                        packet.io(serialized);
                        packet.io(type);
                        packet.io(fingerprint);
                        packet.complete();
                        if (!serialized.empty())
                        {
                            Utils::TemporaryDirectory stage;
                            const auto path = (stage.path / "worker.gpm").string();
                            std::ofstream output(path, std::ios::binary);
                            output.write(serialized.data(), serialized.size());
                            output.close();
                            if (!output)
                                throw std::runtime_error("Cannot stage property worker model");
                            remote.bundle = Potentials::ModelBundle::load(path);
                            model = &remote.bundle->potential();
                            initialize_property_model(*model);
                        }
                        if (type != typeid(*model).name() ||
                            model->get_NL_coeffs_count() != coefficients.size())
                            throw std::runtime_error("Property worker model layout/type mismatch");
                        if (coefficients.size())
                            model->nl_set_coeffs(coefficients.data());
                        if (!fingerprint.empty() &&
                            property_model_fingerprint(*model) != fingerprint)
                            throw std::runtime_error(
                                "Property MPI requires identical complete models after parameter synchronization, including frozen contributions");
                    });
                if (!runtime->training_partition)
                {
                    transfer_geometry(nullptr, remote.problem.get(), include_test);
                    transfer_labels(nullptr, remote.problem.get(), include_test);
                }
                remote.evaluation = std::make_unique<PropertyEvaluation>(
                    *model, *problem, include_test, retain_geometry);
                runtime->evaluations.emplace(id, std::move(remote));
            }
            else if (values[0] == LossGradient)
                runtime->evaluations.at(id).evaluation->loss_gradient();
            else if (values[0] == Vjp)
            {
                std::vector<Eigen::VectorXd> weights;
                property_collective(
                    [&]
                    {
                        packet.io(weights);
                        packet.complete();
                    });
                runtime->evaluations.at(id).evaluation->vjp(weights);
            }
            else if (values[0] == Rows)
            {
                std::vector<int> indices;
                property_collective(
                    [&]
                    {
                        packet.io(indices);
                        packet.complete();
                    });
                runtime->evaluations.at(id).evaluation->visit_rows(
                    indices, [](size_t, int, const Eigen::VectorXd &) {});
            }
            else if (values[0] == Moments || values[0] == Jvp)
            {
                std::vector<int> indices;
                Eigen::VectorXd vector;
                Eigen::MatrixXd projection;
                bool diagonal = false;
                int only_group = -1;
                property_collective(
                    [&]
                    {
                        packet.io(indices);
                        packet.io(vector);
                        if (values[0] == Moments)
                        {
                            packet.io(projection);
                            packet.io(diagonal);
                            packet.io(only_group);
                        }
                        packet.complete();
                    });
                auto &evaluation = *runtime->evaluations.at(id).evaluation;
                if (values[0] == Moments)
                    evaluation.row_moments(indices, vector, projection, diagonal, only_group);
                else
                    evaluation.jvp(indices, vector);
            }
            else if (values[0] == Cache)
            {
                int operation;
                std::vector<int> indices;
                Eigen::VectorXd vector;
                Eigen::MatrixXd matrix;
                property_collective(
                    [&]
                    {
                        packet.io(operation);
                        packet.io(indices);
                        packet.io(vector);
                        packet.io(matrix);
                        packet.complete();
                    });
                auto &evaluation = *runtime->evaluations.at(id).evaluation;
                if (operation == 0)
                    evaluation.prepare_affine_cache(indices);
                else if (operation == 1)
                    evaluation.affine_predict(vector);
                else if (operation == 2)
                    evaluation.affine_moments(vector, matrix);
                else if (operation == 3)
                    evaluation.affine_statistics(vector, indices, matrix);
                else if (operation == 4)
                    evaluation.visit_affine_grams(vector, matrix,
                                                  [](size_t, const Eigen::MatrixXd &) {});
                else
                    throw std::runtime_error("Unknown property cache command");
            }
            else
                throw std::runtime_error("Unknown property worker command");
        }
        catch (const std::exception &)
        {
            // Every evaluation phase reports its exception collectively. Root
            // decides whether to retry, close this session or terminate the job.
        }
    }
}
}

bool property_parallel_active()
{
    return runtime != nullptr;
}

bool property_uses_training_partition()
{
    return runtime && runtime->training_partition;
}

void distribute_training_properties(std::optional<PropertyProblem> &fit)
{
    std::shared_ptr<std::map<size_t, Atoms>> frames;
    property_collective(
        [&]
        {
            if (mpi.rank == 0 && std::ranges::any_of(fit->state_list(),
                                                     [](const State &s)
                                                     {
                                                         return !s.source_file.empty();
                                                     }))
                frames = std::make_shared<std::map<size_t, Atoms>>();
        });
    if (mpi.size == 1)
    {
        if (frames)
        {
            PropertySources sources;
            const auto owners = property_state_owners(*fit, false);
            for (size_t i = 0; i < owners.size(); ++i)
                if (owners[i] == 0 && !fit->state_list()[i].source_file.empty())
                    frames->emplace(i, sources.read(fit->state_list()[i]));
            fit->training_frames = frames;
        }
        return;
    }
    Wire packet;
    packet.compact_labels = true;
    property_collective(
        [&]
        {
            if (mpi.rank == 0)
                packet.put(fit.value());
        });
    if (mpi.rank == 0)
        record(Metric::TrainingInputBytes, double(packet.bytes.size()) * (mpi.size - 1));
    broadcast(packet.bytes);
    property_collective(
        [&]
        {
            if (mpi.rank != 0)
            {
                packet.reading = true;
                packet.io(fit.emplace());
                packet.complete();
            }
        });
    const auto *source = mpi.rank == 0 ? &*fit : nullptr;
    auto *destination = mpi.rank == 0 ? nullptr : &*fit;
    transfer_geometry(source, destination, false, frames.get());
    transfer_labels(source, destination, false, true);
    fit->training_frames = std::move(frames);
}

void property_parallel_run(Potentials::AnyPotential &model, const std::function<void()> &root,
                           const PropertyProblem *training_partition)
{
    if (mpi.size == 1 || runtime)
    {
        root();
        return;
    }
    Runtime execution{model, training_partition};
    runtime = &execution;
    MetricScope metrics(execution.metrics);
    std::string error;
    if (mpi.rank == 0)
    {
        try
        {
            root();
        }
        catch (const std::exception &e)
        {
            error = e.what();
        }
        catch (...)
        {
            error = "Unknown property optimizer exception";
        }
        command(Stop, 0);
    }
    else
        workers();
    runtime = nullptr;
    broadcast(error);
    // Keep every caller's original model at the root's accepted/restored point.
    Wire packet;
    property_collective(
        [&]
        {
            if (mpi.rank == 0)
            {
                Eigen::VectorXd coefficients(model.get_NL_coeffs_count());
                model.nl_get_coeffs(coefficients.data());
                packet.put(coefficients);
            }
        });
    broadcast(packet.bytes);
    property_collective(
        [&]
        {
            if (mpi.rank != 0)
            {
                packet.reading = true;
                Eigen::VectorXd coefficients;
                packet.io(coefficients);
                packet.complete();
                if (coefficients.size() != model.get_NL_coeffs_count())
                    throw std::runtime_error("Property final worker parameter layout changed");
                model.nl_set_coeffs(coefficients.data());
            }
        });
    if (!error.empty())
        throw std::runtime_error(error);
}

void property_remote_metrics_reset()
{
    if (runtime && mpi.rank == 0)
    {
        command(ResetMetrics, 0);
        runtime->metrics = {};
    }
}

void property_remote_metrics_snapshot(ExecutionMetrics &metrics)
{
    if (runtime && mpi.rank == 0)
    {
        command(GatherMetrics, 0);
        metrics = runtime->metrics;
        reduce_metrics(metrics);
    }
}

int property_remote_open(Potentials::AnyPotential &model, const PropertyProblem &problem,
                         bool include_test, bool retain_geometry)
{
    if (!runtime || mpi.rank != 0)
        return -1;
    Wire packet;
    const auto *partition = runtime->training_partition;
    if (!partition)
        packet.put(problem);
    else
    {
        const bool subset = partition != &problem;
        packet.put(subset);
        if (subset)
        {
            if (&partition->state_list() != &problem.state_list())
                throw std::logic_error("Property groups must use the prepared training states");
            std::map<std::string, int> indices;
            for (size_t i = 0; i < partition->observations.size(); ++i)
                indices.emplace(partition->observations[i].id, i);
            std::vector<int> groups;
            std::vector<double> weights;
            for (const auto &o : problem.observations)
            {
                groups.push_back(indices.at(o.id));
                weights.push_back(o.weight);
            }
            packet.put(groups);
            packet.put(weights);
        }
    }
    packet.put(include_test);
    packet.put(retain_geometry);
    Eigen::VectorXd coefficients(model.get_NL_coeffs_count());
    model.nl_get_coeffs(coefficients.data());
    packet.put(coefficients);
    packet.put(&model == &runtime->model ? std::string() : model_bytes(model));
    packet.put(std::string(typeid(model).name()));
    // Check the complete physical model only at evaluation, after the worker's
    // trainable parameters are synchronized. Configuration-only operations may
    // legitimately run before a trainer initializes an MTP template.
    bool portable = false;
    try
    {
        Potentials::ModelBundle::type(model);
        portable = true;
    }
    catch (const std::exception &)
    { /* Custom in-memory models remain supported. */
    }
    packet.put(portable ? property_model_fingerprint(model) : std::string());
    const int id = runtime->next_id++;
    command(Open, id);
    broadcast(packet.bytes);
    property_collective([] {}); // worker decode/load/set phase
    if (!partition)
    {
        transfer_geometry(&problem, nullptr, include_test);
        transfer_labels(&problem, nullptr, include_test);
    }
    return id;
}

void property_remote_close(int id)
{
    if (runtime && mpi.rank == 0 && id >= 0)
        command(Close, id);
}

void property_remote_vjp(int id, const std::vector<Eigen::VectorXd> *weights)
{
    if (runtime && mpi.rank == 0 && id >= 0)
    {
        if (!weights)
        {
            command(LossGradient, id);
            return;
        }
        Wire packet;
        packet.put(*weights);
        command(Vjp, id);
        broadcast(packet.bytes);
        property_collective([] {});
    }
}

void property_remote_rows(int id, const std::vector<int> &indices)
{
    if (runtime && mpi.rank == 0 && id >= 0)
    {
        Wire packet;
        packet.put(indices);
        command(Rows, id);
        broadcast(packet.bytes);
        property_collective([] {});
    }
}

void property_remote_moments(int id, const std::vector<int> &indices, const Eigen::VectorXd &scales,
                             const Eigen::MatrixXd &projection, bool diagonal, int only_group)
{
    if (runtime && mpi.rank == 0 && id >= 0)
    {
        Wire packet;
        packet.put(indices);
        packet.put(scales);
        packet.put(projection);
        packet.put(diagonal);
        packet.put(only_group);
        command(Moments, id);
        broadcast(packet.bytes);
        property_collective([] {});
    }
}

void property_remote_jvp(int id, const std::vector<int> &indices, const Eigen::VectorXd &direction)
{
    if (runtime && mpi.rank == 0 && id >= 0)
    {
        Wire packet;
        packet.put(indices);
        packet.put(direction);
        command(Jvp, id);
        broadcast(packet.bytes);
        property_collective([] {});
    }
}

void property_result_sum(double *values, size_t count)
{
#ifdef IMRMLP_MPI
    if (runtime && mpi.size > 1)
    {
        MetricTimer communication(Metric::Communication);
        for (size_t offset = 0; offset < count;)
        {
            const int n = std::min<size_t>(count - offset, 1 << 26);
            MPI_Reduce(mpi.rank == 0 ? MPI_IN_PLACE : values + offset, values + offset, n,
                       MPI_DOUBLE, MPI_SUM, 0, mpi.comm);
            offset += n;
        }
        return;
    }
#endif
    property_sum(values, count);
}

void property_sum(double *values, size_t count)
{
#ifdef IMRMLP_MPI
    if (mpi.size > 1)
        for (size_t offset = 0; offset < count;)
        {
            const int size = std::min<size_t>(count - offset, 1 << 26);
            {
                MetricTimer communication(Metric::Communication);
                MPI_Allreduce(MPI_IN_PLACE, values + offset, size, MPI_DOUBLE, MPI_SUM, mpi.comm);
            }
            offset += size;
        }
#endif
}

void property_remote_cache(int id, int operation, const std::vector<int> &indices,
                           const Eigen::VectorXd &vector, const Eigen::MatrixXd &matrix)
{
    if (runtime && mpi.rank == 0 && id >= 0)
    {
        Wire packet;
        packet.put(operation);
        packet.put(indices);
        packet.put(vector);
        packet.put(matrix);
        command(Cache, id);
        broadcast(packet.bytes);
        property_collective([] {});
    }
}

std::vector<int> property_state_owners(const PropertyProblem &problem, bool include_test)
{
    // Sampled groups use the same owners as the training partition.
    if (runtime && runtime->training_partition && runtime->training_partition != &problem &&
        &runtime->training_partition->state_list() == &problem.state_list())
        return property_state_owners(*runtime->training_partition, false);
    std::set<std::string> used;
    std::function<void(const Expression &)> collect = [&](const Expression &e)
    {
        if (e.kind == Expression::Quantity)
            used.insert(e.state);
        for (const auto &child : e.children)
            collect(child);
    };
    for (const auto &o : problem.observations)
        if (include_test || o.role != "test")
            o.visit_dependencies(collect);
    std::vector<size_t> order(problem.state_list().size());
    std::iota(order.begin(), order.end(), 0);
    const auto cost = [&](size_t i)
    {
        const auto &s = problem.state_list()[i];
        const double n = s.atom_count();
        return s.fixed_geometry() ? n : n * n * n + 100 * n;
    };
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b)
                     {
                         return cost(a) != cost(b)
                                    ? cost(a) > cost(b)
                                    : problem.state_list()[a].id < problem.state_list()[b].id;
                     });
    std::vector<double> loads(mpi.size, 0.);
    std::vector<int> owners(order.size(), -1);
    for (size_t i : order)
        if (used.count(problem.state_list()[i].id))
        {
            const int owner = std::min_element(loads.begin(), loads.end()) - loads.begin();
            owners[i] = owner;
            loads[owner] += cost(i);
        }
    return owners;
}

}
