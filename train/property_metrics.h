#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <map>
#include <string>
#include <stdexcept>

namespace Training::Properties::Detail
{
enum class Metric : size_t
{
    Forward,
    States,
    Relaxation,
    Vjp,
    Assembly,
    Communication,
    WorkerConstruction,
    Evaluations,
    Vjps,
    Assemblies,
    EfsCalls,
    ParameterVjps,
    FeatureCalls,
    CurvatureCalls,
    Relaxations,
    CacheReadBytes,
    CacheWriteBytes,
    TrainingInputBytes,
    BroadcastBytes,
    CacheIoSeconds,
    ManagedPeak,
    CacheMemoryPeak,
    CacheDiskPeak,
    ModelCopyPeak,
    GraphPeak,
    AdjointPeak,
    FeaturePeak,
    CommunicationPeak,
    Count
};

struct ExecutionMetrics
{
    std::array<double, size_t(Metric::Count)> values{};

    void report(std::map<std::string, double> &output, const std::string &prefix = "") const
    {
        static constexpr const char *names[] = {"forward_seconds",
                                                "state_seconds",
                                                "relax_seconds",
                                                "vjp_seconds",
                                                "assembly_seconds",
                                                "data_communication_seconds",
                                                "worker_construction_seconds",
                                                "evaluations",
                                                "vjp_calls",
                                                "assembly_calls",
                                                "potential_efs_calls",
                                                "potential_parameter_vjp_calls",
                                                "potential_feature_calls",
                                                "curvature_builds",
                                                "relaxation_calls",
                                                "cache_read_bytes",
                                                "cache_write_bytes",
                                                "property_input_payload_bytes",
                                                "property_broadcast_payload_bytes",
                                                "cache_io_seconds_max",
                                                "managed_workspace_bytes_peak",
                                                "cache_memory_bytes_peak_per_rank",
                                                "cache_disk_bytes_peak_per_rank",
                                                "model_copy_bytes_estimate_peak",
                                                "graph_workspace_bytes_estimate_peak",
                                                "adjoint_workspace_bytes_estimate_peak",
                                                "feature_cache_bytes_estimate_peak",
                                                "communication_buffer_bytes_estimate_peak"};
        for (size_t i = 0; i < values.size(); ++i)
            output[prefix + names[i]] = values[i];
    }
};

inline thread_local std::array<ExecutionMetrics *, 16> metric_scopes{};
inline thread_local size_t metric_depth = 0;

class MetricScope
{
    bool pushed_ = false;

  public:
    explicit MetricScope(ExecutionMetrics &metrics)
    {
        for (size_t i = 0; i < metric_depth; ++i)
            if (metric_scopes[i] == &metrics)
                return;
        if (metric_depth == metric_scopes.size())
            throw std::logic_error("Property metric scope nesting exceeded");
        metric_scopes[metric_depth++] = &metrics;
        pushed_ = true;
    }

    ~MetricScope()
    {
        if (pushed_)
            --metric_depth;
    }
};

inline void record(Metric key, double value) noexcept
{
    for (size_t i = 0; i < metric_depth; ++i)
    {
        auto &target = metric_scopes[i]->values[size_t(key)];
        if (key >= Metric::ManagedPeak)
            target = std::max(target, value);
        else
            target += value;
    }
}

class MetricTimer
{
    Metric key_;
    std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();

  public:
    explicit MetricTimer(Metric key) : key_(key) {}

    ~MetricTimer()
    {
        record(key_,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count());
    }
};
}
