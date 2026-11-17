#pragma once
#include "family_cpu.h"
#include "../gpu-direct/mtp_gpu_direct.h"

namespace MLIPCore::Family
{
struct GpuOptions
{
    GpuDirect::MTPGpuPrecision precision = GpuDirect::MTPGpuPrecision::FP64;
    int device = 0, centers_per_chunk = 0;
    int basic_tile = 128, neighbor_lanes = 8, basic_lanes = 16, propagate_threads = 256;
    std::size_t memory_budget_bytes = 0;
    GpuDirect::MTPGpuForceKernel force_kernel = GpuDirect::MTPGpuForceKernel::Auto;
    bool deterministic = false;
};

struct GpuMemoryStats
{
    std::size_t parameters = 0, parameter_copies = 0, moments = 0, adjoints = 0, caches = 0;
    std::size_t geometry = 0, topology = 0, outputs = 0, composite = 0, long_range = 0, total = 0;
};

class GpuExecutor
{
  public:
    GpuExecutor(const Model &, const GpuOptions &);
    ~GpuExecutor();
    const Result &evaluate(const Frame &, const Request &, const Collectives &);
    std::size_t allocated_device_bytes() const;
    GpuMemoryStats memory_stats() const;
    std::size_t device_growth_events() const;
    int minimum_centers_per_chunk() const;
    std::size_t moment_reuses() const;
    std::size_t topology_uploads() const;

  private:
    struct Impl;
    const Model &model_;
    GpuOptions options_;
    std::unique_ptr<Impl> impl_;
    std::size_t retired_growth_events_ = 0;
};
}
