#pragma once
#if __has_include("model/family_cpu.h")
#include "model/family_cpu.h"
#else
#include "family_cpu.h"
#endif
#if __has_include("../mlip_pair_metadata.h")
#include "../mlip_pair_metadata.h"
#else
#include "mlip_pair_metadata.h"
#endif
#include <limits>
#ifdef IMRMLP_GPU
#include "model/family_gpu.h"
#endif
namespace LAMMPS_NS
{
class LAMMPS;
class NeighList;
}

namespace MLIPCore::Family
{
void validate_neighbor_list(LAMMPS_NS::LAMMPS *lmp, const LAMMPS_NS::NeighList *list);
void validate_environment(LAMMPS_NS::LAMMPS *lmp);

// Compute objects can outlive a replaced pair style. Keep the subscription
// counts alive independently so uncompute never touches a destroyed adapter.
struct ObservableRequests
{
    std::size_t charges = 0, latents = 0;
};

struct Options
{
    std::size_t memory_budget_bytes = 0;

    static bool keyword(const char *key)
    {
        return std::string(key) == "derivative_mode" ||
               std::string(key) == "memory_budget_mib";
    }

    void parse(int n, char **args, int first, Cpu::DerivativeMode &mode)
    {
        bool derivative_seen = false, budget_seen = false;
        for (int i = first; i < n; i += 2)
        {
            if (i + 1 >= n)
                throw std::invalid_argument("missing standalone option value");
            const std::string key = args[i], value = args[i + 1];
            if (key == "derivative_mode" && !derivative_seen)
            {
                mode = Cpu::derivative_mode(value.c_str());
                derivative_seen = true;
            }
            else if (key == "memory_budget_mib" && !budget_seen)
            {
                budget_seen = true;
                if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
                    throw std::invalid_argument("memory_budget_mib requires a nonnegative integer");
                const auto mib = std::stoull(value);
                if (mib > std::numeric_limits<std::size_t>::max() / (1u << 20))
                    throw std::invalid_argument("memory_budget_mib exceeds address range");
                memory_budget_bytes = std::size_t(mib) * (1u << 20);
            }
            else
                throw std::invalid_argument("unknown or repeated standalone option: " + key);
        }
    }
};

class Adapter
{
  public:
    Adapter(LAMMPS_NS::LAMMPS *, const std::string &bytes);
    Adapter(LAMMPS_NS::LAMMPS *, Model &&);
    MTPMetadata::Header header() const;

    const Model &model() const
    {
        return model_;
    }

    Cpu::Model release_short_range()
    {
        if (model_.root->long_range.kernel == LongRange::Kernel::None)
            return std::move(model_.root->mtp);
        return {};
    }

    const Result &compute(LAMMPS_NS::NeighList *, const int *mapping,
                          const Request &, int threads, Cpu::DerivativeMode, const Options &);
#ifdef IMRMLP_GPU
    GpuMemoryStats gpu_memory_stats() const
    {
        return gpu_ ? gpu_->memory_stats() : GpuMemoryStats{};
    }

    void gpu_options(const GpuOptions &options)
    {
        gpu_options_ = options;
        use_gpu_ = true;
    }
#endif
    const std::shared_ptr<ObservableRequests> &observable_requests() const
    {
        return observable_requests_;
    }

    bool charge_requested() const
    {
        return observable_requests_->charges != 0;
    }

    bool latent_requested() const
    {
        return observable_requests_->latents != 0;
    }

    int latent_channels() const
    {
        return model_.root->long_range.channels;
    }

    bool has_charge() const
    {
        return model_.root->long_range.kernel == LongRange::Kernel::Coulomb;
    }

    const Result *last_result() const
    {
        return last_result_;
    }

  private:
    LAMMPS_NS::LAMMPS *lmp_;
    Model model_;
    std::shared_ptr<ObservableRequests> observable_requests_ =
        std::make_shared<ObservableRequests>();
    Collectives calls_;
    std::unique_ptr<CpuExecutor> cpu_;
#ifdef IMRMLP_GPU
    std::unique_ptr<GpuExecutor> gpu_;
    GpuOptions gpu_options_;
    bool use_gpu_ = false;
#endif
    int threads_ = 0;
    std::size_t cpu_budget_bytes_ = 0;
    const Result *last_result_ = nullptr;
    std::vector<long long> tags_;
};
}
