#ifdef COMPUTE_CLASS
// clang-format off
ComputeStyle(mlip/standalone/charge, ComputeMLIPStandalone)
// clang-format on
// clang-format off
    ComputeStyle(mlip/standalone/latent, ComputeMLIPStandalone)
// clang-format on
#else
#ifndef LMP_COMPUTE_MLIP_STANDALONE_H
#define LMP_COMPUTE_MLIP_STANDALONE_H
#include "compute.h"
#include <memory>

namespace MLIPCore::Family
{
class Adapter;
struct ObservableRequests;
}

namespace LAMMPS_NS
{
class ComputeMLIPStandalone : public Compute
{
  public:
    ComputeMLIPStandalone(LAMMPS *, int, char **);
    ~ComputeMLIPStandalone() override;
    void init() override;
    void compute_peratom() override;
    double memory_usage() override;

  private:
    bool latent_;
    int channels_ = 0, nmax_ = 0;
    MLIPCore::Family::Adapter *adapter_ = nullptr;
    std::shared_ptr<MLIPCore::Family::ObservableRequests> requests_;
    MLIPCore::Family::Adapter *find_adapter();
};
}
#endif
#endif
