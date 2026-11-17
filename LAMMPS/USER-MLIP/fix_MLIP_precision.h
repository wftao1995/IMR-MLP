#ifdef FIX_CLASS
// clang-format off
FixStyle(mlip/precision/guard, FixMLIPPrecision)
// clang-format on
#else
#ifndef LMP_FIX_MLIP_PRECISION_H
#define LMP_FIX_MLIP_PRECISION_H
#include "fix.h"

namespace LAMMPS_NS
{
class PairMLIPGpuDirect;

class FixMLIPPrecision : public Fix
{
  public:
    FixMLIPPrecision(LAMMPS *, int, char **);
    int setmask() override;
    void init() override;
    void post_integrate() override;
    void pre_exchange() override;
    void pre_neighbor() override;
    void setup_pre_exchange() override;

    void setup_pre_neighbor() override
    {
        pre_neighbor();
    }

    void min_pre_exchange() override
    {
        setup_pre_exchange();
    }

    void min_pre_neighbor() override
    {
        pre_neighbor();
    }

    PairMLIPGpuDirect *owner = nullptr;

  private:
    bool pending = false;
};
}
#endif
#endif
