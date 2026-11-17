#include "fix_MLIP_precision.h"
#include "pair_MLIP_gpu_direct.h"
#include "comm.h"
#include "error.h"
#include "neighbor.h"
#include "update.h"
#include <cstring>
using namespace LAMMPS_NS;

FixMLIPPrecision::FixMLIPPrecision(LAMMPS *lmp, int n, char **a) : Fix(lmp, n, a)
{
    if (n != 3)
        error->all(FLERR, "mlip precision guard is an internal pair helper");
    force_reneighbor = 1;
    next_reneighbor = -1;
}

int FixMLIPPrecision::setmask()
{
    return FixConst::POST_INTEGRATE | FixConst::PRE_EXCHANGE | FixConst::PRE_NEIGHBOR |
           FixConst::MIN_PRE_EXCHANGE | FixConst::MIN_PRE_NEIGHBOR;
}

void FixMLIPPrecision::init()
{
    if (!owner)
        error->all(FLERR, "mlip precision guard requires an owning pair style");
    if (update->whichflag == 1 && std::strcmp(update->integrate_style, "verlet") != 0)
        error->all(FLERR, "FP32 neighbor coverage currently requires the Verlet integrator");
    pending = false;
    next_reneighbor = -1;
}

void FixMLIPPrecision::post_integrate()
{
    if (owner->refresh_fp32_envelope(false))
    {
        pending = true;
        next_reneighbor = update->ntimestep;
    }
}

void FixMLIPPrecision::pre_exchange()
{
    if (pending)
        comm->setup();
}

void FixMLIPPrecision::pre_neighbor()
{
    if (pending)
    {
        if (neighbor->style)
            neighbor->setup_bins();
        pending = false;
        next_reneighbor = -1;
    }
}

void FixMLIPPrecision::setup_pre_exchange()
{
    post_integrate();
    pre_exchange();
}
