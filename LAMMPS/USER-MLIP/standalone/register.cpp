#include "register.h"
#include "lammps.h"
#include "force.h"
#include "modify.h"
#include "../family/compute_mlip_standalone.h"
#include "pair_MLIP_opt.h"
#ifdef MTP_STANDALONE_OPENMP
#include "pair_MLIP_omp.h"
#endif
#ifdef MTP_STANDALONE_GPU
#include "pair_MLIP_gpu_direct.h"
#include "fix_MLIP_precision.h"
#endif

void register_mtp_standalone(LAMMPS_NS::LAMMPS *lmp)
{
    using namespace LAMMPS_NS;
    for (const char *name : {"mlip/standalone/charge", "mlip/standalone/latent"})
        (*lmp->modify->compute_map)[name] = [](LAMMPS *p, int n, char **a) -> Compute *
        {
            return new ComputeMLIPStandalone(p, n, a);
        };
    (*lmp->force->pair_map)["mlip/opt"] = [](LAMMPS *p) -> Pair *
    {
        return new PairMLIPOPT(p);
    };
#ifdef MTP_STANDALONE_OPENMP
    (*lmp->force->pair_map)["mlip/opt/omp"] = [](LAMMPS *p) -> Pair *
    {
        return new PairMLIPOMP(p);
    };
#endif
#ifdef MTP_STANDALONE_GPU
    (*lmp->force->pair_map)["mlip/gpudirect"] = [](LAMMPS *p) -> Pair *
    {
        return new PairMLIPGpuDirect(p);
    };
    (*lmp->modify->fix_map)["mlip/precision/guard"] = [](LAMMPS *p, int n, char **a) -> Fix *
    {
        return new FixMLIPPrecision(p, n, a);
    };
#endif
}
