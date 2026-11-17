#include "compute_mlip_standalone.h"
#include "family_adapter.h"
#include "atom.h"
#include "force.h"
#include "pair.h"
#include "memory.h"
#include "update.h"
#include "error.h"
#include <cstring>
using namespace LAMMPS_NS;

MLIPCore::Family::Adapter *ComputeMLIPStandalone::find_adapter()
{
    int dimension = 0;
    return force->pair ? static_cast<MLIPCore::Family::Adapter *>(
                             force->pair->extract("mlip_standalone", dimension))
                       : nullptr;
}

ComputeMLIPStandalone::ComputeMLIPStandalone(LAMMPS *lmp, int narg, char **arg)
    : Compute(lmp, narg, arg),
      latent_(narg >= 3 && std::strcmp(arg[2], "mlip/standalone/latent") == 0)
{
    if (narg != 3)
        error->all(FLERR, "Illegal standalone observable compute command");
    adapter_ = find_adapter();
    if (!adapter_)
        error->all(
            FLERR,
            "Define a standalone GPM pair style and pair_coeff before its observable compute");
    channels_ = latent_ ? adapter_->latent_channels() : int(adapter_->has_charge());
    if (channels_ <= 0)
        error->all(
            FLERR,
            "This standalone model does not provide the requested observable (SOG latents are dimensionless)");
    requests_ = adapter_->observable_requests();
    if (latent_)
        ++requests_->latents;
    else
        ++requests_->charges;
    peratom_flag = 1;
    size_peratom_cols = channels_ > 1 ? channels_ : 0;
}

ComputeMLIPStandalone::~ComputeMLIPStandalone()
{
    if (requests_)
    {
        if (latent_)
            --requests_->latents;
        else
            --requests_->charges;
    }
    memory->destroy(vector_atom);
    memory->destroy(array_atom);
}

void ComputeMLIPStandalone::init()
{
    auto *current = find_adapter();
    if (!current || current->observable_requests() != requests_)
        error->all(FLERR, "Recreate standalone observable computes after replacing the pair style");
    if ((latent_ ? current->latent_channels() : int(current->has_charge())) != channels_)
        error->all(FLERR, "Standalone observable shape changed; recreate the compute");
}

void ComputeMLIPStandalone::compute_peratom()
{
    invoked_peratom = update->ntimestep;
    if (atom->nmax > nmax_)
    {
        nmax_ = atom->nmax;
        if (channels_ == 1)
        {
            memory->destroy(vector_atom);
            memory->create(vector_atom, nmax_, "mlip/standalone:observable");
        }
        else
        {
            memory->destroy(array_atom);
            memory->create(array_atom, nmax_, channels_, "mlip/standalone:observable");
        }
    }
    const auto *result = adapter_->last_result();
    if (!result)
        error->all(FLERR, "Standalone observable unavailable before pair evaluation");
    const auto &values = latent_ ? result->latents : result->charges;
    if (values.size() < std::size_t(atom->nlocal) * channels_)
        error->all(FLERR, "Standalone observable was not requested before pair evaluation");
    for (int i = 0; i < atom->nlocal; ++i)
        for (int c = 0; c < channels_; ++c)
        {
            double value = atom->mask[i] & groupbit ? values[i * channels_ + c] : 0.;
            if (channels_ == 1)
                vector_atom[i] = value;
            else
                array_atom[i][c] = value;
        }
}

double ComputeMLIPStandalone::memory_usage()
{
    return double(nmax_) * channels_ * sizeof(double);
}
