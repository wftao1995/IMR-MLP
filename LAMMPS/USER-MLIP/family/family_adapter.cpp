#include "family_adapter.h"
#include "lammps.h"
#include "atom.h"
#include "domain.h"
#include "neigh_list.h"
#include "neighbor.h"
#include <algorithm>
#include <cstdint>
#include <mpi.h>

namespace MLIPCore::Family
{
Adapter::Adapter(LAMMPS_NS::LAMMPS *lmp, const std::string &bytes) : Adapter(lmp, load(bytes)) {}

Adapter::Adapter(LAMMPS_NS::LAMMPS *lmp, Model &&model) : lmp_(lmp), model_(std::move(model))
{
    int ranks = 1;
    MPI_Comm_size(lmp_->world, &ranks);
    if (ranks == 1)
        return;

    calls_.sum = [this](double *v, std::size_t n)
    {
        for (std::size_t start = 0; start < n;)
        {
            int count = static_cast<int>(std::min(n - start, std::size_t(INT32_MAX)));
            MPI_Allreduce(MPI_IN_PLACE, v + start, count, MPI_DOUBLE, MPI_SUM, lmp_->world);
            start += count;
        }
    };
}

MTPMetadata::Header Adapter::header() const
{
    MTPMetadata::Header h;
    h.species_count = model_.root->species_count;
    // The family reader has already checked model capabilities. PairArguments
    // uses this synthetic header only to resolve the atom type mapping.
    bool complete = model_.elements.size() == std::size_t(h.species_count);
    for (const auto &name : model_.elements)
        complete = complete && !name.empty();
    if (complete)
        h.tag.set_elements(model_.elements, h.species_count);
    return h;
}

const Result &Adapter::compute(LAMMPS_NS::NeighList *list,
                               const int *mapping, const Request &request, int threads,
                               Cpu::DerivativeMode mode, const Options &options)
{
    Frame f;
    auto *atom = lmp_->atom;
    auto *domain = lmp_->domain;
    auto &calls = calls_;
    calls.stage(
        [&]
        {
#ifdef IMRMLP_GPU
            if (use_gpu_)
            {
                if (!gpu_)
                    gpu_ = std::make_unique<GpuExecutor>(model_, gpu_options_);
            }
            else
#endif
                if (!cpu_ || threads_ != threads ||
                    cpu_budget_bytes_ != options.memory_budget_bytes)
            {
                CpuOptions cpu_options;
                cpu_options.memory_budget_bytes = options.memory_budget_bytes;
                cpu_ = std::make_unique<CpuExecutor>(model_, threads, cpu_options);
                threads_ = threads;
                cpu_budget_bytes_ = options.memory_budget_bytes;
            }
            f.owned = atom->nlocal;
            f.total = atom->nlocal + atom->nghost;
            f.centers_count = list->inum;
            f.centers = list->ilist;
            f.counts = list->numneigh;
            f.neighbors = list->firstneigh;
            f.positions = atom->x;
            f.types = atom->type;
            f.mapping = mapping;
            f.reuse_topology = lmp_->neighbor->ago != 0;
            tags_.resize(f.total);
            for (int i = 0; i < f.total; ++i)
                tags_[i] = atom->tag ? atom->tag[i] : i;
            f.tags = tags_.data();
            f.cell = {domain->xprd, 0,          0,           domain->xy, domain->yprd, 0,
                      domain->xz,   domain->yz, domain->zprd};
            f.periodic = {domain->xperiodic, domain->yperiodic, domain->zperiodic};
        });
#ifdef IMRMLP_GPU
    if (use_gpu_)
    {
        last_result_ = &gpu_->evaluate(f, request, calls);
        return *last_result_;
    }
#endif
    last_result_ = &cpu_->evaluate(f, request, calls, mode);
    return *last_result_;
}
} // namespace MLIPCore::Family
