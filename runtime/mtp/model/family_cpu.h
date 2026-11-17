#pragma once
#include "family_model.h"
#include <functional>
#include <limits>
#include <stdexcept>

namespace MLIPCore::Family
{

struct Frame
{
    int owned = 0, total = 0, centers_count = 0;
    const int *centers = nullptr, *counts = nullptr, *types = nullptr, *mapping = nullptr;
    const int *const *neighbors = nullptr;
    const double *const *positions = nullptr;
    const double *const *neighbor_displacements = nullptr; // optional packed xyz per edge
    const long long *tags = nullptr;
    std::array<double, 9> cell{}; // lattice vectors are rows
    std::array<int, 3> periodic{{1, 1, 1}};
    // Caller guarantees neighbor indices are unchanged since the last call.
    // Atom identities, center order and row sizes are additionally checked.
    // Coordinate, cell, type and mapping changes do not require clearing this.
    bool reuse_topology = false;
};

struct Request
{
    bool energy = true, forces = true, virial = true, site_energy = true, site_virial = true;
    bool charges = false, latents = false;

    bool derivatives() const
    {
        return forces || virial || site_virial;
    }

    bool energies() const
    {
        return energy || site_energy;
    }
};

struct Result
{
    double energy = 0.;
    std::array<double, 6> virial{};
    std::vector<double> forces, site_energy, site_virial, charges, latents;
    void reset(int total, int channels, const Request &);
    void edge(int i, int j, const double *r, const double *g, const Request &);

    void site(int i, double e, const Request &r)
    {
        if (r.energy)
            energy += e;
        if (r.site_energy)
            site_energy[i] += e;
    }

    // Visible to long-range loops so force-only evaluation can eliminate
    // unrequested energy/virial arithmetic and repeated out-of-line calls.
    void direct(int i, double e, const double *f, const double *w, const Request &r)
    {
        site(i, e, r);
        if (r.forces)
            for (int d = 0; d < 3; ++d)
                forces[3 * i + d] += f[d];
        for (int d = 0; d < 6; ++d)
        {
            if (r.virial)
                virial[d] += w[d];
            if (r.site_virial)
                site_virial[6 * i + d] += w[d];
        }
    }
};

struct Collectives
{
    std::function<void(double *, std::size_t)> sum;

    void allreduce(double *v, std::size_t n) const
    {
        if (sum)
            sum(v, n);
    }

    template <class Operation> void stage(Operation &&op) const
    {
        std::string message;
        try
        {
            op();
        }
        catch (const std::exception &e)
        {
            message = e.what();
        }
        catch (...)
        {
            message = "unknown standalone failure";
        }
        double failed = message.empty() ? 0. : 1.;
        allreduce(&failed, 1);
        if (failed)
            throw std::runtime_error(
                message.empty() ? "standalone evaluation failed on another rank" : message);
    }
};

struct CpuOptions
{
    // Tracked resident model, plan and workspace capacities. Allocator metadata,
    // MPI/LAMMPS storage and temporary reallocations are outside this budget.
    std::size_t memory_budget_bytes = 0;
    bool cache_moments = true;
};

class CpuExecutor
{
  public:
    explicit CpuExecutor(const Model &, int threads = 1, const CpuOptions & = {});
    ~CpuExecutor();
    const Result &evaluate(const Frame &, const Request &, const Collectives &,
                           Cpu::DerivativeMode = Cpu::DerivativeMode::Auto);
    std::size_t allocated_bytes() const;
    int cached_moment_atoms() const;
    int shared_moment_graphs() const;

  private:
    const Result &evaluate_once(const Frame &, const Request &, const Collectives &,
                                Cpu::DerivativeMode);
    const Model &model_;
    int threads_;
    CpuOptions options_;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace MLIPCore::Family
