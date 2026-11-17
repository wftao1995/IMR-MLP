#pragma once
#include "family_cpu.h"
#include "family_reciprocal_phases.h"

namespace MLIPCore::Family
{
// Persistent O(N + K*channels) workspace: no atom-by-wave phase matrix.
struct LongRangeWorkspace
{
    int threads = 1;

    struct Wave
    {
        std::array<double, 3> k;
        double k2, taper, taper_derivative, factor;
        std::array<int, 3> index;
    };

    std::vector<Wave> waves;
    ReciprocalPhases phases;
    std::array<int, 3> bounds{};
    std::vector<double> structure, cosine, sine, response;
    std::array<double, 9> cell{};
    double cutoff = -1., taper = -1.;
    bool smooth = false, zero = false, valid = false;

    std::size_t allocated_bytes() const
    {
        return sizeof(LongRangeWorkspace) + waves.capacity() * sizeof(Wave) +
               phases.allocated_bytes() - sizeof(ReciprocalPhases) +
               (structure.capacity() + cosine.capacity() + sine.capacity() + response.capacity()) *
                   sizeof(double);
    }
};

double cell_volume(const Frame &);
void prepare_les_grid(const LongRange &, const Frame &, LongRangeWorkspace &);
void les_kernel(const LongRange &, const LongRangeWorkspace::Wave &, int channel, double &value,
                double &derivative);
double les_self(const LongRange &, int channel);
void evaluate_les(const LongRange &, const Frame &, const double *latents, const Collectives &,
                  const Request &, Result &, LongRangeWorkspace &);
} // namespace MLIPCore::Family
