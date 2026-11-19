#pragma once

#include <cstddef>
#include <memory>

namespace MLIPCore::Family
{
struct DeviceBudget;

// POD-only boundary: the device translation unit does not include Eigen or
// the trainer's C++23 model classes. The executor borrows device coordinates
// and latent values until the next device_atoms call.
class LongRangeGpu
{
  public:
    explicit LongRangeGpu(int device);
    ~LongRangeGpu();
    LongRangeGpu(const LongRangeGpu &) = delete;
    LongRangeGpu &operator=(const LongRangeGpu &) = delete;

    void set_budget(const DeviceBudget *);
    // Specialize the LES/SOG channel reduction for the requested outputs.
    void set_outputs(bool energy, bool virial);
    std::size_t allocated_bytes() const;
    void device_atoms(int owned, int total, const double *positions, const double *charges,
                      int channels = 1);

    struct DeviceOutput
    {
        double *energy, *force, *virial, *response;
    };

    DeviceOutput device_outputs();
    // Packed channel-major-within-wave h,h' and per-channel self coefficients.
    // Structure factors use channel-major real/imaginary planes for coalesced
    // device access. Reduce the returned buffer without reordering it. Channel
    // tiles share phases when the device cache can hold the working set.
    void channel_waves(int count, int channels, const double *wave_vectors, const double *kernels,
                       const double *self);
    // Null pointers keep single-rank structure factors on the device.
    void channel_structure(double *real_imag);
    void channel_reciprocal(const double *global_real_imag, double prefactor);

  private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace MLIPCore::Family
