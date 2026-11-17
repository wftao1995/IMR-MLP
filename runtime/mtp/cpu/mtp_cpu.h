#pragma once

#if __has_include("../mlip.h")
#include "../mlip.h"
#else
#include "mlip.h"
#endif
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

namespace MLIPCore::Cpu
{

enum class DerivativeMode
{
    Auto,
    Cached,
    Recompute
};
DerivativeMode derivative_mode(const char *name);

inline double q2_head(const double *coefficients, double x, double y, bool energy, double *gradient)
{
    const auto *c = coefficients;
    if (gradient)
    {
        gradient[0] = c[0] + 2.0 * c[2] * x + c[4] * y;
        gradient[1] = c[1] + 2.0 * c[3] * y + c[4] * x;
    }
    return energy ? c[0] * x + c[1] * y + c[2] * x * x + c[3] * y * y + c[4] * x * y : 0.0;
}

inline double fs_head(const double *coefficients, double x, double y, bool energy, double *gradient)
{
    if (gradient)
    {
        gradient[0] = 1.0;
        gradient[1] = coefficients[0] / std::sqrt(1.0 + y * y);
    }
    return energy ? x + coefficients[0] * std::asinh(y) : 0.0;
}

struct NeuralHeadWorkspace
{
    std::vector<double> hidden1, hidden2, derivative1;

    void resize(int first_layer, int second_layer);
    std::size_t allocated_bytes() const;
};

// The input has already been projected or gathered. A null gradient requests energy only.
double neural_head(const double *coefficients, int inputs, int first_layer, int second_layer,
                   mlip::activation_type activation, const double *input, bool energy,
                   double *gradient, NeuralHeadWorkspace &workspace);

// Detect the extended coefficient section without narrowing the legacy opt
// reader's supported radial families. The full reader performs validation.
bool has_model_coefficients(const char *filename);

struct ModelDeleter
{
    void operator()(mlip *model) const
    {
        if (model)
            destroy_mlip(model);
    }
};

using Model = std::unique_ptr<mlip, ModelDeleter>;

struct NeighborhoodView
{
    const int *indices = nullptr, *species = nullptr;
    const std::array<double, 3> *displacements = nullptr;
    const double *squared_distances = nullptr, *distances = nullptr;
};

// One workspace per concurrently executing center/thread. Its owner calls
// reserve() before evaluation; evaluate_site() never grows an allocation.
class Workspace
{
  public:
    explicit Workspace(const mlip &model);
    Workspace(const Workspace &) = delete;
    Workspace &operator=(const Workspace &) = delete;
    void reserve(const mlip &model, std::size_t neighbors, DerivativeMode mode);

    std::size_t capacity() const
    {
        return neighbors_.size();
    }

    std::size_t allocated_bytes() const;

    const double *moments() const
    {
        return buffer_->moment_vals;
    }

    double unweighted_energy() const
    {
        return unweighted_energy_;
    }

    DerivativeMode selected_mode() const
    {
        return mode_;
    }

    int edge_count() const
    {
        return edge_count_;
    }

    int neighbor(int edge) const
    {
        return neighbors_[edge];
    }

    const double *displacement(int edge) const
    {
        return displacements_[edge].data();
    }

    const double *gradient(int edge) const
    {
        return gradients_[edge].data();
    }

  private:
    friend class Executor;

    struct BufferDeleter
    {
        void operator()(mlip_buffers *buffer) const
        {
            if (buffer)
                destroy_mlip_buffer(buffer);
        }
    };

    std::unique_ptr<mlip_buffers, BufferDeleter> buffer_;
    std::vector<int> neighbors_;
    std::vector<std::array<double, 3>> displacements_, gradients_;
    std::vector<double> jacobian_, q_, dq_;
    NeuralHeadWorkspace neural_;
    DerivativeMode mode_ = DerivativeMode::Recompute;
    int edge_count_ = 0;
    std::size_t fixed_bytes_ = 0;
    double unweighted_energy_ = 0.;
};

// The model must outlive its executor/workspaces. Geometry and mappings are
// borrowed. Neighbors may include the two LAMMPS special-bond index bits;
// coordinates already contain the intended periodic ghost images.
class Executor
{
  public:
    explicit Executor(const mlip &model);
    // Keep the short-range call statically free of composite/cache branches.
    double evaluate_site(int center, int neighbor_count, const int *neighbors, const int *types,
                         const double *const *positions, const int *type_to_species, bool energy,
                         bool derivatives, Workspace &workspace) const;
    double evaluate_site(int center, int neighbor_count, const int *neighbors, const int *types,
                         const double *const *positions, const int *type_to_species, bool energy,
                         bool derivatives, Workspace &workspace, double weight,
                         const double *response = nullptr, const double *response_moments = nullptr,
                         int channels = 0, const NeighborhoodView *prepared = nullptr,
                         const double *moments = nullptr) const;
    void project(int species, int channels, const double *bias, const double *coefficients,
                 double *output, const Workspace &workspace) const;

    const mlip &model() const
    {
        return model_;
    }

    std::size_t allocated_bytes() const;

  private:
    template <bool Extended>
    double evaluate_impl(int center, int neighbor_count, const int *neighbors, const int *types,
                         const double *const *positions, const int *mapping, bool energy,
                         bool derivatives, Workspace &, double weight, const double *response,
                         const double *response_moments, int channels,
                         const NeighborhoodView *prepared, const double *moments) const;

    struct ProductGroup
    {
        int begin, end, output;
        bool assign;
    };

    const mlip &model_;
    std::vector<ProductGroup> groups_;
    std::vector<int> scalar_ids_;
    std::vector<double> projection_, linear_species_;
    bool linear_ = false;
    bool accepts(int pair, double squared_distance) const;
    double radial(int pair, const double *r, mlip_buffers &buffer, double distance = 0.) const;
    void basic(const double *r, double inverse_distance, mlip_buffers &buffer, double *jacobian,
               double *gradient, bool accumulate) const;
    template <bool Accumulate, bool Jacobian, bool Gradient>
    void basic_impl(const double *, double, mlip_buffers &, double *, double *) const;
    double head(Workspace &workspace, bool energy, bool derivatives) const;
};

} // namespace MLIPCore::Cpu
