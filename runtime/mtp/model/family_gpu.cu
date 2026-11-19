#include "family_gpu.h"
#include "device_budget.h"
#include "long_range.h"
#include "long_range_gpu.h"
#include "../gpu-direct/gpu_runtime.h"
#include <algorithm>
#include <type_traits>
#include <cmath>
#include <string>
#ifdef MTP_GPU_ENABLE_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

namespace MLIPCore::Family
{
namespace
{
using namespace GpuDirect;
using namespace GpuDirect::Runtime;

class ProfileRange
{
    bool active = true;

  public:
    explicit ProfileRange(const char *name)
    {
#ifdef MTP_GPU_ENABLE_NVTX
        nvtxRangePushA(name);
#else
        (void)name;
#endif
    }

    void finish()
    {
#ifdef MTP_GPU_ENABLE_NVTX
        if (active)
            nvtxRangePop();
#endif
        active = false;
    }

    ~ProfileRange()
    {
        finish();
    }
};

void check(gpuError_t e)
{
    if (e != gpuSuccess)
        throw std::runtime_error(std::string("standalone GPU: ") + gpuGetErrorString(e));
}

template <class T> struct Buffer
{
    T *p = nullptr;
    std::size_t capacity = 0;
    const DeviceBudget *budget = nullptr;

    std::size_t bytes() const
    {
        return capacity * sizeof(T);
    }

    ~Buffer()
    {
        if (p)
            gpuFree(p);
    }

    void reserve(std::size_t n)
    {
        if (n <= capacity)
            return;
        if (n > SIZE_MAX / sizeof(T))
            throw std::length_error("device buffer exceeds size range");
        if (budget)
            budget->grow(bytes(), n * sizeof(T));
        if (budget && budget->limit && p)
        {
            check(gpuFree(p));
            p = nullptr;
            capacity = 0;
        }
        T *next = nullptr;
        check(gpuMalloc(reinterpret_cast<void **>(&next), n * sizeof(T)));
        if (p)
            gpuFree(p);
        p = next;
        capacity = n;
    }

    void upload(const T *h, std::size_t n)
    {
        reserve(n);
        if (n)
            check(gpuMemcpy(p, h, n * sizeof(T), gpuMemcpyHostToDevice));
    }

    void zero(std::size_t n)
    {
        reserve(n);
        if (n)
            check(gpuMemset(p, 0, n * sizeof(T)));
    }

    void download(T *h, std::size_t n)
    {
        if (n)
            check(gpuMemcpy(h, p, n * sizeof(T), gpuMemcpyDeviceToHost));
    }
};

struct Geometry
{
    MTPGpuDeviceInput input;
    const long long *tags;
    const double *vectors, *distances;
    int owned;
};

struct Output
{
    double *e, *f, *w;
};

__global__ void prepare_geometry(MTPGpuDeviceInput input, double *vectors, double *distances,
                                 int *error, bool fp32)
{
    const int c = blockIdx.x, i = input.centers[c];
    for (int e = input.offsets[c] + threadIdx.x; e < input.offsets[c + 1]; e += blockDim.x)
    {
        const int j = input.neighbors[e];
        double r2 = 0.;
        for (int d = 0; d < 3; ++d)
        {
            const double r = input.neighbor_vectors
                                 ? vectors[3 * e + d]
                                 : input.positions[3 * j + d] - input.positions[3 * i + d];
            vectors[3 * e + d] = r;
            r2 += r * r;
        }
        if (!(r2 > 1e-24) || !isfinite(r2))
            atomicExch(error, 1);
        distances[e] = sqrt(r2);
        if (fp32)
        {
            float f2 = 0;
            for (int d = 0; d < 3; ++d)
            {
                const float v = input.neighbor_vectors ? float(vectors[3 * e + d])
                                                       : float(input.positions[3 * j + d]) -
                                                             float(input.positions[3 * i + d]);
                f2 += v * v;
            }
            if (!(f2 > 0) || !isfinite(f2))
                atomicExch(error, 1);
        }
    }
}

__device__ void edge(Output out, int i, int j, const double *r, const double *g)
{
    if (out.f)
        for (int a = 0; a < 3; ++a)
        {
            atomicAdd(out.f + 3 * i + a, g[a]);
            atomicAdd(out.f + 3 * j + a, -g[a]);
        }
    if (out.w)
    {
        double v[6] = {-r[0] * g[0],
                       -r[1] * g[1],
                       -r[2] * g[2],
                       -.5 * (r[0] * g[1] + r[1] * g[0]),
                       -.5 * (r[0] * g[2] + r[2] * g[0]),
                       -.5 * (r[1] * g[2] + r[2] * g[1])};
        for (int d = 0; d < 6; ++d)
        {
            atomicAdd(out.w + 6 * i + d, .5 * v[d]);
            atomicAdd(out.w + 6 * j + d, .5 * v[d]);
        }
    }
}

__device__ void smooth(double a, double b, double x, double &v, double &d)
{
    if (x <= a)
    {
        v = d = 0;
        return;
    }
    if (x >= b)
    {
        v = 1;
        d = 0;
        return;
    }
    double t = (x - a) / (b - a);
    v = t * t * t * (10 + t * (-15 + 6 * t));
    d = 30 * t * t * (1 - t) * (1 - t) / (b - a);
}

__global__ void add_output(int n, int owned, Output out, MTPGpuDeviceOutput source)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    if (out.e && i < owned)
        out.e[i] += source.site_energy[i];
    if (out.f)
        for (int d = 0; d < 3; ++d)
            out.f[3 * i + d] += source.force[3 * i + d];
    if (out.w)
        for (int d = 0; d < 6; ++d)
            out.w[6 * i + d] += source.site_virial[6 * i + d];
}

__global__ void scale_weights(Geometry g, bool nearest, double cutoff, double r0, double r1,
                              int children, const double *bounds, const double *parent,
                              double *weights, double *weight_derivatives, double *gradient)
{
    int ci = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci >= g.input.centers_count)
        return;
    int i = g.input.centers[ci], selected = -1;
    double feature = nearest ? INFINITY : 0.;
    for (int e = g.input.offsets[ci]; e < g.input.offsets[ci + 1]; ++e)
    {
        double distance = g.distances[e];
        if (distance >= cutoff)
            continue;
        if (nearest)
        {
            bool less = distance < feature;
            if (distance == feature && selected >= 0)
            {
                int a = g.input.neighbors[e], b = g.input.neighbors[selected];
                if (g.tags[a] != g.tags[b])
                    less = g.tags[a] < g.tags[b];
                else
                    for (int d = 0; d < 3; ++d)
                    {
                        double av = g.input.positions[3 * a + d], bv = g.input.positions[3 * b + d];
                        if (av != bv)
                        {
                            less = av < bv;
                            break;
                        }
                    }
            }
            if (less)
            {
                feature = distance;
                selected = e;
            }
        }
        else
        {
            double v, d;
            smooth(r0, r1, distance, v, d);
            feature += 1 - v;
            for (int a = 0; a < 3; ++a)
                gradient[3 * e + a] = -d * g.vectors[3 * e + a] / distance;
        }
    }
    if (nearest && selected >= 0)
        for (int d = 0; d < 3; ++d)
            gradient[3 * selected + d] = g.vectors[3 * selected + d] / feature;
    double prefix = 1., derivative_prefix = 0.;
    for (int c = 0; c < children; ++c)
    {
        double value = 0., derivative = 0.;
        if (c < children - 1)
            smooth(bounds[2 * c], bounds[2 * c + 1], feature, value, derivative);
        double weight = prefix * (1 - value),
               dw = derivative_prefix * (1 - value) - prefix * derivative;
        const double outer = parent ? parent[i] : 1.;
        weights[std::size_t(c) * g.input.total + i] = weight * outer;
        weight_derivatives[std::size_t(c) * g.input.total + i] = dw * outer;
        derivative_prefix = derivative_prefix * value + prefix * derivative;
        prefix *= value;
    }
}

__global__ void scale_response(Geometry g, const double *raw_energy,
                               const double *weight_derivative, const double *gradient, Output out)
{
    int ci = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci >= g.input.centers_count)
        return;
    int i = g.input.centers[ci];
    double factor = raw_energy[i] * weight_derivative[i];
    if (factor == 0.)
        return;
    for (int e = g.input.offsets[ci]; e < g.input.offsets[ci + 1]; ++e)
    {
        double v[3];
        for (int d = 0; d < 3; ++d)
            v[d] = factor * gradient[3 * e + d];
        edge(out, i, g.input.neighbors[e], g.vectors + 3 * e, v);
    }
}

__global__ void zbl(Geometry g, const double *numbers, double r0, double r1, const double *weights,
                    Output out)
{
    int ci = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci >= g.input.centers_count)
        return;
    int i = g.input.centers[ci];
    double zi = numbers[g.input.type[i]], energy = 0.;
    constexpr double cs[] = {.18175, .50986, .28022, .02817},
                     ps[] = {-3.19980, -.94229, -.40290, -.20162};
    for (int e = g.input.offsets[ci]; e < g.input.offsets[ci + 1]; ++e)
    {
        double r = g.distances[e];
        if (r >= r1)
            continue;
        int j = g.input.neighbors[e];
        double zj = numbers[g.input.type[j]], a = .46850 / (pow(zi, .23) + pow(zj, .23)), v = 0.,
               dv = 0.;
        for (int t = 0; t < 4; ++t)
        {
            double term = cs[t] * exp(ps[t] * r / a);
            v += term;
            dv += term * ps[t] / a;
        }
        double s = 1., ds = 0.;
        if (r > r0)
        {
            double x = (r - r0) / (r1 - r0);
            s = 1 - x * x * (3 - 2 * x);
            ds = -6 * x * (1 - x) / (r1 - r0);
        }
        double prefactor = .5 * 14.3997 * zi * zj * (weights ? weights[i] : 1.);
        energy += prefactor * v * s / r;
        double factor = prefactor * ((dv / r - v / (r * r)) * s + v / r * ds) / r, gradient[3];
        for (int d = 0; d < 3; ++d)
            gradient[d] = factor * g.vectors[3 * e + d];
        edge(out, i, j, g.vectors + 3 * e, gradient);
    }
    if (out.e)
        out.e[i] += energy;
}

__global__ void totals(int owned, int total, Output out, double *sums)
{
    __shared__ double scratch[128];
    const int d = blockIdx.x;
    double sum = 0.;
    if (d == 0 && out.e)
        for (int i = threadIdx.x; i < owned; i += blockDim.x)
            sum += out.e[i];
    if (d > 0 && out.w)
        for (int i = threadIdx.x; i < total; i += blockDim.x)
            sum += out.w[6 * i + d - 1];
    scratch[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = 64; stride; stride /= 2)
    {
        if (threadIdx.x < stride)
            scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        sums[d] = scratch[0];
}

__global__ void add_long_range(int owned, Output out, LongRangeGpu::DeviceOutput source)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= owned)
        return;
    if (out.e)
        out.e[i] += source.energy[i];
    if (out.f)
        for (int d = 0; d < 3; ++d)
            out.f[3 * i + d] += source.force[3 * i + d];
    if (out.w)
        for (int d = 0; d < 6; ++d)
            out.w[6 * i + d] += source.virial[6 * i + d];
}

#include "family_precision.cuh"

struct Plan
{
    struct Graph
    {
        const mlip *model;
        const Plan *owner = nullptr;
        MTPGpuMomentView moments;
    };

    const Node &model;
    std::unique_ptr<MTPGpuDirect> head;
    std::vector<std::unique_ptr<Plan>> children;
    std::vector<Graph> graphs;
    Graph *graph = nullptr;
    int budget_centers = 1;
    std::size_t budget_bytes = 0;
    Buffer<double> numbers, bounds, weights, derivatives, gradient, raw_energy, latent_species,
        latent_coefficients;

    explicit Plan(const Node &n) : model(n)
    {
        if (n.mtp)
            head = std::make_unique<MTPGpuDirect>();
        for (const auto &c : n.children)
            children.push_back(std::make_unique<Plan>(*c));
    }

    void leaves(std::vector<Plan *> &out)
    {
        if (head)
            out.push_back(this);
        for (auto &child : children)
            child->leaves(out);
    }

    void link_graphs()
    {
        std::vector<Plan *> all;
        leaves(all);
        graphs.reserve(all.size());
        for (auto *leaf : all)
        {
            const auto &m = *leaf->model.mtp;
            auto found =
                std::find_if(graphs.begin(), graphs.end(),
                             [&](const Graph &g)
                             {
                                 const auto &n = *g.model;
                                 return same_moment_graph(n, m) &&
                                        n.alpha_scalar_moments == m.alpha_scalar_moments &&
                                        std::equal(n.alpha_moment_mapping,
                                                   n.alpha_moment_mapping + n.alpha_scalar_moments,
                                                   m.alpha_moment_mapping);
                             });
            if (found == graphs.end())
            {
                graphs.push_back({&m, nullptr, {}});
                leaf->graph = &graphs.back();
            }
            else
                leaf->graph = &*found;
        }
    }

    std::size_t moment_reuses() const
    {
        std::size_t count = head ? head->runtime_stats().moment_reuses : 0;
        for (const auto &child : children)
            count += child->moment_reuses();
        return count;
    }

    std::size_t bytes() const
    {
        std::size_t total = head ? head->memory_stats().tracked_device_bytes : 0;
        total += numbers.bytes() + bounds.bytes() + weights.bytes() + derivatives.bytes() +
                 gradient.bytes() + raw_energy.bytes() + latent_species.bytes() +
                 latent_coefficients.bytes();
        for (const auto &c : children)
            total += c->bytes();
        return total;
    }

    void memory_stats(GpuMemoryStats &s) const
    {
        if (head)
        {
            const auto h = head->memory_stats();
            s.parameters += h.potential_bytes;
            s.parameter_copies += h.parameter_copy_bytes;
            s.moments += h.moment_workspace_bytes;
            s.adjoints += h.adjoint_workspace_bytes;
            s.caches += h.neural_cache_bytes;
            s.geometry += h.input_bytes;
            s.topology += h.topology_bytes;
            s.outputs += h.output_bytes + h.conversion_buffer_bytes;
        }
        s.composite += numbers.bytes() + bounds.bytes() + weights.bytes() + derivatives.bytes() +
                       gradient.bytes() + raw_energy.bytes() + latent_species.bytes() +
                       latent_coefficients.bytes();
        for (const auto &c : children)
            c->memory_stats(s);
    }

    std::size_t growth_events() const
    {
        std::size_t total = head ? head->runtime_stats().buffer_reallocations : 0;
        for (const auto &c : children)
            total += c->growth_events();
        return total;
    }

    int minimum_chunk() const
    {
        int minimum = head ? head->runtime_stats().last_centers_per_chunk : INT32_MAX;
        for (const auto &c : children)
            minimum = std::min(minimum, c->minimum_chunk());
        return minimum;
    }

    void distribute_budget(std::size_t available, int maximum, int owned)
    {
        // First evaluation has already reserved geometry and minimum buffers.
        // A complete moment view can be reused across matching heads or phases.
        std::vector<Plan *> all;
        leaves(all);
        if (all.empty())
            return;

        struct Demand
        {
            Plan *leaf;
            std::size_t resident, reusable, per_center, missing, extra;
            double weight, reuse_value;
        };

        std::vector<Demand> demand;
        for (auto *leaf : all)
        {
            const auto &m = *leaf->model.mtp;
            const auto memory = leaf->head->memory_stats();
            const auto policy = leaf->head->potential_stats();
            const auto reusable = memory.moment_workspace_bytes + memory.adjoint_workspace_bytes +
                                  memory.neural_cache_bytes;
            const std::size_t per_center =
                std::size_t(policy.moment_element_bytes + policy.adjoint_element_bytes) *
                    m.alpha_moments_count +
                (fp32_compute(policy.precision) ? sizeof(float) : sizeof(double)) *
                    (2ull * m.descriptor_count + 3ull * m.model_hidden1 + 2ull * m.model_hidden2 +
                     8);
            const auto target = maximum * per_center;
            const auto missing = target - std::min(target, reusable);
            double weight = 1., reuse_value = 0.;
#ifdef MTP_GPU_FAMILY_RECOMPUTE_BUDGET
            const double work = double(m.alpha_index_times_count) + m.alpha_index_basic_count + 1.;
            weight = std::sqrt(work * per_center);
            const auto shared = std::count_if(all.begin(), all.end(),
                                              [&](const Plan *other)
                                              {
                                                  return leaf->graph && other != leaf &&
                                                         other->graph == leaf->graph;
                                              });
            if (maximum == owned && missing)
                reuse_value = work * (shared + (leaf->model.long_range.channels > 0)) / missing;
#endif
            demand.push_back({leaf, memory.tracked_device_bytes, reusable, per_center, missing, 0,
                              weight, reuse_value});
        }
#ifdef MTP_GPU_FAMILY_RECOMPUTE_BUDGET
        std::stable_sort(demand.begin(), demand.end(),
                         [](const Demand &a, const Demand &b)
                         {
                             return a.reuse_value > b.reuse_value;
                         });
        for (auto &d : demand)
            if (d.reuse_value > 0. && d.missing <= available)
            {
                d.extra = d.missing;
                available -= d.missing;
            }
        // Split the residual by estimated work and bytes/center, saturating
        // small heads first so their unused share remains available to others.
        std::stable_sort(demand.begin(), demand.end(),
                         [](const Demand &a, const Demand &b)
                         {
                             return (a.missing - a.extra) / a.weight <
                                    (b.missing - b.extra) / b.weight;
                         });
        long double remaining_weight = 0.;
        for (const auto &d : demand)
            remaining_weight += d.weight;
        for (auto &d : demand)
        {
            const auto share =
                std::min<std::size_t>(available, remaining_weight <= d.weight
                                                     ? available
                                                     : available * (d.weight / remaining_weight));
            const auto increment = std::min(share, d.missing - d.extra);
            d.extra += increment;
            available -= increment;
            remaining_weight -= d.weight;
        }
#else
        for (auto &d : demand)
            d.extra = available / all.size();
#endif
        for (const auto &d : demand)
        {
            d.leaf->budget_bytes = d.resident + d.extra;
            d.leaf->budget_centers = static_cast<int>(std::max<std::size_t>(
                1, std::min<std::size_t>(maximum, (d.reusable + d.extra) / d.per_center)));
        }
    }

    void initialize(int device, const DeviceBudget *budget, MTPGpuPrecision precision)
    {
        const auto &n = model;
        std::string error;
        numbers.budget = bounds.budget = weights.budget = derivatives.budget = gradient.budget =
            raw_energy.budget = latent_species.budget = latent_coefficients.budget = budget;
        if (head)
        {
            MTPGpuInitializationOptions init;
            init.precision = precision;
            init.memory_budget_bytes = budget->available();
            if (!head->set_device(device, &error) ||
                !head->initialize_from_mlip(*n.mtp, init, &error))
                throw std::runtime_error(error);
        }
        numbers.upload(n.atomic_numbers.data(), n.atomic_numbers.size());
        latent_species.upload(n.long_range.species.data(), n.long_range.species.size());
        latent_coefficients.upload(n.long_range.moments.data(), n.long_range.moments.size());
        bounds.upload(n.boundaries.empty() ? nullptr : n.boundaries[0].data(),
                      2 * n.boundaries.size());
        for (auto &c : children)
            c->initialize(device, budget, precision);
    }
};
}

struct GpuExecutor::Impl
{
    const Model &model;
    GpuOptions options;
    Plan plan;
    Result result;
    DeviceBudget budget;
    Buffer<int> centers, offsets, neighbors, types, geometry_error;
    Buffer<long long> tags;
    Buffer<double> positions, vectors, distances, energy, force, virial, sums, values;
    Buffer<float> short_energy, short_force, short_virial;
    LongRangeGpu long_range_gpu;
    LongRangeWorkspace long_range;
    std::vector<double> packed_waves, packed_kernels, self;
    std::vector<int> host_centers, host_offsets, host_neighbors, host_types;
    std::vector<double> host_positions, host_vectors;
    std::vector<long long> host_tags;
    Geometry geometry{};
    MTPGpuBatchRequest base;
    bool budget_distributed = false;
    bool topology_valid = false;
    std::size_t topology_upload_count = 0;
    int budget_owned = 0, budget_total = 0, budget_edges = 0;
    std::array<double, 9> uploaded_cell{};
    double uploaded_cutoff = -1.;
    bool uploaded_grid = false;

    std::size_t bytes() const
    {
        return short_energy.bytes() + short_force.bytes() + short_virial.bytes() + plan.bytes() +
               long_range_gpu.allocated_bytes() + centers.bytes() + offsets.bytes() +
               neighbors.bytes() + types.bytes() + geometry_error.bytes() + tags.bytes() +
               positions.bytes() + vectors.bytes() + distances.bytes() + energy.bytes() +
               force.bytes() + virial.bytes() + sums.bytes() + values.bytes();
    }

    Impl(const Model &m, const GpuOptions &o)
        : model(m), options(o), plan(*m.root), long_range_gpu(o.device)
    {
        if (o.precision == MTPGpuPrecision::MixedAggressive)
            throw std::runtime_error("mixed-aggressive supports classic MTP only");
        if (o.deterministic && o.precision != MTPGpuPrecision::FP64)
            throw std::runtime_error(
                "deterministic reduced precision is supported for individual short-range heads only");
        budget = {o.memory_budget_bytes,
                  [](const void *p)
                  {
                      return static_cast<const Impl *>(p)->bytes();
                  },
                  this};
        centers.budget = offsets.budget = neighbors.budget = types.budget = geometry_error.budget =
        tags.budget = &budget;
        positions.budget = vectors.budget = distances.budget = energy.budget = force.budget =
            virial.budget = sums.budget = values.budget = &budget;
        short_energy.budget = short_force.budget = short_virial.budget = &budget;
        long_range_gpu.set_budget(&budget);
        plan.initialize(o.device, &budget, o.precision);
        plan.link_graphs();
    }

    MTPGpuDeviceOutput leaf(Plan &p, const Request &request, const double *weights,
                            const double *response = nullptr, double *projection = nullptr,
                            double *raw_energy = nullptr)
    {
        auto r = base;
        r.device_center_energy_weights = weights;
        if (p.graph)
            r.device_moments = p.graph->moments;
        r.device_unweighted_site_energy = raw_energy;
        r.centers_per_chunk =
            options.memory_budget_bytes ? p.budget_centers : options.centers_per_chunk;
        if (budget.limit)
        {
            const auto own = p.head->memory_stats().tracked_device_bytes;
            r.memory_budget_bytes = p.budget_bytes ? std::min(p.budget_bytes, budget.available(own))
                                                   : budget.available(own);
        }
        if (projection)
        {
            r.device_projection = projection;
            r.device_projection_species = p.latent_species.p;
            r.device_projection_coefficients = p.latent_coefficients.p;
            r.projection_channels = p.model.long_range.channels;
        }
        r.device_response = response;
        r.device_response_coefficients = p.latent_coefficients.p;
        r.response_channels = response ? p.model.long_range.channels : 0;
        r.compute_forces = request.derivatives();
        r.compute_global_energy = false;
        r.compute_site_energy = request.energies();
        double dummy = 0.;
        r.site_energy = r.compute_site_energy ? &dummy : nullptr;
        r.site_virial = request.virial || request.site_virial ? &dummy : nullptr;
        std::string error;
        if (!p.head->compute_batch(r, &error))
            throw std::runtime_error(error);
        const auto output = p.head->device_outputs();
        if (p.graph)
        {
            if (output.moments.present())
            {
                p.graph->moments = output.moments;
                p.graph->owner = &p;
            }
            else if (p.graph->owner == &p)
            {
                p.graph->moments = {};
                p.graph->owner = nullptr;
            }
        }
        return output;
    }

    bool packed_grid(int channels)
    {
        long_range.structure.resize(2 * long_range.waves.size() * channels);
        if (uploaded_grid && uploaded_cell == long_range.cell &&
            uploaded_cutoff == long_range.cutoff)
            return false;
        uploaded_cell = long_range.cell;
        uploaded_cutoff = long_range.cutoff;
        uploaded_grid = true;
        packed_waves.resize(3 * long_range.waves.size());
        for (std::size_t k = 0; k < long_range.waves.size(); ++k)
            for (int d = 0; d < 3; ++d)
                packed_waves[3 * k + d] = long_range.waves[k].k[d];
        return true;
    }

    void reduce_structure(const Collectives &calls)
    {
        ProfileRange profile("family/structure_communication");
        constexpr std::size_t block = 131072;
        auto &v = long_range.structure;
        for (std::size_t i = 0; i < v.size(); i += block)
            calls.allreduce(v.data() + i, std::min(block, v.size() - i));
    }

    void evaluate_long_range(const Frame &f, const Request &request, const Collectives &calls,
                             Output out)
    {
        ProfileRange profile("family/long_range");
        const auto &root = *model.root;
        const int channels = root.long_range.channels;
        auto download_observables = [&]
        {
            if (request.charges && channels == 1)
            {
                values.download(result.charges.data(), f.owned);
                for (int i = 0; i < f.owned; ++i)
                    result.charges[i] *= root.long_range.parity;
            }
            if (request.latents)
                values.download(result.latents.data(), std::size_t(f.owned) * channels);
        };
        calls.stage(
            [&]
            {
                if (f.periodic != std::array<int, 3>{1, 1, 1})
                    throw std::runtime_error("LES/SOG requires full periodicity");
                values.zero(std::size_t(f.total) * channels);
                Request forward;
                forward.energy = forward.forces = forward.virial = false;
                forward.site_energy = forward.site_virial = false;
                leaf(plan, forward, nullptr, nullptr, values.p);
            });
        if (!request.energies() && !request.derivatives())
        {
            calls.stage(download_observables);
            return;
        }
        long_range_gpu.set_outputs(request.energies(), request.virial || request.site_virial);
        calls.stage(
            [&]
            {
                long_range_gpu.device_atoms(f.owned, f.total, positions.p, values.p, channels);
                prepare_les_grid(root.long_range, f, long_range);
                if (packed_grid(channels))
                {
                    packed_kernels.resize(2 * long_range.waves.size() * channels);
                    self.resize(channels);
                    for (int c = 0; c < channels; ++c)
                        self[c] = les_self(root.long_range, c);
                    for (std::size_t k = 0; k < long_range.waves.size(); ++k)
                        for (int c = 0; c < channels; ++c)
                            les_kernel(root.long_range, long_range.waves[k], c,
                                       packed_kernels[2 * (k * channels + c)],
                                       packed_kernels[2 * (k * channels + c) + 1]);
                    long_range_gpu.channel_waves(long_range.waves.size(), channels,
                                                 packed_waves.data(), packed_kernels.data(),
                                                 self.data());
                }
                long_range_gpu.channel_structure(calls.sum ? long_range.structure.data()
                                                                : nullptr);
            });
        if (calls.sum)
            reduce_structure(calls);
        calls.stage(
            [&]
            {
                long_range_gpu.channel_reciprocal(calls.sum ? long_range.structure.data()
                                                                 : nullptr,
                                                  .5 / cell_volume(f));
            });
        auto lr = long_range_gpu.device_outputs();
        calls.stage(
            [&]
            {
                auto r = leaf(plan, request, nullptr, request.derivatives() ? lr.response : nullptr);
                if (options.precision == MTPGpuPrecision::FP32)
                {
                    auto low = prepare_short(request, f.total);
                    if (f.owned)
                        precision_add<<<(f.total + 127) / 128, 128>>>(f.total, f.owned, low, r);
                    publish_short(low, out, f.total);
                    if (request.energy || request.virial)
                    {
                        sums.reserve(7);
                        precision_totals<<<7, 128>>>(f.owned, f.total, out, sums.p);
                        sums.download(short_sums.data(), 7);
                    }
                }
                else if (f.owned)
                    add_output<<<(f.total + 127) / 128, 128>>>(f.total, f.owned, out, r);
                if (f.owned)
                    add_long_range<<<(f.owned + 127) / 128, 128>>>(f.owned, out, lr);
                download_observables();
                check(gpuGetLastError());
            });
    }

    std::array<double, 7> short_sums{};

    PrecisionOutput<float> prepare_short(const Request &request, int total)
    {
        short_energy.zero(request.energies() ? total : 0);
        short_force.zero(request.forces ? 3ull * total : 0);
        short_virial.zero(request.virial || request.site_virial ? 6ull * total : 0);
        return {request.energies() ? short_energy.p : nullptr,
                request.forces ? short_force.p : nullptr,
                request.virial || request.site_virial ? short_virial.p : nullptr};
    }

    void publish_short(PrecisionOutput<float> low, Output out, int total)
    {
        if (total)
            precision_publish<<<(total + 127) / 128, 128>>>(total, low, out, geometry_error.p);
        check(gpuGetLastError());
        int invalid = 0;
        geometry_error.download(&invalid, 1);
        if (invalid)
            throw std::runtime_error("nonfinite FP32 composite output");
    }

    template <class C, class A, class G>
    void evaluate_precision(Plan &p, const Request &request, PrecisionOutput<A> out,
                            const double *parent = nullptr)
    {
        const auto &n = p.model;
        const int count = geometry.input.total, owned = geometry.input.centers_count;
        if (p.head)
        {
            auto value = leaf(p, request, parent);
            if (count && owned)
                precision_add<<<(count + 127) / 128, 128>>>(count, owned, out, value);
        }
        else if (n.kind == Kind::Sum)
        {
            for (auto &c : p.children)
                evaluate_precision<C, A, G>(*c, request, out, parent);
        }
        else if (n.kind == Kind::ZBL)
        {
            if (owned)
                precision_zbl<C, A, G>
                    <<<(owned + 127) / 128, 128>>>(geometry, p.numbers.p, n.r0, n.r1, parent, out);
        }
        else if (n.kind == Kind::Scale)
        {
            p.weights.zero(std::size_t(count) * p.children.size());
            p.derivatives.zero(std::size_t(count) * p.children.size());
            p.gradient.zero(3ull * geometry.input.edges);
            if (request.derivatives())
                p.raw_energy.reserve(count);
            if (owned)
                precision_weights<C, A, G><<<(owned + 127) / 128, 128>>>(
                    geometry, n.minimum_distance, n.cutoff, n.r0, n.r1, p.children.size(),
                    p.bounds.p, parent, p.weights.p, p.derivatives.p, p.gradient.p);
            auto needed = request;
            needed.site_energy = true;
            for (std::size_t c = 0; c < p.children.size(); ++c)
            {
                auto value = leaf(*p.children[c], needed, p.weights.p + c * count, nullptr, nullptr,
                                  request.derivatives() ? p.raw_energy.p : nullptr);
                if (count && owned)
                    precision_add<<<(count + 127) / 128, 128>>>(count, owned, out, value);
                if (owned && request.derivatives())
                    precision_response<C, A, G><<<(owned + 127) / 128, 128>>>(
                        geometry, p.raw_energy.p, p.derivatives.p + c * count, p.gradient.p, out);
            }
        }
        else
            throw std::runtime_error("unsupported reduced-precision composite");
        check(gpuGetLastError());
    }

    void evaluate(Plan &p, const Request &request, Output out, const double *parent = nullptr)
    {
        const auto &n = p.model;
        int count = geometry.input.total, owned = geometry.input.centers_count;
        if (p.head)
        {
            auto value = leaf(p, request, parent);
            if (count && owned)
                add_output<<<(count + 127) / 128, 128>>>(count, owned, out, value);
        }
        else if (n.kind == Kind::Sum)
        {
            for (auto &c : p.children)
                evaluate(*c, request, out, parent);
        }
        else if (n.kind == Kind::ZBL)
        {
            if (owned)
                zbl<<<(owned + 127) / 128, 128>>>(geometry, p.numbers.p, n.r0, n.r1, parent, out);
        }
        else if (n.kind == Kind::Scale)
        {
            p.weights.zero(std::size_t(count) * p.children.size());
            p.derivatives.zero(std::size_t(count) * p.children.size());
            p.gradient.zero(3ull * geometry.input.edges);
            if (request.derivatives())
                p.raw_energy.reserve(count);
            if (owned)
                scale_weights<<<(owned + 127) / 128, 128>>>(
                    geometry, n.minimum_distance, n.cutoff, n.r0, n.r1, p.children.size(),
                    p.bounds.p, parent, p.weights.p, p.derivatives.p, p.gradient.p);
            auto needed = request;
            needed.site_energy = true;
            // Retain E before weighting in the same forward pass. Dividing
            // w*E by w loses E*dw when smoothstep rounds w to zero inside a
            // narrow transition, and can overflow for a very small weight.
            for (std::size_t c = 0; c < p.children.size(); ++c)
            {
                auto value = leaf(*p.children[c], needed, p.weights.p + c * count, nullptr, nullptr,
                                  request.derivatives() ? p.raw_energy.p : nullptr);
                if (count && owned)
                    add_output<<<(count + 127) / 128, 128>>>(count, owned, out, value);
                if (owned && request.derivatives())
                    scale_response<<<(owned + 127) / 128, 128>>>(
                        geometry, p.raw_energy.p, p.derivatives.p + c * count, p.gradient.p, out);
            }
        }
        else
            throw std::runtime_error("GPU long-range family execution is not available");
        check(gpuGetLastError());
    }
};

GpuExecutor::GpuExecutor(const Model &m, const GpuOptions &o) : model_(m), options_(o)
{
    check(gpuSetDevice(o.device));
    impl_ = std::make_unique<Impl>(m, o);
}

GpuExecutor::~GpuExecutor() = default;

const Result &GpuExecutor::evaluate(const Frame &f, const Request &req, const Collectives &calls)
{
    if (!impl_)
    {
        try
        {
            calls.stage(
                [&]
                {
                    impl_ = std::make_unique<Impl>(model_, options_);
                });
        }
        catch (...)
        {
            impl_.reset();
            throw;
        }
    }
    auto evaluate = [&]() -> const Result &
    {
        auto &s = *impl_;
        auto &g = s.geometry;
        ProfileRange total_profile("family/evaluate");
        const auto &root = *s.model.root;
        const bool has_long_range = root.long_range.kernel != LongRange::Kernel::None;
        calls.stage(
            [&]
            {
                check(gpuSetDevice(s.options.device));
                ProfileRange prepare_profile("family/host_geometry");
                if (f.owned < 0 || f.total < f.owned || f.centers_count != f.owned)
                    throw std::runtime_error("GPU family execution requires all owned centers");
                const bool valid = s.topology_valid;
                s.topology_valid =
                    false; // A failed preparation must not leave a reusable partial cache.
                bool types_changed = !valid || s.host_types.size() != std::size_t(f.total);
                bool tags_changed = !valid || s.host_tags.size() != std::size_t(f.total);
                s.host_types.resize(f.total);
                s.host_positions.resize(3ull * f.total);
                s.host_tags.resize(f.total);
                for (int i = 0; i < f.total; ++i)
                {
                    const int type = f.mapping[f.types[i]];
                    if (type < 0 || type >= s.model.root->species_count)
                        throw std::runtime_error("invalid GPU family atom type");
                    types_changed |= s.host_types[i] != type;
                    s.host_types[i] = type;
                    const long long tag = f.tags ? f.tags[i] : i;
                    tags_changed |= s.host_tags[i] != tag;
                    s.host_tags[i] = tag;
                    for (int d = 0; d < 3; ++d)
                    {
                        double x = f.positions[i][d];
                        if (!std::isfinite(x))
                            throw std::runtime_error("nonfinite atom position");
                        s.host_positions[3 * i + d] = x;
                    }
                }
                bool topology_changed = !valid || !f.reuse_topology || tags_changed ||
                                        s.host_centers.size() != std::size_t(f.owned);
                s.host_centers.resize(f.owned);
                s.host_offsets.resize(std::size_t(f.owned) + 1);
                s.host_offsets[0] = 0;
                for (int c = 0; c < f.owned; ++c)
                {
                    int i = f.centers[c];
                    if (i < 0 || i >= f.owned || f.counts[i] < 0 ||
                        f.counts[i] > INT32_MAX - s.host_offsets[c])
                        throw std::runtime_error("invalid GPU family topology");
                    const int end = s.host_offsets[c] + f.counts[i];
                    topology_changed |= s.host_centers[c] != i || s.host_offsets[c + 1] != end;
                    s.host_centers[c] = i;
                    s.host_offsets[c + 1] = end;
                }
                const int edges = s.host_offsets.back();
                s.host_neighbors.resize(edges);
                if (s.budget.limit && (f.owned > s.budget_owned || f.total > s.budget_total ||
                                       edges > s.budget_edges))
                {
                    s.budget_distributed = false;
                    s.budget_owned = std::max(s.budget_owned, f.owned);
                    s.budget_total = std::max(s.budget_total, f.total);
                    s.budget_edges = std::max(s.budget_edges, edges);
                }
                if (topology_changed)
                    for (int c = 0; c < f.owned; ++c)
                    {
                        int i = f.centers[c];
                        for (int e = s.host_offsets[c]; e < s.host_offsets[c + 1]; ++e)
                        {
                            int j =
                                f.neighbors[i][e - s.host_offsets[c]] & mlip_neighbor_index_mask;
                            if (j < 0 || j >= f.total)
                                throw std::runtime_error("invalid GPU family neighbor");
                            s.host_neighbors[e] = j;
                        }
                    }
                if (f.neighbor_displacements)
                {
                    s.host_vectors.resize(3ull * edges);
                    for (int c = 0; c < f.owned; ++c)
                    {
                        const int begin = s.host_offsets[c], count = s.host_offsets[c + 1] - begin;
                        if (count)
                            std::copy_n(f.neighbor_displacements[f.centers[c]], 3ull * count,
                                        s.host_vectors.data() + 3ull * begin);
                    }
                }
                prepare_profile.finish();
                ProfileRange upload_profile("family/input_upload");
                if (topology_changed)
                {
                    s.centers.upload(s.host_centers.data(), f.owned);
                    s.offsets.upload(s.host_offsets.data(), f.owned + 1);
                    s.neighbors.upload(s.host_neighbors.data(), edges);
                    ++s.topology_upload_count;
                }
                if (types_changed)
                    s.types.upload(s.host_types.data(), f.total);
                if (tags_changed)
                    s.tags.upload(s.host_tags.data(), f.total);
                s.positions.upload(s.host_positions.data(), 3ull * f.total);
                s.vectors.reserve(3ull * edges);
                s.distances.reserve(edges);
                if (f.neighbor_displacements)
                    s.vectors.upload(s.host_vectors.data(), 3ull * edges);
                g = {{s.centers.p, s.offsets.p, s.neighbors.p, s.types.p, s.positions.p,
                      f.neighbor_displacements ? s.vectors.p : nullptr, f.owned, f.total, edges},
                     s.tags.p,
                     s.vectors.p,
                     s.distances.p,
                     f.owned};
                upload_profile.finish();
                ProfileRange geometry_profile("family/device_geometry");
                s.geometry_error.zero(1);
                if (f.owned)
                    prepare_geometry<<<f.owned, 128>>>(
                        g.input, s.vectors.p, s.distances.p, s.geometry_error.p,
                        s.options.precision == MTPGpuPrecision::FP32);
                check(gpuGetLastError());
                int invalid = 0;
                s.geometry_error.download(&invalid, 1);
                if (invalid)
                    throw std::runtime_error(
                        "overlapping atoms or nonfinite displacement in GPU family neighborhood");
                // Every child consumes the same vectors, including explicit displacements.
                g.input.neighbor_vectors = s.vectors.p;
                g.input.explicit_neighbor_vectors = f.neighbor_displacements != nullptr;
                s.topology_valid = true;
                geometry_profile.finish();
                for (auto &graph : s.plan.graphs)
                {
                    graph.moments = {};
                    graph.owner = nullptr;
                }
                s.base = {};
                s.base.device_input = &g.input;
                s.base.centers = f.centers;
                s.base.offsets = s.host_offsets.data();
                s.base.neighbors = s.host_neighbors.data();
                s.base.center_count = f.owned;
                s.base.nlocal = f.owned;
                s.base.ntotal = f.total;
                s.base.type = s.host_types.data();
                s.base.x = s.host_positions.data();
                s.base.copy_outputs_to_host = false;
                s.base.copy_forces_to_host = false;
                s.base.inference_only = true;
                s.base.accumulate_force = false;
                s.base.basic_tile = s.options.basic_tile;
                s.base.neighbor_lanes = s.options.neighbor_lanes;
                s.base.basic_lanes = s.options.basic_lanes;
                s.base.propagate_threads = s.options.propagate_threads;
                s.base.force_kernel = s.options.force_kernel;
                s.base.deterministic_reduction = s.options.deterministic;
                s.energy.zero(req.energies() ? f.total : 0);
                s.force.zero(req.forces ? 3ull * f.total : 0);
                s.virial.zero(req.virial || req.site_virial ? 6ull * f.total : 0);
                s.result.reset(f.total, root.long_range.channels, req);
            });
        Output out{req.energies() ? s.energy.p : nullptr, req.forces ? s.force.p : nullptr,
                   req.virial || req.site_virial ? s.virial.p : nullptr};
        if (has_long_range)
            s.evaluate_long_range(f, req, calls, out);
        else
            calls.stage(
                [&]
                {
                    if (s.options.precision == MTPGpuPrecision::MixedCompute)
                        s.evaluate_precision<float, double, double>(s.plan, req,
                                                                    {out.e, out.f, out.w});
                    else if (s.options.precision == MTPGpuPrecision::FP32)
                    {
                        auto low = s.prepare_short(req, f.total);
                        s.evaluate_precision<float, float, float>(s.plan, req, low);
                        s.publish_short(low, out, f.total);
                    }
                    else
                        s.evaluate(s.plan, req, out);
                });
        calls.stage(
            [&]
            {
                ProfileRange output_profile("family/output_reduce_download");
                if (req.energy || req.virial)
                {
                    s.sums.reserve(7);
                    if (s.options.precision == MTPGpuPrecision::FP32 && has_long_range)
                    {
                        const auto lr = s.long_range_gpu.device_outputs();
                        Output electrostatic{out.e ? lr.energy : nullptr, nullptr,
                                             out.w ? lr.virial : nullptr};
                        totals<<<7, 128>>>(f.owned, f.owned, electrostatic, s.sums.p);
                    }
                    else if (s.options.precision == MTPGpuPrecision::FP32)
                        precision_totals<<<7, 128>>>(f.owned, f.total, out, s.sums.p);
                    else
                        totals<<<7, 128>>>(f.owned, f.total, out, s.sums.p);
                    check(gpuGetLastError());
                    double values[7];
                    s.sums.download(values, 7);
                    if (s.options.precision == MTPGpuPrecision::FP32 && has_long_range)
                        for (int d = 0; d < 7; ++d)
                            values[d] += s.short_sums[d];
                    s.result.energy = req.energy ? values[0] : 0.;
                    if (req.virial)
                        std::copy_n(values + 1, 6, s.result.virial.begin());
                }
                if (req.forces)
                    s.force.download(s.result.forces.data(), 3ull * f.total);
                if (req.site_energy)
                    s.energy.download(s.result.site_energy.data(), f.total);
                if (req.site_virial)
                    s.virial.download(s.result.site_virial.data(), 6ull * f.total);
                if (fp32_compute(s.options.precision))
                {
                    // Composite arithmetic and the final FP64 long-range merge can
                    // overflow independently of the descriptor kernels' device guard.
                    const auto finite = [](const auto &values)
                    {
                        return std::all_of(values.begin(), values.end(),
                                           [](double v)
                                           {
                                               return std::isfinite(v);
                                           });
                    };
                    if (!std::isfinite(s.result.energy) || !finite(s.result.virial) ||
                        !finite(s.result.forces) || !finite(s.result.site_energy) ||
                        !finite(s.result.site_virial) || !finite(s.result.charges) ||
                        !finite(s.result.latents))
                        throw std::runtime_error(
                            "nonfinite reduced-precision composite or long-range result");
                }
                if (s.budget.limit && !s.budget_distributed)
                {
                    // The conservative first pass materializes all child and
                    // long-range buffers. Divide only the remaining aggregate budget,
                    // rather than letting the first head consume later heads' storage.
                    const auto used = s.bytes();
                    if (used <= s.budget.limit)
                    {
                        const int maximum = s.options.centers_per_chunk > 0
                                                ? std::min(f.owned, s.options.centers_per_chunk)
                                                : f.owned;
                        s.plan.distribute_budget(s.budget.limit - used, std::max(1, maximum),
                                                 f.owned);
                    }
                    s.budget_distributed = true;
                }
            });
        return s.result;
    };
    try
    {
        return evaluate();
    }
    catch (const std::exception &error)
    {
        if (!impl_->options.memory_budget_bytes)
            throw;
        const std::string message = error.what();
        double budget_failure = message.find("memory_budget_bytes") != std::string::npos ||
                                        message.find("memory budget") != std::string::npos
                                    ? 1.
                                    : 0.;
        // stage() has already made the failure collective. Its remote-rank
        // message may be generic, so agree on a retry before any rank resumes.
        calls.allreduce(&budget_failure, 1);
        if (!budget_failure)
            throw;
        try
        {
            calls.stage(
                [&]
                {
                    const Model &model = impl_->model;
                    const auto options = impl_->options;
                    retired_growth_events_ +=
                        impl_->budget.growth_calls + impl_->plan.growth_events();
                    impl_.reset();
                    impl_ = std::make_unique<Impl>(model, options);
                });
        }
        catch (...)
        {
            impl_.reset();
            throw;
        }
        // Changed capacity, output flags or reciprocal grids may invalidate
        // the split. Rebuild once with one center, then retune to the new fixed
        // storage. A budget unable to fit that minimum remains an error.
        return evaluate();
    }
}

GpuMemoryStats GpuExecutor::memory_stats() const
{
    GpuMemoryStats s;
    if (!impl_)
        return s;
    const auto &i = *impl_;
    i.plan.memory_stats(s);
    s.geometry += i.positions.bytes() + i.vectors.bytes() + i.distances.bytes();
    s.topology += i.centers.bytes() + i.offsets.bytes() + i.neighbors.bytes() + i.types.bytes() +
                  i.tags.bytes();
    s.outputs += i.energy.bytes() + i.force.bytes() + i.virial.bytes() + i.sums.bytes() +
                 i.values.bytes() + i.short_energy.bytes() + i.short_force.bytes() +
                 i.short_virial.bytes() + i.geometry_error.bytes();
    s.long_range = i.long_range_gpu.allocated_bytes();
    s.total = i.bytes();
    return s;
}

std::size_t GpuExecutor::allocated_device_bytes() const
{
    return impl_ ? impl_->bytes() : 0;
}

std::size_t GpuExecutor::topology_uploads() const
{
    return impl_ ? impl_->topology_upload_count : 0;
}

std::size_t GpuExecutor::moment_reuses() const
{
    return impl_ ? impl_->plan.moment_reuses() : 0;
}

std::size_t GpuExecutor::device_growth_events() const
{
    return retired_growth_events_ +
           (impl_ ? impl_->budget.growth_calls + impl_->plan.growth_events() : 0);
}

int GpuExecutor::minimum_centers_per_chunk() const
{
    const int size = impl_ ? impl_->plan.minimum_chunk() : 0;
    return size == INT32_MAX ? 0 : size;
}
} // namespace MLIPCore::Family
