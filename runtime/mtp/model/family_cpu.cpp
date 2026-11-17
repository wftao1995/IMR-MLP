#include "family_cpu.h"
#include "long_range.h"
#include <algorithm>
#include <cmath>
#include <exception>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace MLIPCore::Family
{
namespace
{
void zero(std::vector<double> &a, std::size_t n)
{
    a.resize(n);
    std::fill(a.begin(), a.end(), 0.);
}

void smooth(double a, double b, double x, double &v, double &d)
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
    const double t = (x - a) / (b - a);
    v = t * t * t * (10. + t * (-15. + 6. * t));
    d = 30. * t * t * (1. - t) * (1. - t) / (b - a);
}

bool tie_less(const Frame &f, int a, int b)
{
    if (b < 0)
        return true;
    if (f.tags && f.tags[a] != f.tags[b])
        return f.tags[a] < f.tags[b];
    for (int d = 0; d < 3; ++d)
        if (f.positions[a][d] != f.positions[b][d])
            return f.positions[a][d] < f.positions[b][d];
    return a < b;
}

struct SitePlan
{
    struct Graph
    {
        const mlip *model;
        const double *moments = nullptr;
    };

    const Node &model;
    std::shared_ptr<const Cpu::Executor> executor;
    std::unique_ptr<Cpu::Workspace> workspace;
    std::vector<std::unique_ptr<SitePlan>> children;
    std::vector<int> geometry_indices, geometry_species;
    std::vector<std::array<double, 3>> geometry_vectors;
    std::vector<double> geometry_squared, geometry_distances;
    Cpu::NeighborhoodView geometry;
    std::vector<Graph> graphs;
    Graph *graph = nullptr;
    int shared_graphs = 0;

    const Cpu::NeighborhoodView *prepare(const Frame &f, int i)
    {
        for (auto &g : graphs)
            g.moments = nullptr;
        for (int e = 0; e < f.counts[i]; ++e)
        {
            int j = f.neighbors[i][e] & mlip_neighbor_index_mask;
            if (j < 0 || j >= f.total)
                throw std::runtime_error("invalid family neighbor index");
            geometry_indices[e] = j;
            geometry_species[e] = f.mapping[f.types[j]];
            double squared = 0.;
            for (int d = 0; d < 3; ++d)
            {
                double r = f.neighbor_displacements ? f.neighbor_displacements[i][3 * e + d]
                                                    : f.positions[j][d] - f.positions[i][d];
                geometry_vectors[e][d] = r;
                squared += r * r;
            }
            if (!(squared > 0.) || !std::isfinite(squared))
                throw std::runtime_error("invalid family neighbor geometry");
            geometry_squared[e] = squared;
            geometry_distances[e] = std::sqrt(squared);
        }
        geometry = {geometry_indices.data(), geometry_species.data(), geometry_vectors.data(),
                    geometry_squared.data(), geometry_distances.data()};
        return &geometry;
    }

    explicit SitePlan(const Node &n, const SitePlan *compiled = nullptr) : model(n)
    {
        if (n.mtp)
        {
            executor =
                compiled ? compiled->executor : std::make_shared<const Cpu::Executor>(*n.mtp);
            workspace = std::make_unique<Cpu::Workspace>(*n.mtp);
        }
        for (std::size_t i = 0; i < n.children.size(); ++i)
            children.push_back(std::make_unique<SitePlan>(
                *n.children[i], compiled ? compiled->children[i].get() : nullptr));
    }

    void leaves(std::vector<SitePlan *> &out)
    {
        if (executor)
            out.push_back(this);
        for (auto &child : children)
            child->leaves(out);
    }

    void link_graphs()
    {
        std::vector<SitePlan *> all;
        leaves(all);
        graphs.reserve(all.size());
        for (auto *leaf : all)
        {
            auto found = std::find_if(graphs.begin(), graphs.end(),
                                      [&](const Graph &g)
                                      {
                                          return same_moment_graph(*g.model, *leaf->model.mtp);
                                      });
            if (found == graphs.end())
            {
                graphs.push_back({leaf->model.mtp.get(), nullptr});
                leaf->graph = &graphs.back();
            }
            else
            {
                leaf->graph = &*found;
                ++shared_graphs;
            }
        }
    }

    std::size_t bytes(bool include_executor) const
    {
        std::size_t bytes =
            sizeof(SitePlan) + graphs.capacity() * sizeof(Graph) +
            children.capacity() * sizeof(children[0]) +
            (geometry_indices.capacity() + geometry_species.capacity()) * sizeof(int) +
            geometry_vectors.capacity() * sizeof(geometry_vectors[0]) +
            (geometry_squared.capacity() + geometry_distances.capacity()) * sizeof(double);
        if (workspace)
            bytes += workspace->allocated_bytes();
        if (executor && include_executor)
            bytes += executor->allocated_bytes();
        for (const auto &child : children)
            bytes += child->bytes(include_executor);
        return bytes;
    }

    void reserve(std::size_t neighbors, Cpu::DerivativeMode mode, bool prepare_geometry = true)
    {
        if (prepare_geometry)
        {
            geometry_indices.resize(neighbors);
            geometry_species.resize(neighbors);
            geometry_vectors.resize(neighbors);
            geometry_squared.resize(neighbors);
            geometry_distances.resize(neighbors);
        }
        if (workspace)
            workspace->reserve(*model.mtp, neighbors, mode);
        for (auto &c : children)
            c->reserve(neighbors, mode, false);
    }

    double site(const Frame &f, int i, bool energy, bool derivatives, double weight, Result &out,
                const Request &req, const double *response = nullptr,
                const Cpu::NeighborhoodView *prepared = nullptr, const double *moments = nullptr)
    {
        if (!prepared)
            prepared = prepare(f, i);
        const auto &n = model;
        if (executor)
        {
            const auto &lr = n.long_range;
            if (!moments && graph)
                moments = graph->moments;
            const double e = executor->evaluate_site(
                i, f.counts[i], f.neighbors[i], f.types, f.positions, f.mapping, energy,
                derivatives, *workspace, weight, response, lr.moments.data(), lr.channels, prepared,
                moments);
            if (graph)
                graph->moments = workspace->moments();
            if (derivatives)
                for (int edge = 0; edge < workspace->edge_count(); ++edge)
                    out.edge(i, workspace->neighbor(edge), workspace->displacement(edge),
                             workspace->gradient(edge), req);
            return e;
        }
        if (n.kind == Kind::Sum)
        {
            double e = 0;
            for (auto &c : children)
                e += c->site(f, i, energy, derivatives, weight, out, req, nullptr, prepared);
            return e;
        }
        if (n.kind == Kind::Scale)
        {
            double feature = n.minimum_distance ? std::numeric_limits<double>::infinity() : 0.;
            int nearest = -1;
            for (int k = 0; k < f.counts[i]; ++k)
            {
                int j = prepared->indices[k];
                const double *r = prepared->displacements[k].data();
                double distance = prepared->distances[k];
                if (distance >= n.cutoff)
                    continue;
                if (n.minimum_distance)
                {
                    if (distance < feature || (distance == feature && tie_less(f, j, nearest)))
                    {
                        feature = distance;
                        nearest = j;
                    }
                }
                else
                {
                    double v, d;
                    smooth(n.r0, n.r1, distance, v, d);
                    feature += 1. - v;
                }
            }
            double prefix = 1., dprefix = 0., e = 0., response_feature = 0.;
            for (std::size_t k = 0; k < children.size(); ++k)
            {
                double value = 0., derivative = 0.;
                if (k < n.boundaries.size())
                    smooth(n.boundaries[k][0], n.boundaries[k][1], feature, value, derivative);
                const double w = prefix * (1. - value),
                             dw = dprefix * (1. - value) - prefix * derivative;
                dprefix = dprefix * value + prefix * derivative;
                prefix *= value;
                // Preserve E before weighting, including when w*E underflows
                // or smoothstep rounds w to zero inside the transition.
                if (w != 0. || dw != 0.)
                {
                    e += children[k]->site(f, i, true, derivatives && w != 0., weight * w, out, req,
                                           nullptr, prepared);
                    response_feature += weight * dw * children[k]->workspace->unweighted_energy();
                }
            }
            if (derivatives && response_feature != 0.)
                for (int k = 0; k < f.counts[i]; ++k)
                {
                    int j = prepared->indices[k];
                    const double *r = prepared->displacements[k].data();
                    double distance = prepared->distances[k];
                    if (distance >= n.cutoff)
                        continue;
                    double derivative = 0.;
                    if (n.minimum_distance)
                    {
                        if (j != nearest)
                            continue;
                        derivative = 1.;
                    }
                    else
                    {
                        double value;
                        smooth(n.r0, n.r1, distance, value, derivative);
                        derivative = -derivative;
                    }
                    double g[3];
                    for (int d = 0; d < 3; ++d)
                        g[d] = response_feature * derivative * r[d] / distance;
                    out.edge(i, j, r, g, req);
                }
            return energy ? e : 0.;
        }
        if (n.kind == Kind::ZBL)
        {
            const double zi = n.atomic_numbers[f.mapping[f.types[i]]];
            double energy_value = 0.;
            constexpr double cs[] = {.18175, .50986, .28022, .02817},
                             ps[] = {-3.19980, -.94229, -.40290, -.20162};
            for (int k = 0; k < f.counts[i]; ++k)
            {
                int j = prepared->indices[k];
                const double *r = prepared->displacements[k].data();
                double d = prepared->distances[k];
                if (d >= n.r1)
                    continue;
                const double zj = n.atomic_numbers[f.mapping[f.types[j]]],
                             a = .46850 / (std::pow(zi, .23) + std::pow(zj, .23));
                double v = 0., dv = 0.;
                for (int t = 0; t < 4; ++t)
                {
                    const double x = cs[t] * std::exp(ps[t] * d / a);
                    v += x;
                    dv += x * ps[t] / a;
                }
                const double prefactor = .5 * weight * 14.3997 * zi * zj;
                double s = 1., ds = 0.;
                if (d > n.r0)
                {
                    double x = (d - n.r0) / (n.r1 - n.r0);
                    s = 1. - x * x * (3. - 2. * x);
                    ds = -6. * x * (1. - x) / (n.r1 - n.r0);
                }
                if (energy)
                    energy_value += prefactor * v * s / d;
                if (derivatives)
                {
                    double g[3], factor = prefactor * ((dv / d - v / (d * d)) * s + v / d * ds) / d;
                    for (int axis = 0; axis < 3; ++axis)
                        g[axis] = factor * r[axis];
                    out.edge(i, j, r, g, req);
                }
            }
            return energy_value;
        }
        throw std::runtime_error("standalone site evaluation needs a short-range model");
    }

    Result scratch;
    const Request empty_request{false, false, false, false, false, false, false};
};
}

void Result::reset(int total, int channels, const Request &r)
{
    energy = 0;
    virial.fill(0);
    zero(forces, r.forces ? 3ull * total : 0);
    zero(site_energy, r.site_energy ? total : 0);
    zero(site_virial, r.site_virial ? 6ull * total : 0);
    zero(charges, r.charges ? total : 0);
    zero(latents, r.latents ? std::size_t(total) * channels : 0);
}

void Result::edge(int i, int j, const double *r, const double *g, const Request &req)
{
    if (req.forces)
        for (int d = 0; d < 3; ++d)
        {
            forces[3 * i + d] += g[d];
            forces[3 * j + d] -= g[d];
        }
    if (req.virial || req.site_virial)
    {
        const double w[6] = {-r[0] * g[0],
                             -r[1] * g[1],
                             -r[2] * g[2],
                             -.5 * (r[0] * g[1] + r[1] * g[0]),
                             -.5 * (r[0] * g[2] + r[2] * g[0]),
                             -.5 * (r[1] * g[2] + r[2] * g[1])};
        for (int d = 0; d < 6; ++d)
        {
            if (req.virial)
                virial[d] += w[d];
            if (req.site_virial)
            {
                site_virial[6 * i + d] += .5 * w[d];
                site_virial[6 * j + d] += .5 * w[d];
            }
        }
    }
}

struct CpuExecutor::Impl
{
    const Model &model;
    CpuOptions options;
    bool low_memory = false;
    std::size_t model_storage = 0;
    std::vector<std::unique_ptr<SitePlan>> plans;
    std::vector<Result> partial;
    Result result;
    LongRangeWorkspace long_range;
    std::vector<double> values, moments;
    int moment_count = 0, cache_attempt_owned = -1;

    explicit Impl(const Model &m, int threads, const CpuOptions &o, bool low = false)
        : model(m), options(o), low_memory(low), model_storage(model_bytes(m))
    {
        if (threads < 1)
            throw std::invalid_argument("standalone thread count must be positive");
#ifndef _OPENMP
        if (threads != 1)
            throw std::invalid_argument("standalone runtime was built without OpenMP");
#endif
        long_range.threads = threads;
        if (low_memory)
            long_range.phases.budget_bytes = 0;
        for (int t = 0; t < threads; ++t)
        {
            plans.push_back(std::make_unique<SitePlan>(*m.root, t ? plans.front().get() : nullptr));
            plans.back()->link_graphs();
        }
        partial.resize(threads);
        const auto &root = *m.root;
        if (root.long_range.kernel != LongRange::Kernel::None)
            moment_count = root.mtp->alpha_moments_count;
    }

    std::size_t bytes() const
    {
        auto result_bytes = [](const Result &r)
        {
            return sizeof(Result) +
                   (r.forces.capacity() + r.site_energy.capacity() + r.site_virial.capacity() +
                    r.charges.capacity() + r.latents.capacity()) *
                       sizeof(double);
        };
        std::size_t bytes = sizeof(Impl) + model_storage + plans.capacity() * sizeof(plans[0]) +
                            partial.capacity() * sizeof(Result) +
                            (values.capacity() + moments.capacity()) * sizeof(double) +
                            result_bytes(result) - sizeof(Result) + long_range.allocated_bytes() -
                            sizeof(LongRangeWorkspace);
        for (std::size_t i = 0; i < plans.size(); ++i)
            bytes += plans[i]->bytes(i == 0);
        for (const auto &r : partial)
            bytes += result_bytes(r) - sizeof(Result);
        return bytes;
    }

    void check_budget() const
    {
        if (options.memory_budget_bytes && bytes() > options.memory_budget_bytes)
            throw std::runtime_error(
                "standalone CPU memory budget cannot hold model and working storage");
    }

    void plan_cache(int owned)
    {
        if (cache_attempt_owned == owned)
            return;
        cache_attempt_owned = owned;
        if (!options.cache_moments || !moment_count || owned == 0)
            return;
        const auto count = std::size_t(owned) * moment_count;
        const auto limit =
            options.memory_budget_bytes ? options.memory_budget_bytes : 128ull * 1024 * 1024;
        const auto fixed = bytes() - moments.capacity() * sizeof(double);
        if (fixed >= limit || count > (limit - fixed) / sizeof(double))
        {
            if (!moments.empty())
                std::vector<double>().swap(moments);
        }
        else if (moments.size() < count)
        {
            // Exact capacity avoids vector growth consuming another head's budget.
            std::vector<double> next(count);
            moments.swap(next);
        }
    }
};

CpuExecutor::CpuExecutor(const Model &m, int threads, const CpuOptions &o)
    : model_(m), threads_(threads), options_(o), impl_(new Impl(m, threads, o))
{
}

CpuExecutor::~CpuExecutor() = default;

const Result &CpuExecutor::evaluate(const Frame &f, const Request &req, const Collectives &calls,
                                    Cpu::DerivativeMode mode)
{
    if (!impl_)
    {
        try
        {
            calls.stage(
                [&]
                {
                    impl_ = std::make_unique<Impl>(model_, threads_, options_, true);
                });
        }
        catch (...)
        {
            impl_.reset();
            throw;
        }
    }
    try
    {
        return evaluate_once(f, req, calls, mode);
    }
    catch (const std::exception &e)
    {
        if (!impl_->options.memory_budget_bytes)
            throw;
        double budget_failure =
            std::string(e.what()).find("CPU memory budget") != std::string::npos;
        calls.allreduce(&budget_failure, 1);
        if (!budget_failure || impl_->low_memory)
            throw;
        // All ranks take the same retry. Releasing before rebuilding bounds
        // retained capacities and avoids allocation oscillation on later calls.
        impl_.reset();
        try
        {
            calls.stage(
                [&]
                {
                    impl_ = std::make_unique<Impl>(model_, threads_, options_, true);
                });
        }
        catch (...)
        {
            impl_.reset();
            throw;
        }
        return evaluate_once(f, req, calls, mode);
    }
}

const Result &CpuExecutor::evaluate_once(const Frame &f, const Request &req,
                                         const Collectives &calls, Cpu::DerivativeMode mode)
{
    auto &s = *impl_;
    const auto &root = *s.model.root;
    if (s.low_memory)
        mode = Cpu::DerivativeMode::Recompute;
    const bool long_range = root.long_range.kernel != LongRange::Kernel::None;
    const int channels = root.long_range.channels;
    calls.stage(
        [&]
        {
            if (f.owned < 0 || f.total < f.owned || f.centers_count != f.owned)
                throw std::runtime_error("standalone requires all owned centers");
            std::size_t maximum = 0;
            for (int k = 0; k < f.centers_count; ++k)
            {
                int i = f.centers[k];
                if (i < 0 || i >= f.owned || f.counts[i] < 0)
                    throw std::runtime_error("invalid owned center");
                maximum = std::max(maximum, std::size_t(f.counts[i]));
            }
            for (auto &p : s.plans)
                p->reserve(maximum, mode);
            s.result.reset(f.total, channels, req);
            for (auto &r : s.partial)
                r.reset(f.total, 0, req);
            if (long_range)
                zero(s.values, std::size_t(f.total) * channels);
            s.check_budget();
        });
    auto parallel = [&](auto &&operation, bool finish = false)
    {
        std::exception_ptr failure;
#pragma omp parallel num_threads(static_cast<int>(s.plans.size()))
        {
            int thread = 0;
#ifdef _OPENMP
            thread = omp_get_thread_num();
#endif
#pragma omp for schedule(static)
            for (int k = 0; k < f.centers_count; ++k)
            {
                try
                {
                    operation(f.centers[k], *s.plans[thread], s.partial[thread]);
                }
                catch (...)
                {
#pragma omp critical(standalone_cpu_error)
                    {
                        if (!failure)
                            failure = std::current_exception();
                    }
                }
            }
        }
        calls.stage(
            [&]
            {
                if (failure)
                    std::rethrow_exception(failure);
                if (finish)
                {
                    s.plan_cache(f.owned);
                    s.check_budget();
                }
            });
    };
    bool cached =
        long_range && s.moment_count && s.moments.size() >= std::size_t(f.owned) * s.moment_count;
    if (long_range)
    {
        parallel(
            [&](int i, SitePlan &p, Result &out)
            {
                p.site(f, i, false, false, 1., out, req);
                p.executor->project(
                    f.mapping[f.types[i]], channels, root.long_range.species.data(),
                    root.long_range.moments.data(), &s.values[i * channels], *p.workspace);
                if (cached)
                    std::copy_n(p.workspace->moments(), s.moment_count,
                                s.moments.data() + std::size_t(i) * s.moment_count);
            });
        if (req.charges && channels == 1)
            for (int i = 0; i < f.owned; ++i)
                s.result.charges[i] = root.long_range.parity * s.values[i];
        if (req.latents)
            std::copy_n(s.values.data(), std::size_t(f.owned) * channels, s.result.latents.data());
        // Charge and latent observables use the short-range forward projection.
        if (!req.energies() && !req.derivatives())
        {
            calls.stage(
                [&]
                {
                    if (f.periodic != std::array<int, 3>{1, 1, 1})
                        throw std::runtime_error(
                            "unsupported periodicity for standalone long-range model");
                    for (int i = 0; i < f.total; ++i)
                        for (int d = 0; d < 3; ++d)
                            if (!std::isfinite(f.positions[i][d]))
                                throw std::runtime_error("nonfinite atom coordinates");
                });
            return s.result;
        }
        evaluate_les(root.long_range, f, s.values.data(), calls, req, s.result, s.long_range);
        if (s.options.memory_budget_bytes)
            calls.stage(
                [&]
                {
                    if (s.options.memory_budget_bytes &&
                        s.bytes() > s.options.memory_budget_bytes && !s.moments.empty())
                    {
                        std::vector<double>().swap(s.moments);
                        cached = false;
                    }
                    s.check_budget();
                });
    }
    parallel(
        [&](int i, SitePlan &p, Result &out)
        {
            out.site(i,
                     p.site(f, i, req.energies(), req.derivatives(), 1., out, req,
                            long_range ? &s.long_range.response[i * channels] : nullptr, nullptr,
                            cached ? s.moments.data() + std::size_t(i) * s.moment_count : nullptr),
                     req);
        },
        true);
    auto add = [](std::vector<double> &to, const std::vector<double> &from)
    {
        for (std::size_t i = 0; i < to.size(); ++i)
            to[i] += from[i];
    };
    for (const auto &part : s.partial)
    {
        s.result.energy += part.energy;
        for (int d = 0; d < 6; ++d)
            s.result.virial[d] += part.virial[d];
        add(s.result.forces, part.forces);
        add(s.result.site_energy, part.site_energy);
        add(s.result.site_virial, part.site_virial);
    }
    return s.result;
}

std::size_t CpuExecutor::allocated_bytes() const
{
    return impl_ ? impl_->bytes() : 0;
}

int CpuExecutor::cached_moment_atoms() const
{
    return impl_ && impl_->moment_count ? impl_->moments.size() / impl_->moment_count : 0;
}

int CpuExecutor::shared_moment_graphs() const
{
    return impl_ ? impl_->plans.front()->shared_graphs : 0;
}
} // namespace MLIPCore::Family
