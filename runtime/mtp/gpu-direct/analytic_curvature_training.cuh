// Included inside the GPU core's anonymous namespace after radial helpers.
// Each center owns its four-channel graph; parameter tiles reuse the graph
// and recompute edge-local radial values instead of retaining edge Jacobians.
using CurvatureJet = Potentials::MTPDirectional::Jet;

__device__ bool curvature_edge(DevicePotential pot, int i, int edge, const int *neighbors,
                               const double *vectors, const int *types, const double *positions,
                               const double *v, const double *u, double *r, double *dv, double *du,
                               double &radius, int &pair)
{
    const int j = neighbors[edge];
    radius = 0.;
    for (int a = 0; a < 3; ++a)
    {
        r[a] =
            vectors ? vectors[3 * size_t(edge) + a] : positions[3 * j + a] - positions[3 * i + a];
        dv[a] = v[3 * j + a] - v[3 * i + a];
        du[a] = u[3 * j + a] - u[3 * i + a];
        radius += r[a] * r[a];
    }
    radius = sqrt(radius);
    pair = pot.spmap[types[i]] * pot.species_count + pot.spmap[types[j]];
    const auto *b = pot.pair_radial_basis_count ? pot.pair_radial_bases + pair : nullptr;
    const int kind = b ? b->rb_type : pot.rb_type;
    const bool below =
        b && radius < b->min_dist &&
        (kind == int(RadialBasis::ChebyshevPoly4) || kind == int(RadialBasis::ChebyshevPoly5) ||
         kind == int(RadialBasis::ChebyshevConfigurable));
    return radius > 0. && radius <= (b ? b->max_dist : pot.cutoff) && !below;
}

// Ordered training mode must also order the coordinate scatter: ordering only
// the graph and parameter reductions leaves u dependent on atomic-add order.
// One thread streams a bounded center chunk, including repeated periodic images.
__global__ void curvature_ordered_product_kernel(DevicePotential pot, int count, const int *centers,
                                                 const int *offsets, const int *neighbors,
                                                 const double *vectors, const int *types,
                                                 const double *positions, const double *direction,
                                                 const double *adjoints,
                                                 const double *adjoint_tangent, double *output)
{
    extern __shared__ double radial[];
    double *rv = radial, *rd = rv + pot.rb_size, *rdd = rd + pot.rb_size;
    for (int c = 0; c < count; ++c)
    {
        const int i = centers[c];
        const size_t base = size_t(c) * pot.alpha_moments_count;
        double center_sum[3] = {};
        for (int edge = offsets[c]; edge < offsets[c + 1]; ++edge)
        {
            const int j = neighbors[edge];
            double r[3], dv[3], unused[3], radius;
            int pair;
            if (j == i || !curvature_edge(pot, i, edge, neighbors, vectors, types, positions,
                                          direction, direction, r, dv, unused, radius, pair))
                continue;
            rb_calc_second(pot, pair, radius, rv, rd, rdd);
            double sum[3] = {};
            for (int k = 0; k < pot.alpha_index_basic_count; ++k)
            {
                const size_t parameter =
                    (size_t(pair) * pot.radial_func_count + pot.basic_mu[k]) * pot.rb_size;
                double f = 0., df = 0., ddf = 0.;
                for (int xi = 0; xi < pot.rb_size; ++xi)
                {
                    const double coefficient = pot.radial_coeffs[parameter + xi];
                    f += coefficient * rv[xi];
                    df += coefficient * rd[xi];
                    ddf += coefficient * rdd[xi];
                }
                double value, gradient[3], product[3];
                analytic_basic(pot, k, r, dv, 1. / radius, f, df, ddf, value, gradient, product);
                for (int axis = 0; axis < 3; ++axis)
                    sum[axis] += adjoint_tangent[base + k] * gradient[axis] +
                                 adjoints[base + k] * product[axis];
            }
            for (int axis = 0; axis < 3; ++axis)
            {
                output[3 * j + axis] += sum[axis];
                center_sum[axis] += sum[axis];
            }
        }
        for (int axis = 0; axis < 3; ++axis)
            output[3 * i + axis] -= center_sum[axis];
    }
}

__global__ void curvature_graph_kernel(DevicePotential pot, int first, int count,
                                       const int *centers, const int *offsets, const int *neighbors,
                                       const double *vectors, const int *types,
                                       const double *positions, const double *v, const double *u,
                                       double *workspace, size_t stride)
{
    using namespace Potentials::MTPDirectional;
    const int c = blockIdx.x;
    if (c >= count || threadIdx.x)
        return;
    const int i = centers[first + c];
    double *storage = workspace + size_t(c) * stride;
    Jet *m = reinterpret_cast<Jet *>(storage), *adj = m + pot.alpha_moments_count;
    double *rv = storage + 8 * pot.alpha_moments_count, *rd = rv + pot.rb_size,
           *rdd = rd + pot.rb_size;
    for (int k = 0; k < pot.alpha_moments_count; ++k)
        m[k] = adj[k] = {};
    for (int edge = offsets[first + c]; edge < offsets[first + c + 1]; ++edge)
    {
        double r[3], dv[3], du[3], radius;
        int pair;
        if (!curvature_edge(pot, i, edge, neighbors, vectors, types, positions, v, u, r, dv, du,
                            radius, pair))
            continue;
        rb_calc_second(pot, pair, radius, rv, rd, rdd);
        for (int k = 0; k < pot.alpha_index_basic_count; ++k)
        {
            const size_t base =
                (size_t(pair) * pot.radial_func_count + pot.basic_mu[k]) * pot.rb_size;
            double f = 0., df = 0., ddf = 0.;
            for (int xi = 0; xi < pot.rb_size; ++xi)
            {
                const double coefficient = pot.radial_coeffs[base + xi];
                f += coefficient * rv[xi];
                df += coefficient * rd[xi];
                ddf += coefficient * rdd[xi];
            }
            m[k] += basic(r, dv, du, radius, pot.basic_b1[k], pot.basic_b2[k], pot.basic_b3[k], f,
                          df, ddf);
        }
    }
    for (int k = 0; k < pot.alpha_index_times_count; ++k)
        m[pot.times_id[k]] += double(pot.times_c[k]) * (m[pot.times_l1[k]] * m[pot.times_l2[k]]);
    for (int k = 0; k < pot.alpha_scalar_moments; ++k)
        adj[pot.alpha_moment_mapping[k]].uv += pot.moment_coeffs[k];
    for (int k = pot.alpha_index_times_count - 1; k >= 0; --k)
    {
        const int a = pot.times_l1[k], b = pot.times_l2[k];
        const Jet seed = double(pot.times_c[k]) * adj[pot.times_id[k]];
        adj[a] += pullback(seed, m[b]);
        adj[b] += pullback(seed, m[a]);
    }
}

__global__ void curvature_parameter_tile_kernel(DevicePotential pot, int first, int count,
                                                const int *centers, const int *offsets,
                                                const int *neighbors, const double *vectors,
                                                const int *types, const double *positions,
                                                const double *v, const double *u, double *workspace,
                                                size_t stride, int parameter_first, int parameters,
                                                double *partial)
{
    using namespace Potentials::MTPDirectional;
    const int c = blockIdx.x;
    if (c >= count || threadIdx.x)
        return;
    const int i = centers[first + c];
    double *storage = workspace + size_t(c) * stride;
    const Jet *m = reinterpret_cast<Jet *>(storage), *adj = m + pot.alpha_moments_count;
    double *rv = storage + 8 * pot.alpha_moments_count, *rd = rv + pot.rb_size,
           *rdd = rd + pot.rb_size;
    double *out = partial + size_t(c) * parameters;
    const int radial = pot.species_count * pot.species_count * pot.radial_func_count * pot.rb_size;
    for (int p = 0; p < parameters; ++p)
    {
        const int moment = parameter_first + p - radial - pot.species_count;
        out[p] = moment >= 0 ? m[pot.alpha_moment_mapping[moment]].uv : 0.;
    }
    if (parameter_first >= radial)
        return;
    for (int edge = offsets[first + c]; edge < offsets[first + c + 1]; ++edge)
    {
        double r[3], dv[3], du[3], radius;
        int pair;
        if (!curvature_edge(pot, i, edge, neighbors, vectors, types, positions, v, u, r, dv, du,
                            radius, pair))
            continue;
        rb_calc_second(pot, pair, radius, rv, rd, rdd);
        for (int k = 0; k < pot.alpha_index_basic_count; ++k)
        {
            const int base = (pair * pot.radial_func_count + pot.basic_mu[k]) * pot.rb_size;
            const int begin = max(0, parameter_first - base),
                      end = min(pot.rb_size, parameter_first + parameters - base);
            for (int xi = begin; xi < end; ++xi)
                out[base + xi - parameter_first] +=
                    dot(adj[k], basic(r, dv, du, radius, pot.basic_b1[k], pot.basic_b2[k],
                                      pot.basic_b3[k], rv[xi], rd[xi], rdd[xi]));
        }
    }
}

__global__ void curvature_parameter_reduce_kernel(const double *partial, int count, int parameters,
                                                  int first, double *gradient)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= parameters)
        return;
    double sum = 0.;
    for (int c = 0; c < count; ++c)
        sum += partial[size_t(c) * parameters + p];
    gradient[first + p] += sum;
}

__global__ void analytic_curvature_loss_kernel(int count, const double *product,
                                               const double *target, double weight,
                                               double *cotangent, double *metrics)
{
    // Ordered metric accumulation is shared by fast and deterministic modes.
    if (blockIdx.x || threadIdx.x)
        return;
    double squared = 0.;
    for (int i = 0; i < count; ++i)
    {
        const double residual = product[i] - target[i];
        squared += residual * residual;
        cotangent[i] = 2. * weight * residual;
    }
    metrics[0] = weight * squared;
    metrics[1] = squared;
}
