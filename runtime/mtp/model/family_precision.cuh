// Included in family_gpu.cu; long-range operators continue to use Output/FP64.
template <class A> struct PrecisionOutput
{
    A *e, *f, *w;
};

template <class G> __device__ G short_vector(Geometry g, int i, int j, int e, int d)
{
    if constexpr (std::is_same_v<G, float>)
    {
        if (g.input.explicit_neighbor_vectors)
            return G(g.vectors[3 * e + d]);
        return G(g.input.positions[3 * j + d]) - G(g.input.positions[3 * i + d]);
    }
    return G(g.vectors[3 * e + d]);
}

template <class G> __device__ G short_distance(Geometry g, int i, int j, int e)
{
    if constexpr (std::is_same_v<G, double>)
        return g.distances[e];
    G r2 = G(0);
    for (int d = 0; d < 3; ++d)
    {
        G v = short_vector<G>(g, i, j, e, d);
        r2 += v * v;
    }
    return sqrt(r2);
}

template <class A, class C>
__device__ void precision_edge(PrecisionOutput<A> out, int i, int j, const C *r, const C *g)
{
    if (out.f)
        for (int d = 0; d < 3; ++d)
        {
            atomicAdd(out.f + 3 * i + d, A(g[d]));
            atomicAdd(out.f + 3 * j + d, -A(g[d]));
        }
    if (out.w)
    {
        const C v[6] = {-r[0] * g[0],
                        -r[1] * g[1],
                        -r[2] * g[2],
                        -C(.5) * (r[0] * g[1] + r[1] * g[0]),
                        -C(.5) * (r[0] * g[2] + r[2] * g[0]),
                        -C(.5) * (r[1] * g[2] + r[2] * g[1])};
        for (int d = 0; d < 6; ++d)
        {
            atomicAdd(out.w + 6 * i + d, A(C(.5) * v[d]));
            atomicAdd(out.w + 6 * j + d, A(C(.5) * v[d]));
        }
    }
}

template <class C> __device__ void precision_smooth(C a, C b, C x, C &v, C &d)
{
    if (x <= a)
    {
        v = d = C(0);
        return;
    }
    if (x >= b)
    {
        v = C(1);
        d = C(0);
        return;
    }
    C t = (x - a) / (b - a);
    v = t * t * t * (C(10) + t * (-C(15) + C(6) * t));
    d = C(30) * t * t * (C(1) - t) * (C(1) - t) / (b - a);
}

template <class A>
__global__ void precision_add(int n, int owned, PrecisionOutput<A> out, MTPGpuDeviceOutput source)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    if (out.e && i < owned)
        out.e[i] += A(source.site_energy[i]);
    if (out.f)
        for (int d = 0; d < 3; ++d)
            out.f[3 * i + d] += A(source.force[3 * i + d]);
    if (out.w)
        for (int d = 0; d < 6; ++d)
            out.w[6 * i + d] += A(source.site_virial[6 * i + d]);
}

template <class C, class A, class G>
__global__ void precision_weights(Geometry g, bool nearest, double cutoff, double r0, double r1,
                                  int children, const double *bounds, const double *parent,
                                  double *weights, double *derivatives, double *gradient)
{
    int ci = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci >= g.input.centers_count)
        return;
    int i = g.input.centers[ci], selected = -1;
    A feature = nearest ? A(INFINITY) : A(0);
    G nearest_distance = G(INFINITY);
    for (int e = g.input.offsets[ci]; e < g.input.offsets[ci + 1]; ++e)
    {
        int j = g.input.neighbors[e];
        G distance = short_distance<G>(g, i, j, e);
        if (distance >= G(cutoff))
            continue;
        if (nearest)
        {
            bool less = distance < nearest_distance;
            if (distance == nearest_distance && selected >= 0)
            {
                int b = g.input.neighbors[selected];
                if (g.tags[j] != g.tags[b])
                    less = g.tags[j] < g.tags[b];
                else
                    for (int d = 0; d < 3; ++d)
                    {
                        G x = G(g.input.positions[3 * j + d]), y = G(g.input.positions[3 * b + d]);
                        if (x != y)
                        {
                            less = x < y;
                            break;
                        }
                    }
            }
            if (less)
            {
                nearest_distance = distance;
                feature = A(distance);
                selected = e;
            }
        }
        else
        {
            C v, d;
            precision_smooth(C(r0), C(r1), C(distance), v, d);
            feature += A(C(1) - v);
            for (int a = 0; a < 3; ++a)
                gradient[3 * e + a] = double(-d * C(short_vector<G>(g, i, j, e, a)) / C(distance));
        }
    }
    if (nearest && selected >= 0)
        for (int d = 0; d < 3; ++d)
            gradient[3 * selected + d] = double(
                C(short_vector<G>(g, i, g.input.neighbors[selected], selected, d)) / C(feature));
    C prefix = C(1), dp = C(0);
    for (int c = 0; c < children; ++c)
    {
        C v = C(0), d = C(0);
        if (c < children - 1)
            precision_smooth(C(bounds[2 * c]), C(bounds[2 * c + 1]), C(feature), v, d);
        const C weight = prefix * (C(1) - v), dw = dp * (C(1) - v) - prefix * d,
                outer = parent ? C(parent[i]) : C(1);
        weights[std::size_t(c) * g.input.total + i] = double(weight * outer);
        derivatives[std::size_t(c) * g.input.total + i] = double(dw * outer);
        dp = dp * v + prefix * d;
        prefix *= v;
    }
}

template <class C, class A, class G>
__global__ void precision_response(Geometry g, const double *energy, const double *derivative,
                                   const double *gradient, PrecisionOutput<A> out)
{
    int ci = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci >= g.input.centers_count)
        return;
    int i = g.input.centers[ci];
    C factor = C(energy[i]) * C(derivative[i]);
    if (factor == C(0))
        return;
    for (int e = g.input.offsets[ci]; e < g.input.offsets[ci + 1]; ++e)
    {
        C v[3], r[3];
        for (int d = 0; d < 3; ++d)
        {
            v[d] = factor * C(gradient[3 * e + d]);
            r[d] = C(short_vector<G>(g, i, g.input.neighbors[e], e, d));
        }
        precision_edge(out, i, g.input.neighbors[e], r, v);
    }
}

template <class C, class A, class G>
__global__ void precision_zbl(Geometry g, const double *numbers, double r0, double r1,
                              const double *weights, PrecisionOutput<A> out)
{
    int ci = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci >= g.input.centers_count)
        return;
    int i = g.input.centers[ci];
    C zi = C(numbers[g.input.type[i]]);
    A energy = A(0);
    constexpr C cs[] = {C(.18175), C(.50986), C(.28022), C(.02817)},
                ps[] = {C(-3.19980), C(-.94229), C(-.40290), C(-.20162)};
    for (int e = g.input.offsets[ci]; e < g.input.offsets[ci + 1]; ++e)
    {
        int j = g.input.neighbors[e];
        G distance = short_distance<G>(g, i, j, e);
        if (distance >= G(r1))
            continue;
        C r = C(distance), zj = C(numbers[g.input.type[j]]),
          a = C(.46850) / (pow(zi, C(.23)) + pow(zj, C(.23))), v = C(0), dv = C(0);
        for (int k = 0; k < 4; ++k)
        {
            C term = cs[k] * exp(ps[k] * r / a);
            v += term;
            dv += term * ps[k] / a;
        }
        C s = C(1), ds = C(0);
        if (distance > G(r0))
        {
            C x = (r - C(r0)) / (C(r1) - C(r0));
            s = C(1) - x * x * (C(3) - C(2) * x);
            ds = -C(6) * x * (C(1) - x) / (C(r1) - C(r0));
        }
        C pref = C(.5) * C(14.3997) * zi * zj * (weights ? C(weights[i]) : C(1));
        energy += A(pref * v * s / r);
        C factor = pref * ((dv / r - v / (r * r)) * s + v / r * ds) / r, grad[3], vec[3];
        for (int d = 0; d < 3; ++d)
        {
            vec[d] = C(short_vector<G>(g, i, j, e, d));
            grad[d] = factor * vec[d];
        }
        precision_edge(out, i, j, vec, grad);
    }
    if (out.e)
        out.e[i] += energy;
}

__global__ void precision_publish(int n, PrecisionOutput<float> source, Output out, int *error)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    if (out.e)
    {
        out.e[i] = source.e[i];
        if (!isfinite(out.e[i]))
            atomicExch(error, 1);
    }
    if (out.f)
        for (int d = 0; d < 3; ++d)
        {
            out.f[3 * i + d] = source.f[3 * i + d];
            if (!isfinite(out.f[3 * i + d]))
                atomicExch(error, 1);
        }
    if (out.w)
        for (int d = 0; d < 6; ++d)
        {
            out.w[6 * i + d] = source.w[6 * i + d];
            if (!isfinite(out.w[6 * i + d]))
                atomicExch(error, 1);
        }
}

__global__ void precision_totals(int owned, int total, Output out, double *sums)
{
    __shared__ float partial[128];
    const int d = blockIdx.x;
    float sum = 0;
    if (d == 0 && out.e)
        for (int i = threadIdx.x; i < owned; i += blockDim.x)
            sum += float(out.e[i]);
    if (d && out.w)
        for (int i = threadIdx.x; i < total; i += blockDim.x)
            sum += float(out.w[6 * i + d - 1]);
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = 64; stride; stride /= 2)
    {
        if (threadIdx.x < stride)
            partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        sums[d] = double(partial[0]);
}
