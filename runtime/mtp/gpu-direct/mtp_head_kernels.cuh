// Included after the generated HeadAot topology and device activation helpers.
namespace HeadAot
{
#ifndef MTP_GPU_HEAD_NETWORK_LAYOUT
constexpr bool network_fused = false;
#endif
constexpr int threads = 128;

inline bool eligible(const MTPGpuComputeRequest &r)
{
    return r.inference_only && r.discard_terminal_moments && !r.deterministic_reduction &&
           !r.device_input && !r.device_moments.present() &&
           !r.device_unweighted_site_energy && !r.device_response && !r.device_projection &&
           !r.center_energy_weights && !r.device_center_energy_weights && !r.sog_grid;
}

template <typename M, bool Pack> __global__ void basic_input(M *m, double *a, size_t n)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= basic * n)
        return;
    const size_t row = i / n, atom = i % n;
    if constexpr (Pack)
        a[i] = m[atom * stride + row];
    else
        m[i] = M(a[i]);
}

template <typename M>
__global__ void forward(DevicePotential p, M *m, double *scratch, size_t n, int begin, int end,
                        int tile_offset, bool need_projection)
{
    const size_t atom = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (atom >= n)
        return;
    double partial[dims] = {};
    const int first = begin + 8 * blockIdx.y;
    for (int r = first; r < first + 8 && r < end; ++r)
    {
        const int dst = fw_dst[r];
        if (dst >= live && !need_projection)
            continue;
        double sum = 0.;
        for (int j = fw_begin[r]; j < fw_begin[r + 1]; ++j)
        {
            const int *t = fw_term + 3 * j;
            sum += double(t[2]) * double(m[t[0] * n + atom]) * double(m[t[1] * n + atom]);
        }
        const M rounded = M(sum);
        if (!fused || dst < live)
            m[dst * n + atom] = rounded;
        if constexpr (fused)
            if (dst >= live && need_projection)
                for (int s = seed_begin[dst]; s < seed_begin[dst + 1]; ++s)
                    for (int d = 0; d < dims; ++d)
                        partial[d] +=
                            p.descriptor_moment_coeffs[d * scalars + scalar_id[s]] * rounded;
    }
    if constexpr (fused)
        if (need_projection)
            for (int d = 0; d < dims; ++d)
                scratch[((projected + tile_offset + blockIdx.y) * dims + d) * n + atom] =
                    partial[d];
}

template <typename M>
__global__ void projection(DevicePotential p, const M *m, double *scratch, size_t n)
{
    const size_t atom = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (atom >= n)
        return;
    const int first = blockIdx.y * 32;
    double q[dims] = {};
    for (int s = first; s < first + 32 && s < scalars; ++s)
    {
        const int slot = scalar_slot[s];
        if (fused && slot >= live)
            continue;
        const double b = m[slot * n + atom];
        for (int d = 0; d < dims; ++d)
            q[d] += p.descriptor_moment_coeffs[d * scalars + s] * b;
    }
    for (int d = 0; d < dims; ++d)
        scratch[(blockIdx.y * dims + d) * n + atom] = q[d];
}

template <typename M>
__global__ void energy_gradient(DevicePotential p, const int *centers, const int *types,
                                const double *scratch, M *m, size_t n, double *sites, double *total,
                                double *energies, int *error, double *gradient)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int atom = centers[i], species = p.spmap[types[atom]];
    if (species < 0)
    {
        for (int d = 0; d < dims; ++d)
            gradient[d * n + i] = 0.0;
        if (sites)
            sites[atom] = 0.0;
        if (energies)
            energies[i] = 0.0;
        return;
    }
    double q[dims], g[dims] = {};
    for (int d = 0; d < dims; ++d)
    {
        q[d] = p.descriptor_species_coeffs[d * p.species_count + species];
        if constexpr (network_fused)
        {
            // Match the materialized projection's 32-scalar summation boundaries.
            for (int tile = 0; tile < projected; ++tile)
            {
                double partial = 0.0;
                for (int s = tile * 32; s < scalars && s < (tile + 1) * 32; ++s)
                    partial +=
                        p.descriptor_moment_coeffs[d * scalars + s] * m[scalar_slot[s] * n + i];
                q[d] += partial;
            }
        }
        else
            for (int tile = 0; tile < partials; ++tile)
                q[d] += scratch[(tile * dims + d) * n + i];
    }
    const double *c = p.model_coeffs;
    double e = p.species_coeffs[species];
    if constexpr (head == int(MTPGpuModel::MTPMLinear))
    {
        e += q[0];
        g[0] = 1.;
    }
    else if constexpr (head == int(MTPGpuModel::MTPMQuadratic))
    {
        e += c[0] * q[0] + c[1] * q[1] + c[2] * q[0] * q[0] + c[3] * q[1] * q[1] +
             c[4] * q[0] * q[1];
        g[0] = c[0] + 2 * c[2] * q[0] + c[4] * q[1];
        g[1] = c[1] + 2 * c[3] * q[1] + c[4] * q[0];
    }
    else if constexpr (head == int(MTPGpuModel::MTPMAsinh))
    {
        e += q[0] + c[0] * asinh(q[1]);
        g[0] = 1.;
        g[1] = c[0] / sqrt(1. + q[1] * q[1]);
    }
    else
    {
        constexpr bool nn1 = head == int(MTPGpuModel::MTPMNN1);
        constexpr int input_end = dims * h1, bias = nn1 ? input_end + h1 : input_end;
        double v[h1 ? h1 : 1], dv[h1 ? h1 : 1], up[h1 ? h1 : 1] = {}, unused;
        for (int h = 0; h < h1; ++h)
        {
            double z = c[bias + h];
            for (int d = 0; d < dims; ++d)
                z += c[h * dims + d] * q[d];
            mtpm_activation(activation, z, v + h, dv + h, &unused);
        }
        if constexpr (nn1)
            for (int h = 0; h < h1; ++h)
            {
                up[h] = c[input_end + h];
                e += up[h] * v[h];
            }
        else
        {
            constexpr int weights = input_end + h1, biases = weights + h1 * h2,
                          output = biases + h2;
            for (int k = 0; k < h2; ++k)
            {
                double z = c[biases + k], v2, dv2;
                for (int h = 0; h < h1; ++h)
                    z += c[weights + k * h1 + h] * v[h];
                mtpm_activation(activation, z, &v2, &dv2, &unused);
                e += c[output + k] * v2;
                for (int h = 0; h < h1; ++h)
                    up[h] += c[output + k] * dv2 * c[weights + k * h1 + h];
            }
        }
        for (int d = 0; d < dims; ++d)
            for (int h = 0; h < h1; ++h)
                g[d] += up[h] * dv[h] * c[h * dims + d];
    }
    for (int d = 0; d < dims; ++d)
        gradient[d * n + i] = g[d];
    if (error && !isfinite(e))
        atomicExch(error, 1);
    if (sites)
        sites[atom] = e;
    if (total)
        atomic_add_double(total, e);
    if (energies)
        energies[i] = e;
}

__global__ void seed(DevicePotential p, const double *g, double *a, size_t n)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int row = blockIdx.y;
    double value = 0.;
    for (int entry = seed_begin[row]; entry < seed_begin[row + 1]; ++entry)
        for (int d = 0; d < dims; ++d)
            value += (head == int(MTPGpuModel::MTPMLinear) ? 1. : g[d * n + i]) *
                     p.descriptor_moment_coeffs[d * scalars + scalar_id[entry]];
    a[row * n + i] = value;
}

template <typename M> __global__ void reverse(const M *m, double *a, size_t n, int begin, int end)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int first = begin + 8 * blockIdx.y;
    for (int r = first; r < first + 8 && r < end; ++r)
    {
        double s = 0.;
        for (int j = rv_begin[r]; j < rv_begin[r + 1]; ++j)
        {
            const int *t = rv_term + 3 * j;
            s += a[t[0] * n + i] * double(t[2]) * double(m[t[1] * n + i]);
        }
        a[rv_dst[r] * n + i] += s;
    }
}

template <bool Pack> __global__ void basic_output(double *temp, double *a, size_t n)
{
    const size_t j = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= basic * n)
        return;
    if constexpr (Pack)
        temp[j] = a[(j % basic) * n + j / basic];
    else
        a[(j / basic) * stride + j % basic] = temp[j];
}

template <typename M>
inline void launch(DevicePotential p, const int *centers, const int *type, M *m, double *a,
                   int count, double *sites, double *total, double *energies, int *error,
                   double *neural_cache)
{
    const int blocks = (count + threads - 1) / threads;
    const size_t copy_blocks = (size_t(count) * basic + 255) / 256;
    // The same two workspaces change layouts at kernel boundaries. Only basic
    // adjoints remain observable after the final transpose into the force layout.
    basic_input<M, true><<<copy_blocks, 256>>>(m, a, count);
    basic_input<M, false><<<copy_blocks, 256>>>(m, a, count);
    const bool project = head != int(MTPGpuModel::MTPMLinear) || sites || total || energies;
    for (int l = 0; l < levels; ++l)
        if (fw_level[l + 1] > fw_level[l])
            forward<<<dim3(blocks, fw_tile[l + 1] - fw_tile[l]), threads>>>(
                p, m, a, count, fw_level[l], fw_level[l + 1], fw_tile[l], project);
    // Projecting directly from scalar slots keeps them live until the head has
    // finished on every center. Store gradients in the existing neural cache.
    double *gradient = network_fused
                           ? neural_cache
                           : reinterpret_cast<double *>(m + size_t(gradient_offset) * count);
    if (project)
    {
        if constexpr (!network_fused)
            projection<<<dim3(blocks, projected), threads>>>(p, m, a, count);
        energy_gradient<<<blocks, threads>>>(p, centers, type, a, m, count, sites, total, energies,
                                             error, gradient);
    }
    seed<<<dim3(blocks, stride), threads>>>(p, gradient, a, count);
    for (int l = levels - 1; l >= 0; --l)
        if (rv_level[l + 1] > rv_level[l])
            reverse<<<dim3(blocks, (rv_level[l + 1] - rv_level[l] + 7) / 8), threads>>>(
                m, a, count, rv_level[l], rv_level[l + 1]);
    auto *temp = reinterpret_cast<double *>(m);
    basic_output<true><<<copy_blocks, 256>>>(temp, a, count);
    basic_output<false><<<copy_blocks, 256>>>(temp, a, count);
}
} // namespace HeadAot
