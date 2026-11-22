// Included only by the generated forward branch inside one central atom.
constexpr int fw = MTP_OPT_LAB_FORWARD_NEIGHBOR_WIDTH;
constexpr int mu_count = MLIPOptLab::neighbor_radial_count;
constexpr int degree_count = MLIPOptLab::neighbor_degree_count;
using NeighborLayout = MLIPOptNeighborCPU::Layout<mu_count, degree_count>;
static_assert(NeighborLayout::fields == MLIPOptLab::neighbor_fields);
alignas(64) double tile_r[3 * fw], tile_radius[fw];
const MLIPOpt::RadialBasis *tile_bases[fw];
const double *tile_coefficients[fw];
int filled = 0;
#ifdef MTP_OPT_LAB_PROFILE_STAGES
ProfileTime detail_start;
if (profile_detail)
    detail_start = ProfileClock::now();
auto mark_detail = [&](int part)
{
    if (profile_detail)
    {
        const auto now = ProfileClock::now();
        lab_profile_forward_detail_[part] += elapsed_ns(detail_start, now);
        detail_start = now;
    }
};
#else
MLIPOptNeighborCPU::NoProfile mark_detail;
#endif
auto process_tile = [&](auto width_tag, int start, const double *r, const double *radius,
                        const MLIPOpt::RadialBasis *const *bases, const double *const *coefficients)
{
    constexpr int w = decltype(width_tag)::value;
    alignas(64) double temporary[NeighborLayout::fields * w];
    double *block = temporary;
#ifdef MTP_OPT_LAB_SHARED_NEIGHBOR_CACHE
    const auto tile_size = static_cast<std::size_t>(NeighborLayout::fields) * fw;
    const auto offset = static_cast<std::size_t>(start / fw) * tile_size;
    if (grow_shared_cache && slot.shared_cache.size() < offset + tile_size)
        slot.shared_cache.resize(offset + tile_size);
    if constexpr (w == fw)
        block = slot.shared_cache.data() + offset;
#endif
    mark_detail(0);
#ifdef MTP_OPT_LAB_RADIAL_KERNEL
    constexpr int radial_kernel = MTP_OPT_LAB_RADIAL_KERNEL;
#else
    constexpr int radial_kernel = 0;
#endif
    MLIPOptNeighborCPU::evaluate<w, mu_count, degree_count, radial_kernel, std::max(1, lab_radial_terms)>(
        bases, coefficients, r, radius, block, mark_detail);
#ifdef MTP_OPT_LAB_FORWARD_ACCUMULATION
    if constexpr (w == fw)
    {
        if (start == 0)
            MLIPOptLab::forward_accumulate<w, true>(block, lab_forward_partial_.data());
        else
            MLIPOptLab::forward_accumulate<w, false>(block, lab_forward_partial_.data());
    }
    else
#endif
        MLIPOptLab::forward_block<w>(block, moment_vals);
    mark_detail(4);
#ifdef MTP_OPT_LAB_SHARED_NEIGHBOR_CACHE
    if constexpr (w != fw)
        for (int field = 0; field < NeighborLayout::fields; ++field)
            for (int lane = 0; lane < w; ++lane)
                slot.shared_cache[NeighborLayout::offset<fw>(start + lane, field)] =
                    block[field * w + lane];
#else
    for (int lane = 0; lane < w; ++lane)
    {
        const int j = start + lane;
        double *radial = slot.radial_cache.data() + static_cast<size_t>(j) * 2 * mu_count;
        for (int mu = 0; mu < 2 * mu_count; ++mu)
            radial[mu] = block[mu * w + lane];
        slot.geometry_inverse[j] = block[NeighborLayout::inverse * w + lane];
        for (int k = 0; k < degree_count; ++k)
            slot.geometry_dist[static_cast<size_t>(j) * degree_count + k] =
                block[(NeighborLayout::distance + k) * w + lane];
        for (int k = 0; k <= degree_count; ++k)
            slot.geometry_coords[static_cast<size_t>(j) * (degree_count + 1) + k] = {
                block[NeighborLayout::coordinate(0, k) * w + lane],
                block[NeighborLayout::coordinate(1, k) * w + lane],
                block[NeighborLayout::coordinate(2, k) * w + lane]};
    }
#endif
    mark_detail(5);
};
for (int jj = 0; jj < jnum; ++jj)
{
    const int atj = neighbors[jj] & NEIGHMASK;
    const double r0 = x[atj][0] - ivec[0], r1 = x[atj][1] - ivec[1], r2 = x[atj][2] - ivec[2];
    const double rijsq = r0 * r0 + r1 * r1 + r2 * r2;
    if (!(rijsq > 0.0 && rijsq < cutoffsq))
        continue;
    const double rij = sqrt(rijsq);
    const int pair = type_central * species_count + mapping[type[atj]];
    const MLIPOpt::RadialBasis &basis = radial_basis_split ? radial_bases[pair] : radial_bases[0];
    if (basis.excludes(rij))
        continue;
    jlist_true[jnum_true++] = atj;
    tile_r[filled] = r0;
    tile_r[fw + filled] = r1;
    tile_r[2 * fw + filled] = r2;
    tile_radius[filled] = rij;
    tile_bases[filled] = &basis;
#ifdef MTP_OPT_LAB_RADIAL_KERNEL
    tile_coefficients[filled] =
        lab_radial_coefficients_.data() + size_t(pair) * rb_size * ((mu_count + 7) / 8 * 8);
#else
    tile_coefficients[filled] = radial_coeffs + pair * radial_func_count * rb_size;
#endif
    if (++filled == fw)
    {
        process_tile(std::integral_constant<int, fw>{}, jnum_true - fw, tile_r, tile_radius,
                     tile_bases, tile_coefficients);
        filled = 0;
    }
}
#ifdef MTP_OPT_LAB_FORWARD_ACCUMULATION
mark_detail(0);
if (jnum_true >= fw)
    MLIPOptLab::forward_finish<fw>(lab_forward_partial_.data(), moment_vals);
mark_detail(4);
#endif
// Evaluate only real neighbors: no padding distance can reach a square root or cutoff.
for (int lane = 0; lane < filled; ++lane)
{
    const double r[3] = {tile_r[lane], tile_r[fw + lane], tile_r[2 * fw + lane]};
    process_tile(std::integral_constant<int, 1>{}, jnum_true - filled + lane, r, tile_radius + lane,
                 tile_bases + lane, tile_coefficients + lane);
}
mark_detail(0);
