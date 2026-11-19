// Each batch holds a few central atoms and
// evaluates the same contraction rule across lanes. The direct-contraction
// option caches radial values instead of per-neighbor Jacobians.
template <bool Nonlinear, bool FoldEnergy> void PairMLIPOPT::compute_batched()
{
#ifdef MTP_OPT_LAB_PROFILE_STAGES
    using ProfileClock = std::chrono::steady_clock;
    using ProfileTime = ProfileClock::time_point;
    bool profile = comm->me == 0;
    if (const char *ranks = getenv("MTP_OPT_LAB_PROFILE_RANKS"))
    {
        const std::string selected = "," + std::string(ranks) + ",";
        profile = selected.find("," + std::to_string(comm->me) + ",") != std::string::npos;
    }
    const bool profile_detail = profile && getenv("MTP_OPT_LAB_PROFILE_DETAIL");
    auto elapsed_ns = [](ProfileTime start, ProfileTime end) -> unsigned long long
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    };
#endif
    constexpr int width = MTP_OPT_LAB_BATCH_WIDTH;
    const bool collect_work = !lab_work_reported_ && getenv("MTP_OPT_LAB_WORK");
    unsigned long long work_candidates = 0, work_neighbors = 0, work_tail = 0,
                       work_forward_tail = 0;
    const bool need_energy = eflag_global || eflag_atom;
#ifdef MTP_OPT_LAB_SHARED_NEIGHBOR_CACHE
    const bool grow_shared_cache = Nonlinear && !neural_.hidden1.empty();
#endif
    const int *mapping = Nonlinear ? mtp_species_map_.data() : spmap;
    int graph_moments = alpha_moments_count;
    const int *graph_zeros = moment_zero_ids;
    int graph_zero_count = moment_zero_count;
#ifdef MTP_OPT_LAB_GRAPH_LEAF_COMPACT
    const bool compact_force_graph = !Nonlinear && !need_energy && lab_runtime_graph_;
    if (compact_force_graph)
    {
        graph_moments = lab_force_graph_.active_count;
        graph_zeros = lab_force_graph_.zero_ids.data();
        graph_zero_count = static_cast<int>(lab_force_graph_.zero_ids.size());
    }
#endif
    if constexpr (FoldEnergy)
    {
        graph_moments = terminal_energy_.active_count();
        graph_zero_count = 0;
    }
    double en = 0.0;
    double *p_site_en = eflag_atom ? &eatom[0] : nullptr;
    double **p_site_virial = vflag_atom ? vatom : nullptr;
    double **x = atom->x;
    double **f = atom->f;
    int *type = atom->type;
    const int basic_count = alpha_index_basic_count;
    lab_sites_.resize(width);
#if defined(MTP_OPT_LAB_FP32_GRAPH) || defined(MTP_OPT_LAB_FORWARD_GRAPH_FP32)
    using LabGraphReal = float;
    lab_moments_f32_.resize(static_cast<size_t>(graph_moments) * width);
    float *__restrict__ batch = lab_moments_f32_.data();
#ifdef MTP_OPT_LAB_FORWARD_GRAPH_FP32
    using LabAdjointReal = double;
    lab_adjoints_.resize(static_cast<size_t>(graph_moments) * width);
    double *__restrict__ grad = lab_adjoints_.data();
#else
    using LabAdjointReal = float;
    lab_adjoints_f32_.resize(static_cast<size_t>(graph_moments) * width);
    float *__restrict__ grad = lab_adjoints_f32_.data();
#endif
#else
    using LabGraphReal = double;
    using LabAdjointReal = double;
    if constexpr (FoldEnergy)
    {
        // Preserve the full energy graph's buffer capacity for subsequent force batches.
        // Only the compact rows take part in initialization and evaluation.
        const auto capacity = static_cast<size_t>(alpha_moments_count) * width;
        lab_moments_.reserve(capacity);
        lab_adjoints_.reserve(capacity);
    }
    lab_moments_.resize(static_cast<size_t>(graph_moments) * width);
    lab_adjoints_.resize(static_cast<size_t>(graph_moments) * width);
    double *__restrict__ batch = lab_moments_.data();
    double *__restrict__ grad = lab_adjoints_.data();
#endif
#ifdef MTP_OPT_LAB_TERMINAL_PROJECTION
    alignas(64) LabGraphReal terminal_value[width];
    const auto scalar_value = [&](int scalar) -> const LabGraphReal *
    {
        const int id = alpha_moment_mapping[scalar];
        if constexpr (Nonlinear)
        {
            const int group = lab_projection_plan_.group_for_moment[id];
            if (group >= 0)
            {
                MLIPOptGraphCPU::project_terminal<LabGraphReal, width>(
                    lab_graph_rules_.data(), alpha_times_groups[group], batch, terminal_value);
                return terminal_value;
            }
        }
        return batch + id * width;
    };
#else
    const auto scalar_value = [&](int scalar)
    {
        return batch + alpha_moment_mapping[scalar] * width;
    };
#endif
    for (int begin = 0; begin < list->inum; begin += width)
    {
#ifdef MTP_OPT_LAB_PROFILE_STAGES
        ProfileTime stage_start;
        if (profile)
            stage_start = ProfileClock::now();
#endif
        const int active = std::min(width, list->inum - begin);
        for (int k = 0; k < graph_zero_count; ++k)
        {
            const int off = graph_zeros[k] * width;
#pragma omp simd
            for (int lane = 0; lane < width; ++lane)
                batch[off + lane] = 0.0;
        }
        for (int lane = 0; lane < active; ++lane)
        {
            auto &slot = lab_sites_[lane];
            const int ati = list->ilist[begin + lane];
            const int jnum = list->numneigh[ati];
            const int type_central = mapping[type[ati]];
            double *ivec = x[ati];
            slot.atom = ati;
            slot.central_type = type_central;
            slot.basic.resize(basic_count);
            slot.gradient.resize(basic_count);
            slot.neighbors.resize(jnum);
#ifdef MTP_OPT_LAB_DIRECT_CONTRACTION
#ifdef MTP_OPT_LAB_SHARED_NEIGHBOR_CACHE
            if (lab_forward_supported_)
            {
                if (!grow_shared_cache)
                    slot.shared_cache.resize(
                        static_cast<size_t>((jnum + MTP_OPT_LAB_FORWARD_NEIGHBOR_WIDTH - 1) /
                                            MTP_OPT_LAB_FORWARD_NEIGHBOR_WIDTH) *
                        MLIPOptLab::neighbor_fields * MTP_OPT_LAB_FORWARD_NEIGHBOR_WIDTH);
            }
            else
#endif
            {
                slot.radial_cache.resize(static_cast<size_t>(jnum) * 2 * max_mu);
#ifdef MTP_OPT_LAB_GEOMETRY_CACHE
            slot.geometry_inverse.resize(jnum);
            slot.geometry_dist.resize(static_cast<size_t>(jnum) * max_alpha_index_basic);
            slot.geometry_coords.resize(static_cast<size_t>(jnum) * (max_alpha_index_basic + 1));
#endif
            }
#else
            slot.jacobian.resize(static_cast<size_t>(jnum) * 3 * basic_count);
#endif
            double *moment_vals = slot.basic.data();
#ifndef MTP_OPT_LAB_DIRECT_CONTRACTION
            double *moment_jacobian = slot.jacobian.data();
#endif
            int *jlist_true = slot.neighbors.data();
            std::fill_n(moment_vals, basic_count, 0.0);
            int jnum_true = 0;
            int *neighbors = list->firstneigh[ati];
#ifdef MTP_OPT_LAB_FORWARD_NEIGHBOR_WIDTH
            if (lab_forward_supported_)
            {
#include "pair_MLIP_opt_forward.inc"
            }
            else
#endif
            {
#ifdef MTP_OPT_LAB_PROFILE_STAGES
                ProfileTime scalar_detail_start;
                if (profile_detail)
                    scalar_detail_start = ProfileClock::now();
                auto scalar_mark = [&](int part)
                {
                    if (profile_detail)
                    {
                        const auto now = ProfileClock::now();
                        lab_profile_forward_detail_[part] += elapsed_ns(scalar_detail_start, now);
                        scalar_detail_start = now;
                    }
                };
#endif
                for (int jj = 0; jj < jnum; jj++)
                {
                    int atj = neighbors[jj] & NEIGHMASK;
                    double *jvec = x[atj];
                    int jtype = mapping[type[atj]];
                    // if (jtype < 0)
                    //     continue;
                    double rvec[3] = {jvec[0] - ivec[0], jvec[1] - ivec[1], jvec[2] - ivec[2]};
                    double rijsq = rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2];
                    if (rijsq > 0.0 && rijsq < cutoffsq)
                    {
#ifdef COUNT_TIME
                    t2 = clock();
#endif
                    double rij = sqrt(rijsq);
                    const int pair = type_central * species_count + jtype;
                    const MLIPOpt::RadialBasis &basis =
                        radial_basis_split ? radial_bases[pair] : radial_bases[0];
                    if (basis.excludes(rij))
                        continue;
#ifdef MTP_OPT_LAB_PROFILE_STAGES
                    const bool sample = profile && ((jnum_true & 15) == 0);
                    ProfileTime sample_start;
                    if (sample)
                        sample_start = ProfileClock::now();
#endif
                    double rijinv = 1.0 / rij;
                    jlist_true[jnum_true] = atj;
#ifdef MTP_OPT_LAB_PROFILE_STAGES
                    scalar_mark(0);
#endif
                    basis.evaluate_inside(rij, rb_vals, rb_ders);
#ifdef MTP_OPT_LAB_PROFILE_STAGES
                    scalar_mark(1);
#endif

                    // dist_powers[0] = 1;
                    // coords_powers[0] = coords_powers[1] = coords_powers[2] = 1;
                    for (int k = 1; k < max_alpha_index_basic; k++)
                    {
                        dist_powers[k] = dist_powers[k - 1] * rijinv;
                        coords_powers[k + 1] = {coords_powers[k].x * rvec[0],
                                               coords_powers[k].y * rvec[1],
                                               coords_powers[k].z * rvec[2]};
                    }

#ifdef MTP_OPT_LAB_PROFILE_STAGES
                    scalar_mark(3);
#endif
                    for (int mu = 0; mu < max_mu; ++mu)
                    {
                        double val = 0.0;
                        double der = 0.0;
                        const int idxoffset = pair * radial_func_count * rb_size + mu * rb_size;
#ifdef MTP_OPT_LAB_RADIAL_UNROLL8
                        if (rb_size == 8)
                        {
                            const double *coeff = radial_coeffs + idxoffset;
                            double v0 = coeff[0] * rb_vals[0], v1 = coeff[1] * rb_vals[1];
                            double v2 = coeff[2] * rb_vals[2], v3 = coeff[3] * rb_vals[3];
                            double d0 = coeff[0] * rb_ders[0], d1 = coeff[1] * rb_ders[1];
                            double d2 = coeff[2] * rb_ders[2], d3 = coeff[3] * rb_ders[3];
                            v0 += coeff[4] * rb_vals[4];
                            v1 += coeff[5] * rb_vals[5];
                            v2 += coeff[6] * rb_vals[6];
                            v3 += coeff[7] * rb_vals[7];
                            d0 += coeff[4] * rb_ders[4];
                            d1 += coeff[5] * rb_ders[5];
                            d2 += coeff[6] * rb_ders[6];
                            d3 += coeff[7] * rb_ders[7];
                            val = (v0 + v1) + (v2 + v3);
                            der = (d0 + d1) + (d2 + d3);
                        }
                        else
#endif
                        {
#ifdef MTP_OPT_LAB_RADIAL_SIMD
#pragma omp simd reduction(+ : val, der)
#else
#pragma ivdep
#endif
                            for (int xi = 0; xi < rb_size; ++xi)
                            {
                                const double coeff = radial_coeffs[idxoffset + xi];
                                val += coeff * rb_vals[xi];
                                der += coeff * rb_ders[xi];
                            }
                        }
                        val_mu[mu] = val;
                        der_mu[mu] = der;
                    }

#ifdef MTP_OPT_LAB_PROFILE_STAGES
                    scalar_mark(2);
                    if (sample)
                    {
                        lab_profile_radial_ns_ += elapsed_ns(sample_start, ProfileClock::now());
                        ++lab_profile_samples_;
                    }
#endif
#ifdef MTP_OPT_LAB_DIRECT_CONTRACTION
#ifdef MTP_OPT_LAB_GEOMETRY_CACHE
                    slot.geometry_inverse[jnum_true] = rijinv;
                    std::copy_n(dist_powers, max_alpha_index_basic,
                                slot.geometry_dist.data() +
                                    static_cast<size_t>(jnum_true) * max_alpha_index_basic);
                    std::copy_n(coords_powers, max_alpha_index_basic + 1,
                                slot.geometry_coords.data() +
                                    static_cast<size_t>(jnum_true) * (max_alpha_index_basic + 1));
#endif
                    double *radial =
                        slot.radial_cache.data() + static_cast<size_t>(jnum_true) * 2 * max_mu;
                    std::copy_n(val_mu, max_mu, radial);
                    std::copy_n(der_mu, max_mu, radial + max_mu);
#ifdef MTP_OPT_LAB_PROFILE_STAGES
                    scalar_mark(5);
#endif
#if defined(MTP_OPT_LAB_BASIC) && defined(MTP_LAB_DIRECT_KERNEL)
                    if (lab_generated_basic_)
                        MLIPOptLab::forward(val_mu, dist_powers, coords_powers, moment_vals);
                    else
#endif
                    {
#ifdef MTP_OPT_LAB_SIMD_BASIC
#pragma omp simd
#endif
                        for (int i = 0; i < basic_count; ++i)
                        {
                            const auto &index = alpha_index_basic[i];
                            const double val = val_mu[index.mu] * dist_powers[nu_arr_list[i]];
                            const double mult = coords_powers[index.b1 + 1].x *
                                                coords_powers[index.b2 + 1].y *
                                                coords_powers[index.b3 + 1].z;
                            moment_vals[i] += val * mult;
                        }
                    }
#else
                    // The generated kernel is only selected after matching every basic index.
#ifdef MTP_OPT_LAB_BASIC
                    if (lab_generated_basic_)
                    {
                        MLIPOptLab::evaluate(val_mu, der_mu, dist_powers, coords_powers, rvec,
                                             rijinv, moment_vals,
                                             moment_jacobian + jnum_true * 3 * basic_count);
                    }
                    else
#endif
                    {
                        // Each basic moment and Jacobian lane is independent for this neighbor.
#ifdef MTP_OPT_LAB_SIMD_BASIC
#pragma omp simd
#endif
                        for (int i = 0; i < basic_count; i++)
                        {
                            const int mu = alpha_index_basic[i].mu;
                            double val = val_mu[mu], der = der_mu[mu];

                            const int k = nu_arr_list[i];
                            const double rpowk = dist_powers[k];
                            val *= rpowk;
                            der = der * rpowk - k * val * rijinv;
                            const double pow0 = coords_powers[alpha_index_basic[i].b1 + 1].x;
                            const double pow1 = coords_powers[alpha_index_basic[i].b2 + 1].y;
                            const double pow2 = coords_powers[alpha_index_basic[i].b3 + 1].z;

                            double mult0 = pow0 * pow1 * pow2;
                            moment_vals[i] += val * mult0;
                            mult0 *= der * rijinv;
                            moment_jacobian[(jnum_true * 3 + 0) * basic_count + i] =
                                mult0 * rvec[0] + alpha_index_basic[i].b1 * val *
                                                      coords_powers[alpha_index_basic[i].b1].x *
                                                      pow1 * pow2;
                            moment_jacobian[(jnum_true * 3 + 1) * basic_count + i] =
                                mult0 * rvec[1] + alpha_index_basic[i].b2 * val *
                                                      coords_powers[alpha_index_basic[i].b2].y *
                                                      pow0 * pow2;
                            moment_jacobian[(jnum_true * 3 + 2) * basic_count + i] =
                                mult0 * rvec[2] + alpha_index_basic[i].b3 * val *
                                                      coords_powers[alpha_index_basic[i].b3].z *
                                                      pow0 * pow1;
                        }
                    }

#endif
#ifdef MTP_OPT_LAB_PROFILE_STAGES
                    scalar_mark(4);
#endif
                    jnum_true++;
                    }
                }
#ifdef MTP_OPT_LAB_PROFILE_STAGES
                scalar_mark(0);
#endif
            }

            slot.count = jnum_true;
            if (collect_work)
            {
                work_candidates += jnum;
                work_neighbors += jnum_true;
#ifdef MTP_OPT_LAB_FORWARD_NEIGHBOR_WIDTH
                work_forward_tail += lab_forward_supported_
                                         ? jnum_true % MTP_OPT_LAB_FORWARD_NEIGHBOR_WIDTH
                                         : jnum_true;
#else
                work_forward_tail += jnum_true;
#endif
#if defined(MTP_OPT_LAB_NEIGHBOR_WIDTH) && defined(MTP_LAB_SEPARABLE_KERNEL)
                work_tail += lab_generated_basic_ ? jnum_true % MTP_OPT_LAB_NEIGHBOR_WIDTH : jnum_true;
#else
                work_tail += jnum_true;
#endif
            }
#ifdef MTP_OPT_LAB_PROFILE_STAGES
            if (profile)
                lab_profile_neighbor_count_ += jnum_true;
#endif
            for (int i = 0; i < basic_count; ++i)
                batch[i * width + lane] = moment_vals[i];
        }
#ifdef MTP_OPT_LAB_PROFILE_STAGES
        if (profile)
        {
            const auto now = ProfileClock::now();
            lab_profile_forward_ns_ += elapsed_ns(stage_start, now);
            stage_start = now;
            ++lab_profile_batches_;
        }
#endif
#if defined(MTP_OPT_LAB_GRAPH_COMPACT) || defined(MTP_OPT_LAB_GRAPH_RUNTIME)
        auto graph_rule = [&](int i) -> alpha_times_t
        {
#ifdef MTP_OPT_LAB_GRAPH_RUNTIME
            if (lab_runtime_graph_)
            {
                const auto &r = lab_graph_rules_[i];
                return {r.left, r.right, r.coefficient, r.out};
            }
#else
            if (lab_generated_graph_)
            {
                const auto &r = MLIPOptGraphLab::rules[i];
                return {r.left, r.right, r.coefficient, r.out};
            }
#endif
            return alpha_index_times[i];
        };
#endif
        int graph_begin = 0;
#ifdef MTP_FOLD_TERMINAL_ENERGY
        if constexpr (FoldEnergy)
        {
            if (active < width)
                for (int i = 0; i < basic_count; ++i)
                    std::fill(batch + i * width + active, batch + (i + 1) * width, 0.0);
            terminal_energy_.forward<width>(batch);
            graph_begin = alpha_times_group_count;
        }
#endif
#ifdef MTP_OPT_LAB_GRAPH_AOT
        if (!FoldEnergy && lab_generated_graph_)
        {
            MLIPOptGraphLab::forward_prefix<LabGraphReal, width>(batch);
            graph_begin = MLIPOptGraphLab::prefix_groups;
        }
#endif
#ifdef MTP_OPT_LAB_GRAPH_VECTOR
#ifdef MTP_OPT_LAB_GRAPH_LEAF_COMPACT
        if (!FoldEnergy && compact_force_graph)
        {
            MLIPOptGraphCPU::forward<LabGraphReal, width>(
                lab_force_graph_.rules.data(), lab_force_graph_.groups.data(),
                static_cast<int>(lab_force_graph_.groups.size()), batch);
            graph_begin = alpha_times_group_count;
        }
        else
#endif
            if (!FoldEnergy && lab_runtime_graph_)
        {
#ifdef MTP_OPT_LAB_GRAPH_LEAF_SKIP
            const auto *terminal = Nonlinear || need_energy ? nullptr : lab_graph_terminal_.data();
#else
            const unsigned char *terminal = nullptr;
#endif
#ifdef MTP_OPT_LAB_TERMINAL_PROJECTION
            if constexpr (Nonlinear)
                terminal = lab_projection_plan_.skip.data();
#endif
            MLIPOptGraphCPU::forward<LabGraphReal, width>(
                lab_graph_rules_.data(), alpha_times_groups, alpha_times_group_count, batch,
                terminal);
            graph_begin = alpha_times_group_count;
        }
#endif
        for (int g = graph_begin; g < alpha_times_group_count; ++g)
        {
            const alpha_times_group_t &group = alpha_times_groups[g];
#ifdef MTP_OPT_LAB_GRAPH_LEAF_SKIP
            if (!Nonlinear && !need_energy && lab_graph_terminal_[group.id])
                continue;
#endif
            if (group.assign)
            {
#if defined(MTP_OPT_LAB_GRAPH_COMPACT) || defined(MTP_OPT_LAB_GRAPH_RUNTIME)
                const alpha_times_t first = graph_rule(group.begin);
#elif defined(MTP_OPT_LAB_GRAPH_VALUE_COPY)
                const alpha_times_t first = alpha_index_times[group.begin];
#else
                const alpha_times_t &first = alpha_index_times[group.begin];
#endif
#ifdef MTP_OPT_LAB_GRAPH_HOIST
                const int first_left = first.l1 * width, first_right = first.l2 * width;
                const int first_coefficient = first.c;
#endif
                alignas(64) LabGraphReal acc[width];
#pragma omp simd
                for (int lane = 0; lane < width; ++lane)
#ifdef MTP_OPT_LAB_GRAPH_HOIST
                    acc[lane] =
                        first_coefficient * batch[first_left + lane] * batch[first_right + lane];
#else
                    acc[lane] =
                        first.c * batch[first.l1 * width + lane] * batch[first.l2 * width + lane];
#endif
                for (int i = group.begin + 1; i < group.end; ++i)
                {
#if defined(MTP_OPT_LAB_GRAPH_COMPACT) || defined(MTP_OPT_LAB_GRAPH_RUNTIME)
                    const alpha_times_t term = graph_rule(i);
#elif defined(MTP_OPT_LAB_GRAPH_VALUE_COPY)
                    const alpha_times_t term = alpha_index_times[i];
#else
                    const alpha_times_t &term = alpha_index_times[i];
#endif
#ifdef MTP_OPT_LAB_GRAPH_HOIST
                    const int left = term.l1 * width, right = term.l2 * width;
                    const int coefficient = term.c;
#endif
#pragma omp simd
                    for (int lane = 0; lane < width; ++lane)
#ifdef MTP_OPT_LAB_GRAPH_HOIST
                        acc[lane] += coefficient * batch[left + lane] * batch[right + lane];
#else
                        acc[lane] +=
                            term.c * batch[term.l1 * width + lane] * batch[term.l2 * width + lane];
#endif
                }
#pragma omp simd
                for (int lane = 0; lane < width; ++lane)
                    batch[group.id * width + lane] = acc[lane];
            }
            else
            {
                for (int i = group.begin; i < group.end; ++i)
                {
#if defined(MTP_OPT_LAB_GRAPH_COMPACT) || defined(MTP_OPT_LAB_GRAPH_RUNTIME)
                    const alpha_times_t term = graph_rule(i);
#elif defined(MTP_OPT_LAB_GRAPH_VALUE_COPY)
                    const alpha_times_t term = alpha_index_times[i];
#else
                    const alpha_times_t &term = alpha_index_times[i];
#endif
#ifdef MTP_OPT_LAB_GRAPH_HOIST
                    const int left = term.l1 * width, right = term.l2 * width;
                    const int coefficient = term.c;
#endif
#pragma omp simd
                    for (int lane = 0; lane < width; ++lane)
#ifdef MTP_OPT_LAB_GRAPH_HOIST
                        batch[group.id * width + lane] +=
                            coefficient * batch[left + lane] * batch[right + lane];
#else
                        batch[group.id * width + lane] +=
                            term.c * batch[term.l1 * width + lane] * batch[term.l2 * width + lane];
#endif
                }
            }
        }
#ifdef MTP_OPT_LAB_FP32_GRAPH
        std::fill(lab_adjoints_f32_.begin(), lab_adjoints_f32_.end(), 0.0f);
#else
        if constexpr (!FoldEnergy)
            std::fill(lab_adjoints_.begin(), lab_adjoints_.end(), 0.0);
#endif
        alignas(64) double energy[width] = {};
#ifdef MTP_FOLD_TERMINAL_ENERGY
        if constexpr (FoldEnergy)
        {
            for (int lane = 0; lane < active; ++lane)
                energy[lane] = specie_coeffs[lab_sites_[lane].central_type];
            terminal_energy_.energy_and_seed<width>(batch, grad, energy);
        }
        else
#endif
            if constexpr (Nonlinear)
        {
#ifdef MTP_OPT_LAB_PROFILE_STAGES
            auto head_stage_start = ProfileClock::now();
            const auto finish_head_part = [&](int part)
            {
                if (profile)
                {
                    const auto now = ProfileClock::now();
                    lab_profile_head_parts_[part] += elapsed_ns(head_stage_start, now);
                    head_stage_start = now;
                }
            };
#endif
            if (neural_.hidden1.empty())
            {
                alignas(64) double q0[width] = {}, q1[width] = {};
                const double *projection0 = moment_coeffs;
                const double *projection1 = moment_coeffs + alpha_scalar_moments;
                for (int lane = 0; lane < active; ++lane)
                {
                    const int species = lab_sites_[lane].central_type;
                    q0[lane] = descriptor_bias_[species];
                    q1[lane] = descriptor_bias_[species_count + species];
                }
                for (int i = 0; i < alpha_scalar_moments; ++i)
                {
                    const auto *moment = scalar_value(i);
#pragma omp simd
                    for (int lane = 0; lane < width; ++lane)
                    {
                        q0[lane] += projection0[i] * double(moment[lane]);
                        q1[lane] += projection1[i] * double(moment[lane]);
                    }
                }
#ifdef MTP_OPT_LAB_PROFILE_STAGES
                finish_head_part(0);
#endif
                alignas(64) double dq0[width] = {}, dq1[width] = {};
                const auto evaluate_head = batched_head_ == MLIPCore::mlip::MODEL_MTPM_FS
                                               ? MLIPCore::Cpu::fs_head
                                               : MLIPCore::Cpu::q2_head;
                for (int lane = 0; lane < active; ++lane)
                {
                    double dq[2];
                    const double value = evaluate_head(head_coefficients_.data(), q0[lane], q1[lane],
                                                       need_energy, dq);
                    if (need_energy)
                        energy[lane] = specie_coeffs[lab_sites_[lane].central_type] + value;
                    dq0[lane] = dq[0];
                    dq1[lane] = dq[1];
                }
#ifdef MTP_OPT_LAB_PROFILE_STAGES
                finish_head_part(1);
#endif
                for (int i = 0; i < alpha_scalar_moments; ++i)
                {
                    const int off = alpha_moment_mapping[i] * width;
#pragma omp simd
                    for (int lane = 0; lane < width; ++lane)
                        grad[off + lane] = projection0[i] * dq0[lane] + projection1[i] * dq1[lane];
                }
            }
            else
            {
                auto *projected = projected_.data();
                auto *response = projected_gradient_.data();
                // Reuse each loaded moment across four descriptor rows.
                int projected_rows = 0;
                constexpr int tile = 4;
                for (; projected_rows + tile <= descriptors_; projected_rows += tile)
                {
                    auto *q = projected + static_cast<std::size_t>(projected_rows) * width;
                    std::fill_n(q, tile * width, 0.0);
                    for (int row = 0; row < tile; ++row)
                        for (int lane = 0; lane < active; ++lane)
                            q[row * width + lane] =
                                descriptor_bias_[(projected_rows + row) * species_count +
                                                 lab_sites_[lane].central_type];
                    const double *projection =
                        moment_coeffs + projected_rows * alpha_scalar_moments;
                    for (int i = 0; i < alpha_scalar_moments; ++i)
                    {
                        const auto *moment = scalar_value(i);
                        for (int row = 0; row < tile; ++row)
                        {
                            const double coefficient = projection[row * alpha_scalar_moments + i];
#pragma omp simd
                            for (int lane = 0; lane < width; ++lane)
                                q[row * width + lane] += coefficient * double(moment[lane]);
                        }
                    }
                }
                for (int p = projected_rows; p < descriptors_; ++p)
                {
                    auto *q = projected + static_cast<std::size_t>(p) * width;
                    const double *bias = descriptor_bias_.data() + p * species_count;
                    const double *projection = moment_coeffs + p * alpha_scalar_moments;
                    std::fill_n(q, width, 0.0);
                    for (int lane = 0; lane < active; ++lane)
                        q[lane] = bias[lab_sites_[lane].central_type];
                    for (int i = 0; i < alpha_scalar_moments; ++i)
                    {
                        const auto *moment = scalar_value(i);
                        const double coefficient = projection[i];
#pragma omp simd
                        for (int lane = 0; lane < width; ++lane)
                            q[lane] += coefficient * double(moment[lane]);
                    }
                }
#ifdef MTP_OPT_LAB_PROFILE_STAGES
                finish_head_part(0);
#endif
                std::fill(projected_gradient_.begin(), projected_gradient_.end(), 0.0);
                for (int lane = 0; lane < active; ++lane)
                {
                    for (int p = 0; p < descriptors_; ++p)
                        head_input_[p] = projected[static_cast<std::size_t>(p) * width + lane];
                    const double value = MLIPCore::Cpu::neural_head(
                        head_coefficients_.data(), descriptors_, static_cast<int>(neural_.hidden1.size()),
                        static_cast<int>(neural_.hidden2.size()), activation_, head_input_.data(),
                        need_energy, head_gradient_.data(), neural_);
                    if (need_energy)
                        energy[lane] = specie_coeffs[lab_sites_[lane].central_type] + value;
                    for (int p = 0; p < descriptors_; ++p)
                        response[static_cast<std::size_t>(p) * width + lane] = head_gradient_[p];
                }
#ifdef MTP_OPT_LAB_PROFILE_STAGES
                finish_head_part(1);
#endif
                // Keep a moment's adjoint local while adding rows in projection order.
                int seeded_rows = 0;
                for (; seeded_rows + tile <= descriptors_; seeded_rows += tile)
                {
                    const double *dq = response + static_cast<std::size_t>(seeded_rows) * width;
                    const double *projection = moment_coeffs + seeded_rows * alpha_scalar_moments;
                    for (int i = 0; i < alpha_scalar_moments; ++i)
                    {
                        double *seed = grad + alpha_moment_mapping[i] * width;
#pragma omp simd
                        for (int lane = 0; lane < width; ++lane)
                        {
                            double value = seed[lane];
                            for (int row = 0; row < tile; ++row)
                                value += projection[row * alpha_scalar_moments + i] *
                                         dq[row * width + lane];
                            seed[lane] = value;
                        }
                    }
                }
                for (int p = seeded_rows; p < descriptors_; ++p)
                {
                    const double *dq = response + static_cast<std::size_t>(p) * width;
                    const double *projection = moment_coeffs + p * alpha_scalar_moments;
                    for (int i = 0; i < alpha_scalar_moments; ++i)
                    {
                        const int off = alpha_moment_mapping[i] * width;
                        const double coefficient = projection[i];
#pragma omp simd
                        for (int lane = 0; lane < width; ++lane)
                            grad[off + lane] += coefficient * dq[lane];
                    }
                }
            }
#ifdef MTP_OPT_LAB_PROFILE_STAGES
            finish_head_part(2);
#endif
        }
        else
        {
            if (need_energy)
            {
                for (int lane = 0; lane < active; ++lane)
                    energy[lane] = specie_coeffs[lab_sites_[lane].central_type];
                for (int i = 0; i < alpha_scalar_moments; ++i)
                {
                    const int off = alpha_moment_mapping[i] * width;
                    const double coeff = moment_coeffs[i];
#pragma omp simd
                    for (int lane = 0; lane < width; ++lane)
                        energy[lane] += coeff * batch[off + lane];
                }
            }
#ifdef MTP_OPT_LAB_GRAPH_LEAF_COMPACT
            if (compact_force_graph)
            {
                for (const auto &seed : lab_force_graph_.seeds)
                {
                    const int off = seed.id * width;
                    const LabGraphReal coeff = static_cast<LabGraphReal>(seed.coefficient);
#pragma omp simd
                    for (int lane = 0; lane < width; ++lane)
                        grad[off + lane] = coeff;
                }
            }
            else
#endif
            for (int i = 0; i < alpha_scalar_moments; ++i)
            {
                const int off = alpha_moment_mapping[i] * width;
                const LabGraphReal coeff = static_cast<LabGraphReal>(moment_coeffs[i]);
#pragma omp simd
                for (int lane = 0; lane < width; ++lane)
                    grad[off + lane] = coeff;
            }
        }
#ifdef MTP_OPT_LAB_PROFILE_STAGES
        if (profile)
        {
            const auto now = ProfileClock::now();
            lab_profile_graph_forward_ns_ += elapsed_ns(stage_start, now);
            stage_start = now;
        }
#endif
#ifdef MTP_OPT_LAB_FORWARD_GRAPH_PROMOTE
        using ReverseMomentReal = double;
        lab_moments_.resize(static_cast<size_t>(graph_moments) * width);
        auto *reverse_batch = lab_moments_.data();
#pragma omp simd
        for (int i = 0; i < graph_moments * width; ++i)
            reverse_batch[i] = batch[i];
#else
        using ReverseMomentReal = LabGraphReal;
        const auto *reverse_batch = batch;
#endif
        int graph_reverse_begin = alpha_index_times_count - 1;
#ifdef MTP_FOLD_TERMINAL_ENERGY
        if constexpr (FoldEnergy)
        {
            terminal_energy_.backward<width>(batch, grad);
            graph_reverse_begin = -1;
        }
#endif
#ifdef MTP_OPT_LAB_GRAPH_AOT
        if (!FoldEnergy && lab_generated_graph_)
        {
            MLIPOptGraphLab::reverse_suffix<LabGraphReal, width>(batch, grad);
            graph_reverse_begin -= MLIPOptGraphLab::reverse_terms;
        }
#endif
#ifdef MTP_OPT_LAB_GRAPH_VECTOR
#ifdef MTP_OPT_LAB_GRAPH_LEAF_COMPACT
        if (!FoldEnergy && compact_force_graph)
        {
#ifdef MTP_OPT_LAB_GRAPH_REVERSE_PLAN
#ifdef MTP_OPT_LAB_GRAPH_TERMINAL_WEIGHTS
#ifdef MTP_OPT_LAB_FP32_GRAPH
            const auto &terminal_weights = lab_terminal32_;
#else
            const auto &terminal_weights = lab_terminal64_;
#endif
            MLIPOptGraphCPU::reverse_planned<LabGraphReal, width, MTP_OPT_LAB_GRAPH_TERMINAL_WEIGHTS>(
                lab_force_reverse_plan_, lab_force_graph_.rules.data(), batch, grad, &lab_force_graph_,
                &terminal_weights);
#else
            constexpr int residency =
                MTP_OPT_LAB_GRAPH_REVERSE_PLAN >= 4 ? MTP_OPT_LAB_GRAPH_REVERSE_PLAN - 3 : 0;
            MLIPOptGraphCPU::reverse_planned<LabAdjointReal, width, 0, LabGraphReal, residency>(
                lab_force_reverse_plan_, lab_force_graph_.rules.data(), batch, grad,
                &lab_force_graph_);
#endif
#else
            MLIPOptGraphCPU::reverse_force<LabGraphReal, width>(lab_force_graph_, batch, grad);
#endif
            graph_reverse_begin = -1;
        }
        else
#endif
            if (!FoldEnergy && lab_runtime_graph_)
        {
#ifdef MTP_OPT_LAB_GRAPH_REVERSE_PLAN
            MLIPOptGraphCPU::reverse_planned<LabAdjointReal, width, 0, ReverseMomentReal>(
                lab_reverse_plan_, lab_graph_rules_.data(), reverse_batch, grad);
#else
            MLIPOptGraphCPU::reverse<LabAdjointReal, width>(lab_graph_rules_.data(),
                                                            alpha_index_times_count, batch, grad);
#endif
            graph_reverse_begin = -1;
        }
#endif
        for (int i = graph_reverse_begin; i >= 0; --i)
        {
#if defined(MTP_OPT_LAB_GRAPH_COMPACT) || defined(MTP_OPT_LAB_GRAPH_RUNTIME)
            const alpha_times_t term = graph_rule(i);
#elif defined(MTP_OPT_LAB_GRAPH_VALUE_COPY)
            const alpha_times_t term = alpha_index_times[i];
#else
            const auto &term = alpha_index_times[i];
#endif
            const int left = term.l1 * width, right = term.l2 * width;
            const int out = term.id * width, c = term.c;
#ifdef MTP_OPT_LAB_GRAPH_FUSE
#pragma omp simd
            for (int lane = 0; lane < width; ++lane)
            {
                grad[right + lane] += grad[out + lane] * c * batch[left + lane];
                grad[left + lane] += grad[out + lane] * c * batch[right + lane];
            }
#else
#pragma omp simd
            for (int lane = 0; lane < width; ++lane)
                grad[right + lane] += grad[out + lane] * c * batch[left + lane];
#pragma omp simd
            for (int lane = 0; lane < width; ++lane)
                grad[left + lane] += grad[out + lane] * c * batch[right + lane];
#endif
        }
#ifdef MTP_OPT_LAB_PROFILE_STAGES
        if (profile)
        {
            const auto now = ProfileClock::now();
            lab_profile_graph_reverse_ns_ += elapsed_ns(stage_start, now);
            stage_start = now;
        }
#endif
        for (int lane = 0; lane < active; ++lane)
        {
            auto &slot = lab_sites_[lane];
            const int ati = slot.atom;
            const int jnum_true = slot.count;
            double *ivec = x[ati];
            const double buff_site_energy = energy[lane];
#ifndef MTP_OPT_LAB_DIRECT_CONTRACTION
            double *moment_jacobian = slot.jacobian.data();
#endif
            int *jlist_true = slot.neighbors.data();
            double *site_energy_ders_wrt_moments_ = slot.gradient.data();
            for (int i = 0; i < basic_count; ++i)
                site_energy_ders_wrt_moments_[i] = grad[i * width + lane];
            if (need_energy)
                en += buff_site_energy;
            if (p_site_en != NULL)
                p_site_en[ati] = buff_site_energy;

            // Contract each neighbor with the basic-moment adjoints.
#if defined(MTP_OPT_LAB_NEIGHBOR_WIDTH) && defined(MTP_LAB_SEPARABLE_KERNEL)
            constexpr int neighbor_width = MTP_OPT_LAB_NEIGHBOR_WIDTH;
            alignas(64) double neighbor_result[3 * neighbor_width];
            const int tiled_neighbors =
                lab_generated_basic_ ? (jnum_true / neighbor_width) * neighbor_width : 0;
#endif
#ifdef MTP_OPT_LAB_FORCE_ACCUM
            double center0 = 0.0, center1 = 0.0, center2 = 0.0;
#endif
            for (int j = 0; j < jnum_true; ++j)
            {
#ifdef MTP_OPT_LAB_PROFILE_STAGES
                const bool edge_sample = profile && ((j & 15) == 0);
                ProfileTime edge_start;
                if (edge_sample)
                    edge_start = ProfileClock::now();
#endif
#ifdef MTP_OPT_LAB_DIRECT_CONTRACTION
                const int atj = jlist_true[j];
                double der0 = 0.0, der1 = 0.0, der2 = 0.0;
#if defined(MTP_OPT_LAB_NEIGHBOR_WIDTH) && defined(MTP_LAB_SEPARABLE_KERNEL)
                if (j < tiled_neighbors)
                {
                    const int neighbor_lane = j % neighbor_width;
                    if (neighbor_lane == 0)
                    {
#ifdef MTP_OPT_LAB_SHARED_NEIGHBOR_CACHE
                        if (lab_forward_supported_)
                        {
                            constexpr int fw = MTP_OPT_LAB_FORWARD_NEIGHBOR_WIDTH;
                            using L = MLIPOptNeighborCPU::Layout<MLIPOptLab::neighbor_radial_count,
                                                                 MLIPOptLab::neighbor_degree_count>;
                            alignas(64) double packed[L::fields * neighbor_width];
                            const double *block;
                            if constexpr (neighbor_width == fw)
                                block = slot.shared_cache.data() +
                                        static_cast<size_t>(j / fw) * L::fields * fw;
                            else
                            {
                                for (int field = 0; field < L::fields; ++field)
                                    for (int lane = 0; lane < neighbor_width; ++lane)
                                        packed[field * neighbor_width + lane] =
                                            slot.shared_cache[L::offset<fw>(j + lane, field)];
                                block = packed;
                            }
#ifdef MTP_OPT_LAB_ANGULAR_CONTRACTION
                            MLIPOptLab::contract_angular_shared<
                                neighbor_width, MTP_OPT_LAB_ANGULAR_CONTRACTION == 2>(
#else
                            MLIPOptLab::contract_shared<neighbor_width>(
#endif
                                block, x, jlist_true + j, ivec, site_energy_ders_wrt_moments_,
                                neighbor_result);
                        }
                        else
#endif
                        {
#ifdef MTP_OPT_LAB_ANGULAR_CONTRACTION
                            MLIPOptLab::contract_angular_neighbors<
                                neighbor_width, MTP_OPT_LAB_ANGULAR_CONTRACTION == 2>(
                                slot.radial_cache.data() + static_cast<size_t>(j) * 2 * max_mu,
                                max_mu, slot.geometry_inverse.data() + j, x, jlist_true + j, ivec,
                                site_energy_ders_wrt_moments_, neighbor_result);
#else
#ifdef MTP_OPT_LAB_FP32_NEIGHBOR
                        MLIPOptLab::contract_neighbors<neighbor_width, float>(
#else
                        MLIPOptLab::contract_neighbors<neighbor_width>(
#endif
                            slot.radial_cache.data() + static_cast<size_t>(j) * 2 * max_mu, max_mu,
                            slot.geometry_dist.data() +
                                static_cast<size_t>(j) * max_alpha_index_basic,
                            max_alpha_index_basic,
                            slot.geometry_coords.data() +
                                static_cast<size_t>(j) * (max_alpha_index_basic + 1),
                            slot.geometry_inverse.data() + j, x, jlist_true + j, ivec,
                            site_energy_ders_wrt_moments_, neighbor_result);
#endif
                        }
                    }
                    der0 = neighbor_result[neighbor_lane];
                    der1 = neighbor_result[neighbor_width + neighbor_lane];
                    der2 = neighbor_result[2 * neighbor_width + neighbor_lane];
                }
                else
#endif
#ifdef MTP_OPT_LAB_SHARED_NEIGHBOR_CACHE
                    if (lab_forward_supported_)
                {
                    using L = MLIPOptNeighborCPU::Layout<MLIPOptLab::neighbor_radial_count,
                                                         MLIPOptLab::neighbor_degree_count>;
                    alignas(64) double block[L::fields];
                    for (int field = 0; field < L::fields; ++field)
                        block[field] =
                            slot.shared_cache[L::offset<MTP_OPT_LAB_FORWARD_NEIGHBOR_WIDTH>(j,
                                                                                            field)];
                    double result[3];
#ifdef MTP_OPT_LAB_ANGULAR_CONTRACTION
                    MLIPOptLab::contract_angular_shared<1, MTP_OPT_LAB_ANGULAR_CONTRACTION == 2>(
#else
                    MLIPOptLab::contract_shared<1>(
#endif
                        block, x, jlist_true + j, ivec, site_energy_ders_wrt_moments_, result);
                    der0 = result[0];
                    der1 = result[1];
                    der2 = result[2];
                }
                else
#endif
                {
                    const double rvec[3] = {x[atj][0] - ivec[0], x[atj][1] - ivec[1],
                                            x[atj][2] - ivec[2]};
#ifdef MTP_OPT_LAB_GEOMETRY_CACHE
                    const double rijinv = slot.geometry_inverse[j];
                    const double *edge_dist_powers =
                        slot.geometry_dist.data() + static_cast<size_t>(j) * max_alpha_index_basic;
                    const coordpow_t *edge_coords_powers =
                        slot.geometry_coords.data() +
                        static_cast<size_t>(j) * (max_alpha_index_basic + 1);
#else
                    const double rijinv =
                        1.0 / sqrt(rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]);
                    for (int k = 1; k < max_alpha_index_basic; ++k)
                    {
                        dist_powers[k] = dist_powers[k - 1] * rijinv;
                        coords_powers[k + 1] = {coords_powers[k].x * rvec[0],
                                                coords_powers[k].y * rvec[1],
                                                coords_powers[k].z * rvec[2]};
                    }
                    const double *edge_dist_powers = dist_powers;
                    const coordpow_t *edge_coords_powers = coords_powers;
#endif
                    const double *radial =
                        slot.radial_cache.data() + static_cast<size_t>(j) * 2 * max_mu;
#if defined(MTP_OPT_LAB_BASIC) && defined(MTP_LAB_DIRECT_KERNEL)
                    if (lab_generated_basic_)
                    {
                        double result[3];
#ifdef MTP_OPT_LAB_ANGULAR_CONTRACTION
                        MLIPOptLab::contract_angular_neighbors<1, MTP_OPT_LAB_ANGULAR_CONTRACTION ==
                                                                      2>(
                            radial, max_mu, &rijinv, x, jlist_true + j, ivec,
                            site_energy_ders_wrt_moments_, result);
#else
#ifdef MTP_LAB_SEPARABLE_KERNEL
                        MLIPOptLab::contract_separable(radial, radial + max_mu, edge_dist_powers,
#else
                        MLIPOptLab::contract(radial, radial + max_mu, edge_dist_powers,
#endif
                                                       edge_coords_powers, rvec, rijinv,
                                                       site_energy_ders_wrt_moments_, result);
#endif
                        der0 = result[0];
                        der1 = result[1];
                        der2 = result[2];
                    }
                    else
#endif
                    {
#pragma omp simd reduction(+ : der0, der1, der2)
                        for (int i = 0; i < basic_count; ++i)
                        {
                            const auto &index = alpha_index_basic[i];
                            const int k = nu_arr_list[i];
                            const double val = radial[index.mu] * edge_dist_powers[k];
                            const double der =
                                radial[max_mu + index.mu] * edge_dist_powers[k] - k * val * rijinv;
                            const double pow0 = edge_coords_powers[index.b1 + 1].x;
                            const double pow1 = edge_coords_powers[index.b2 + 1].y;
                            const double pow2 = edge_coords_powers[index.b3 + 1].z;
                            const double mult = pow0 * pow1 * pow2 * der * rijinv;
                            const double coeff = site_energy_ders_wrt_moments_[i];
                            der0 += coeff *
                                    (mult * rvec[0] +
                                     index.b1 * val * edge_coords_powers[index.b1].x * pow1 * pow2);
                            der1 += coeff *
                                    (mult * rvec[1] +
                                     index.b2 * val * edge_coords_powers[index.b2].y * pow0 * pow2);
                            der2 += coeff *
                                    (mult * rvec[2] +
                                     index.b3 * val * edge_coords_powers[index.b3].z * pow0 * pow1);
                        }
                    }
                }
#else
                const double *jac0 = moment_jacobian + (j * 3 + 0) * basic_count;
                const double *jac1 = moment_jacobian + (j * 3 + 1) * basic_count;
                const double *jac2 = moment_jacobian + (j * 3 + 2) * basic_count;
                double der0 = 0.0;
                double der1 = 0.0;
                double der2 = 0.0;
#pragma omp simd reduction(+ : der0, der1, der2)
                for (int i = 0; i < basic_count; ++i)
                {
                    const double coeff = site_energy_ders_wrt_moments_[i];
                    der0 += coeff * jac0[i];
                    der1 += coeff * jac1[i];
                    der2 += coeff * jac2[i];
                }
                const int atj = jlist_true[j];
#endif
#ifdef MTP_OPT_LAB_PROFILE_STAGES
                ProfileTime scatter_start;
                if (edge_sample)
                {
                    scatter_start = ProfileClock::now();
                    auto edge_ns = elapsed_ns(edge_start, scatter_start);
#if defined(MTP_OPT_LAB_NEIGHBOR_WIDTH) && defined(MTP_LAB_SEPARABLE_KERNEL)
                    // Width divides the sampling interval; a sampled tile includes W neighbors.
                    if (j < tiled_neighbors)
                        edge_ns /= neighbor_width;
#endif
                    lab_profile_edge_ns_ += edge_ns;
                }
#endif
#ifdef MTP_OPT_LAB_FORCE_ACCUM
                center0 += der0;
                center1 += der1;
                center2 += der2;
#else
                f[ati][0] += der0;
                f[ati][1] += der1;
                f[ati][2] += der2;
#endif
                f[atj][0] -= der0;
                f[atj][1] -= der1;
                f[atj][2] -= der2;

                if (vflag_global || p_site_virial != NULL)
                {
                    const double rvec[3] = {x[atj][0] - ivec[0], x[atj][1] - ivec[1],
                                            x[atj][2] - ivec[2]};
                    const double derivative[3] = {der0, der1, der2};
                    double edge_virial[6];
                    MLIPOpt::standard_virial(rvec, derivative, edge_virial);
                    if (vflag_global)
                        for (int component = 0; component < 6; ++component)
                            virial[component] += edge_virial[component];
                    if (p_site_virial != NULL)
                        MLIPOpt::add_per_atom_virial(p_site_virial[ati], p_site_virial[atj],
                                                     edge_virial);
                }
#ifdef MTP_OPT_LAB_PROFILE_STAGES
                if (edge_sample)
                    lab_profile_scatter_ns_ += elapsed_ns(scatter_start, ProfileClock::now());
#endif
            }
#ifdef MTP_OPT_LAB_FORCE_ACCUM
            f[ati][0] += center0;
            f[ati][1] += center1;
            f[ati][2] += center2;
#endif
        }
#ifdef MTP_OPT_LAB_PROFILE_STAGES
        if (profile)
            lab_profile_reverse_ns_ += elapsed_ns(stage_start, ProfileClock::now());
#endif
    }
#ifdef MTP_OPT_LAB_PROFILE_STAGES
    if (profile && ++lab_profile_calls_ % 100 == 0)
        fprintf(
            stderr,
            "MTP_STAGE calls=%llu batches=%llu neighbors=%llu samples=%llu "
            "forward_ns=%llu graph_forward_ns=%llu graph_reverse_ns=%llu reverse_ns=%llu "
            "sample_radial_geometry_ns=%llu sample_edge_ns=%llu sample_scatter_ns=%llu rank=%d\n",
            lab_profile_calls_, lab_profile_batches_, lab_profile_neighbor_count_,
            lab_profile_samples_, lab_profile_forward_ns_, lab_profile_graph_forward_ns_,
            lab_profile_graph_reverse_ns_, lab_profile_reverse_ns_, lab_profile_radial_ns_,
            lab_profile_edge_ns_, lab_profile_scatter_ns_, comm->me);
    if (profile && lab_profile_calls_ % 100 == 0)
        fprintf(stderr,
                "MTP_HEAD rank=%d calls=%llu projection_ns=%llu head_ns=%llu seed_ns=%llu\n",
                comm->me, lab_profile_calls_, lab_profile_head_parts_[0],
                lab_profile_head_parts_[1], lab_profile_head_parts_[2]);
    if (profile && lab_profile_calls_ % 100 == 0)
        fprintf(
            stderr,
            "MTP_FORWARD rank=%d calls=%llu filter_ns=%llu basis_ns=%llu coefficients_ns=%llu geometry_ns=%llu basic_ns=%llu cache_ns=%llu\n",
            comm->me, lab_profile_calls_, lab_profile_forward_detail_[0],
            lab_profile_forward_detail_[1], lab_profile_forward_detail_[2],
            lab_profile_forward_detail_[3], lab_profile_forward_detail_[4],
            lab_profile_forward_detail_[5]);
#endif
    if (collect_work)
    {
        const int last_active = list->inum ? (list->inum - 1) % width + 1 : 0;
        const auto workspace =
            lab_workspace_counters(last_active, graph_moments, width, sizeof(LabGraphReal));
        fprintf(
            stderr,
            "MTP_TUNER_WORK {\"rank\":%d,\"centers\":%d,\"central_tail\":%d,"
            "\"candidate_neighbors\":%llu,\"effective_neighbors\":%llu,"
            "\"reverse_scalar_neighbors\":%llu,\"forward_scalar_neighbors\":%llu,"
            "\"workspace_sample\":\"last_batch\",\"energy_requested\":%d,\"logical_live_workspace_bytes\":%zu,\"workspace_capacity_bytes\":%zu}\n",
            comm->me, list->inum, list->inum % width, work_candidates, work_neighbors, work_tail,
            work_forward_tail, int(eflag_global || eflag_atom), workspace.live, workspace.capacity);
        lab_work_reported_ = true;
    }
    if (eflag_global)
        eng_vdwl += en;
    if (vflag_fdotr)
        virial_fdotr_compute();
}
