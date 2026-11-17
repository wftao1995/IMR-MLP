bool MTPGpuDirect::prepare_analytic_curvature_loss(const MTPGpuBatchRequest &geometry,
                                                   const double *direction, const double *target,
                                                   size_t count, double weight,
                                                   MTPGpuHVPPairMetrics &metrics,
                                                   GpuCacheToken &token, std::string *error)
{
    token = {};
    State::CallGuard guard{*state_};
    invalidate_forward();
#if defined(IMRMLP_HIP)
    set_error(error, "Analytical curvature training currently requires CUDA");
    return false;
#endif
    if (!state_->initialized || !state_->training_memory_budget_bytes || !direction || !target ||
        count == 0 || count != size_t(geometry.ntotal) * 3 ||
        count > size_t(std::numeric_limits<int>::max()) || !std::isfinite(weight) || weight < 0. ||
        !geometry.input_token.valid() ||
        state_->prepared_loss_generation == std::numeric_limits<std::uint64_t>::max())
    {
        set_error(error, "Invalid bounded analytical curvature request");
        return false;
    }
    for (size_t i = 0; i < count; ++i)
        if (!std::isfinite(direction[i]) || !std::isfinite(target[i]))
        {
            set_error(error, "Analytical curvature directions and targets must be finite");
            return false;
        }
    AnalyticHvpOperation operation;
    operation.training = true;
    operation.direction = direction;
    operation.direction_count = operation.product_count = count;
    if (!compute_analytic_hvp_impl(geometry, operation, error))
        return false;
    const auto reserve = [&](auto **p, size_t *capacity, size_t needed)
    {
        return state_->reserve_training(p, capacity, needed, memory_stats().tracked_device_bytes,
                                        error);
    };
    if (!reserve(&state_->d_hvp_target, &state_->capacity_hvp_target, count) ||
        !reserve(&state_->d_dloss_dforce, &state_->capacity_dloss_dforce, count) ||
        !reserve(&state_->d_hvp_metrics, &state_->capacity_hvp_metrics, 2))
        return false;
    MTP_GPU_CHECK(
        gpuMemcpy(state_->d_hvp_target, target, count * sizeof(double), gpuMemcpyHostToDevice));
    state_->runtime_stats.hvp_target_upload_bytes += count * sizeof(double);
    state_->runtime_stats.label_upload_bytes += count * sizeof(double);
    analytic_curvature_loss_kernel<<<1, 1>>>(int(count), state_->d_analytic_product,
                                             state_->d_hvp_target, weight, state_->d_dloss_dforce,
                                             state_->d_hvp_metrics);
    MTP_GPU_CHECK(gpuGetLastError());
    if (!check_training_values(state_->d_dloss_dforce, count, state_->d_training_status,
                               state_->runtime_stats.training_diagnostic_download_bytes, error))
        return false;
    double pending[2];
    MTP_GPU_CHECK(
        gpuMemcpy(pending, state_->d_hvp_metrics, sizeof(pending), gpuMemcpyDeviceToHost));
    state_->runtime_stats.hvp_metric_download_bytes += sizeof(pending);
    if (!std::isfinite(pending[0]) || !std::isfinite(pending[1]))
    {
        set_error(error, "Nonfinite analytical curvature metrics");
        return false;
    }
    state_->prepared_curvature_token = {state_->identity, ++state_->prepared_loss_generation};
    token = state_->prepared_curvature_token;
    metrics = {pending[0], pending[1]};
    ++state_->runtime_stats.analytic_curvature_loss_calls;
    guard.success = true;
    return true;
}

bool MTPGpuDirect::accumulate_analytic_curvature_gradient(const MTPGpuGradientRequest &request,
                                                          std::string *error)
{
    State::CallGuard guard{*state_};
    const auto &p = state_->pot;
    const size_t radial =
        size_t(p.species_count) * p.species_count * p.radial_func_count * p.rb_size;
    const size_t expected = radial + p.species_count + p.alpha_scalar_moments;
    if (!state_->training_memory_budget_bytes || !request.adjoints_on_device ||
        request.prepared_loss_token != state_->prepared_curvature_token ||
        !state_->prepared_curvature_token.valid() || !request.gradient ||
        expected != size_t(request.gradient_count) || request.radial_parameter_tile <= 0 ||
        (request.accumulate_gradient && !request.accumulate_gradient_on_device) ||
        (request.accumulate_gradient && !state_->gradient_valid))
    {
        set_error(error, "Invalid or stale analytical curvature gradient request");
        return false;
    }
    MTP_GPU_CHECK(gpuSetDevice(state_->device_id));
    const auto reserve = [&](auto **ptr, size_t *capacity, size_t needed)
    {
        return state_->reserve_training(ptr, capacity, needed, memory_stats().tracked_device_bytes,
                                        error);
    };
    if (!reserve(&state_->d_gradient, &state_->capacity_gradient, expected))
        return false;
    if (!request.accumulate_gradient)
        MTP_GPU_CHECK(gpuMemset(state_->d_gradient, 0, expected * sizeof(double)));
    const int tile = std::min(request.radial_parameter_tile, request.gradient_count);
    const size_t stride = 8 * size_t(p.alpha_moments_count) + 3 * size_t(p.rb_size);
    const size_t per_center = stride + tile;
    if (per_center > std::numeric_limits<size_t>::max() / sizeof(double))
    {
        set_error(error, "Analytical curvature workspace size overflow");
        return false;
    }
    const size_t used = memory_stats().tracked_device_bytes;
    const size_t cap = state_->training_memory_budget_bytes;
    // Include the old arena while choosing a replacement; reserve_training
    // frees/replaces it without exceeding the aggregate ownership budget.
    const size_t old = state_->capacity_curvature_workspace * sizeof(double);
    if (used < old || used - old > cap)
    {
        set_error(error, "Analytical curvature retained storage exceeds budget");
        return false;
    }
    const size_t available = cap - (used - old);
    const int chunk = int(std::min(
        {size_t(32), size_t(state_->forward_inum), available / (per_center * sizeof(double))}));
    if (chunk < 1)
    {
        set_error(error, "Analytical curvature budget cannot fit one center");
        return false;
    }
    if (!reserve(&state_->d_curvature_workspace, &state_->capacity_curvature_workspace,
                 size_t(chunk) * per_center))
        return false;
    double *partials = state_->d_curvature_workspace + size_t(chunk) * stride;
    for (int first = 0; first < state_->forward_inum; first += chunk)
    {
        const int count = std::min(chunk, state_->forward_inum - first);
        const double *vectors =
            state_->forward_has_neighbor_vectors ? state_->d_neighbor_vectors : nullptr;
        curvature_graph_kernel<<<count, 1>>>(
            p, first, count, state_->d_centers, state_->d_offsets, state_->d_neighbors, vectors,
            state_->d_type, state_->d_x, state_->d_analytic_direction, state_->d_dloss_dforce,
            state_->d_curvature_workspace, stride);
        MTP_GPU_CHECK(gpuGetLastError());
        for (int begin = 0; begin < request.gradient_count; begin += tile)
        {
            const int width = std::min(tile, request.gradient_count - begin);
            curvature_parameter_tile_kernel<<<count, 1>>>(
                p, first, count, state_->d_centers, state_->d_offsets, state_->d_neighbors, vectors,
                state_->d_type, state_->d_x, state_->d_analytic_direction, state_->d_dloss_dforce,
                state_->d_curvature_workspace, stride, begin, width, partials);
            curvature_parameter_reduce_kernel<<<(width + 127) / 128, 128>>>(
                partials, count, width, begin, state_->d_gradient);
            MTP_GPU_CHECK(gpuGetLastError());
        }
    }
    if (!check_training_values(state_->d_gradient, expected, state_->d_training_status,
                               state_->runtime_stats.training_diagnostic_download_bytes, error))
        return false;
    if (request.copy_gradient_to_host)
    {
        std::vector<double> pending(expected);
        MTP_GPU_CHECK(gpuMemcpy(pending.data(), state_->d_gradient, expected * sizeof(double),
                                gpuMemcpyDeviceToHost));
        state_->runtime_stats.training_gradient_download_bytes += expected * sizeof(double);
        std::copy(pending.begin(), pending.end(), request.gradient);
    }
    state_->gradient_valid = true;
    ++state_->runtime_stats.analytic_curvature_gradient_calls;
    guard.success = true;
    return true;
}
