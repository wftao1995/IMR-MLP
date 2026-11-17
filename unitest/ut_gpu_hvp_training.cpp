#include <catch2/catch_all.hpp>
#include "fixtures/gpu_hvp_training.h"
#include "train/train_nonlinear_potential.h"
#include <array>
#include <cstdlib>
#include <limits>
#include <filesystem>
#include <unistd.h>

namespace F = GpuHVPTrainingFixture;

namespace
{
void loss_close(double actual, double expected)
{
    REQUIRE(std::isfinite(actual));
    REQUIRE(std::isfinite(expected));
    REQUIRE(std::abs(actual - expected) <= F::loss_atol + F::loss_rtol * std::abs(expected));
}

void gradient_close(const Eigen::VectorXd &actual, const Eigen::VectorXd &expected)
{
    REQUIRE(actual.size() == expected.size());
    REQUIRE(actual.allFinite());
    REQUIRE(expected.allFinite());
    INFO("gradient maxabs=" << (actual - expected).cwiseAbs().maxCoeff()
                            << ", norm=" << (actual - expected).norm());
    for (int i = 0; i < actual.size(); ++i)
    {
        CAPTURE(i);
        REQUIRE(std::abs(actual[i] - expected[i]) <=
                F::gradient_atol + F::gradient_rtol * std::abs(expected[i]));
    }
}
}

TEST_CASE("HVP training CPU oracle qualifies every nonlinear parameter at fixed steps",
          "[hvp-training][cpu-oracle]")
{
    Potentials::PotMTP model;
    F::load(model);
    const int probes = GENERATE(1, 2);
    const auto input = F::frame(probes);
    const auto original = F::coefficients(model);
    REQUIRE(model.get_NL_coeffs_count() ==
            model.radial_coeff_size + model.species_count + model.alpha_scalar_moments);
    for (int i = 0; i < input.size(); ++i)
        for (int j = i + 1; j < input.size(); ++j)
        {
            const double distance = (input.pos_[i] - input.pos_[j]).norm();
            REQUIRE(std::abs(distance - 4.) > .05);
            REQUIRE(std::abs(distance - 5.) > .05);
        }
    for (double h : {1e-3, 5e-4, 2e-4, 1e-4})
    {
        CAPTURE(probes, h);
        const auto oracle = F::oracle(model, input, h);
        REQUIRE(oracle.metrics.loss > 0.);
        REQUIRE(oracle.metrics.observations == 12 * probes);
        for (const auto &group : model.nl_parameter_groups())
            if (group.name != "all")
            {
                CAPTURE(group.name);
                REQUIRE(group.end > group.begin);
                for (int i = group.begin; i < group.end; ++i)
                    for (double step : {1e-5, 5e-6})
                    {
                        CAPTURE(i, step);
                        auto changed = original;
                        changed[i] += step;
                        model.nl_set_coeffs(changed.data());
                        const double plus =
                            Training::finite_difference_hvp_loss(model, input, {.7, .5, h}).loss;
                        changed[i] = original[i] - step;
                        model.nl_set_coeffs(changed.data());
                        const double minus =
                            Training::finite_difference_hvp_loss(model, input, {.7, .5, h}).loss;
                        model.nl_set_coeffs(original.data());
                        REQUIRE(
                            oracle.gradient[i] ==
                            Catch::Approx((plus - minus) / (2 * step)).margin(3e-5).epsilon(1e-4));
                        if (group.name == "species")
                            REQUIRE(std::abs(oracle.gradient[i]) <= F::gradient_atol);
                    }
            }
        std::vector<Atoms> atoms{input};
        std::vector<Neighborhoods> neighbors{Neighborhoods(input, model.cutoff)};
        TrainNonlinear trainer(F::settings("cpu", h));
        trainer.init(atoms, neighbors, &model);
        double loss = 0.;
        Eigen::VectorXd gradient(model.get_NL_coeffs_count());
        trainer.AccumulateGard(loss, gradient);
        loss_close(loss, oracle.metrics.loss);
        gradient_close(gradient, oracle.gradient);
        REQUIRE(trainer.emonitor.nhvp == oracle.metrics.observations);
    }
    REQUIRE(F::coefficients(model) == original);
}

TEST_CASE("HVP CPU probe scaling averaging and atomic weights retain fixed semantics",
          "[hvp-training][cpu-oracle]")
{
    Potentials::PotMTP model;
    F::load(model);
    auto input = F::frame();
    const auto base = F::oracle(model, input);
    for (double scale : {.1, -3.})
    {
        auto changed = input;
        changed.hvp_directions_ *= scale;
        changed.hvp_targets_ *= scale;
        const auto actual = F::oracle(model, changed);
        loss_close(actual.metrics.loss, scale * scale * base.metrics.loss);
        gradient_close(actual.gradient, scale * scale * base.gradient);
    }
    input.hvp_directions_ = input.hvp_directions_.replicate(1, 2).eval();
    input.hvp_targets_ = input.hvp_targets_.replicate(1, 2).eval();
    input.atomic_fitness.assign(4, 17.);
    const auto duplicate = F::oracle(model, input);
    loss_close(duplicate.metrics.loss, base.metrics.loss);
    gradient_close(duplicate.gradient, base.gradient);
    REQUIRE(duplicate.metrics.observations == 2 * base.metrics.observations);
    const auto normalized = F::oracle(model, input, 1e-4, .3);
    loss_close(normalized.metrics.loss, .3 * base.metrics.loss);
    gradient_close(normalized.gradient, .3 * base.gradient);
    REQUIRE_THROWS(F::oracle(model, input, 1e-4, 1., -1.));
    REQUIRE_THROWS(F::oracle(model, input, 1e-4, std::numeric_limits<double>::infinity()));
    input.hvp_directions_.setZero();
    REQUIRE_THROWS(F::oracle(model, input));
}

TEST_CASE("HVP pair geometry and neighborhood budgets avoid copying observation payloads",
          "[hvp-training][memory][cpu-oracle]")
{
    auto input = F::frame();
    input.hessian_ = Eigen::MatrixXd::Constant(12, 12, .3);
    input.have_hessian = true;
    input.features_["caller-owned"] = std::string(1024, 'x');
    input.charges_.assign(4, .2);
    const auto geometry = Training::gpu_hvp_geometry_copy(input);
    REQUIRE(geometry.pos_ == input.pos_);
    REQUIRE(geometry.cell_ == input.cell_);
    REQUIRE(geometry.chemmap_ == input.chemmap_);
    REQUIRE(geometry.hvp_targets_.size() == 0);
    REQUIRE(geometry.hvp_directions_.size() == 0);
    REQUIRE(geometry.hessian_.size() == 0);
    REQUIRE(geometry.features_.empty());
    REQUIRE(geometry.charges_.empty());
    REQUIRE(input.hessian_.size() == 144);
    REQUIRE(input.features_.at("caller-owned").size() == 1024);
    const size_t bound = Neighborhoods::construction_memory_bound(input, 5., size_t{16} << 20);
    REQUIRE(bound > 0);
    REQUIRE_THROWS(Neighborhoods::construction_memory_bound(input, 5., bound - 1));
    REQUIRE(Neighborhoods::construction_memory_bound(input, 5., bound) == bound);
    auto extreme = input;
    extreme.pbc_ = {true, true, true};
    extreme.cell_ = 1e-100 * Eigen::Matrix3d::Identity();
    REQUIRE_THROWS(Neighborhoods::construction_memory_bound(extreme, 5., size_t{16} << 20));
    REQUIRE_THROWS(Neighborhoods::construction_memory_bound(
        input, std::numeric_limits<double>::max(), size_t{16} << 20));
    Atoms tiny;
    tiny.pos_ = {{1., 1., 1.}};
    tiny.chemmap_ = {0};
    tiny.cell_ = 20. * Eigen::Matrix3d::Identity();
    tiny.pbc_ = {false, false, false};
    REQUIRE_THROWS(Neighborhoods::construction_memory_bound(tiny, 1e-200, size_t{16} << 20));
#ifdef BOXED_NEBH
    REQUIRE_THROWS(Neighborhoods::construction_memory_bound(tiny, 1e-100, size_t{16} << 20));
#endif
    REQUIRE_THROWS(Training::hvp_probe_epsilon(input, -1, 1e-4));
    input.hvp_directions_.col(0).setZero();
    REQUIRE_THROWS(Training::hvp_probe_epsilon(input, 0, 1e-4));
}

#if !defined(IMRMLP_GPU)
TEST_CASE("HVP explicit GPU training cannot fall back in a CPU build", "[hvp-training][cpu-only]")
{
    Potentials::PotMTP model;
    F::load(model);
    std::vector<Atoms> atoms{F::frame()};
    std::vector<Neighborhoods> neighbors{Neighborhoods(atoms[0], model.cutoff)};
    const auto saved = F::coefficients(model);
    for (const char *device : {"cuda", "hip"})
    {
        REQUIRE_THROWS((
            [&]
            {
                TrainNonlinear trainer(F::settings(device));
                trainer.init(atoms, neighbors, &model);
            }()));
        REQUIRE(F::coefficients(model) == saved);
    }
}
#endif

#if defined(IMRMLP_GPU) && !defined(IMRMLP_MPI)
namespace G = MLIPCore::GpuDirect;

namespace
{
bool available()
{
    int count = 0;
    std::string error;
    const bool ok = G::MTPGpuDirect::available_device_count(&count, &error) && count > 0;
    if (std::getenv("IMRMLP_REQUIRE_GPU"))
    {
        INFO(error);
        REQUIRE(ok);
    }
    return ok;
}

std::string backend()
{
    return G::MTPGpuDirect::backend_name();
}

bool build_pair(Potentials::MTPGpuBatch &batch, const F::Pair &pair, std::string &error,
                size_t cap = size_t{16} << 20)
{
    return batch.build_bounded({&pair.plus, &pair.minus},
                               {&pair.plus_neighbors, &pair.minus_neighbors}, cap, &error);
}

F::Oracle gpu_oracle(Potentials::PotMTP &model, const Atoms &a, double step = 1e-4,
                     bool deterministic = false)
{
    Potentials::MTPGpuEvaluator evaluator;
    Potentials::MTPGpuBatch batch;
    std::string error;
    INFO(error);
    REQUIRE(evaluator.initialize_training_bounded(model, 0, size_t{64} << 20, &error));
    batch.configure_gradient_reduction(deterministic, 16);
    F::Oracle result;
    result.gradient = Eigen::VectorXd::Constant(model.get_NL_coeffs_count(), 37.);
    const double weight = Training::HVPFitSettings{.7, .5, step}.observation_weight(a);
    for (int k = 0; k < a.hvp_directions_.cols(); ++k)
    {
        F::Pair pair(a, k, step, model.cutoff);
        REQUIRE(build_pair(batch, pair, error));
        G::MTPGpuHVPPairMetrics metrics;
        const Eigen::VectorXd target = a.hvp_targets_.col(k);
        REQUIRE(batch.evaluate_hvp_pair_loss(evaluator, target.data(), target.size(), pair.epsilon,
                                             weight, metrics, &error));
        REQUIRE(batch.accumulate_prepared_gradient(evaluator, result.gradient.data(),
                                                   result.gradient.size(), k == 0,
                                                   k + 1 == a.hvp_directions_.cols(), &error));
        result.metrics.loss += metrics.loss;
        result.metrics.squared_error += metrics.squared_error;
        result.metrics.observations += 3 * a.size();
        REQUIRE(batch.owned_host_bytes() <= (size_t{16} << 20));
    }
    const auto memory = evaluator.context().memory_stats();
    const auto counters = evaluator.context().runtime_stats();
    REQUIRE(memory.training_memory_budget_bytes == (size_t{64} << 20));
    REQUIRE(memory.tracked_device_bytes <= memory.training_memory_budget_bytes);
    REQUIRE(memory.training_peak_device_bytes <= memory.training_memory_budget_bytes);
    REQUIRE(counters.hvp_pair_loss_calls == size_t(a.hvp_directions_.cols()));
    REQUIRE(counters.hvp_target_upload_bytes == size_t(a.hvp_targets_.size()) * sizeof(double));
    REQUIRE(counters.hvp_metric_download_bytes ==
            size_t(a.hvp_directions_.cols()) * 2 * sizeof(double));
    REQUIRE(counters.training_gradient_download_bytes ==
            size_t(model.get_NL_coeffs_count()) * sizeof(double));
    REQUIRE(counters.training_force_download_bytes == 0);
    REQUIRE(counters.training_force_adjoint_upload_bytes == 0);
    return result;
}

struct Sample
{
    Potentials::PotMTP model;
    std::vector<Atoms> atoms;
    std::vector<Neighborhoods> neighbors;

    explicit Sample(bool mixed = false)
    {
        F::load(model);
        for (int i = 0; i < (mixed ? 4 : 1); ++i)
        {
            auto a = F::frame(i % 2 + 1, i);
            if (mixed)
            {
                model.getEFS(a);
                a.energy_ += .03;
                a.forces_[1][0] -= .02;
                a.stress_(0, 1) += .01;
                if (i == 0)
                {
                    a.forces_.clear();
                    a.have_stress = false;
                } // E + HVP
                if (i == 1)
                {
                    a.have_energy = false;
                    a.have_stress = false;
                } // F + HVP
                if (i == 2)
                    a.clear_hvp(); // EFS only
                if (i == 3)
                {
                    a.clear_hvp();
                    a.have_energy = a.have_stress = false;
                    a.forces_.clear();
                } // empty tail
            }
            a.id = i;
            atoms.push_back(a);
            neighbors.emplace_back(a, model.cutoff);
        }
    }
};

GPSettings trainer_settings(bool gpu, bool mixed = false)
{
    auto s = F::settings(gpu ? backend() : "cpu");
    if (mixed)
    {
        s.Modify("energy_weight", ".4");
        s.Modify("force_weight", ".2");
        s.Modify("stress_weight", ".03");
        s.Modify("force_wgt_d", ".3");
        s.Modify("force_wgt_f", ".8");
        s.Modify("force_wgt_p", "1.4");
    }
    return s;
}

void monitors_equal(const ErrorMonitor &a, const ErrorMonitor &b)
{
    REQUIRE(a.nhvp == b.nhvp);
    REQUIRE(a.nforces == b.nforces);
    REQUIRE(a.nenergy == b.nenergy);
    REQUIRE(a.nstresstensor == b.nstresstensor);
    loss_close(a.loss_hvp, b.loss_hvp);
    loss_close(a.sq_hvp_error, b.sq_hvp_error);
    loss_close(a.loss_e, b.loss_e);
    loss_close(a.loss_f, b.loss_f);
    loss_close(a.loss_s, b.loss_s);
    loss_close(a.sq_energy_at_error, b.sq_energy_at_error);
    loss_close(a.sq_force_error, b.sq_force_error);
    loss_close(a.sq_stress_error, b.sq_stress_error);
}

struct Files
{
    std::filesystem::path path;

    Files()
    {
        auto pattern =
            (std::filesystem::temp_directory_path() / "gpml-hvp-training-XXXXXX").string();
        const char *p = mkdtemp(pattern.data());
        if (!p)
            throw std::runtime_error("HVP test temporary directory failed");
        path = p;
    }

    ~Files()
    {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};
}

TEST_CASE("GPU HVP pair loss and every nonlinear gradient match the qualified CPU steps",
          "[gpu][hvp-training][pair][gpu-hvp-pair][numerics]")
{
    if (!available())
        SKIP("No GPU");
    Potentials::PotMTP model;
    F::load(model);
    const int probes = GENERATE(1, 2);
    const bool deterministic = GENERATE(false, true);
    const auto input = F::frame(probes);
    for (double step : {1e-3, 5e-4, 2e-4, 1e-4})
    {
        CAPTURE(step, probes, deterministic);
        const auto cpu = F::oracle(model, input, step),
                   gpu = gpu_oracle(model, input, step, deterministic);
        loss_close(gpu.metrics.loss, cpu.metrics.loss);
        loss_close(gpu.metrics.squared_error, cpu.metrics.squared_error);
        gradient_close(gpu.gradient, cpu.gradient);
    }
    for (double scale : {.1, -3.})
    {
        auto changed = input;
        changed.hvp_directions_ *= scale;
        changed.hvp_targets_ *= scale;
        const auto cpu = F::oracle(model, changed), gpu = gpu_oracle(model, changed);
        loss_close(gpu.metrics.loss, cpu.metrics.loss);
        gradient_close(gpu.gradient, cpu.gradient);
    }
    auto duplicated = input;
    duplicated.hvp_directions_ = input.hvp_directions_.replicate(1, 2).eval();
    duplicated.hvp_targets_ = input.hvp_targets_.replicate(1, 2).eval();
    const auto cpu = F::oracle(model, input), gpu = gpu_oracle(model, duplicated);
    loss_close(gpu.metrics.loss, cpu.metrics.loss);
    gradient_close(gpu.gradient, cpu.gradient);
}

TEST_CASE("GPU HVP pair accepts independent periodic and cutoff crossing neighborhoods",
          "[gpu][hvp-training][pair][gpu-hvp-pair][topology]")
{
    if (!available())
        SKIP("No GPU");
    Potentials::PotMTP model;
    F::load(model);
    auto input = F::frame(1);
    const bool periodic = GENERATE(false, true);
    if (periodic)
    {
        input.pbc_ = {true, true, true};
        input.cell_ = 6.2 * Eigen::Matrix3d::Identity();
    }
    else
    {
        input.pos_[2] = input.pos_[0] + Eigen::RowVector3d(4., 0., 0.);
        input.hvp_directions_.col(0).setZero();
        input.hvp_directions_(6, 0) = 1.;
    }
    const auto cpu = F::oracle(model, input, 1e-3), gpu = gpu_oracle(model, input, 1e-3);
    loss_close(gpu.metrics.loss, cpu.metrics.loss);
    gradient_close(gpu.gradient, cpu.gradient);
}

TEST_CASE("GPU HVP prepared tokens reject stale labels owners forwards and malformed pairs",
          "[gpu][hvp-training][pair][gpu-hvp-pair][token]")
{
    if (!available())
        SKIP("No GPU");
    Potentials::PotMTP model;
    F::load(model);
    const auto input = F::frame(1);
    F::Pair pair(input, 0, 1e-4, model.cutoff);
    Potentials::MTPGpuEvaluator evaluator, other;
    Potentials::MTPGpuBatch batch;
    std::string error;
    INFO(error);
    REQUIRE(evaluator.initialize_training_bounded(model, 0, size_t{64} << 20, &error));
    REQUIRE(other.initialize_training_bounded(model, 0, size_t{64} << 20, &error));
    REQUIRE(build_pair(batch, pair, error));
    int offsets[] = {0, 4, 8}, centers[] = {0, 0, 0, 0, 1, 1, 1, 1};
    Eigen::VectorXd target = input.hvp_targets_.col(0);
    G::MTPGpuHVPForcePairLossRequest request;
    request.atoms_per_structure = 4;
    request.structure_offsets = offsets;
    request.center_structure = centers;
    request.target = target.data();
    request.target_count = 12;
    request.epsilon = pair.epsilon;
    request.observation_weight = .7;
    G::GpuCacheToken token;
    G::MTPGpuHVPPairMetrics metrics{31., 37.};
    REQUIRE_FALSE(evaluator.context().prepare_hvp_pair_loss(request, metrics, token, &error));
    REQUIRE(metrics.loss == 31.);
    auto forward = [&](Potentials::MTPGpuEvaluator &owner)
    {
        auto r = batch.request();
        r.copy_outputs_to_host = false;
        r.compute_global_energy = false;
        r.inference_only = false;
        REQUIRE(owner.context().compute_batch(r, &error));
        request.input_token = r.input_token;
    };
    auto prepare = [&]
    {
        forward(evaluator);
        REQUIRE(evaluator.context().prepare_hvp_pair_loss(request, metrics, token, &error));
    };
    Eigen::VectorXd gradient = Eigen::VectorXd::Constant(model.get_NL_coeffs_count(), 41.);
    G::MTPGpuGradientRequest backward;
    backward.structure_count = 2;
    backward.center_structure = centers;
    backward.gradient = gradient.data();
    backward.gradient_count = gradient.size();
    backward.adjoints_on_device = true;
    prepare();
    const auto first = token;
    backward.prepared_loss_token = first;
    REQUIRE(evaluator.context().accumulate_gradient(backward, &error));
    prepare();
    backward.prepared_loss_token = {};
    REQUIRE_FALSE(evaluator.context().accumulate_gradient(backward, &error));
    prepare();
    backward.prepared_loss_token = token;
    backward.adjoints_on_device = false;
    REQUIRE_FALSE(evaluator.context().accumulate_gradient(backward, &error));
    backward.adjoints_on_device = true;
    prepare();
    backward.prepared_loss_token = token;
    forward(evaluator);
    REQUIRE_FALSE(evaluator.context().accumulate_gradient(backward, &error));
    prepare();
    backward.prepared_loss_token = token;
    // prepare copies target data before returning: mutating caller storage must
    // not change the prepared device adjoint consumed by backward.
    const auto saved_target = target;
    target.setConstant(91.);
    Eigen::VectorXd frozen = gradient;
    REQUIRE(evaluator.context().accumulate_gradient(backward, &error));
    frozen = gradient;
    target = saved_target;
    prepare();
    backward.prepared_loss_token = token;
    REQUIRE(evaluator.context().accumulate_gradient(backward, &error));
    gradient_close(gradient, frozen);
    backward.prepared_loss_token = first;
    target[0] += .1;
    request.observation_weight = .3;
    request.epsilon *= 2;
    prepare();
    REQUIRE_FALSE(evaluator.context().accumulate_gradient(backward, &error)); // previous generation
    prepare();
    backward.prepared_loss_token = token;
    forward(other);
    REQUIRE_FALSE(other.context().accumulate_gradient(backward, &error)); // different context
    prepare();
    backward.prepared_loss_token = token;
    model.radial_coeffs[0] += .001;
    REQUIRE(evaluator.update_coefficients(model, &error));
    REQUIRE_FALSE(evaluator.context().accumulate_gradient(backward, &error));
    for (int invalid = 0; invalid < 8; ++invalid)
    {
        CAPTURE(invalid);
        prepare();
        auto bad = request;
        if (invalid == 0)
            bad.target_count = 11;
        if (invalid == 1)
            bad.target_count = std::numeric_limits<size_t>::max();
        if (invalid == 2)
            bad.epsilon = 0.;
        if (invalid == 3)
            bad.epsilon = std::numeric_limits<double>::denorm_min();
        if (invalid == 4)
            bad.observation_weight = -1.;
        if (invalid == 5)
            bad.target = nullptr;
        if (invalid == 6)
            bad.atoms_per_structure = std::numeric_limits<int>::max();
        if (invalid == 7)
            bad.observation_weight = std::numeric_limits<double>::infinity();
        metrics = {31., 37.};
        const auto previous = token;
        REQUIRE_FALSE(evaluator.context().prepare_hvp_pair_loss(bad, metrics, token, &error));
        REQUIRE(metrics.loss == 31.);
        REQUIRE(metrics.squared_error == 37.);
        REQUIRE_FALSE(token.valid());
        backward.prepared_loss_token = previous;
        REQUIRE_FALSE(evaluator.context().accumulate_gradient(backward, &error));
    }
    // A finite target can fail only after the first valid pair has completed.
    prepare();
    backward.prepared_loss_token = token;
    REQUIRE(evaluator.context().accumulate_gradient(backward, &error));
    target.setConstant(1e308);
    forward(evaluator);
    metrics = {31., 37.};
    REQUIRE_FALSE(evaluator.context().prepare_hvp_pair_loss(request, metrics, token, &error));
    REQUIRE(metrics.loss == 31.);
    target = input.hvp_targets_.col(0);
    request.epsilon = pair.epsilon;
    request.observation_weight = .7;
    prepare();
    backward.prepared_loss_token = token;
    REQUIRE(evaluator.context().accumulate_gradient(backward, &error));
    auto bad_pair = pair;
    bad_pair.minus.chemmap_[0] = 1;
    bad_pair.minus_neighbors.init(bad_pair.minus, model.cutoff);
    REQUIRE(build_pair(batch, bad_pair, error));
    REQUIRE_FALSE(batch.evaluate_hvp_pair_loss(evaluator, target.data(), target.size(),
                                               pair.epsilon, .7, metrics, &error));
}

TEST_CASE("GPU EFS and HVP prepared losses cannot reuse each other's adjoints",
          "[gpu][hvp-training][pair][gpu-hvp-pair][token]")
{
    if (!available())
        SKIP("No GPU");
    Potentials::PotMTP model;
    F::load(model);
    const auto input = F::frame(1);
    F::Pair pair(input, 0, 1e-4, model.cutoff);
    Potentials::MTPGpuEvaluator evaluator;
    Potentials::MTPGpuBatch batch;
    std::string error;
    INFO(error);
    REQUIRE(evaluator.initialize_training_bounded(model, 0, size_t{64} << 20, &error));
    REQUIRE(build_pair(batch, pair, error));
    int offsets[] = {0, 4, 8}, centers[] = {0, 0, 0, 0, 1, 1, 1, 1};
    Eigen::VectorXd target = input.hvp_targets_.col(0);
    auto forward = batch.request();
    forward.copy_outputs_to_host = false;
    forward.compute_global_energy = false;
    REQUIRE(evaluator.context().compute_batch(forward, &error));
    G::MTPGpuHVPForcePairLossRequest request;
    request.atoms_per_structure = 4;
    request.structure_offsets = offsets;
    request.center_structure = centers;
    request.target = target.data();
    request.target_count = 12;
    request.epsilon = pair.epsilon;
    request.observation_weight = .7;
    request.input_token = forward.input_token;
    G::MTPGpuHVPPairMetrics metrics;
    G::GpuCacheToken token;
    REQUIRE(evaluator.context().prepare_hvp_pair_loss(request, metrics, token, &error));
    Eigen::VectorXd gradient(model.get_NL_coeffs_count());
    std::array<double, 7> efs;
    REQUIRE(batch.evaluate_loss(evaluator, {.1, .2}, {.3, .4}, std::vector<double>(24, .01),
                                std::vector<double>(8, .2), std::vector<double>(18, .03), {.1, .1},
                                efs, true, true, &error));
    G::MTPGpuGradientRequest backward;
    backward.structure_count = 2;
    backward.center_structure = centers;
    backward.gradient = gradient.data();
    backward.gradient_count = gradient.size();
    backward.adjoints_on_device = true;
    backward.prepared_loss_token = token;
    REQUIRE_FALSE(evaluator.context().accumulate_gradient(backward, &error));
    REQUIRE(batch.evaluate_hvp_pair_loss(evaluator, target.data(), target.size(), pair.epsilon, .7,
                                         metrics, &error));
    backward.prepared_loss_token = {};
    REQUIRE_FALSE(evaluator.context().accumulate_gradient(backward, &error));
    REQUIRE(batch.evaluate_hvp_pair_loss(evaluator, target.data(), target.size(), pair.epsilon, .7,
                                         metrics, &error));
    REQUIRE(batch.accumulate_prepared_gradient(evaluator, gradient.data(), gradient.size(), true,
                                               true, &error));
    // Raw EFS loss must not read omitted outputs or stale buffers retained
    // from an earlier full EFS forward. The adapter performs its own forward.
    for (bool warm : {false, true})
        for (int missing = 0; missing < 3; ++missing)
        {
            CAPTURE(warm, missing);
            Potentials::MTPGpuEvaluator owner;
            REQUIRE(owner.initialize_training_bounded(model, 0, size_t{64} << 20, &error));
            std::vector<double> te{.1, .2}, ew{.3, .4}, tf(24, .01), fw(8, .2), ts(18, .03),
                sw{.1, .1};
            if (warm)
                REQUIRE(
                    batch.evaluate_loss(owner, te, ew, tf, fw, ts, sw, efs, true, true, &error));
            auto incomplete = batch.request();
            incomplete.copy_outputs_to_host = false;
            incomplete.compute_global_energy = false;
            if (missing != 1)
            {
                incomplete.compute_site_energy = false;
                incomplete.site_energy = nullptr;
            }
            if (missing != 0)
                incomplete.site_virial = nullptr;
            REQUIRE(owner.context().compute_batch(incomplete, &error));
            G::MTPGpuLossRequest loss;
            loss.structure_count = 2;
            loss.structure_offsets = offsets;
            loss.center_structure = centers;
            loss.target_energy = te.data();
            loss.energy_weight = ew.data();
            loss.target_force = tf.data();
            loss.force_weight = fw.data();
            loss.target_stress = ts.data();
            loss.stress_weight = sw.data();
            efs.fill(53.);
            loss.metrics = efs.data();
            REQUIRE_FALSE(owner.context().prepare_loss(loss, &error));
            for (double value : efs)
                REQUIRE(value == 53.);
            gradient.setConstant(59.);
            backward.prepared_loss_token = {};
            REQUIRE_FALSE(owner.context().accumulate_gradient(backward, &error));
            REQUIRE((gradient.array() == 59.).all());
            REQUIRE(batch.evaluate_loss(owner, te, ew, tf, fw, ts, sw, efs, true, true, &error));
            REQUIRE(batch.accumulate_prepared_gradient(owner, gradient.data(), gradient.size(),
                                                       true, true, &error));
            REQUIRE(gradient.allFinite());
        }
}

TEST_CASE("GPU HVP pair budgets reject before publication and fresh owners retry",
          "[gpu][hvp-training][pair][gpu-hvp-pair][memory]")
{
    if (!available())
        SKIP("No GPU");
    Potentials::PotMTP model;
    F::load(model);
    auto input = F::frame(1);
    F::Pair pair(input, 0, 1e-4, model.cutoff);
    Potentials::MTPGpuEvaluator evaluator;
    Potentials::MTPGpuBatch batch;
    std::string error;
    INFO(error);
    REQUIRE_FALSE(evaluator.initialize_training_bounded(model, 0, 1, &error));
    REQUIRE_FALSE(build_pair(batch, pair, error, 1));
    REQUIRE(batch.owned_host_bytes() <= 1);
    REQUIRE_FALSE(batch.build(
        std::vector<const Atoms *>{&pair.plus, &pair.minus},
        std::vector<const AnyNeighborhoods *>{&pair.plus_neighbors, &pair.minus_neighbors},
        &error));
    REQUIRE(batch.owned_host_bytes() <= 1); // ordinary build must not remove a prior host cap
    REQUIRE(evaluator.initialize_training_bounded(model, 0, size_t{64} << 20, &error));
    const size_t tiny_cap = evaluator.context().memory_stats().tracked_device_bytes + 64;
    Potentials::MTPGpuEvaluator tiny;
    REQUIRE(tiny.initialize_training_bounded(model, 0, tiny_cap, &error));
    REQUIRE(build_pair(batch, pair, error));
    Eigen::VectorXd tiny_target = input.hvp_targets_.col(0);
    G::MTPGpuHVPPairMetrics sentinel{31., 37.};
    REQUIRE_FALSE(batch.evaluate_hvp_pair_loss(tiny, tiny_target.data(), tiny_target.size(),
                                               pair.epsilon, .7, sentinel, &error));
    REQUIRE(sentinel.loss == 31.);
    REQUIRE(sentinel.squared_error == 37.);
    REQUIRE(tiny.context().memory_stats().training_peak_device_bytes <= tiny_cap);
    REQUIRE(build_pair(batch, pair, error));
    const auto old = F::coefficients(model);
    REQUIRE_FALSE(evaluator.initialize_training_bounded(model, 0, size_t{32} << 20, &error));
    Potentials::MTPGpuEvaluator retry;
    REQUIRE(retry.initialize_training_bounded(model, 0, size_t{64} << 20, &error));
    Eigen::VectorXd target = input.hvp_targets_.col(0), gradient(model.get_NL_coeffs_count());
    G::MTPGpuHVPPairMetrics metrics;
    const double weight = Training::HVPFitSettings{.7, .5, 1e-4}.observation_weight(input);
    REQUIRE(batch.evaluate_hvp_pair_loss(retry, target.data(), target.size(), pair.epsilon, weight,
                                         metrics, &error));
    REQUIRE(batch.accumulate_prepared_gradient(retry, gradient.data(), gradient.size(), true, true,
                                               &error));
    const auto expected = F::oracle(model, input);
    loss_close(metrics.loss, expected.metrics.loss);
    gradient_close(gradient, expected.gradient);
    REQUIRE(batch.evaluate_hvp_pair_loss(retry, target.data(), target.size(), pair.epsilon, 0.,
                                         metrics, &error));
    REQUIRE(batch.accumulate_prepared_gradient(retry, gradient.data(), gradient.size(), true, true,
                                               &error));
    REQUIRE(metrics.loss == 0.);
    gradient_close(gradient, Eigen::VectorXd::Zero(gradient.size()));
    REQUIRE(F::coefficients(model) == old);
}

TEST_CASE("GPU HVP mixed partial-label objectives preserve chunk order normalization and repeats",
          "[gpu][hvp-training][trainer]")
{
    if (!available())
        SKIP("No GPU");
    const bool mixed = GENERATE(false, true);
    const int structures = GENERATE(2, 3);
    const bool reverse = GENERATE(false, true);
    Sample sample(mixed);
    if (reverse)
    {
        std::reverse(sample.atoms.begin(), sample.atoms.end());
        std::reverse(sample.neighbors.begin(), sample.neighbors.end());
    }
    for (int i = 0; i < sample.atoms.size(); ++i)
        sample.atoms[i].id = i;
    auto cs = trainer_settings(false, mixed), gs = trainer_settings(true, mixed);
    gs.Modify("gpu_batch_structures", std::to_string(structures));
    gs.Modify("gpu_batch_atoms", std::to_string(4 * structures));
    gs.Modify("gpu_deterministic_reduction", reverse ? "true" : "false");
    TrainNonlinear cpu(cs), gpu(gs);
    cpu.init(sample.atoms, sample.neighbors, &sample.model);
    gpu.init(sample.atoms, sample.neighbors, &sample.model);
    double lc = 0, lg = 0;
    Eigen::VectorXd gc(sample.model.get_NL_coeffs_count()), gg(gc.size());
    cpu.AccumulateGard(lc, gc);
    for (int repeat = 0; repeat < 2; ++repeat)
    {
        gpu.AccumulateGard(lg, gg);
        loss_close(lg, lc);
        gradient_close(gg, gc);
        monitors_equal(gpu.emonitor, cpu.emonitor);
        double loss_only = 0.;
        gpu.AccumulateLoss(loss_only);
        loss_close(loss_only, lc);
    }
    // Public data changes are re-read; an all-zero-weight probe adds no observations.
    for (auto &a : gpu.training_set_)
        a.fitness = 0.;
    for (auto &a : cpu.training_set_)
        a.fitness = 0.;
    cpu.AccumulateGard(lc, gc);
    gpu.AccumulateGard(lg, gg);
    loss_close(lg, lc);
    gradient_close(gg, gc);
    REQUIRE(gpu.emonitor.nhvp == 0);
}

TEST_CASE("GPU HVP late failures preserve caller loss gradient monitor and retry",
          "[gpu][hvp-training][trainer][transaction]")
{
    if (!available())
        SKIP("No GPU");
    Sample sample;
    sample.atoms[0] = F::frame(2);
    sample.neighbors[0].init(sample.atoms[0], sample.model.cutoff);
    TrainNonlinear gpu(trainer_settings(true));
    gpu.init(sample.atoms, sample.neighbors, &sample.model);
    double good = 0.;
    Eigen::VectorXd expected(sample.model.get_NL_coeffs_count());
    gpu.AccumulateGard(good, expected);
    const auto monitor = gpu.emonitor;
    const auto coefficients = F::coefficients(sample.model);
    const auto target = gpu.training_set_[0].hvp_targets_;
    for (int invalid = 0; invalid < 3; ++invalid)
    {
        CAPTURE(invalid);
        gpu.training_set_[0].hvp_targets_ = target;
        if (invalid == 0)
            gpu.training_set_[0].hvp_targets_.col(1).setConstant(1e308);
        if (invalid == 1)
            gpu.training_set_[0].hvp_targets_(0, 1) = std::numeric_limits<double>::quiet_NaN();
        if (invalid == 2)
            gpu.training_set_[0].hvp_directions_.col(1).setZero();
        double loss = 123.;
        Eigen::VectorXd gradient = Eigen::VectorXd::Constant(expected.size(), 47.);
        REQUIRE_THROWS(gpu.AccumulateGard(loss, gradient));
        REQUIRE(loss == 123.);
        REQUIRE((gradient.array() == 47.).all());
        monitors_equal(gpu.emonitor, monitor);
        REQUIRE(F::coefficients(sample.model) == coefficients);
        REQUIRE_THROWS(gpu.AccumulateLoss(loss));
        REQUIRE(loss == 123.);
        monitors_equal(gpu.emonitor, monitor);
        gpu.training_set_[0] = sample.atoms[0];
        gpu.AccumulateGard(loss, gradient);
        loss_close(loss, good);
        gradient_close(gradient, expected);
    }
}

TEST_CASE("GPU HVP SGD partial minibatches match the same seeded CPU subset sequence",
          "[gpu][hvp-training][trainer][sgd]")
{
    if (!available())
        SKIP("No GPU");
    Sample cpu_sample, gpu_sample;
    Files files;
    for (auto *sample : {&cpu_sample, &gpu_sample})
        for (int i = 1; i < 3; ++i)
        {
            sample->atoms.push_back(F::frame(i % 2 + 1, i));
            sample->neighbors.emplace_back(sample->atoms.back(), sample->model.cutoff);
        }
    auto cs = trainer_settings(false), gs = trainer_settings(true);
    for (auto *settings : {&cs, &gs})
    {
        settings->Modify("batch_size", "2");
        settings->Modify("learning_rate", ".00001");
        settings->Modify("momentum", "0");
        settings->Modify("save_every", "100");
        settings->Modify("trainable_groups", "moment");
    }
    cs.Modify("save_to", (files.path / "cpu.mtp").string());
    gs.Modify("save_to", (files.path / "gpu.mtp").string());
    TrainNonlinear cpu(cs), gpu(gs);
    cpu.init(cpu_sample.atoms, cpu_sample.neighbors, &cpu_sample.model);
    gpu.init(gpu_sample.atoms, gpu_sample.neighbors, &gpu_sample.model);
    cpu.ConfigureTrainableGroups({"moment"});
    gpu.ConfigureTrainableGroups({"moment"});
    const auto random_state = RNG.mtd;
    RNG.mtd.seed(20261029);
    cpu.TrainNonLinearSGD(1);
    RNG.mtd.seed(20261029);
    gpu.TrainNonLinearSGD(1);
    RNG.mtd = random_state;
    REQUIRE(cpu.bfgs_iter == gpu.bfgs_iter);
    REQUIRE(cpu.bfgs_iter == 2);
    double lc = 0., lg = 0.;
    Eigen::VectorXd gc(cpu_sample.model.get_NL_coeffs_count()), gg(gc.size());
    cpu.AccumulateGard(lc, gc);
    gpu.AccumulateGard(lg, gg);
    loss_close(lg, lc);
    gradient_close(gg, gc);
    const auto xc = F::coefficients(cpu_sample.model), xg = F::coefficients(gpu_sample.model);
    const Eigen::Map<const Eigen::VectorXd> vc(xc.data(), xc.size()), vg(xg.data(), xg.size());
    REQUIRE((vg - vc).norm() <= 5e-7 * std::max(1., vc.norm()));
}

TEST_CASE("GPU HVP configuration and validation guards never change model or outputs",
          "[gpu][hvp-training][trainer][rejection]")
{
    if (!available())
        SKIP("No GPU");
    Sample sample;
    const auto saved = F::coefficients(sample.model);
    for (const auto &[key, value] :
         std::vector<std::pair<std::string, std::string>>{{"gpu_device_loss", "false"},
                                                          {"gpu_batch_atoms", "7"},
                                                          {"gpu_batch_structures", "1"},
                                                          {"hvp_weight", "-1"},
                                                          {"gpu_hvp_memory_mib", "0"},
                                                          {"gpu_hvp_host_memory_mib", "0"},
                                                          {"linear_refit", "sr"},
                                                          {"curvature_precondition", "gn_diag"}})
    {
        CAPTURE(key, value);
        auto settings = trainer_settings(true);
        settings.Modify(key, value);
        REQUIRE_THROWS((
            [&]
            {
                TrainNonlinear invalid(settings);
                invalid.init(sample.atoms, sample.neighbors, &sample.model);
                double loss = 0.;
                invalid.AccumulateLoss(loss);
            }()));
        REQUIRE(F::coefficients(sample.model) == saved);
    }
    TrainNonlinear gpu(trainer_settings(true));
    gpu.init(sample.atoms, sample.neighbors, &sample.model);
    REQUIRE_NOTHROW(gpu.init_valid(sample.atoms, sample.neighbors));
    REQUIRE(gpu.valid_set_.size() == sample.atoms.size());
    auto valid = sample.atoms;
    valid[0].clear_hvp();
    sample.model.getEFS(valid[0]);
    gpu.init_valid(valid, sample.neighbors);
    double loss = 0.;
    REQUIRE_NOTHROW(gpu.AccumulateTestErr(loss));
    gpu.valid_set_[0].hvp_directions_ = sample.atoms[0].hvp_directions_;
    gpu.valid_set_[0].hvp_targets_ = sample.atoms[0].hvp_targets_;
    loss = 71.;
    REQUIRE_NOTHROW(gpu.AccumulateTestErr(loss));
    REQUIRE(loss > 0.);
    REQUIRE(F::coefficients(sample.model) == saved);
    gpu.valid_set_[0].hvp_directions_.col(0).setZero();
    loss = 71.;
    REQUIRE_THROWS(gpu.AccumulateTestErr(loss));
    REQUIRE(loss == 71.);
    gpu.valid_set_[0].clear_hvp();
    gpu.valid_set_[0].have_hessian = true;
    gpu.valid_set_[0].hessian_ = Eigen::MatrixXd::Identity(12, 12);
    GPSettings enabled;
    enabled.Modify("hessian_weight", ".1");
    gpu.ApplySettings(enabled);
    REQUIRE_NOTHROW(gpu.AccumulateTestErr(loss));
    REQUIRE(loss > 0.);
    REQUIRE(gpu.emonitor_valid.nhessian == 144);
    auto full = sample.atoms;
    full[0].have_hessian = true;
    full[0].hessian_ = Eigen::MatrixXd::Identity(12, 12);
    auto full_settings = trainer_settings(true);
    full_settings.Modify("hessian_weight", ".1");
    REQUIRE_NOTHROW((
        [&]
        {
            TrainNonlinear supported(full_settings);
            supported.init(full, sample.neighbors, &sample.model);
            double value = 0.;
            supported.AccumulateLoss(value);
            REQUIRE(value > 0.);
            REQUIRE(supported.emonitor.nhessian == 144);
        }()));

    struct Derived : Potentials::PotMTP
    {
    };

    Derived derived;
    F::load(derived);
    REQUIRE_THROWS((
        [&]
        {
            TrainNonlinear rejected(trainer_settings(true));
            rejected.init(sample.atoms, sample.neighbors, &derived);
        }()));
    sample.model.radial_mode = 1;
    REQUIRE_THROWS((
        [&]
        {
            TrainNonlinear rejected(trainer_settings(true));
            rejected.init(sample.atoms, sample.neighbors, &sample.model);
        }()));
    sample.model.radial_mode = 0;
    REQUIRE(F::coefficients(sample.model) == saved);
}

TEST_CASE("GPU HVP mode streams partial EFS validation and preserves failed validation state",
          "[gpu][hvp-training][trainer][validation]")
{
    if (!available())
        SKIP("No GPU");
    Sample sample(true);
    auto cs = trainer_settings(false, true), gs = trainer_settings(true, true);
    cs.Modify("force_wgt_f", "0");
    gs.Modify("force_wgt_f", "0");
    TrainNonlinear cpu(cs), gpu(gs);
    cpu.init(sample.atoms, sample.neighbors, &sample.model);
    gpu.init(sample.atoms, sample.neighbors, &sample.model);
    auto valid = sample.atoms;
    valid.resize(3);
    for (auto &a : valid)
        a.clear_hvp();
    auto neighbors = sample.neighbors;
    neighbors.resize(3);
    cpu.init_valid(valid, neighbors);
    gpu.init_valid(valid, neighbors);
    REQUIRE(gpu.efs_valid_set_.empty());
    double lc = 0., lg = 0.;
    cpu.AccumulateTestErr(lc);
    gpu.AccumulateTestErr(lg);
    loss_close(lg, lc);
    monitors_equal(gpu.emonitor_valid, cpu.emonitor_valid);
    auto monitor = gpu.emonitor_valid;
    const auto saved = F::coefficients(sample.model);
    gpu.valid_set_[1].forces_[0][0] = 1e308;
    lg = 79.;
    REQUIRE_THROWS(gpu.AccumulateTestErr(lg));
    REQUIRE(lg == 79.);
    monitors_equal(gpu.emonitor_valid, monitor);
    REQUIRE(F::coefficients(sample.model) == saved);
    REQUIRE(gpu.efs_valid_set_.empty());
    // AccumulateTestErr adds to its monitor. Match successful CPU/GPU call
    // counts; failed GPU calls must preserve the last accepted snapshot.
    gpu.valid_set_[1] = valid[1];
    cpu.AccumulateTestErr(lc);
    gpu.AccumulateTestErr(lg);
    loss_close(lg, lc);
    monitors_equal(gpu.emonitor_valid, cpu.emonitor_valid);
    monitor = gpu.emonitor_valid;
    GPSettings invalid;
    invalid.Modify("gpu_hvp_host_memory_mib", "0");
    gpu.ApplySettings(invalid);
    lg = 79.;
    REQUIRE_THROWS(gpu.AccumulateTestErr(lg));
    REQUIRE(lg == 79.);
    monitors_equal(gpu.emonitor_valid, monitor);
    GPSettings restored;
    restored.Modify("gpu_hvp_host_memory_mib", "16");
    gpu.ApplySettings(restored);
    cpu.AccumulateTestErr(lc);
    gpu.AccumulateTestErr(lg);
    loss_close(lg, lc);
    monitors_equal(gpu.emonitor_valid, cpu.emonitor_valid);
    monitor = gpu.emonitor_valid;
    REQUIRE(gpu.efs_valid_set_.empty());
    GPSettings disabled;
    disabled.Modify("hessian_weight", "0");
    disabled.Modify("hvp_weight", "0");
    gpu.ApplySettings(disabled);
    lg = 79.;
    REQUIRE_THROWS(gpu.AccumulateTestErr(lg));
    REQUIRE(lg == 79.);
    monitors_equal(gpu.emonitor_valid, monitor);
    REQUIRE(F::coefficients(sample.model) == saved);
}

TEST_CASE("GPU HVP short shared optimizers preserve masks and CG saved accepted coefficients",
          "[gpu][hvp-training][cg][optimizer]")
{
    if (!available())
        SKIP("No GPU");
    const std::string method = GENERATE("cg", "bfgs", "sgd");
    Sample cpu_sample, gpu_sample;
    Files files;
    auto cs = trainer_settings(false), gs = trainer_settings(true);
    for (auto *settings : {&cs, &gs})
    {
        settings->Modify("trainable_groups", "moment");
        settings->Modify("bfgs_maxiteration", "2");
        settings->Modify("bfgs_grad_tol", "0");
        settings->Modify("bfgs_step_tol", "0");
        settings->Modify("bfgs_conv_tol", "0");
        settings->Modify("learning_rate", ".00001");
        settings->Modify("momentum", "0");
        settings->Modify("batch_size", "1");
        settings->Modify("save_every", "100");
    }
    cs.Modify("save_to", (files.path / "cpu.mtp").string());
    gs.Modify("save_to", (files.path / "gpu.mtp").string());
    TrainNonlinear cpu(cs), gpu(gs);
    cpu.init(cpu_sample.atoms, cpu_sample.neighbors, &cpu_sample.model);
    gpu.init(gpu_sample.atoms, gpu_sample.neighbors, &gpu_sample.model);
    const auto before = F::coefficients(cpu_sample.model);
    double initial = 0.;
    cpu.AccumulateLoss(initial);
    auto run = [&](TrainNonlinear &trainer)
    {
        if (method == "cg")
            trainer.TrainCG();
        else if (method == "bfgs")
            trainer.TrainBFGS();
        else
            trainer.TrainSGD();
    };
    run(cpu);
    run(gpu);
    double lc = 0., lg = 0.;
    cpu.AccumulateLoss(lc);
    gpu.AccumulateLoss(lg);
    REQUIRE(lc < initial);
    REQUIRE(lg < initial);
    REQUIRE(std::abs(lg - lc) <= 5e-8 * std::max(1., std::abs(lc)));
    const auto xc = F::coefficients(cpu_sample.model), xg = F::coefficients(gpu_sample.model);
    const Eigen::Map<const Eigen::VectorXd> vc(xc.data(), xc.size()), vg(xg.data(), xg.size());
    REQUIRE((vg - vc).norm() <= 5e-7 * std::max(1., vc.norm()));
    for (int i = 0; i < cpu_sample.model.radial_coeff_size + cpu_sample.model.species_count; ++i)
    {
        REQUIRE(xc[i] == before[i]);
        REQUIRE(xg[i] == before[i]);
    }
    if (method == "cg")
    {
        REQUIRE(cpu.bfgs_accepted_iter == 2);
        REQUIRE(gpu.bfgs_accepted_iter == 2);
        REQUIRE(gpu.cg_termination_type > 0);
        gpu.SaveCGResult((files.path / "accepted.mtp").string());
        Potentials::PotMTP restored((files.path / "accepted.mtp").string());
        restored.train_init();
        restored.set_inited();
        const auto expected = F::oracle(gpu_sample.model, gpu_sample.atoms[0]),
                   actual = F::oracle(restored, gpu_sample.atoms[0]);
        loss_close(actual.metrics.loss, expected.metrics.loss);
        gradient_close(actual.gradient, expected.gradient);
    }
}
#endif
