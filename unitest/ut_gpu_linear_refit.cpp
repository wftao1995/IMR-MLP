#include <catch2/catch_all.hpp>
#include "fixtures/mtp_linear_efs.h"
#include "train/linear_refit.h"
#include "train/train_nonlinear_potential.h"
#include "train/linear_efs_observations.h"
#include "train/collective_error.h"
#include "train/error_monitor.h"
#include "potentials/mtp_gpu_adapter.h"
#include "utils/comm.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <tuple>

using Potentials::PotMTP;
namespace Fixture = MTPLinearEFSFixture;

#ifdef IMRMLP_MPI
int main(int argc, char **argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    mpi.InitComm(MPI_COMM_WORLD);
    Catch::Session session;
    session.configData().rngSeed = 20261028;
    session.configData().runOrder = Catch::TestRunOrder::Declared;
    const int status = session.run(argc, argv);
    MPI_Finalize();
    return status;
}
#endif

namespace
{
struct SelfCommunicator
{
#ifdef IMRMLP_MPI
    MPI_Comm previous = mpi.comm;

    SelfCommunicator()
    {
        mpi.InitComm(MPI_COMM_SELF);
    }

    ~SelfCommunicator()
    {
        mpi.InitComm(previous);
    }
#endif
};

struct TempDirectory
{
    std::filesystem::path path;

    TempDirectory()
    {
        char name[] = "/tmp/gpml_gpu_refit_XXXXXX";
        const char *created = mkdtemp(name);
        if (!created)
            throw std::runtime_error("Cannot create refit test directory");
        path = created;
    }

    ~TempDirectory()
    {
        std::filesystem::remove_all(path);
    }
};

std::string read(const std::filesystem::path &path)
{
    std::ifstream input(path);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

void load(PotMTP &model, int variant, bool l2 = false)
{
    Fixture::load(model, variant);
    model.train_init();
    model.set_inited();
    if (l2)
        for (int c = model.species_count; c < model.lin_coeff_size; ++c)
            model.reg_L2_vector[c] = .007 + .001 * (c % 3);
}

void prepare_copy(PotMTP &model)
{
    // PotMTP clones coefficients and penalties, but neither training scratch
    // (needed by the generic "all" CPU basis) nor AnyPotential::nl_inited.
    auto l1 = model.reg_L1_vector, l2 = model.reg_L2_vector;
    model.train_init();
    model.set_inited();
    model.reg_L1_vector = std::move(l1);
    model.reg_L2_vector = std::move(l2);
}

Atoms geometry(int k, int species, bool fixed_composition = false)
{
    Atoms a;
    a.id = k;
    a.cell_ << 10., 0., 0., .8, 10.5, 0., -.3, .6, 11.;
    a.pos_ = {{2., 2., 2.},
              {4.1 + .07 * std::sin(k), 2.2, 2.},
              {2.3, 4.2 + .09 * std::cos(k), 2.4},
              {5., 4.8, 3.1 + .04 * k}};
    for (size_t i = 0; i < a.size(); ++i)
        a.chemmap_.push_back(i % species);
    if (!fixed_composition && k % 2)
    {
        a.pos_.push_back({3.6, 3.3, 4.6 + .03 * k});
        a.chemmap_.push_back(species - 1);
    }
    a.fitness = .4 + .13 * k;
    a.atomic_fitness.assign(a.size(), .5 + .2 * k);
    a.atomic_fitness[0] = 0.;
    return a;
}

std::vector<Atoms> labelled(PotMTP &model, int count = 7, bool missing = true,
                            bool fixed_composition = false)
{
    std::vector<Atoms> data;
    for (int k = 0; k < count; ++k)
    {
        auto a = geometry(k, model.species_count, fixed_composition);
        model.getEFS(a);
        a.energy_ += .013 * std::cos(.6 * k);
        a.forces_[1][0] += .011;
        a.stress_(0, 1) += .017;
        a.stress_(1, 0) -= .009;
        if (missing && k == 1)
            a.have_energy = false;
        if (missing && k == 2)
            a.forces_.clear();
        if (missing && k == 3)
            a.have_stress = false;
        if (missing && k == 4)
            a.fitness = 0.;
        if (k == 5)
            a.global_attribs_d_["__gpml_fixed_core_force_norm2"] = 1.7;
        data.push_back(std::move(a));
    }
    return data;
}

std::vector<Neighborhoods> neighborhoods(std::vector<Atoms> &data, double cutoff)
{
    std::vector<Neighborhoods> result;
    for (auto &a : data)
        result.emplace_back(a, cutoff);
    return result;
}

void perturb(PotMTP &model)
{
    for (int c = 0; c < model.lin_coeff_size; ++c)
        model.linear_coeffs[c] += .04 * std::cos(.7 * c + .2);
}

Eigen::VectorXd coefficients(PotMTP &model)
{
    Eigen::VectorXd value(model.get_NL_coeffs_count());
    model.nl_get_coeffs(value.data());
    return value;
}

EFSFitWeights weights()
{
    EFSFitWeights w;
    w.energy = 2.3;
    w.force = .17;
    w.stress = .031;
    w.energy_power = 1.3;
    w.force_power = .2;
    w.stress_power = .7;
    w.norm_d = .3;
    w.norm_f = .8;
    w.norm_p = 1.4;
    return w;
}

LinearRefitSettings controls(bool gpu)
{
    LinearRefitSettings settings;
    settings.mode = "sr";
    settings.report = "";
    if (gpu)
    {
#ifdef IMRMLP_GPU
        settings.observations.device = MLIPCore::GpuDirect::compiled_backend();
#else
        settings.observations.device = "cuda";
#endif
        settings.observations.gpu_id = 0;
        settings.observations.gpu_batch_atoms = 12;
        settings.observations.gpu_batch_structures = 2;
        settings.observations.gpu_workspace_bytes = 8192;
    }
    return settings;
}

void close(double actual, double expected, double atol = 2e-8, double rtol = 1e-9)
{
    CAPTURE(actual, expected);
    REQUIRE(std::isfinite(actual));
    REQUIRE(std::isfinite(expected));
    REQUIRE(std::abs(actual - expected) <= atol + rtol * std::abs(expected));
}

void same_result(const LinearRefitResult &gpu, const LinearRefitResult &cpu)
{
    REQUIRE(gpu.parameters == cpu.parameters);
    REQUIRE(gpu.parameter_indices == cpu.parameter_indices);
    REQUIRE(gpu.blocks == cpu.blocks);
    REQUIRE(gpu.composition_rank == cpu.composition_rank);
    REQUIRE(gpu.data_rank == cpu.data_rank);
    REQUIRE(gpu.solve_rank == cpu.solve_rank);
    close(gpu.before, cpu.before);
    close(gpu.after, cpu.after);
    close(gpu.predicted, cpu.predicted);
    close(gpu.data_before, cpu.data_before);
    close(gpu.data_after, cpu.data_after);
    close(gpu.penalty_before, cpu.penalty_before);
    close(gpu.penalty_after, cpu.penalty_after);
    REQUIRE(gpu.optimality <= 1e-8);
    REQUIRE(gpu.after <= gpu.before + 1e-10 * std::max(1., std::abs(gpu.before)));
    close(gpu.after, gpu.predicted, 1e-10 * std::max(1., std::abs(gpu.before)), 0.);
    REQUIRE(gpu.solve_backend == cpu.solve_backend);
    REQUIRE(gpu.solve_backend == "cpu/qr_svd");
}

void same_predictions(PotMTP &gpu, PotMTP &cpu, const std::vector<Atoms> &data)
{
    for (auto reference : data)
    {
        auto a = reference, b = reference;
        cpu.getEFS(a);
        gpu.getEFS(b);
        close(b.energy_, a.energy_, 2e-7, 1e-8);
        for (int i = 0; i < a.size(); ++i)
            for (int d = 0; d < 3; ++d)
                close(b.forces_[i][d], a.forces_[i][d], 2e-7, 1e-8);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                close(b.stress_(i, j), a.stress_(i, j), 2e-7, 1e-8);
    }
}

double direct_data_loss(PotMTP &model, const std::vector<Atoms> &data, const EFSFitWeights &w)
{
    Training::EFSFitErrors report(w);
    for (auto reference : data)
    {
        auto prediction = reference;
        model.getEFS(prediction);
        report.add(prediction, reference);
    }
    return report.loss / data.size();
}
}

TEST_CASE("Linear refit keeps CPU default and rejects unavailable observation requests",
          "[refit][linear-refit-options]")
{
    SelfCommunicator self;
    PotMTP model;
    load(model, 1);
    auto data = labelled(model, 2);
    auto nbhs = neighborhoods(data, model.cutoff);
    perturb(model);
    auto settings = controls(false);
    REQUIRE(settings.observations.device == "cpu");
    const auto before = coefficients(model);
    settings.observations.device = "automatic";
    REQUIRE_THROWS(linear_refit(model, data, nbhs, weights(), 0., settings));
    REQUIRE((coefficients(model).array() == before.array()).all());
#ifndef IMRMLP_GPU
    REQUIRE_THROWS(linear_refit(model, data, nbhs, weights(), 0., controls(true)));
    REQUIRE((coefficients(model).array() == before.array()).all());
#endif
}

#ifdef IMRMLP_GPU
using MLIPCore::GpuDirect::MTPGpuDirect;
#define REQUIRE_REFIT_GPU()                                                                        \
    int devices = 0;                                                                               \
    std::string error;                                                                             \
    if (!MTPGpuDirect::available_device_count(&devices, &error) || !devices)                       \
    {                                                                                              \
        if (std::getenv("IMRMLP_REQUIRE_GPU"))                                                       \
            FAIL("Required GPU unavailable: " << error);                                           \
        SKIP("No GPU: " << error);                                                                 \
    }                                                                                              \
    INFO(error)

TEST_CASE("GPU conditional refit preserves CPU rank objective and frozen coefficients",
          "[refit][gpu][linear-refit]")
{
    SelfCommunicator self;
    REQUIRE_REFIT_GPU();
    const int variant = GENERATE(0, 1, 2, 3, 4);
    const std::string mode = GENERATE(std::string("sr"), std::string("all"));
    const bool l2 = GENERATE(false, true);
    PotMTP cpu;
    load(cpu, variant, l2);
    auto data = labelled(cpu);
    auto nbhs = neighborhoods(data, cpu.cutoff);
    perturb(cpu);
    PotMTP gpu(cpu);
    prepare_copy(gpu);
    const auto before = coefficients(gpu);
    auto cs = controls(false), gs = controls(true);
    cs.mode = gs.mode = mode;
    const auto expected = linear_refit(cpu, data, nbhs, weights(), 0., cs);
    const auto actual = linear_refit(gpu, data, nbhs, weights(), 0., gs);
    CAPTURE(variant, mode, l2);
    same_result(actual, expected);
    same_predictions(gpu, cpu, data);
    close(actual.data_after, direct_data_loss(gpu, data, weights()));
    REQUIRE(actual.observation_backend == gs.observations.device);
    REQUIRE(actual.observation_statistics.batches > 0);
    REQUIRE(actual.observation_statistics.observation_workspace_bytes <=
            gs.observations.gpu_workspace_bytes);
    REQUIRE(actual.cpu_anchor_seconds > 0.);
    const auto after = coefficients(gpu);
    REQUIRE(
        (after.head(gpu.radial_coeff_size).array() == before.head(gpu.radial_coeff_size).array())
            .all());
    for (int i : actual.parameter_indices)
        REQUIRE(i >= gpu.radial_coeff_size);
    std::ostringstream output;
    gpu.Save(output);
    PotMTP restored;
    std::istringstream input(output.str());
    restored.Load(input);
    same_predictions(restored, gpu, data);
    if (variant == 2)
        REQUIRE(actual.data_rank < actual.parameters);
}

TEST_CASE("GPU refit preserves composition gauges and zero-weight species",
          "[refit][gpu][linear-refit]")
{
    SelfCommunicator self;
    REQUIRE_REFIT_GPU();
    const int channel = GENERATE(-1, 1, 2);
    PotMTP cpu;
    load(cpu, 2);
    auto data = labelled(cpu, 6, false, true);
    auto nbhs = neighborhoods(data, cpu.cutoff);
    perturb(cpu);
    PotMTP gpu(cpu);
    prepare_copy(gpu);
    auto w = weights();
    if (channel >= 0)
    {
        w.energy = 0.;
        if (channel == 1)
            w.stress = 0.;
        else
            w.force = 0.;
    }
    const double b0 = gpu.linear_coeffs[0], b1 = gpu.linear_coeffs[1];
    const auto a = linear_refit(cpu, data, nbhs, w, 0., controls(false));
    const auto b = linear_refit(gpu, data, nbhs, w, 0., controls(true));
    same_result(b, a);
    same_predictions(gpu, cpu, data);
    REQUIRE(b.composition_rank == (channel < 0 ? 1 : 0));
    close(gpu.linear_coeffs[0] - gpu.linear_coeffs[1], b0 - b1, 1e-12, 0.);
    if (channel >= 0)
    {
        REQUIRE(gpu.linear_coeffs[0] == b0);
        REQUIRE(gpu.linear_coeffs[1] == b1);
    }
}

TEST_CASE("GPU refit row budgets preserve objective and report failures roll back",
          "[refit][gpu][linear-refit]")
{
    SelfCommunicator self;
    REQUIRE_REFIT_GPU();
    PotMTP cpu;
    load(cpu, 1, true);
    auto data = labelled(cpu, 3, false);
    auto nbhs = neighborhoods(data, cpu.cutoff);
    perturb(cpu);
    PotMTP gpu(cpu);
    prepare_copy(gpu);
    auto settings = controls(true);
    settings.observations.gpu_workspace_bytes = 600;
    settings.observations.gpu_batch_structures = 1;
    const auto expected = linear_refit(cpu, data, nbhs, weights(), 0., controls(false));
    const auto original = coefficients(gpu);
    TempDirectory temp;
    settings.report = (temp.path / "absent" / "refit.json").string();
    REQUIRE_THROWS(linear_refit(gpu, data, nbhs, weights(), 0., settings));
    REQUIRE((coefficients(gpu).array() == original.array()).all());
    REQUIRE_FALSE(std::filesystem::exists(settings.report));
    settings.report = (temp.path / "accepted.json").string();
    const auto actual = linear_refit(gpu, data, nbhs, weights(), 0., settings);
    same_result(actual, expected);
    same_predictions(gpu, cpu, data);
    REQUIRE(actual.observation_statistics.observation_workspace_bytes <= 600);
    REQUIRE(actual.observation_statistics.observation_blocks >
            3 * actual.observation_statistics.batches);
    const auto report = read(settings.report);
    REQUIRE(report.find("\"status\":\"accepted\"") != std::string::npos);
    REQUIRE(report.find("\"observation_backend\"") != std::string::npos);
    REQUIRE(report.find("\"solve_backend\"") != std::string::npos);
    REQUIRE(report.find("\"cpu_anchor_seconds\"") != std::string::npos);
}

TEST_CASE("GPU refit rejects unsupported models observations and limits without mutation",
          "[refit][gpu][linear-refit]")
{
    SelfCommunicator self;
    REQUIRE_REFIT_GPU();
    PotMTP model;
    load(model, 1);
    auto data = labelled(model, 2);
    auto nbhs = neighborhoods(data, model.cutoff);
    perturb(model);
    const auto original = coefficients(model);
    for (int failure = 0; failure < 10; ++failure)
    {
        auto settings = controls(true);
        auto w = weights();
        if (failure == 0)
            settings.observations.gpu_workspace_bytes = 1;
        if (failure == 1)
            settings.observations.gpu_batch_atoms = 1;
        if (failure == 2)
            settings.observations.gpu_id = devices;
        if (failure == 3)
            settings.hvp.weight = 1.;
        if (failure == 4)
            settings.hessian.weight = 1.;
        if (failure == 5)
        {
            settings.charge_weight = [](const Atoms &)
            {
                return 1.;
            };
            settings.charge_target = [](const Atoms &)
            {
                return 0.;
            };
        }
        if (failure == 6)
            w.energy = w.force = w.stress = 0.;
        if (failure == 7)
            model.radial_mode = 1;
        if (failure == 8)
            model.reg_L1_vector[model.species_count] = .1;
        if (failure == 9)
            w.force = -1.;
        CAPTURE(failure);
        REQUIRE_THROWS(linear_refit(model, data, nbhs, w, 0., settings));
        REQUIRE((coefficients(model).array() == original.array()).all());
        model.radial_mode = 0;
        model.reg_L1_vector[model.species_count] = 0.;
    }

    struct UnsupportedHead : PotMTP
    {
    } derived;

    load(derived, 1);
    const auto derived_original = coefficients(derived);
    REQUIRE_THROWS(linear_refit(derived, data, nbhs, weights(), 0., controls(true)));
    REQUIRE((coefficients(derived).array() == derived_original.array()).all());
    const auto recovered = linear_refit(model, data, nbhs, weights(), 0., controls(true));
    REQUIRE(recovered.after <= recovered.before + 1e-10 * std::max(1., std::abs(recovered.before)));
}

TEST_CASE("GPU nonlinear trainer uses GPU observations for linear refinement",
          "[refit][gpu][trainer]")
{
    SelfCommunicator self;
    REQUIRE_REFIT_GPU();
    PotMTP cpu, gpu;
    load(cpu, 1);
    load(gpu, 1);
    auto data = labelled(cpu, 4);
    auto nbhs = neighborhoods(data, cpu.cutoff);
    perturb(cpu);
    perturb(gpu);
    const auto expected = linear_refit(cpu, data, nbhs, weights(), 0., controls(false));
    TempDirectory temp;
    GPSettings settings;
    settings.Modify("device", "cuda");
    settings.Modify("gpu_id", "0");
    settings.Modify("linear_refit", "sr");
    settings.Modify("linear_refit_report", "");
    settings.Modify("linear_refit_gpu_workspace_mib", "1");
    settings.Modify("save_to", (temp.path / "fitted.mtp").string());
    const auto w = weights();
    settings.Modify("energy_weight", std::to_string(w.energy));
    settings.Modify("force_weight", std::to_string(w.force));
    settings.Modify("stress_weight", std::to_string(w.stress));
    settings.Modify("energy_pow", std::to_string(w.energy_power));
    settings.Modify("force_pow", std::to_string(w.force_power));
    settings.Modify("stress_pow", std::to_string(w.stress_power));
    settings.Modify("force_wgt_d", std::to_string(w.norm_d));
    settings.Modify("force_wgt_f", std::to_string(w.norm_f));
    settings.Modify("force_wgt_p", std::to_string(w.norm_p));
    settings.Modify("penalty_weight", "0");
    TrainNonlinear trainer(settings);
    trainer.init(data, nbhs, &gpu);
    trainer.TrainLinearRefit();
    REQUIRE((coefficients(cpu) - coefficients(gpu)).norm() < 1e-7);
    REQUIRE(expected.after < expected.before);
}


#endif
