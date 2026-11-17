#include <catch2/catch_all.hpp>
#include "fixtures/gpu_analytic_hvp.h"
#include "fixtures/gpu_hvp_training.h"
#include "train/train_nonlinear_potential.h"
#include "train/train_mtp.h"
#include "train/fixed_core.h"
#include "potentials/potential_zbl.h"
#include <chrono>
#include <cstdlib>
#include <fstream>

namespace F = GpuHVPTrainingFixture;
namespace A = GpuAnalyticHvpFixture;
using Potentials::PotMTP;

#ifdef IMRMLP_MPI
int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    mpi.InitComm(MPI_COMM_WORLD);
    Catch::Session session;
    session.configData().runOrder = Catch::TestRunOrder::Declared;
    const int result = session.run(argc, argv);
    MPI_Finalize();
    return result;
}
#endif

TEST_CASE("Measure analytic and finite-difference curvature training",
          "[.analytic-curvature-benchmark]")
{
    const auto env = [](const char *key, const char *fallback)
    {
        const char *value = std::getenv(key);
        return std::string(value ? value : fallback);
    };
    const int count = std::stoi(env("IMRMLP_CURVATURE_BENCH_ATOMS", "4"));
    const int probes = std::stoi(env("IMRMLP_CURVATURE_BENCH_PROBES", "2"));
    const auto device = env("IMRMLP_CURVATURE_BENCH_DEVICE", "cpu");
    const auto method = env("IMRMLP_CURVATURE_BENCH_METHOD", "analytic");
    const auto directory = env("IMRMLP_CURVATURE_BENCH_OUTPUT", ".");
    REQUIRE((count == 4 || count == 32));
    PotMTP p;
    F::load(p);
    auto a = F::frame(probes);
    if (count == 32)
    {
        const auto positions = a.pos_;
        a.pos_.clear();
        a.chemmap_.clear();
        for (int x = 0; x < 2; ++x)
            for (int y = 0; y < 2; ++y)
                for (int z = 0; z < 2; ++z)
                    for (int i = 0; i < 4; ++i)
                    {
                        a.pos_.push_back(positions[i] +
                                         Eigen::RowVector3d(4.2 * x, 4.2 * y, 4.2 * z));
                        a.chemmap_.push_back(i % 2);
                    }
        a.cell_ = 8.4 * Eigen::Matrix3d::Identity();
        a.pbc_ = {true, true, true};
        a.atomic_fitness.clear();
        a.hvp_directions_.resize(96, probes);
        a.hvp_targets_.resize(96, probes);
        for (int k = 0; k < probes; ++k)
            for (int i = 0; i < 96; ++i)
            {
                a.hvp_directions_(i, k) = std::sin(.37 * (i + 1) + .41 * k);
                a.hvp_targets_(i, k) = .7 * a.hvp_directions_(i, k);
            }
    }
    auto settings = F::settings(device);
    settings.Modify("curvature_method", method);
    settings.Modify("gpu_batch_atoms", "64");
    settings.Modify("bfgs_maxiteration", "2");
    settings.Modify("bfgs_conv_tol", "0");
    settings.Modify("bfgs_grad_tol", "1e-12");
    settings.Modify("trainable_groups", "moment");
    const auto stem =
        device + "-" + method + "-N" + std::to_string(count) + "-V" + std::to_string(probes);
    settings.Modify("save_to", directory + "/" + stem + ".mtp");
    std::vector<Atoms> data{a};
    std::vector<Neighborhoods> neighbors{Neighborhoods(a, p.cutoff)};
    TrainNonlinear trainer(settings);
    trainer.init(data, neighbors, &p);
    trainer.init_valid(data, neighbors);
    double loss;
    Eigen::VectorXd gradient(p.get_NL_coeffs_count());
    trainer.AccumulateGard(loss, gradient); // warm caches and CUDA context
    trainer.AccumulateTestErr(loss);
    const auto timing = [](auto &&operation, int repeats)
    {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i)
            operation();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                   .count() /
               repeats;
    };
    const double gradient_ms = timing(
        [&]
        {
            trainer.AccumulateGard(loss, gradient);
        },
        5);
    const double validation_ms = timing(
        [&]
        {
            trainer.AccumulateTestErr(loss);
        },
        5);
    const double training_ms = timing(
        [&]
        {
            trainer.TrainBFGS();
        },
        1);
    size_t device_peak = 0, host_peak = 0;
#ifdef IMRMLP_GPU
    device_peak = trainer.gpu_memory_stats().training_peak_device_bytes;
    host_peak = trainer.gpu_hvp_host_workspace_peak_bytes();
#endif
    std::ofstream output(directory + "/" + stem + ".json");
    REQUIRE(output.good());
    output << std::setprecision(12) << "{\"atoms\":" << count << ",\"probes\":" << probes
           << ",\"device\":\"" << device << "\",\"method\":\"" << method
           << "\",\"loss_gradient_ms\":" << gradient_ms << ",\"validation_ms\":" << validation_ms
           << ",\"two_iteration_training_ms\":" << training_ms
           << ",\"device_peak_bytes\":" << device_peak
           << ",\"accounted_host_peak_bytes\":" << host_peak << "}\n";
}

namespace
{
void close(const Eigen::VectorXd &a, const Eigen::VectorXd &b, double atol = 2e-7,
           double rtol = 2e-6)
{
    REQUIRE(a.size() == b.size());
    for (int i = 0; i < a.size(); ++i)
    {
        CAPTURE(i, a[i], b[i]);
        REQUIRE(std::abs(a[i] - b[i]) <= atol + rtol * std::abs(b[i]));
    }
}

Eigen::VectorXd vjp(PotMTP &p, Atoms &a, const Eigen::VectorXd &v, const Eigen::VectorXd &u)
{
    Neighborhoods n(a, p.cutoff);
    Eigen::VectorXd g = Eigen::VectorXd::Zero(p.get_NL_coeffs_count());
    p.AccumulateHVPParameterGradient(a, n, v, u, {g.data(), size_t(g.size())});
    return g;
}

void high_order_model(PotMTP &p)
{
    // Unused indices exercise the GPU compact/native graph mapping.
    std::istringstream input(
        "MTP\nversion = 1.1.0\npotential_name = curvature-high-order\nscaling = 0.65\n"
        "species_count = 1\npotential_tag =\nradial_basis_type = RBChebyCos\n"
        "min_dist = 0.5\nmax_dist = 5\nradial_basis_size = 2\nradial_funcs_count = 1\n"
        "radial_coeffs\n0-0\n{0.17,-0.02}\n"
        "alpha_moments_count = 10\nalpha_index_basic_count = 4\n"
        "alpha_index_basic = {{0,0,0,0},{0,2,0,0},{0,0,2,0},{0,0,0,2}}\n"
        "alpha_index_times_count = 6\n"
        "alpha_index_times = {{1,1,1,4},{2,2,1,4},{3,3,1,4},{4,4,2,7},{0,7,-1,8},{8,7,1,9}}\n"
        "alpha_scalar_moments = 4\nalpha_moment_mapping = {0,4,7,9}\n"
        "species_coeffs = {0.3}\nmoment_coeffs = {0.12,-0.04,0.02,0.01}\n");
    p.Load(input);
    p.omp_init();
    p.set_inited();
}

void check(PotMTP &p, Atoms a, bool spatial_difference = true)
{
    REQUIRE(p.supports_analytical_hvp_parameter_gradient());
    const int dof = 3 * a.size();
    Eigen::VectorXd v(dof), u(dof);
    for (int i = 0; i < dof; ++i)
    {
        v[i] = std::sin(.31 * (i + 1));
        u[i] = std::cos(.43 * (i + 1));
    }
    const auto g = vjp(p, a, v, u);
    close(g, vjp(p, a, u, v), 1e-10, 1e-10);
    close(6. * g, vjp(p, a, 2. * v, 3. * u), 1e-10, 1e-10);
    const auto x = F::coefficients(p);
    Neighborhoods n(a, p.cutoff);
    for (const double h : {1e-4, 1e-5})
    {
        Eigen::VectorXd numeric(g.size());
        for (int i = 0; i < g.size(); ++i)
        {
            auto trial = x;
            trial[i] += h;
            p.nl_set_coeffs(trial.data());
            Eigen::VectorXd plus, minus;
            p.applyHessianVectorProduct(a, n, v, plus);
            trial[i] -= 2. * h;
            p.nl_set_coeffs(trial.data());
            p.applyHessianVectorProduct(a, n, v, minus);
            numeric[i] = u.dot(plus - minus) / (2. * h);
        }
        p.nl_set_coeffs(x.data());
        close(g, numeric);
    }
    REQUIRE(g.segment(p.radial_coeff_size, p.species_count).isZero(0.));
    Eigen::VectorXd translation(dof);
    for (int i = 0; i < a.size(); ++i)
        translation.segment<3>(3 * i) << .4, -.2, .7;
    REQUIRE(vjp(p, a, translation, u).norm() < 1e-14);
    if (!spatial_difference)
        return; // At cutoff branch boundaries only parameter differences are smooth.
    // The legacy force pullback requires its training buffers; the new VJP above does not.
    p.train_init();
    // An independent spatial-force pullback must converge to the same VJP.
    a.hvp_directions_ = v;
    a.hvp_targets_ = Eigen::VectorXd::Zero(dof);
    double previous = std::numeric_limits<double>::infinity();
    for (double step : {1e-2, 1e-3, 1e-4})
    {
        Eigen::VectorXd fd = Eigen::VectorXd::Zero(g.size());
        Eigen::Matrix3d stress = Eigen::Matrix3d::Zero();
        Training::curvature_vjp(
            p, a, step, false, "finite_difference", u, {fd.data(), size_t(fd.size())},
            [&](Atoms &at, Neighborhoods &nb, Eigen::Matrix<double, -1, 3> &fw)
            {
                p.AccumulateEFSCombinationGard(at, nb, 0., fw, stress, fd.data());
            });
        const double error = (fd - g).norm();
        REQUIRE(error <= previous + 1e-8);
        previous = error;
        if (step == 1e-4)
            close(fd, g, 2e-7, 2e-6);
    }
}
}

TEST_CASE("Analytic MTP curvature VJP differentiates all native parameters", "[analytic-curvature]")
{
#ifdef USE_OMP
    omp_set_num_threads(2);
#endif

    PotMTP p;
    F::load(p);
    check(p, F::frame());
    for (const auto *name : A::radial_names)
    {
        CAPTURE(name);
        PotMTP radial;
        A::radial_model(radial, A::radial_block(name));
        check(radial, A::single_species());
    }
    PotMTP high;
    high_order_model(high);
    check(high, A::single_species());
}

TEST_CASE("Analytic curvature gradients are transactional and capabilities are opt in",
          "[analytic-curvature]")
{
    PotMTP p;
    F::load(p);
    auto a = F::frame();
    Neighborhoods n(a, p.cutoff);
    Eigen::VectorXd g = Eigen::VectorXd::Constant(p.get_NL_coeffs_count(), 2.);
    const Eigen::VectorXd old = g;
    auto v = a.hvp_directions_.col(0).eval(), u = v;
    v[0] = std::numeric_limits<double>::quiet_NaN();
    REQUIRE_THROWS(p.AccumulateHVPParameterGradient(a, n, v, u, {g.data(), size_t(g.size())}));
    REQUIRE(g == old);
    v = u;
    REQUIRE_THROWS(p.AccumulateHVPParameterGradient(a, n, v, u, {g.data(), size_t(g.size() - 1)}));
    REQUIRE(g == old);
    p.AccumulateHVPParameterGradient(a, n, v, Eigen::VectorXd::Zero(v.size()),
                                     {g.data(), size_t(g.size())});
    REQUIRE(g == old);

    struct Derived : PotMTP
    {
    } derived;

    F::load(derived);
    REQUIRE_FALSE(derived.supports_analytical_hvp_parameter_gradient());
    p.radial_mode = 1;
    REQUIRE_FALSE(p.supports_analytical_hvp_parameter_gradient());
    p.radial_mode = 0;
    p.hc_correction = true;
    REQUIRE_FALSE(p.supports_analytical_hvp_parameter_gradient());
    p.hc_correction = false;
    p.add_efs = true;
    REQUIRE_FALSE(p.supports_analytical_hvp_parameter_gradient());
}

TEST_CASE("Analytic cutoff conventions agree with native HVP parameter differences",
          "[analytic-curvature]")
{
    const double radius = GENERATE(.5, 5.);
    for (const auto *name : A::radial_names)
    {
        CAPTURE(name, radius);
        PotMTP p;
        A::radial_model(p, A::radial_block(name));
        auto a = A::single_species(2);
        a.pos_[0].setZero();
        a.pos_[1] = Eigen::RowVector3d(radius, 0., 0.);
        check(p, a, false);
    }
}

TEST_CASE("Analytic probe averaging GN diagonals and ZBL fixed cores retain their contracts",
          "[analytic-curvature][training]")
{
    PotMTP p;
    F::load(p);
    auto a = F::frame();
    Eigen::VectorXd one = Eigen::VectorXd::Zero(p.get_NL_coeffs_count()), two = one;
    const auto first = Training::curvature_loss(p, a, {.7, .5, 1e-4}, false, "analytic", 1.,
                                                {one.data(), size_t(one.size())});
    auto repeated = a;
    repeated.hvp_directions_ = a.hvp_directions_.replicate(1, 2);
    repeated.hvp_targets_ = a.hvp_targets_.replicate(1, 2);
    const auto second = Training::curvature_loss(p, repeated, {.7, .5, .1}, false, "analytic", 1.,
                                                 {two.data(), size_t(two.size())});
    REQUIRE(first.loss == Catch::Approx(second.loss).epsilon(1e-12));
    close(one, two, 1e-10, 1e-10);
    std::vector<Atoms> data{a};
    std::vector<Neighborhoods> n{Neighborhoods(a, p.cutoff)};
    auto analytic = F::settings(), fd = F::settings();
    analytic.Modify("curvature_method", "analytic");
    analytic.Modify("curvature_precondition", "gn_diag");
    fd.Modify("curvature_precondition", "gn_diag");
    TrainNonlinear at(analytic), ft(fd);
    at.init(data, n, &p);
    ft.init(data, n, &p);
    close(at.EstimateGNDiagonal(), ft.EstimateGNDiagonal());
    GPSettings core_settings;
    core_settings.Modify("z", "13 28");
    core_settings.Modify("r0", "1");
    core_settings.Modify("r1", "4");
    Potentials::PotentialZBL core(core_settings);
    auto residual = Training::fixed_core_residuals(core, data, 1e-3, 1e-3, "analytic");
    auto finer = Training::fixed_core_residuals(core, data, 1e-5, 1e-5, "finite_difference");
    close(Eigen::Map<const Eigen::VectorXd>(residual[0].hvp_targets_.data(), 24),
          Eigen::Map<const Eigen::VectorXd>(finer[0].hvp_targets_.data(), 24));
    for (const auto &setting : {std::pair{"curvature_method", "auto"},
                                std::pair{"linear_refit", "all"}, std::pair{"hvp_fd_step", "0"}})
    {
        auto invalid = analytic;
        invalid.Modify(setting.first, setting.second);
        TrainNonlinear trainer(invalid);
        REQUIRE_THROWS(trainer.init(data, n, &p));
    }
}

TEST_CASE("Analytic nonlinear loss preserves weighting Hessian columns and GN pullbacks",
          "[analytic-curvature][training]")
{
#ifdef USE_OMP
    omp_set_num_threads(2);
#endif
    PotMTP p;
    F::load(p);
    auto a = F::frame();
    a.have_hessian = true;
    a.hessian_ = .3 * Eigen::MatrixXd::Identity(12, 12);
    a.hessian_(0, 1) = .17;
    auto s = F::settings();
    s.Modify("curvature_method", "analytic");
    s.Modify("hessian_weight", ".4");
    s.Modify("hessian_pow", ".7");
    std::vector<Atoms> atoms{a};
    std::vector<Neighborhoods> n{Neighborhoods(a, p.cutoff)};
    TrainNonlinear trainer(s);
    trainer.init(atoms, n, &p);
    double loss, value;
    Eigen::VectorXd g(p.get_NL_coeffs_count());
    trainer.AccumulateGard(loss, g);
    trainer.AccumulateLoss(value);
    REQUIRE(value == Catch::Approx(loss).epsilon(1e-12));
    Eigen::VectorXd reference = Eigen::VectorXd::Zero(g.size());
    auto hvp = Training::curvature_loss(p, a, {.7, .5, 1e-4}, false, "analytic", 1.,
                                        {reference.data(), size_t(reference.size())});
    auto hess = Training::curvature_loss(p, a, {.4, .7, 1e-4}, true, "analytic", 1.,
                                         {reference.data(), size_t(reference.size())});
    REQUIRE(loss == Catch::Approx(hvp.loss + hess.loss).epsilon(1e-12));
    close(g, reference, 1e-10, 1e-10);
    REQUIRE(trainer.emonitor.nhessian == 144);
    const auto x = F::coefficients(p);
    Eigen::VectorXd numeric(g.size());
    for (int i = 0; i < g.size(); ++i)
    {
        auto trial = x;
        trial[i] += 1e-5;
        p.nl_set_coeffs(trial.data());
        trainer.AccumulateLoss(value);
        const double plus = value;
        trial[i] -= 2e-5;
        p.nl_set_coeffs(trial.data());
        trainer.AccumulateLoss(value);
        numeric[i] = (plus - value) / 2e-5;
    }
    p.nl_set_coeffs(x.data());
    close(g, numeric);
    auto core = Training::fixed_core_residuals(p, atoms, 1e-3, 1e-3, "analytic");
    auto core2 = Training::fixed_core_residuals(p, atoms, 1e-6, 1e-6, "analytic");
    REQUIRE(core[0].hessian_ == core2[0].hessian_);
    REQUIRE(core[0].hvp_targets_ == core2[0].hvp_targets_);
    REQUIRE(atoms[0].hessian_ == a.hessian_);
    Eigen::VectorXd seeds = Eigen::VectorXd::Ones(trainer.WeightedResidualCount()), gn;
    trainer.AccumulateResidualVJP(seeds, gn);
    REQUIRE(gn.allFinite());
    Eigen::VectorXd expected = Eigen::VectorXd::Zero(g.size());
    Eigen::VectorXd vs =
        Eigen::VectorXd::Constant(24, std::sqrt(.7 / std::sqrt(4.) / 2. * a.fitness));
    Training::curvature_vjp(p, a, 1e-4, false, "analytic", vs,
                            {expected.data(), size_t(expected.size())});
    vs = Eigen::VectorXd::Constant(144, std::sqrt(.4 / std::pow(4., .7) * a.fitness));
    Training::curvature_vjp(p, a, 1e-4, true, "analytic", vs,
                            {expected.data(), size_t(expected.size())});
    close(gn, expected, 1e-10, 1e-10);
}

#ifdef IMRMLP_CUDA
TEST_CASE("CUDA analytic curvature stays on device and matches CPU training",
          "[analytic-curvature][cuda]")
{
    using namespace MLIPCore::GpuDirect;
    int devices = 0;
    std::string error;
    if (!MTPGpuDirect::available_device_count(&devices, &error) || !devices)
        SKIP("No CUDA device");
    const bool hessian = GENERATE(false, true);
    const bool deterministic = GENERATE(false, true);
    const bool mixed = GENERATE(false, true);
    PotMTP cpu, gpu;
    F::load(cpu);
    F::load(gpu);
    auto a = F::frame(2);
    if (mixed)
    {
        Neighborhoods neighbors(a, cpu.cutoff);
        cpu.getEFS(a, neighbors);
        a.energy_ += .1;
        a.forces_[0][1] += .02;
        a.stress_(1, 2) += .03;
        a.stress_(2, 1) += .03;
    }
    if (hessian)
    {
        a.have_hessian = true;
        a.hessian_ = .3 * Eigen::MatrixXd::Identity(12, 12);
        a.hessian_(0, 1) = .17;
    }
    std::vector<Atoms> atoms{a};
    std::vector<Neighborhoods> n{Neighborhoods(a, cpu.cutoff)};
    auto cs = F::settings(), gs = F::settings("cuda");
    for (auto *s : {&cs, &gs})
    {
        s->Modify("curvature_method", "analytic");
        s->Modify("hessian_weight", hessian ? ".4" : "0");
        s->Modify("energy_weight", mixed ? ".2" : "0");
        s->Modify("force_weight", mixed ? ".1" : "0");
        s->Modify("stress_weight", mixed ? ".3" : "0");
        s->Modify("gpu_deterministic_reduction", deterministic ? "true" : "false");
        s->Modify("gpu_batch_atoms", "4");
        s->Modify("gpu_batch_structures", "1");
        s->Modify("gpu_radial_parameter_tile", "3");
    }
    TrainNonlinear ct(cs), gt(gs);
    ct.init(atoms, n, &cpu);
    gt.init(atoms, n, &gpu);
    ct.init_valid(atoms, n);
    gt.init_valid(atoms, n);
    double cl, gl, cv, gv;
    Eigen::VectorXd cg(cpu.get_NL_coeffs_count()), gg(cg.size());
    ct.AccumulateGard(cl, cg);
    gt.AccumulateGard(gl, gg);
    REQUIRE(std::abs(cl - gl) <= 1e-8 + 1e-7 * std::abs(cl));
    close(gg, cg, 2e-7, 2e-7);
    auto stats = gt.gpu_runtime_stats();
    REQUIRE(stats.hvp_pair_loss_calls == 0);
    REQUIRE(stats.analytic_curvature_gradient_calls > 0);
    REQUIRE(stats.analytic_output_download_bytes == 0);
    REQUIRE(stats.training_force_download_bytes == 0);
    if (deterministic)
    {
        const double prior_loss = gl;
        const Eigen::VectorXd prior_gradient = gg;
        gt.AccumulateGard(gl, gg);
        REQUIRE(gl == prior_loss);
        REQUIRE(gg == prior_gradient);
    }
    const auto backward = gt.gpu_runtime_stats().analytic_curvature_gradient_calls;
    ct.AccumulateTestErr(cv);
    gt.AccumulateTestErr(gv);
    REQUIRE(std::abs(cv - gv) <= 1e-8 + 1e-7 * std::abs(cv));
    REQUIRE(gt.gpu_runtime_stats().analytic_curvature_gradient_calls == backward);
    REQUIRE(gt.gpu_runtime_stats().training_force_download_bytes == 0);
    REQUIRE(gt.emonitor_valid.sq_energy_at_error ==
            Catch::Approx(ct.emonitor_valid.sq_energy_at_error).margin(1e-10));
    REQUIRE(gt.emonitor_valid.sq_force_error ==
            Catch::Approx(ct.emonitor_valid.sq_force_error).margin(1e-10));
    REQUIRE(gt.emonitor_valid.sq_stress_error ==
            Catch::Approx(ct.emonitor_valid.sq_stress_error).margin(1e-10));
    REQUIRE(gt.gpu_memory_stats().tracked_device_bytes <= (size_t{64} << 20));
    REQUIRE(gt.gpu_hvp_host_workspace_peak_bytes() <= (size_t{16} << 20));
    auto x = F::coefficients(gpu);
    x[0] += .03;
    cpu.nl_set_coeffs(x.data());
    gpu.nl_set_coeffs(x.data());
    ct.AccumulateGard(cl, cg);
    gt.AccumulateGard(gl, gg);
    close(gg, cg, 2e-7, 2e-7);
    const double old_loss = gl, old_monitor = gt.emonitor.loss_hvp;
    const Eigen::VectorXd old_gradient = gg;
    const double target = gt.training_set_[0].hvp_targets_(0, 1);
    gt.training_set_[0].hvp_targets_(0, 1) = 1e308; // fail after the first valid direction
    REQUIRE_THROWS(gt.AccumulateGard(gl, gg));
    REQUIRE(gl == old_loss);
    REQUIRE(gg == old_gradient);
    REQUIRE(gt.emonitor.loss_hvp == old_monitor);
    gt.training_set_[0].hvp_targets_(0, 1) = target;
    gt.AccumulateGard(gl, gg);
    close(gg, cg, 2e-7, 2e-7);
}
#endif

TEST_CASE("Analytic legacy trainer maps compact fixed-parameter layouts",
          "[analytic-curvature][training]")
{
    const int mode = GENERATE(0, 1, 2);
    PotMTP p;
    F::load(p);
    auto a = F::frame();
    a.have_hessian = true;
    a.hessian_ = .2 * Eigen::MatrixXd::Identity(12, 12);
    std::vector<Atoms> data{a};
    std::vector<Neighborhoods> neighbors{Neighborhoods(a, p.cutoff)};
    auto settings = F::settings();
    settings.Modify("curvature_method", "analytic");
    settings.Modify("hessian_weight", ".3");
    settings.Modify("final_linear_refit", "false");
    settings.Modify("fix_radial_coeffs", mode == 1 ? "true" : "false");
    settings.Modify("fix_linear_coeffs", mode == 2 ? "true" : "false");
    Trainer_MTP trainer(settings);
    trainer.init(data, neighbors, &p);
    Eigen::VectorXd reference = Eigen::VectorXd::Zero(p.get_NL_coeffs_count());
    const auto hvp = Training::curvature_loss(p, a, {.7, .5, 1e-4}, false, "analytic", 1.,
                                              {reference.data(), size_t(reference.size())});
    const auto hess = Training::curvature_loss(p, a, {.3, 0., 1e-4}, true, "analytic", 1.,
                                               {reference.data(), size_t(reference.size())});
    const int count = mode == 1   ? p.lin_coeff_size
                      : mode == 2 ? p.radial_coeff_size
                                  : p.get_NL_coeffs_count();
    alglib::real_1d_array gradient;
    gradient.setlength(count);
    double loss;
    trainer.AccumulateGard(loss, gradient);
    REQUIRE(loss == Catch::Approx(hvp.loss + hess.loss).epsilon(1e-10));
    Eigen::VectorXd expected =
        mode == 1 ? Eigen::VectorXd(reference.tail(count)) : Eigen::VectorXd(reference.head(count));
    close(Eigen::Map<Eigen::VectorXd>(gradient.getcontent(), count), expected);
}

TEST_CASE("Analytic VJP handles periodic images axis coordinates and OpenMP teams",
          "[analytic-curvature]")
{
    PotMTP p;
    F::load(p);
    auto a = F::frame();
    a.cell_ = 4. * Eigen::Matrix3d::Identity();
    a.pbc_ = {true, true, true};
    a.pos_[1] = a.pos_[0] + Eigen::RowVector3d(1.5, 0., 0.);
    const auto v = a.hvp_directions_.col(0).eval(), u = a.hvp_directions_.col(1).eval();
#ifdef USE_OMP
    omp_set_num_threads(1);
#endif
    const auto serial = vjp(p, a, v, u);
#ifdef USE_OMP
    omp_set_num_threads(2);
#endif
    close(vjp(p, a, v, u), serial, 1e-9, 1e-10);
    check(p, a);
}

TEST_CASE("Analytic optimizers preserve masks and finite accepted points",
          "[analytic-curvature][training]")
{
    const std::string optimizer = GENERATE("bfgs", "cg", "sgd");
#ifdef IMRMLP_CUDA
    const std::string device = GENERATE("cpu", "cuda");
#else
    const std::string device = "cpu";
#endif
    PotMTP p;
    F::load(p);
    auto a = F::frame(1);
    std::vector<Atoms> data{a};
    std::vector<Neighborhoods> neighbors{Neighborhoods(a, p.cutoff)};
    auto settings = F::settings(device);
    settings.Modify("curvature_method", "analytic");
    settings.Modify("trainable_groups", "moment");
    settings.Modify("bfgs_maxiteration", "2");
    settings.Modify("bfgs_grad_tol", "1e-12");
    settings.Modify("bfgs_conv_tol", "0");
    settings.Modify("bfgs_step_tol", "0");
    settings.Modify("epoch_limit", "2");
    settings.Modify("batch_size", "1");
    settings.Modify("save_to", "analytic-short-" + optimizer + ".mtp");
    TrainNonlinear trainer(settings);
    trainer.init(data, neighbors, &p);
    trainer.init_valid(data, neighbors);
    const auto before = F::coefficients(p);
    double initial, final;
    trainer.AccumulateLoss(initial);
    if (optimizer == "bfgs")
        trainer.TrainBFGS();
    else if (optimizer == "cg")
        trainer.TrainCG();
    else
        trainer.TrainSGD();
    trainer.AccumulateLoss(final);
    REQUIRE(std::isfinite(final));
    REQUIRE(final < initial);
    const auto after = F::coefficients(p);
    for (int i = 0; i < p.radial_coeff_size + p.species_count; ++i)
        REQUIRE(after[i] == before[i]);
}

#ifdef IMRMLP_CUDA
TEST_CASE("CUDA analytic curvature tokens and budgets fail transactionally and permit retry",
          "[analytic-curvature][cuda][token][memory]")
{
    namespace G = MLIPCore::GpuDirect;
    PotMTP p;
    F::load(p);
    auto a = F::frame(1);
    Neighborhoods n(a, p.cutoff);
    Potentials::MTPGpuBatch batch;
    Potentials::MTPGpuEvaluator evaluator;
    std::string error;
    INFO(error);
    REQUIRE(evaluator.initialize_training_bounded(p, 0, size_t{64} << 20, &error));
    REQUIRE(batch.build_bounded({&a}, {&n}, size_t{16} << 20, &error));
    auto geometry = batch.request();
    geometry.memory_budget_bytes = size_t{64} << 20;
    auto v = a.hvp_directions_.col(0).eval(), target = a.hvp_targets_.col(0).eval();
    G::MTPGpuHVPPairMetrics metrics;
    G::GpuCacheToken token;
    Eigen::VectorXd gradient = Eigen::VectorXd::Constant(p.get_NL_coeffs_count(), 41.);
    G::MTPGpuGradientRequest backward;
    backward.gradient = gradient.data();
    backward.gradient_count = gradient.size();
    backward.adjoints_on_device = true;
    auto prepare = [&]
    {
        REQUIRE(evaluator.context().prepare_analytic_curvature_loss(
            geometry, v.data(), target.data(), v.size(), .7, metrics, token, &error));
        backward.prepared_loss_token = token;
    };
    prepare();
    REQUIRE(evaluator.context().accumulate_gradient(backward, &error));
    const Eigen::VectorXd reference = gradient;
    for (int invalid = 0; invalid < 4; ++invalid)
    {
        CAPTURE(invalid);
        prepare();
        gradient.setConstant(41.);
        if (invalid == 0)
        {
            prepare(); // a new direction generation invalidates the previous token
            --backward.prepared_loss_token.revision;
        }
        else if (invalid == 1)
            REQUIRE(evaluator.update_coefficients(p, &error));
        else if (invalid == 2)
        {
            G::MTPGpuAnalyticHvpRequest query;
            REQUIRE_FALSE(evaluator.context().compute_analytic_hvp(geometry, query, &error));
        }
        else
        {
            metrics = {31., 37.};
            REQUIRE_FALSE(evaluator.context().prepare_analytic_curvature_loss(
                geometry, v.data(), target.data(), v.size() - 1, .7, metrics, token, &error));
            REQUIRE(metrics.loss == 31.);
            REQUIRE(metrics.squared_error == 37.);
            REQUIRE_FALSE(token.valid());
        }
        REQUIRE_FALSE(evaluator.context().accumulate_gradient(backward, &error));
        REQUIRE(gradient.isConstant(41.));
        prepare();
        REQUIRE(evaluator.context().accumulate_gradient(backward, &error));
        close(gradient, reference, 2e-7, 2e-7);
    }
    const size_t cap = evaluator.context().memory_stats().potential_bytes + 64;
    Potentials::MTPGpuEvaluator tiny;
    REQUIRE(tiny.initialize_training_bounded(p, 0, cap, &error));
    geometry.memory_budget_bytes = cap;
    metrics = {31., 37.};
    REQUIRE_FALSE(tiny.context().prepare_analytic_curvature_loss(
        geometry, v.data(), target.data(), v.size(), .7, metrics, token, &error));
    REQUIRE(metrics.loss == 31.);
    REQUIRE(tiny.context().memory_stats().training_peak_device_bytes <= cap);
    geometry.memory_budget_bytes = size_t{64} << 20;
    prepare();
    REQUIRE(evaluator.context().accumulate_gradient(backward, &error));
    close(gradient, reference, 2e-7, 2e-7);
}

TEST_CASE("CUDA curvature covers radial families compact high-order graphs and periodic images",
          "[analytic-curvature][cuda]")
{
    const int kind = GENERATE(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
    PotMTP p;
    auto a = F::frame();
    if (kind < 7)
        A::radial_model(p, A::radial_block(A::radial_names[kind]));
    else if (kind == 7)
        high_order_model(p);
    else if (kind == 8)
    {
        F::load(p);
        a.cell_ = 4. * Eigen::Matrix3d::Identity();
        a.pbc_ = {true, true, true};
        a.pos_[1] = a.pos_[0] + Eigen::RowVector3d(1.5, 0., 0.);
    }
    else
    {
        A::radial_model(
            p, A::radial_block(kind == 9 ? "RBChebyshevConfigurable" : "RBChebyshevPoly5"));
        a.pos_[1] = a.pos_[0] + Eigen::RowVector3d(kind == 9 ? .5 : 5., 0., 0.);
    }
    if (kind != 8)
        std::fill(a.chemmap_.begin(), a.chemmap_.end(), 0);
    std::vector<Atoms> data{a};
    std::vector<Neighborhoods> n{Neighborhoods(a, p.cutoff)};
    Eigen::VectorXd cg = Eigen::VectorXd::Zero(p.get_NL_coeffs_count()), gg(cg.size());
    const auto reference = Training::curvature_loss(p, a, {.7, .5, 1e-4}, false, "analytic", 1.,
                                                    {cg.data(), size_t(cg.size())});
    auto settings = F::settings("cuda");
    settings.Modify("curvature_method", "analytic");
    TrainNonlinear trainer(settings);
    trainer.init(data, n, &p);
    double loss;
    trainer.AccumulateGard(loss, gg);
    REQUIRE(std::abs(loss - reference.loss) <= 1e-8 + 1e-7 * std::abs(reference.loss));
    close(gg, cg, 2e-7, 2e-7);
}
#endif

#ifdef IMRMLP_MPI
TEST_CASE("Analytic curvature handles empty MPI shards and initialization failures",
          "[analytic-curvature-mpi]")
{
    PotMTP p;
    F::load(p);
    auto a = F::frame();
    std::vector<Atoms> data;
    std::vector<Neighborhoods> n;
    if (mpi.rank == 0)
    {
        data.push_back(a);
        n.emplace_back(a, p.cutoff);
    }
    auto settings = F::settings();
    settings.Modify("curvature_method", "analytic");
    TrainNonlinear trainer(settings);
    trainer.init(data, n, &p);
    Eigen::VectorXd gradient(p.get_NL_coeffs_count());
    double loss = 0.;
    trainer.AccumulateGard(loss, gradient);
    if (mpi.rank == 0)
    {
        Eigen::VectorXd reference = Eigen::VectorXd::Zero(gradient.size());
        const auto result = Training::curvature_loss(p, a, {.7, .5, 1e-4}, false, "analytic", 1.,
                                                     {reference.data(), size_t(reference.size())});
        REQUIRE(loss == Catch::Approx(result.loss).epsilon(1e-12));
        close(gradient, reference);
    }
    if (mpi.rank == 0)
        data[0].hvp_targets_(0, 0) = std::numeric_limits<double>::quiet_NaN();
    TrainNonlinear invalid(settings);
    REQUIRE_THROWS(invalid.init(data, n, &p));
}
#endif

#if defined(IMRMLP_HIP) && !defined(IMRMLP_MPI)
TEST_CASE("HIP rejects analytic curvature before changing the model", "[analytic-curvature][hip]")
{
    PotMTP model;
    F::load(model);
    auto atom = F::frame();
    std::vector<Atoms> data{atom};
    std::vector<Neighborhoods> neighbors{Neighborhoods(atom, model.cutoff)};
    auto settings = F::settings("hip");
    settings.Modify("curvature_method", "analytic");
    const auto before = F::coefficients(model);
    TrainNonlinear trainer(settings);
    REQUIRE_THROWS_WITH(trainer.init(data, neighbors, &model),
                        Catch::Matchers::ContainsSubstring("requires CUDA"));
    REQUIRE(F::coefficients(model) == before);
}
#endif
