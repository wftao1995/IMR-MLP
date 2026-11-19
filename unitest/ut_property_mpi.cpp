#include <catch2/catch_all.hpp>
#include "property_fit_fixture.h"
#include "potentials/potential_mtp.h"
#include "train/property_execution.h"
#include "train/property_training.h"
#include "io/gpio.h"
#include "utils/temporary_directory.h"

int main(int argc, char **argv)
{
    int support = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &support);
    mpi.InitComm(MPI_COMM_WORLD);
    Catch::Session session;
    session.configData().rngSeed = 20261105;
    session.configData().runOrder = Catch::TestRunOrder::Declared;
    const int result = session.run(argc, argv);
    MPI_Finalize();
    return result;
}

namespace
{
using namespace Training::Properties;

void all_require(bool condition)
{
    int local = condition, result = 0;
    MPI_Allreduce(&local, &result, 1, MPI_INT, MPI_MIN, mpi.comm);
    REQUIRE(result == 1);
}

}

TEST_CASE("Compact file EFS labels stay on owners and retain global nine-component stress",
          "[properties][mpi][cache]")
{
    const std::string solver = GENERATE("subspace_cached", "alm_lbfgs");
    const std::string cache = GENERATE("memory", "disk", "off");
    Potentials::PotMTP model("unitest/test-data/portable-mtp/les.mtp");
    model.train_init();
    Utils::TemporaryDirectory directory;
    PropertyProblem p;
    if (mpi.rank == 0)
    {
        std::vector<Atoms> frames;
        for (int i = 0; i < 3; ++i)
        {
            auto atoms = PropertyFitTest::geometry(i);
            Neighborhoods neighbors(atoms, model.cutoff);
            model.getEFS(atoms, neighbors);
            atoms.have_energy = atoms.have_stress = true;
            frames.push_back(std::move(atoms));
        }
        GPIO io;
        io.write(frames, (directory.path / "labels.cfg").string(), "cfg");
        std::string json = R"({"schema_version":1,
          "datasets":[{"id":"all","file":"labels.cfg"}],
          "efs":[{"id":"E","dataset":"all","channel":"energy_per_atom","scale":1},
                 {"id":"F","dataset":"all","channel":"force","scale":1,"role":"guard","rmse_max":0.1},
                 {"id":"S","dataset":"all","channel":"stress","scale":1,"role":"guard","rmse_max":1}],
          "options":{"blocks":["sr"],"solver":")" +
                           solver + "\",\"cache_mode\":\"" + cache + "\",\"iterations\":100}}";
        p = PropertyProblem::from_json(json, directory.path.string());
        p.options.cache_directory = directory.path.string();
        p.observations[0].targets.array() += .01;
    }
    const auto result = fit_properties(model, p);
    all_require(mpi.rank != 0 || (result.verified && result.feasible));
    all_require(mpi.rank != 0 || result.after.component_counts[2] == 27);
    Training::PropertyTrainingObjective training;
    double reference_loss = 0;
    Eigen::VectorXd reference_gradient;
    if (mpi.rank == 0)
    {
        for (auto &o : p.observations)
        {
            o.role = "fit";
            o.rmse_max.reset();
        }
        p.options.solver = "auto";
        p.observations[2].targets.array() += .0123;
        const auto previous = mpi.comm;
        mpi.InitComm(MPI_COMM_SELF);
        {
            PropertyEvaluation serial(model, p);
            reference_loss = serial.result().loss;
            reference_gradient = serial.loss_gradient();
        }
        mpi.InitComm(previous);
        training.set_problem(std::move(p));
    }
    training.initialize(model, "cpu");
    Eigen::VectorXd before, after;
    const auto bytes = size_t(Detail::Metric::BroadcastBytes);
    const auto initialized = training.execution.values[bytes];
    training.evaluate(model);
    const auto forward = training.execution.values[bytes] - initialized;
    const double loss = training.evaluate(model, &before);
    all_require(mpi.rank != 0 || (std::abs(loss - reference_loss) < 1e-12 &&
                                  before.isApprox(reference_gradient, 1e-10)));
    all_require(training.execution.values[bytes] - initialized == 2 * forward);
    if (mpi.rank == 0)
        std::filesystem::rename(directory.path / "labels.cfg", directory.path / "original.cfg");
    all_require(std::abs(training.evaluate(model, &after) - loss) < 1e-13 &&
                before.isApprox(after, 1e-12));
}
