#include "apps.h"
#include "train/property_problem.h"
#include "train/property_execution.h"
#include "potentials/potential_wrapper.h"
#include "tools/gpm_container.h"
#include "utils/cmdopts.h"
#include "utils/temporary_directory.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string_view>

namespace
{
bool parse_property_options(int argc, char *argv[], CMDOption::CommandLineOptions &cmdopts)
{
    cmdopts.set_helponexit(false);
    cmdopts.set_usage(std::string("imrmlp ") + argv[0] + " problem.json model\n");
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h")
        {
            if (mpi.rank == 0)
                cmdopts.showhelp(std::cout);
            return false;
        }
    }
    if (argc < 3)
        throw std::invalid_argument(std::string(argv[0]) + " requires problem.json and model");

    // Preserve the OpenMP runtime's thread count unless the caller requested one.
    const int threads = get_omp_max_threads();
    cmdopts.phrase_options(argc, argv, 3);
    if (!cmdopts.was_provided("num_threads"))
        set_omp_num_threads(threads);
    if (cmdopts.displayhelp && mpi.rank == 0)
        cmdopts.showhelp(std::cout);
    return !cmdopts.displayhelp;
}

int property_command(const char *problem, const char *model, bool fit, const std::string &type,
                     const std::string &report, const std::string &output)
{
    namespace fs = std::filesystem;
    std::unique_ptr<Potentials::potential_wrapper> wrapper;
    Training::Properties::Detail::property_collective(
        [&]
        {
            wrapper = std::make_unique<Potentials::potential_wrapper>(model, type);
        });
    int status = 0;
    Training::Properties::Detail::property_parallel_run(
        *wrapper->pot,
        [&]
        {
            if (!report.empty() &&
                (fs::exists(report) || fs::is_symlink(report) ||
                 (!output.empty() && fs::weakly_canonical(report) == fs::weakly_canonical(output))))
                throw std::invalid_argument(
                    "Property report must be a new path distinct from output");
            if (fit && (output.empty() || !GPM::extension(output) || fs::exists(output) ||
                        fs::is_symlink(output)))
                throw std::invalid_argument("Property output must be a new .gpm path");
            std::unique_ptr<Utils::TemporaryDirectory> model_stage, report_stage;
            if (fit)
                model_stage =
                    std::make_unique<Utils::TemporaryDirectory>(fs::absolute(output).parent_path());
            if (!report.empty())
                report_stage =
                    std::make_unique<Utils::TemporaryDirectory>(fs::absolute(report).parent_path());
            std::ifstream input(problem);
            if (!input)
                throw std::invalid_argument("Cannot read property problem");
            std::ostringstream text;
            text << input.rdbuf();
            auto p = Training::Properties::PropertyProblem::from_json(
                text.str(), fs::absolute(problem).parent_path().string());
            std::string result;
            if (fit)
            {
                auto r = Training::Properties::fit_properties(
                    *wrapper->pot, p, (model_stage->path / "candidate.gpm").string());
                result = Training::Properties::result_json(p, r);
                status = r.verified ? 0 : 2;
            }
            else
                result = Training::Properties::evaluation_json(
                    p, Training::Properties::evaluate_properties(*wrapper->pot, p));
            if (!report.empty())
            {
                std::ofstream out(report_stage->path / "report.json");
                if (!(out << result << '\n'))
                    throw std::runtime_error("Cannot write property report");
                out.close();
                if (!out)
                    throw std::runtime_error("Cannot close property report");
            }
            bool model_published = false;
            try
            {
                if (fit && status == 0)
                {
                    fs::create_hard_link(model_stage->path / "candidate.gpm", output);
                    model_published = true;
                }
                if (report_stage)
                    fs::create_hard_link(report_stage->path / "report.json", report);
            }
            catch (...)
            {
                // Both files are complete before publication. Roll back our model link
                // if publishing its companion report fails; never remove another file.
                std::error_code error;
                if (model_published &&
                    fs::equivalent(model_stage->path / "candidate.gpm", output, error))
                    fs::remove(output, error);
                throw;
            }
            std::cout << result << '\n';
        });
    MPI_Bcast(&status, 1, MPI_INT, 0, mpi.comm);
    return status;
}
}

int fit_properties(int argc, char *argv[])
{
    CMDOption::CommandLineOptions cmdopts;
    std::string type, report, output = "properties-fitted.gpm";
    cmdopts.addop(type, "type", "", "Input model type (detected if omitted)")
        .addop(report, "report", "", "Write the JSON report to a new path")
        .addop(output, "output", "", "Write the fitted model to a new .gpm path");
    if (!parse_property_options(argc, argv, cmdopts))
        return 0;
    return property_command(argv[1], argv[2], true, type, report, output);
}

int eval_properties(int argc, char *argv[])
{
    CMDOption::CommandLineOptions cmdopts;
    std::string type, report;
    cmdopts.addop(type, "type", "", "Input model type (detected if omitted)")
        .addop(report, "report", "", "Write the JSON report to a new path");
    if (!parse_property_options(argc, argv, cmdopts))
        return 0;
    return property_command(argv[1], argv[2], false, type, report, {});
}
