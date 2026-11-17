#include "apps.h"
#include "train/property_problem.h"
#include "train/property_execution.h"
#include "potentials/potential_wrapper.h"
#include "tools/gpm_container.h"
#include "utils/temporary_directory.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

namespace
{
int property_command(int argc, char *argv[], bool fit)
{
    const char *name = fit ? "fit_properties" : "eval_properties";
    if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h"))
    {
        std::cout << "Usage: gpmain " << name
                  << " problem.json model [--type TYPE] [--report report.json]"
                  << (fit ? " [--output candidate.gpm]" : "") << '\n';
        return 0;
    }
    if (argc < 3)
        throw std::invalid_argument(std::string(name) + " requires problem.json and model");
    std::string output = fit ? "properties-fitted.gpm" : "", report, type;
    for (int i = 3; i < argc; ++i)
    {
        const std::string key = argv[i];
        if (++i >= argc)
            throw std::invalid_argument("Missing property command option value");
        if (key == "--type")
            type = argv[i];
        else if (key == "--report")
            report = argv[i];
        else if (key == "--output" && fit)
            output = argv[i];
        else
            throw std::invalid_argument("Unknown property command option: " + key);
    }
    namespace fs = std::filesystem;
    std::unique_ptr<Potentials::potential_wrapper> wrapper;
    Training::Properties::Detail::property_collective(
        [&]
        {
            wrapper = std::make_unique<Potentials::potential_wrapper>(argv[2], type);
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
            std::ifstream input(argv[1]);
            if (!input)
                throw std::invalid_argument("Cannot read property problem");
            std::ostringstream text;
            text << input.rdbuf();
            auto p = Training::Properties::PropertyProblem::from_json(
                text.str(), fs::absolute(argv[1]).parent_path().string());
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
    return property_command(argc, argv, true);
}

int eval_properties(int argc, char *argv[])
{
    return property_command(argc, argv, false);
}
