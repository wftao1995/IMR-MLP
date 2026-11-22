// Copyright (c) 2026 IMR-MLP contributors
// SPDX-License-Identifier: MIT

#include "basis_analysis/MTPAlphaPool.h"
#include "potentials/potential_mtp.h"
#include "utils/temporary_directory.h"

int mtp2alphapool(int argc, char *argv[])
{
    auto &options = CMDOption::global_cmdopts;
    std::string input;
    std::string output = "alphapool.dat";
    bool overwrite = false;
    options.set_usage("imrmlp mtp2alphapool final.mtp [--output FILE] [--overwrite]\n")
        .addop(input, "input", "i", "MTP template or trained potential", true)
        .addop(output, "output", "o", "Alpha pool in input scalar order")
        .addop(overwrite, "overwrite", "", "Replace an existing alpha pool", false, 0)
        .set_helponexit(false)
        .phrase_options(argc, argv);
    if (mpi.rank != 0)
        return 0;
    if (options.displayhelp)
    {
        options.showhelp(std::cout);
        return 0;
    }
    if (input.empty())
        throw std::runtime_error("mtp2alphapool requires an input MTP file");
    namespace fs = std::filesystem;
    const auto destination = fs::absolute(output);
    if (fs::exists(destination) && fs::equivalent(input, destination))
        throw std::runtime_error("input and output must differ");
    if (!overwrite && (fs::exists(destination) || fs::is_symlink(destination)))
        throw std::runtime_error("output exists; use --overwrite: " + output);

    Potentials::PotMTP potential;
    potential.read_flag_early_exit = true;
    potential.Load(input);
    auto pool =
        BasisAnalysis::recover_mtp_alpha_pool(BasisAnalysis::mtp_basis_definition(potential));

    Utils::TemporaryDirectory stage(destination.parent_path());
    const auto temporary = stage.path / "alphapool.dat";
    PickTensors().save_pool(temporary.string(), pool);
    if (overwrite)
        fs::rename(temporary, destination);
    else
        fs::create_hard_link(temporary, destination);
    std::cout << "Exported " << pool.size() << " scalar alphas to " << output << '\n';
    return 0;
}
