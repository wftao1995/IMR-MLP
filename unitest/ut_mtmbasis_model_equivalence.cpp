#include <catch2/catch_all.hpp>
#ifndef IMRMLP_MPI
#include "mtmbasis/mtm.h"
#include "potentials/potential_mtp.h"
#include "apps/apps.h"
#include "basis_analysis/MTPAlphaPool.h"
#include <filesystem>
#include <fstream>
#include <climits>
#include <unistd.h>

namespace
{
struct BasisDirectory
{
    std::filesystem::path original = std::filesystem::current_path(), directory;
    CMDOption::CommandLineOptions saved = CMDOption::global_cmdopts;

    BasisDirectory()
    {
        char pattern[] = "/tmp/imrmlp-basis-model-XXXXXX";
        const auto path = mkdtemp(pattern);
        if (!path)
            throw std::runtime_error("Cannot create basis test directory");
        directory = path;
        std::filesystem::current_path(directory);
    }

    ~BasisDirectory()
    {
        CMDOption::global_cmdopts = saved;
        std::filesystem::current_path(original);
        std::filesystem::remove_all(directory);
    }

    int command(std::vector<std::string> args)
    {
        CMDOption::global_cmdopts.reset();
        std::vector<char *> argv;
        for (auto &arg : args)
            argv.push_back(arg.data());
        return command_maps.at(args.front()).first(argv.size(), argv.data());
    }
};

void write_template(Potentials::PotMTP &source, const std::string &file)
{
    std::ofstream output(file);
    source.write_header(output);
    source.write_radial_info(output);
    source.write_rules(output);
}

std::string contents(const std::string &file)
{
    std::ifstream input(file);
    REQUIRE(input.is_open());
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

void require_exact_rebuild(BasisDirectory &work, const std::string &source)
{
    std::ofstream("rebuild.ini") << "mode 0\nmaxiter 0\nseed 17\nadd_new_scalar_to_pot false\n";
    REQUIRE(work.command({"mtmbasis", "--settings=rebuild.ini", "--alphapool=alphapool.dat",
                          "--potfile=rebuilt.mtp"}) == 0);
    const auto original = BasisAnalysis::mtp_basis_definition(Potentials::PotMTP(source));
    const auto rebuilt = BasisAnalysis::mtp_basis_definition(Potentials::PotMTP("rebuilt.mtp_0"));
    REQUIRE(original.scalars.size() == rebuilt.scalars.size());
    const auto comparison =
        BasisAnalysis::compare_mtp_bases(original, rebuilt, BasisAnalysis::MTPBasisMode::Item);
    REQUIRE(comparison.relation == BasisAnalysis::MTPBasisRelation::ItemEquivalent);
    auto permutation = comparison.source_to_target;
    std::sort(permutation.begin(), permutation.end());
    REQUIRE(permutation.size() == original.scalars.size());
    for (size_t i = 0; i < permutation.size(); ++i)
        REQUIRE(permutation[i] == i);
}

struct ModelValues
{
    Atoms atom;
    std::vector<std::vector<double>> basis;
};

ModelValues evaluate(const std::string &file)
{
    Potentials::PotMTP potential(file);
    potential.train_init();
    potential.set_inited();
    for (int i = 0; i < potential.radial_coeff_size; ++i)
        potential.radial_coeffs[i] = .02 * std::cos(.7 * i);
    for (int i = 0; i < potential.lin_coeff_size; ++i)
        potential.linear_coeffs[i] = 1.;
    for (int i = 0; i < potential.species_count; ++i)
        potential.species_coeffs[i] = 0.;
    ModelValues values;
    auto &a = values.atom;
    a.cell_ = 14. * Eigen::Matrix3d::Identity();
    a.pbc_ = {false, false, false};
    a.pos_ = {{2., 2., 2.}, {4.4, 2.3, 2.1}, {2.2, 4.6, 2.4}, {4.5, 4.8, 3.1}};
    a.chemmap_ = {0, 0, 0, 0};
    potential.getEFS(a);
    Neighborhoods neighborhoods(a, potential.cutoff);
    for (int i = 0; i < a.size(); ++i)
    {
        potential.CalcSiteBasis(neighborhoods[i]);
        std::vector<double> basis;
        for (int j = 0; j < potential.alpha_scalar_moments; ++j)
            basis.push_back(potential.moment_vals[potential.alpha_moment_mapping[j]]);
        std::sort(basis.begin(), basis.end());
        values.basis.push_back(std::move(basis));
    }
    return values;
}

void same_observables(const ModelValues &a, const ModelValues &b)
{
    REQUIRE(b.basis.size() == a.basis.size());
    for (size_t i = 0; i < a.basis.size(); ++i)
    {
        REQUIRE(b.basis[i].size() == a.basis[i].size());
        for (size_t j = 0; j < a.basis[i].size(); ++j)
            REQUIRE(b.basis[i][j] == Catch::Approx(a.basis[i][j]).margin(2e-12));
    }
    REQUIRE(b.atom.energy_ == Catch::Approx(a.atom.energy_).margin(2e-12));
    REQUIRE((b.atom.stress_ - a.atom.stress_).norm() < 2e-11);
    for (int i = 0; i < a.atom.size(); ++i)
        REQUIRE((b.atom.forces_[i] - a.atom.forces_[i]).norm() < 2e-11);
}
}

TEST_CASE("Alternative repaired contraction choices load with identical scalar basis and EFS",
          "[mtmbasis][ga][model]")
{
    BasisDirectory work;
    PickTensors pick;
    pick.alphas_gen = mtmbasis_detail::enumerate_scalar_alpha_indices({0, 1, 2, 3}, {1, 1, 1, 1});
    pick.mode = 2;
    pick.maxiter = 0;
    pick.ga_seed = 27;
    pick.elite_count = 2;
    pick.initial_population = "diverse";
    pick.output_file = "basis.mtp";
    pick.gen_pot_by_alphapool_GA();
    REQUIRE(pick.cnt > 0);
    std::vector<int> genes(pick.ga_upperlim.size());
    for (size_t i = 0; i < genes.size(); ++i)
        genes[i] = pick.ga_upperlim[i] < 0 ? -1 : 0;
    int alternatives = 0;
    for (size_t i = 0; i < genes.size() && alternatives < 8; ++i)
        for (int allele = 0; allele <= pick.ga_upperlim[i] && alternatives < 8; ++allele)
        {
            if (pick.ga_upperlim[i] < 1)
                continue;
            auto candidate = genes;
            candidate[i] = allele;
            // Emit this legal repaired candidate independently of its search score.
            pick.alpha_moments_count_min = INT_MAX;
            pick.alpha_index_times_count_min = INT_MAX;
            pick.build_pot_from_tree(candidate, pick.collections);
            ++alternatives;
        }
    REQUIRE(alternatives >= 2);
    const auto reference = evaluate("basis.mtp_0");
    for (int i = 1; i < pick.cnt; ++i)
        same_observables(reference, evaluate("basis.mtp_" + std::to_string(i)));
}

TEST_CASE("mtmbasis CLI accepts seeded elite diverse settings and publishes loadable basis",
          "[mtmbasis][ga][cli]")
{
    BasisDirectory work;
    PickTensors source;
    auto pool = mtmbasis_detail::enumerate_scalar_alpha_indices({0, 1, 2, 3}, {1, 1, 1, 1});
    source.save_pool("pool.dat", pool);
    std::ofstream("settings.ini") << "mode 2\nseed 42\nelite_count 2\ninitial_population diverse\n"
                                  << "maxiter 2\npopsize 4\nchildsize 6\n";
    REQUIRE(work.command({"mtmbasis", "--settings=settings.ini", "--alphapool=pool.dat",
                          "--potfile=cli.mtp"}) == 0);
    REQUIRE(std::filesystem::exists("cli.mtp_0"));
    const auto result = evaluate("cli.mtp_0");
    REQUIRE(std::isfinite(result.atom.energy_));
}

TEST_CASE("Both mode 1 scheduling policies publish an exact scalar basis",
          "[mtmbasis][schedule][cli]")
{
    BasisDirectory work;
    const auto source = work.original / "unitest/test-data/mtp-basis-corpus" /
                        GENERATE("shapeev-02.mtp", "shapeev-16.mtp");
    const std::string arm = GENERATE("after", "during");
    REQUIRE(work.command({"mtp2alphapool", source.string()}) == 0);
    std::ofstream("settings.ini") << "mode 1\nmode1_schedule " << arm
                                  << "\nmaxiter 1\nseed 17\nadd_new_scalar_to_pot false\n";
    REQUIRE(work.command({"mtmbasis", "--settings=settings.ini", "--alphapool=alphapool.dat",
                          "--potfile=scheduled.mtp"}) == 0);
    const auto basis = BasisAnalysis::mtp_basis_definition(Potentials::PotMTP(source.string()));
    const auto result =
        BasisAnalysis::mtp_basis_definition(Potentials::PotMTP("scheduled.mtp_best"));
    REQUIRE(basis.scalars.size() == result.scalars.size());
    const auto exact =
        BasisAnalysis::compare_mtp_bases(basis, result, BasisAnalysis::MTPBasisMode::Item);
    REQUIRE(exact.relation == BasisAnalysis::MTPBasisRelation::ItemEquivalent);
    auto permutation = exact.source_to_target;
    std::sort(permutation.begin(), permutation.end());
    REQUIRE(permutation.size() == basis.scalars.size());
    REQUIRE(exact.transform.size() == permutation.size());
    for (size_t i = 0; i < permutation.size(); ++i)
    {
        REQUIRE(permutation[i] == i);
        REQUIRE(exact.transform[i].numerator == "1");
        REQUIRE(exact.transform[i].denominator == "1");
    }
}

TEST_CASE("Single-branch trials reuse generated rules and preserve checkpoint scores",
          "[mtmbasis][model][search]")
{
    BasisDirectory work;
    const auto source = work.original / "unitest/test-data/mtp-basis-corpus/shapeev-16.mtp";
    REQUIRE(work.command({"mtp2alphapool", source.string()}) == 0);
    PickTensors pick;
    pick.load_alpha_pool_from_file("alphapool.dat");
    pick.maxiter = 0;
    pick.ga_seed = 17;
    pick.add_new_scalar_to_pot = false;
    pick.reassign = true;
    pick.gen_pot_by_alphapool_GA();

    std::vector<int> choices(pick.ga_upperlim.size());
    for (size_t i = 0; i < choices.size(); ++i)
        choices[i] = pick.ga_upperlim[i] < 0 ? -1 : 0;
    const auto initial_connections = pick.conn_rule_range.size();
    for (size_t i = 0; i < choices.size(); ++i)
    {
        if (pick.ga_upperlim[i] < 1)
            continue;
        choices[i] = 1;
        auto trial = choices;
        pick.alpha_moments_count_min = pick.alpha_index_times_count_min = INT_MAX;
        const auto score = pick.build_pot_from_tree(trial, pick.collections);
        // Independently sum the root and rule contributions for the saved graph.
        const auto checkpoint = std::to_string(pick.cnt - 1);
        std::ifstream graph("conns_use_curr_" + checkpoint + ".dat");
        REQUIRE(graph.good());
        std::pair<int, int> expected{static_cast<int>(pick.alpha_index_basic_count), 0};
        alpha_decomp_connection conn;
        while (graph >> conn[0] >> conn[1] >> conn[2])
        {
            expected.first += pick.root_moment_ids.at(conn[0]).size();
            const auto [begin, end] = pick.conn_rule_range.at(conn);
            expected.second += end - begin;
        }
        REQUIRE(score == expected);
        const auto scalar_count = pick.alpha_moment_mapping_persist.size();
        const auto rules = pick.alpha_index_times_persist.size();
        const auto checkpoint_count = pick.cnt;
        trial = choices;
        REQUIRE(pick.build_pot_from_tree(trial, pick.collections) == expected);
        REQUIRE(pick.alpha_moment_mapping_persist.size() == scalar_count);
        REQUIRE(pick.alpha_index_times_persist.size() == rules);
        REQUIRE(pick.cnt == checkpoint_count);
        choices[i] = 0;
    }
    REQUIRE(pick.conn_rule_range.size() > initial_connections);
}

TEST_CASE("mtp2alphapool exports distinct pairings in input scalar order", "[mtp2alphapool]")
{
    BasisDirectory work;
    // Four distinctly labelled vectors have three inequivalent pairings with identical ranks.
    PickTensors generator;
    generator.alphas_gen =
        mtmbasis_detail::enumerate_scalar_alpha_indices({0, 1, 2, 3}, {1, 1, 1, 1});
    generator.maxiter = 0;
    generator.add_new_scalar_to_pot = false;
    generator.gen_pot_by_alphapool_GA();
    PickTensors expected;
    expected.load_alpha_pool_from_file("scalar_pool_0.dat");
    Potentials::PotMTP source(generator.output_file + "_0");
    REQUIRE(source.alpha_scalar_moments == 3);
    REQUIRE(expected.alphas_gen.size() == 3);
    std::reverse(source.alpha_moment_mapping, source.alpha_moment_mapping + 3);
    std::reverse(expected.alphas_gen.begin(), expected.alphas_gen.end());

    std::filesystem::create_directory("export");
    std::filesystem::current_path("export");
    write_template(source, "final.mtp");
    REQUIRE(work.command({"mtp2alphapool", "final.mtp"}) == 0);
    PickTensors exported;
    exported.load_alpha_pool_from_file("alphapool.dat");
    REQUIRE(exported.alphas_gen == expected.alphas_gen);
    const auto text = contents("alphapool.dat");
    REQUIRE(text.starts_with("Bid: 0\n"));
    REQUIRE(text.find("Bid: 1\n") < text.find("Bid: 2\n"));
    REQUIRE(text.find("Bid: 2\n") != std::string::npos);
    REQUIRE(text.find("level: 24 dim 4 maxpoly 4") != std::string::npos);
    source.train_init();
    source.set_inited();
    source.moment_coeffs[0] = 0.0;
    source.moment_coeffs[1] = -7.0;
    source.Save("trained.mtp");
    REQUIRE(work.command({"mtp2alphapool", "trained.mtp", "--output=fitted.dat"}) == 0);
    REQUIRE(contents("fitted.dat") == text);
    require_exact_rebuild(work, "final.mtp");
}

TEST_CASE("mtp2alphapool round trips production templates", "[mtp2alphapool][corpus]")
{
    const auto name =
        GENERATE("shapeev-06.mtp", "shapeev-20.mtp", "shapeev-20-t.mtp", "ps1-5b-5323.mtp");
    CAPTURE(name);
    BasisDirectory work;
    std::filesystem::copy_file(work.original / "unitest/test-data/mtp-basis-corpus" / name,
                               "final.mtp");
    REQUIRE(work.command({"mtp2alphapool", "final.mtp"}) == 0);
    require_exact_rebuild(work, "final.mtp");
}

TEST_CASE("Pruned scalar dependencies remain intermediate during exact reconstruction",
          "[mtp2alphapool]")
{
    BasisDirectory work;
    Potentials::PotMTP source(
        (work.original / "unitest/test-data/mtp-basis-corpus/shapeev-06.mtp").string());
    // M_(0,0)^3 uses both the rank-zero basic moment and its square internally.
    source.alpha_scalar_moments = 1;
    source.alpha_moment_mapping[0] = 7;
    write_template(source, "pruned.mtp");
    REQUIRE(work.command({"mtp2alphapool", "pruned.mtp"}) == 0);
    require_exact_rebuild(work, "pruned.mtp");
}

TEST_CASE("mtp2alphapool reads interleaved level-group accumulations", "[mtp2alphapool]")
{
    BasisDirectory work;
    Potentials::PotMTP source(
        (work.original / "unitest/test-data/mtp-basis-corpus/shapeev-20.mtp").string());
    source.ReorderByLevelGroup();
    const auto rules = BasisAnalysis::mtp_basis_definition(source).rules;
    REQUIRE_FALSE(std::ranges::is_sorted(rules, {},
                                         [](const auto &rule)
                                         {
                                             return rule[3];
                                         }));
    write_template(source, "grouped.mtp");
    REQUIRE(work.command({"mtp2alphapool", "grouped.mtp"}) == 0);
    require_exact_rebuild(work, "grouped.mtp");
}

TEST_CASE("mtp2alphapool rejects unmatched scalars and preserves existing files", "[mtp2alphapool]")
{
    BasisDirectory work;
    Potentials::PotMTP source(
        (work.original / "unitest/test-data/mtp-basis-corpus/shapeev-06.mtp").string());
    write_template(source, "final.mtp");
    std::ofstream("alphapool.dat") << "previous pool\n";
    REQUIRE_THROWS_WITH(work.command({"mtp2alphapool", "final.mtp"}),
                        Catch::Matchers::ContainsSubstring("output exists"));
    REQUIRE(contents("alphapool.dat") == "previous pool\n");
    REQUIRE_THROWS_WITH(
        work.command({"mtp2alphapool", "final.mtp", "--output=final.mtp", "--overwrite"}),
        Catch::Matchers::ContainsSubstring("input and output must differ"));
    REQUIRE(work.command({"mtp2alphapool", "final.mtp", "--overwrite"}) == 0);
    auto saved = contents("alphapool.dat");
    REQUIRE(saved.starts_with("Bid: 0\n"));
    source.alpha_index_times(4, 2) =
        2; // Twice a valid contraction, with the same factor signature.
    write_template(source, "scaled.mtp");
    REQUIRE_THROWS_WITH(
        work.command({"mtp2alphapool", "scaled.mtp", "--overwrite"}),
        Catch::Matchers::ContainsSubstring("scalar 4 (moment 7): cannot be expressed"));
    REQUIRE(contents("alphapool.dat") == saved);
    source.alpha_moment_mapping[4] = source.alpha_moment_mapping[0];
    write_template(source, "duplicate.mtp");
    REQUIRE_THROWS_WITH(
        work.command({"mtp2alphapool", "duplicate.mtp", "--output=new.dat"}),
        Catch::Matchers::ContainsSubstring("scalar 4 (moment 0): duplicates scalar 0"));
    REQUIRE_FALSE(std::filesystem::exists("new.dat"));

    BasisAnalysis::MTPBasisDefinition powers{
        5, {{{0, 0, 0, 0}}}, {{{0, 0, 1, 1}}, {{1, 1, 1, 2}}, {{1, 2, 1, 3}}, {{0, 3, 1, 4}}}, {4}};
    REQUIRE(BasisAnalysis::recover_mtp_alpha_pool(powers).front().size() == 7);
    powers.rules.push_back({0, 4, 1, 5});
    ++powers.moments_count;
    powers.scalars.push_back(5);
    REQUIRE_THROWS_WITH(
        BasisAnalysis::recover_mtp_alpha_pool(powers),
        Catch::Matchers::ContainsSubstring("scalar 1 (moment 5): more than 7 factors"));
}
#else
TEST_CASE("MTP basis model CLI integration uses the serial CLI harness", "[mtmbasis][ga][model]")
{
    SKIP(
        "Serial model/CLI tests run in the release gate; distributed basis is checked by ut_mtmbasis_transport_mpi");
}
#endif
