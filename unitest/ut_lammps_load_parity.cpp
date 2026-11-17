#include <catch2/catch_all.hpp>
#include "potentials/native_inference.h"
#include "unitest/maxvol_mtp_fixture.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>

using namespace Potentials;

namespace
{
std::string read_text(const std::filesystem::path &path)
{
    std::ifstream input(path);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

void write_text(const std::filesystem::path &path, const std::string &text)
{
    std::ofstream output(path);
    output << text;
    if (!output)
        throw std::runtime_error("failed to write test fixture");
}

struct TemporaryModels
{
    std::filesystem::path dir =
        std::filesystem::temp_directory_path() /
        ("lammps-load-parity-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::vector<MaxVolMTPCase> cases = make_maxvol_mtp_models(dir);

    ~TemporaryModels()
    {
        std::filesystem::remove_all(dir);
    }

    std::filesystem::path model(const std::string &name) const
    {
        for (const auto &entry : cases)
            if (entry.name == name)
                return entry.path;
        throw std::runtime_error("missing model fixture: " + name);
    }
};
}

TEST_CASE("LAMMPS native loading checks model metadata and settings", "[lammps][native][metadata]")
{
    TemporaryModels fixtures;
    NativeInferenceOptions options;
    options.pottype = "mtp";
    options.settings_file = (fixtures.dir / "settings.ini").string();
    write_text(fixtures.dir / "partial.map", "Al\n");
    write_text(options.settings_file, "typemap " + (fixtures.dir / "partial.map").string() + "\n");
    REQUIRE_THROWS_WITH(NativeInference((fixtures.dir / "base.mtp").string(), options),
                        Catch::Matchers::ContainsSubstring("elements count does not match"));
    write_text(fixtures.dir / "complete.map", "Al\nNi\n");
    write_text(options.settings_file, "typemap " + (fixtures.dir / "complete.map").string() + "\n");
    NativeInference complete((fixtures.dir / "base.mtp").string(), options);
    REQUIRE(complete.elements() == std::vector<std::string>{"Al", "Ni"});

    for (const auto &name : {"mtp_m_n1", "mtp_m_n2"})
    {
        auto legacy = read_text(fixtures.model(name));
        const auto first = legacy.find("potential_tag =");
        REQUIRE(first != std::string::npos);
        legacy.erase(first, legacy.find('\n', first) + 1 - first);
        const auto path = fixtures.dir / (std::string(name) + "-legacy.mtp");
        write_text(path, legacy);
        write_text(options.settings_file, "extmodel " + std::string(name) + "\n");
        options.pottype = "mtp_m";
        NativeInference loaded(path.string(), options);
        REQUIRE(loaded.species_count() == 2);
        write_text(options.settings_file, "extmodel " + std::string(name) + "\nn_neuron 99\n");
        REQUIRE_THROWS_WITH(
            NativeInference(path.string(), options),
            Catch::Matchers::ContainsSubstring("setting conflicts with potential_tag"));
    }

    const auto mtpm_les = fixtures.model("mtp_m_les");
    write_text(options.settings_file, "les_dl 2\n");
    REQUIRE_NOTHROW(NativeInference(mtpm_les.string(), options));
    write_text(options.settings_file, "les_dl 3\n");
    REQUIRE_THROWS_WITH(
        NativeInference(mtpm_les.string(), options),
        Catch::Matchers::ContainsSubstring("setting conflicts with Coulomb definition: les_dl"));

    const auto mtpm_sog = fixtures.model("mtp_m_sog");
    write_text(options.settings_file, "les_dl 2\n");
    REQUIRE_NOTHROW(NativeInference(mtpm_sog.string(), options));
    write_text(options.settings_file, "les_dl 3\n");
    REQUIRE_THROWS_WITH(
        NativeInference(mtpm_sog.string(), options),
        Catch::Matchers::ContainsSubstring("setting conflicts with SOG definition: les_dl"));

    auto les = read_text(fixtures.model("les"));
    const auto channels = les.find("\"channels\":1");
    REQUIRE(channels != std::string::npos);
    les.replace(channels, std::string("\"channels\":1").size(), "\"channels\":2");
    const auto bad_les = fixtures.dir / "bad-les.mtp";
    write_text(bad_les, les);
    write_text(options.settings_file, "");
    options.pottype = "mtp_les";
    REQUIRE_THROWS_WITH(
        NativeInference(bad_les.string(), options),
        Catch::Matchers::ContainsSubstring("long_range.channels conflicts with LES body"));

    auto missing_equals = read_text(fixtures.dir / "base.mtp");
    const auto tag = missing_equals.find("potential_tag =");
    REQUIRE(tag != std::string::npos);
    const auto tag_end = missing_equals.find('\n', tag);
    missing_equals.replace(tag, tag_end - tag, "potential_tag");
    const auto bare_tag = fixtures.dir / "bare-tag.mtp";
    write_text(bare_tag, missing_equals);
    options.pottype = "mtp";
    REQUIRE_NOTHROW(NativeInference(bare_tag.string(), options));
}
