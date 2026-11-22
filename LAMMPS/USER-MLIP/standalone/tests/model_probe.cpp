#include "mlip.h"
#include "model/family_model.h"
#include "gpm_container.h"
#include "opt/mtp_graph_reverse_plan.h"
#include <iostream>
#include <memory>
#include <vector>
#include <iomanip>
#include <cmath>
#include <stdexcept>
#include <string>

namespace
{
GPM::Object fixed_reverse_coverage(const MLIPCore::mlip &m)
{
    using namespace MLIPOptGraphCPU;
    std::vector<Rule> rules;
    ReversePlan plan;
    int internal_rules = 0;
    const bool packed =
        pack(m.alpha_index_times, m.alpha_index_times_count, m.alpha_moments_count, rules);
    if (packed)
    {
        plan.build(rules, 3, 16);
        const auto leaf = terminals(m.alpha_index_times, m.alpha_index_times_count,
                                    m.alpha_index_basic_count, m.alpha_moments_count);
        for (const auto &block : plan.blocks)
        {
            // Compact remapping is bijective; only nonterminal output groups
            // use the fixed kernels when force-only pruning is active.
            if ((block.kind == ReversePlan::unit3 || block.kind == ReversePlan::unit9 ||
                 block.kind == ReversePlan::contiguous_unit3) &&
                !leaf[block.id])
                internal_rules += block.end - block.begin;
        }
    }
    return {{"packed", GPM::Value(packed)},
            {"block_limit", GPM::Value(16.)},
            {"full_rules", GPM::Value(double(plan.fixed_rules))},
            {"nonterminal_rules", GPM::Value(double(internal_rules))}};
}

void inspect(const char *path, bool gpu_graph)
{
    using namespace MLIPCore;
    using GPM::Value;
    const auto bytes = Family::read_bytes(path);
    auto model = Family::load(bytes);
    const auto &root = *model.root;
    const bool gpm = Family::is_gpm(bytes);
    GPM::Object result{{"schema", Value(1.)},
                       {"format", Value(std::string(gpm ? "gpm" : "mtp"))},
                       {"sha256", Value(model.fingerprint)},
                       {"root_type", Value(root.type)}};
    if (root.kind != Family::Kind::MTP || !root.mtp ||
        root.long_range.kernel != Family::LongRange::Kernel::None)
        throw std::runtime_error("Standalone tuner supports a single short-range MTP/MTP-M root; "
                                 "composite and long-range GPM models must remain intact");
    const auto &m = *root.mtp;
    std::string head;
    switch (m.site_model)
    {
    case mlip::MODEL_LINEAR:
        head = "linear";
        break;
    case mlip::MODEL_MTPM_LI:
        head = "li";
        break;
    case mlip::MODEL_MTPM_Q2:
        head = "q2";
        break;
    case mlip::MODEL_MTPM_FS:
        head = "fs";
        break;
    case mlip::MODEL_MTPM_NN1:
        head = "n1";
        break;
    case mlip::MODEL_MTPM_NN2:
        head = "n2";
        break;
    default:
        throw std::runtime_error("CPU tuner does not support this head");
    }
    bool ordinary_chebyshev = true;
    if (m.pair_radial_basis_count)
        for (int i = 0; i < m.pair_radial_basis_count; ++i)
            ordinary_chebyshev = ordinary_chebyshev &&
                                 m.pair_radial_bases[i].rb == mlip::RB_CHEBVHAR &&
                                 m.pair_radial_bases[i].size == m.rb_size;
    else
        ordinary_chebyshev = m.rb == mlip::RB_CHEBVHAR;
    result["head"] = Value(head);
    result["species_count"] = Value(double(m.species_count));
    result["descriptor_count"] = Value(double(m.descriptor_count));
    result["moments"] = Value(double(m.alpha_moments_count));
    result["fp64_reverse_blocks"] = Value(fixed_reverse_coverage(m));
    result["products"] = Value(double(m.alpha_index_times_count));
    result["scalars"] = Value(double(m.alpha_scalar_moments));
    result["radial_channels"] = Value(double(m.radial_func_count));
    result["radial8"] = Value(ordinary_chebyshev && m.rb_size == 8);
    result["ordinary_chebyshev"] = Value(ordinary_chebyshev);
    result["radial_size"] = Value(double(m.rb_size));
    result["scalar_gather"] = Value(m.scalar_gather);
    GPM::Array elements, basic;
    for (const auto &s : model.elements)
        elements.emplace_back(s);
    for (int i = 0; i < m.alpha_index_basic_count; ++i)
    {
        const auto &a = m.alpha_index_basic[i];
        basic.emplace_back(GPM::Array{Value(double(a.mu)), Value(double(a.b1)), Value(double(a.b2)),
                                      Value(double(a.b3))});
    }
    result["elements"] = Value(elements);
    result["basic_indices"] = Value(basic);
    if (gpu_graph)
    {
        GPM::Array rules, mapping, radial;
        for (int i = 0; i < m.alpha_index_times_count; ++i)
        {
            const auto &r = m.alpha_index_times[i];
            rules.emplace_back(GPM::Array{Value(double(r.l1)), Value(double(r.l2)),
                                          Value(double(r.c)), Value(double(r.id))});
        }
        for (int i = 0; i < m.alpha_scalar_moments; ++i)
            mapping.emplace_back(double(m.alpha_moment_mapping[i]));
        for (int i = 0; i < m.pair_radial_basis_count; ++i)
            radial.emplace_back(double(m.pair_radial_bases[i].rb));
        result["rules"] = Value(rules);
        result["mapping"] = Value(mapping);
        result["hidden1"] = Value(double(m.model_hidden1));
        result["hidden2"] = Value(double(m.model_hidden2));
        result["activation"] = Value(double(m.model_activation));
        result["radial_type"] = Value(double(m.rb));
        result["pair_radial_types"] = Value(radial);
    }
    std::cout << Value(result).serialize() << '\n';
}
}

int main(int argc, char **argv)
{
    if (argc == 3 &&
        (std::string(argv[1]) == "--tuner-json" || std::string(argv[1]) == "--gpu-tuner-json"))
    {
        try
        {
            inspect(argv[2], std::string(argv[1]) == "--gpu-tuner-json");
            return 0;
        }
        catch (const std::exception &error)
        {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (argc != 2 && argc != 5)
    {
        std::cerr << "Usage: model_probe MODEL.mtp [--radial PAIR R]\n"
                     "       model_probe --tuner-json MODEL.mtp|MODEL.gpm\n";
        return 2;
    }
    try
    {
        // Exercise more than the historical ten atom types without allocating
        // from an untrusted species_count before the reader validates it.
        std::vector<int> mapping(14, 0);
        mapping[0] = -1;
        double cutoff = 0.;
        auto model = std::unique_ptr<MLIPCore::mlip, decltype(&MLIPCore::destroy_mlip)>(
            MLIPCore::setup(argv[1], mapping.data(), &cutoff, mapping.size()),
            &MLIPCore::destroy_mlip);
        if (argc == 5)
        {
            if (std::string(argv[2]) != "--radial")
                throw std::runtime_error("expected --radial PAIR R");
            const int pair = std::stoi(argv[3]);
            const double radius = std::stod(argv[4]);
            if (pair < 0 || pair >= model->species_count * model->species_count ||
                !std::isfinite(radius))
                throw std::runtime_error("invalid radial probe pair or radius");
            std::unique_ptr<MLIPCore::mlip_buffers, decltype(&MLIPCore::destroy_mlip_buffer)>
                buffer(MLIPCore::create_mlip_buffer(model.get()), MLIPCore::destroy_mlip_buffer);
            if (model->pair_radial_basis_count)
                MLIPCore::RB_CalcDerPair(model.get(), model->pair_radial_bases + pair, buffer.get(),
                                         radius);
            else
                model->rbcalc(model.get(), buffer.get(), radius);
            std::cout << std::setprecision(17) << "{\"values\":[";
            for (int i = 0; i < model->rb_size; ++i)
                std::cout << (i ? "," : "") << buffer->rb_vals[i];
            std::cout << "],\"derivatives\":[";
            for (int i = 0; i < model->rb_size; ++i)
                std::cout << (i ? "," : "") << buffer->rb_ders[i];
            std::cout << "]}\n";
            return 0;
        }
        std::cout << "species=" << model->species_count << " cutoff=" << cutoff
                  << " descriptors=" << model->descriptor_count << '\n';
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
