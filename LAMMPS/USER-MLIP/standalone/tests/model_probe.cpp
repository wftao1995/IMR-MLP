#include "mlip.h"
#include "model/family_model.h"
#include "gpm_container.h"
#include <iostream>
#include <memory>
#include <vector>
#include <iomanip>
#include <cmath>
#include <stdexcept>
#include <string>

namespace
{
void inspect(const char *path)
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
        throw std::runtime_error("CPU tuner supports a single short-range MTP/MTP-M root; "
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
    bool radial8 = m.rb_size == 8;
    if (m.pair_radial_basis_count)
        for (int i = 0; i < m.pair_radial_basis_count; ++i)
            radial8 = radial8 && m.pair_radial_bases[i].rb == mlip::RB_CHEBVHAR &&
                      m.pair_radial_bases[i].size == 8;
    else
        radial8 = radial8 && m.rb == mlip::RB_CHEBVHAR;
    result["head"] = Value(head);
    result["species_count"] = Value(double(m.species_count));
    result["descriptor_count"] = Value(double(m.descriptor_count));
    result["moments"] = Value(double(m.alpha_moments_count));
    result["products"] = Value(double(m.alpha_index_times_count));
    result["scalars"] = Value(double(m.alpha_scalar_moments));
    result["radial_channels"] = Value(double(m.radial_func_count));
    result["radial8"] = Value(radial8);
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
    std::cout << Value(result).serialize() << '\n';
}
}

int main(int argc, char **argv)
{
    if (argc == 3 && std::string(argv[1]) == "--tuner-json")
    {
        try
        {
            inspect(argv[2]);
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
