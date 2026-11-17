#include "family_model.h"
#if __has_include("../radial_basis.h")
#include "../radial_basis.h"
#else
#include "radial_basis.h"
#endif
#if __has_include("../radial_cache.h")
#include "../radial_cache.h"
#else
#include "radial_cache.h"
#endif
#if __has_include("gpm_mtp.h")
#include "gpm_mtp.h"
#include "mtp_metadata.h"
#else
#include "../../../tools/gpm_mtp.h"
#include "../../../tools/mtp_metadata.h"
#endif
#include <fstream>
#include <numeric>
#include <set>
#include <tuple>

namespace MLIPCore::Family
{
namespace
{
using namespace GPM;

int size_int(std::size_t n)
{
    require(n <= INT32_MAX, "standalone array exceeds index range");
    return static_cast<int>(n);
}

std::size_t mul(std::size_t a, std::size_t b)
{
    return size_int(checked_mul(a, b));
}

double real(const std::string &s)
{
    std::size_t end = 0;
    const double v = std::stod(s, &end);
    require(end == s.size() && std::isfinite(v), "invalid finite real: " + s);
    return v;
}

std::vector<double> numbers(const Reader &r, const Value &v)
{
    auto result = values(r, v);
    for (double x : result)
        require(std::isfinite(x), "nonfinite standalone coefficient");
    return result;
}

double scalar(const Reader &r, const Object &o, const std::string &name)
{
    const auto &value = at(o, name);
    if (value.is<double>())
    {
        require(std::isfinite(value.get<double>()), "expected finite scalar " + name);
        return value.get<double>();
    }
    if (value.is<Object>() && object(value).count("float"))
    {
        require(string(at(object(value), "float")) == "-0", "expected finite scalar " + name);
        return -0.;
    }
    // Effective settings may represent a scalar as a one-element parameter array.
    auto a = numbers(r, value);
    require(a.size() == 1, "expected scalar " + name);
    return a[0];
}

std::vector<double> sized(const Reader &r, const Value &v, std::size_t n)
{
    auto a = numbers(r, v);
    require(a.size() == n, "invalid coefficient dimensions");
    return a;
}

template <class T> T *copy_array(const std::vector<T> &a)
{
    auto p = std::make_unique<T[]>(a.size());
    std::copy(a.begin(), a.end(), p.get());
    return p.release();
}

mlip::activation_type activation(const std::string &s)
{
    if (s == "TANH")
        return mlip::ACTIVATION_TANH;
    if (s == "RELU")
        return mlip::ACTIVATION_RELU;
    if (s == "SIGMOID")
        return mlip::ACTIVATION_SIGMOID;
    if (s == "LINEAR")
        return mlip::ACTIVATION_LINEAR;
    throw std::runtime_error("Unsupported standalone activation: " + s);
}

Cpu::Model mtp_model(const Reader &r, const Object &node, LongRange &lr)
{
    const auto &c = object(at(node, "configuration")), &p = object(at(node, "parameters"));
    Cpu::Model owner(new mlip{});
    auto &m = *owner;
    m.species_count = integer(at(c, "species_count"));
    m.rb_size = integer(at(c, "radial_size"));
    m.radial_func_count = integer(at(c, "radial_functions"));
    m.alpha_moments_count = integer(at(c, "moments_count"));
    require(m.species_count > 0 && m.rb_size > 0 && m.radial_func_count > 0 &&
                m.alpha_moments_count > 0,
            "invalid MTP dimensions");
    require(integer(at(c, "radial_mode")) >= 0 && integer(at(c, "radial_mode")) <= 1,
            "unsupported radial mode");
    const auto pairs = mul(m.species_count, m.species_count);
    const auto &bases = array(at(c, "radial_bases"));
    require(bases.size() == 1 || bases.size() == pairs, "invalid ordered radial basis count");
    m.pair_radial_basis_count = size_int(pairs);
    m.pair_radial_bases = new mlip::radial_basis_t[pairs];
    for (std::size_t i = 0; i < bases.size(); ++i)
    {
        const auto &definition = object(bases[i]);
        // Reuse the audited small radial-definition parser. Numeric model
        // blocks below are decoded directly, never printed and reparsed.
        std::ostringstream out;
        print_basis(out, definition);
        out << "end\n";
        std::istringstream in(out.str());
        std::string key;
        in >> key;
        auto b = Radial::read_radial_basis(in, real(string(at(definition, "scaling")))).basis;
        require(b.size == m.rb_size, "ordered pair radial sizes differ");
        polynomial_data(r, definition, b.size, b.polynomial_matrix, b.polynomial_normalizations);
        std::vector<mlip::radial_basis_t *> pointers{&b};
        Radial::finish_bases("", pointers, false, 1);
        m.pair_radial_bases[i] = std::move(b);
    }
    if (bases.size() == 1)
        for (std::size_t i = 1; i < pairs; ++i)
            m.pair_radial_bases[i] = m.pair_radial_bases[0];
    m.rb = m.pair_radial_bases[0].rb;
    m.min_dist = m.pair_radial_bases[0].min_dist;
    m.max_dist = m.pair_radial_bases[0].max_dist;
    for (std::size_t i = 0; i < pairs; ++i)
        m.cutoff = std::max(m.cutoff, m.pair_radial_bases[i].max_dist);
    m.cutoffsq = m.cutoff * m.cutoff;
    auto radial = sized(r, at(p, "radial"), mul(mul(pairs, m.radial_func_count), m.rb_size));
    auto basic = indices(r, at(p, "basic_indices")), times = indices(r, at(p, "product_indices")),
         mapping = indices(r, at(p, "scalar_mapping"));
    require(!basic.empty() && basic.size() % 4 == 0 && times.size() % 4 == 0 && !mapping.empty(),
            "invalid moment block dimensions");
    m.alpha_index_basic_count = size_int(basic.size() / 4);
    m.alpha_index_times_count = size_int(times.size() / 4);
    m.alpha_scalar_moments = size_int(mapping.size());
    require(m.alpha_index_basic_count <= m.alpha_moments_count, "basic count exceeds moment count");
    m.alpha_index_basic = new alpha_basic_t[m.alpha_index_basic_count];
    m.nu_arr_list = new int[m.alpha_index_basic_count];
    for (int i = 0; i < m.alpha_index_basic_count; ++i)
    {
        const auto *v = &basic[4 * i];
        require(v[0] >= 0 && v[0] < m.radial_func_count && v[1] >= 0 && v[2] >= 0 && v[3] >= 0 &&
                    v[1] <= 128 && v[2] <= 128 && v[3] <= 128,
                "invalid basic index");
        m.alpha_index_basic[i] = {v[0], v[1], v[2], v[3]};
        m.nu_arr_list[i] = v[1] + v[2] + v[3];
        m.max_mu = std::max(m.max_mu, v[0] + 1);
        m.max_alpha_index_basic = std::max(m.max_alpha_index_basic, m.nu_arr_list[i] + 1);
    }
    m.alpha_index_times = new alpha_times_t[m.alpha_index_times_count];
    std::set<int> defined, consumed;
    for (int i = 0; i < m.alpha_index_basic_count; ++i)
        defined.insert(i);
    for (int i = 0; i < m.alpha_index_times_count; ++i)
    {
        const auto *v = &times[4 * i];
        require(defined.count(v[0]) && defined.count(v[1]) && v[3] >= m.alpha_index_basic_count &&
                    v[3] < m.alpha_moments_count && v[0] != v[3] && v[1] != v[3] &&
                    !consumed.count(v[3]),
                "invalid moment DAG or late accumulation");
        m.alpha_index_times[i] = {v[0], v[1], v[2], v[3]};
        defined.insert(v[3]);
        consumed.insert(v[0]);
        consumed.insert(v[1]);
    }
    for (int v : mapping)
        require(defined.count(v), "undefined scalar moment");
    m.alpha_moment_mapping = new int[mapping.size()];
    std::copy(mapping.begin(), mapping.end(), m.alpha_moment_mapping);
    MTPMetadata::Tag tag;
    tag.fields = object(at(c, "metadata"));
    tag.validate(m.species_count);
    const auto model = MTPMetadata::canonical_model(tag.text("model"));
    const std::map<std::string, mlip::site_model_type> heads{
        {"linear", mlip::MODEL_LINEAR},     {"mtp_m_li", mlip::MODEL_MTPM_LI},
        {"mtp_m_q2", mlip::MODEL_MTPM_Q2},  {"mtp_m_fs", mlip::MODEL_MTPM_FS},
        {"mtp_m_n1", mlip::MODEL_MTPM_NN1}, {"mtp_m_n2", mlip::MODEL_MTPM_NN2}};
    require(heads.count(model), "unsupported MTP head " + model);
    m.site_model = heads.at(model);
    const bool nonlinear = m.site_model != mlip::MODEL_LINEAR;
    m.descriptor_count = nonlinear ? integer(at(tag.fields, "q")) : 0;
    const int q = nonlinear ? m.descriptor_count : 1;
    require(q > 0, "invalid descriptor count");
    if (m.site_model == mlip::MODEL_MTPM_LI)
        require(q == 1, "LI needs one input");
    if (m.site_model == mlip::MODEL_MTPM_Q2 || m.site_model == mlip::MODEL_MTPM_FS)
        require(q == 2, "Q2/FS needs two inputs");
    if (m.site_model == mlip::MODEL_MTPM_NN1 || m.site_model == mlip::MODEL_MTPM_NN2)
    {
        const auto &nn = object(at(tag.fields, "nn"));
        const auto &layers = array(at(nn, "hidden_layers"));
        require(layers.size() == (m.site_model == mlip::MODEL_MTPM_NN1 ? 1u : 2u),
                "incorrect NN depth");
        m.model_hidden1 = integer(layers[0]);
        m.model_hidden2 = layers.size() == 2 ? integer(layers[1]) : 0;
        require(m.model_hidden1 > 0 && (layers.size() == 1 || m.model_hidden2 > 0),
                "empty hidden layer");
        m.model_activation = activation(string(at(nn, "activation")));
        require(m.site_model != mlip::MODEL_MTPM_NN2 ||
                    m.model_activation != mlip::ACTIVATION_LINEAR,
                "NN2 does not support LINEAR");
    }
    std::map<std::string, Value> arrays;
    std::map<std::string, std::string> fields;
    std::set<std::string> seen;
    for (const auto &entry : array(at(c, "head_fields")))
    {
        const auto &f = object(entry);
        auto name = string(at(f, "name"));
        require(seen.insert(name).second, "duplicate head field " + name);
        if (f.count("array"))
            arrays[name] = f.at("array");
        else
            fields[name] = string(at(f, "value"));
    }
    auto coeff = arrays.count("model_coeffs") ? numbers(r, arrays.at("model_coeffs"))
                                              : std::vector<double>{};
    std::size_t expected = 0;
    switch (m.site_model)
    {
    case mlip::MODEL_MTPM_Q2:
        expected = 5;
        break;
    case mlip::MODEL_MTPM_FS:
        expected = 1;
        break;
    case mlip::MODEL_MTPM_NN1:
        expected = mul(q, m.model_hidden1) + 2ull * m.model_hidden1;
        break;
    case mlip::MODEL_MTPM_NN2:
        expected = mul(q, m.model_hidden1) + m.model_hidden1 +
                   mul(m.model_hidden1, m.model_hidden2) + 2ull * m.model_hidden2;
        break;
    default:
        break;
    }
    require(coeff.size() == expected, "incorrect head coefficient count");
    if (tag.fields.count("model_coeffs_count"))
        require(integer(tag.fields.at("model_coeffs_count")) == size_int(expected),
                "conflicting head coefficient metadata");
    auto species = sized(r, at(p, "species"), mul(m.species_count, nonlinear ? q + 1 : 1));
    auto moments = sized(r, at(p, "moments"), mul(q, m.alpha_scalar_moments));
    m.radial_coeffs_count = size_int(radial.size());
    m.moment_coeffs_count = size_int(moments.size());
    m.model_coeffs_count = size_int(coeff.size());
    m.linear_coeffs_count = size_int(species.size() + moments.size() + coeff.size());
    m.coeffs_count = size_int(radial.size() + m.linear_coeffs_count);
    std::vector<double> all;
    all.reserve(m.coeffs_count);
    all.insert(all.end(), radial.begin(), radial.end());
    all.insert(all.end(), species.begin(), species.end());
    all.insert(all.end(), moments.begin(), moments.end());
    all.insert(all.end(), coeff.begin(), coeff.end());
    m.regression_coeffs = copy_array(all);
    m.radial_coeffs = m.regression_coeffs;
    m.species_coeffs = m.radial_coeffs + radial.size();
    m.moment_coeffs = m.species_coeffs + species.size();
    if (nonlinear)
    {
        m.descriptor_species_coeffs = m.species_coeffs + m.species_count;
        m.descriptor_moment_coeffs = m.moment_coeffs;
        m.descriptor_species_coeffs_count = size_int(species.size() - m.species_count);
        m.descriptor_moment_coeffs_count = m.moment_coeffs_count;
        m.model_coeffs = m.moment_coeffs + moments.size();
    }
    m.type_mapping.resize(m.species_count);
    std::iota(m.type_mapping.begin(), m.type_mapping.end(), 0);
    if (tag.fields.count("long_range"))
    {
        const auto &meta = object(tag.fields.at("long_range"));
        const auto kernel = string(at(meta, "kernel"));
        require(kernel == "sog" || kernel == "coulomb", "unsupported long-range kernel");
        lr.kernel = kernel == "sog" ? LongRange::Kernel::SOG : LongRange::Kernel::Coulomb;
        lr.channels = integer(at(meta, "channels"));
        require(lr.channels > 0 && lr.channels <= 16 && (kernel == "sog" || lr.channels == 1),
                "invalid long-range channels");
        lr.species = sized(r, at(arrays, "les_species_coeffs"), mul(lr.channels, m.species_count));
        lr.moments =
            sized(r, at(arrays, "les_moment_coeffs"), mul(lr.channels, m.alpha_scalar_moments));
        auto number = [&](const char *name, double fallback)
        {
            return fields.count(name) ? real(fields.at(name)) : fallback;
        };
        lr.dl = number("les_dl", 2.);
        lr.sigma = number("les_sigma", 1.);
        lr.taper = number("les_taper_fraction", .1);
        require(lr.dl > 0 && lr.sigma > 0 && lr.taper > 0 && lr.taper < 1,
                "invalid long-range parameters");
        const double parity = number("les_response_parity", 1);
        require(parity == 1. || parity == -1., "invalid charge parity");
        lr.parity = static_cast<int>(parity);
        if (fields.count("les_cutoff_mode"))
        {
            auto mode = fields.at("les_cutoff_mode");
            require(mode == "smooth" || mode == "reference_hard", "unknown reciprocal cutoff");
            lr.smooth = mode == "smooth";
        }
        if (kernel == "sog")
        {
            lr.weights = numbers(r, at(arrays, "sog_weights"));
            lr.log_bandwidths = sized(r, at(arrays, "sog_log_bandwidths"), lr.weights.size());
            require(!lr.weights.empty() && lr.weights.size() % lr.channels == 0 &&
                        lr.weights.size() / lr.channels <= 256,
                    "invalid SOG terms");
            require(number("sog_channels", 1) == lr.channels &&
                        number("sog_terms", 0) == double(lr.weights.size() / lr.channels),
                    "conflicting SOG dimensions");
            const auto lo = number("sog_log_bandwidth_min", -4),
                       hi = number("sog_log_bandwidth_max", 1);
            require(lo >= -30 && hi <= 30 && lo < hi, "invalid SOG bandwidth bounds");
            for (auto u : lr.log_bandwidths)
                require(u > lo && u < hi, "SOG bandwidth out of range");
            require(fields.at("sog_zero_mode") == "include" || fields.at("sog_zero_mode") == "omit",
                    "unknown zero mode");
            require(fields.at("sog_self_mode") == "onsite" || fields.at("sog_self_mode") == "none",
                    "unknown self mode");
            lr.include_zero = fields.at("sog_zero_mode") == "include";
            lr.remove_self = fields.at("sog_self_mode") == "onsite";
        }
        else
        {
            lr.include_zero = false;
            lr.remove_self = number("remove_self_interaction", 0) != 0;
            if (fields.count("les_charge_treatment"))
                require(fields.at("les_charge_treatment") == "uniform_background",
                        "unsupported LES charge treatment");
        }
    }
    else
    {
        for (const auto &name : seen)
            require(name == "model_coeffs" || name.rfind("lev_", 0) == 0 || name == "max_level",
                    "unexpected MTP head payload " + name);
    }
    return owner;
}

void legacy_nn(const Reader &r, const Object &state, mlip &m)
{
    const int layers = integer(at(state, "layers")), q = integer(at(state, "input")),
              h = integer(at(state, "hidden")), h2 = integer(at(state, "hidden2"));
    require((layers == 1 || layers == 2) && q == m.alpha_scalar_moments + 1 && h > 0 &&
                (layers == 1 ? h2 == 0 : h2 > 0),
            "invalid legacy NN dimensions");
    auto weights = sized(r, at(state, "input_weights"), mul(q, h));
    const auto &shape = r.info(string(at(object(at(state, "input_weights")), "block"))).shape;
    require(shape == std::vector<uint64_t>{uint64_t(q), uint64_t(h)}, "invalid input weight shape");
    auto bias = sized(r, at(state, layers == 1 ? "hidden_bias" : "hidden1_bias"), h);
    auto output = sized(r, at(state, "output_weights"), layers == 1 ? h : h2);
    m.input_mean = sized(r, at(state, "mean"), q);
    m.input_inverse_std = sized(r, at(state, "inverse_std"), q);
    m.input_species.assign(m.species_coeffs, m.species_coeffs + m.species_count);
    auto species = sized(r, at(state, "species_coefficients"), m.species_count);
    std::vector<double> head(mul(q, h));
    for (int i = 0; i < q; ++i)
        for (int j = 0; j < h; ++j)
            head[j * q + i] = weights[i * h + j];
    if (layers == 1)
    {
        head.insert(head.end(), output.begin(), output.end());
        head.insert(head.end(), bias.begin(), bias.end());
    }
    else
    {
        head.insert(head.end(), bias.begin(), bias.end());
        auto hidden = sized(r, at(state, "hidden_weights"), mul(h, h2));
        const auto &dims = r.info(string(at(object(at(state, "hidden_weights")), "block"))).shape;
        require(dims == std::vector<uint64_t>{uint64_t(h), uint64_t(h2)},
                "invalid hidden weight shape");
        for (int j = 0; j < h2; ++j)
            for (int i = 0; i < h; ++i)
                head.push_back(hidden[i * h2 + j]);
        auto b2 = sized(r, at(state, "hidden2_bias"), h2);
        head.insert(head.end(), b2.begin(), b2.end());
        head.insert(head.end(), output.begin(), output.end());
    }
    std::vector<double> all(m.radial_coeffs, m.radial_coeffs + m.radial_coeffs_count);
    all.insert(all.end(), species.begin(), species.end());
    all.insert(all.end(), head.begin(), head.end());
    auto storage = std::unique_ptr<double[]>(copy_array(all));
    delete[] m.regression_coeffs;
    m.regression_coeffs = storage.release();
    m.radial_coeffs = m.regression_coeffs;
    m.species_coeffs = m.radial_coeffs + m.radial_coeffs_count;
    m.model_coeffs = m.species_coeffs + m.species_count;
    m.moment_coeffs = nullptr;
    m.descriptor_species_coeffs = nullptr;
    m.descriptor_moment_coeffs = nullptr;
    m.moment_coeffs_count = 0;
    m.model_coeffs_count = size_int(head.size());
    m.linear_coeffs_count = m.species_count + m.model_coeffs_count;
    m.coeffs_count = size_int(all.size());
    m.scalar_gather = true;
    m.descriptor_count = q;
    m.model_hidden1 = h;
    m.model_hidden2 = h2;
    const int act = integer(at(state, "activation"));
    require(act >= 0 && act <= 2, "unsupported legacy activation");
    m.model_activation = static_cast<mlip::activation_type>(act);
    m.site_model = layers == 1 ? mlip::MODEL_MTPM_NN1 : mlip::MODEL_MTPM_NN2;
}

class Loader
{
    const Reader &r;
    const Object &nodes;
    std::set<std::string> active;

  public:
    explicit Loader(const Reader &reader) : r(reader), nodes(object(at(r.manifest, "models"))) {}

    std::unique_ptr<Node> node(const std::string &id)
    {
        require(active.size() < 64 && active.insert(id).second,
                "cyclic or excessively nested model");
        const auto &o = object(at(nodes, id));
        auto result = std::make_unique<Node>();
        auto &n = *result;
        n.id = id;
        n.type = string(at(o, "type"));
        require(integer(at(o, "version")) == 1, "unsupported model version");
        if (o.count("required_features"))
            require(array(o.at("required_features")).empty(), "unsupported required model feature");
        const auto &common = object(at(o, "common"));
        n.species_count = integer(at(common, "species_count"));
        require(n.species_count > 0, "invalid model species count");
        n.cutoff = scalar(r, common, "cutoff");
        require(at(common, "add_efs").is<bool>(), "invalid add_efs flag");
        const auto symbols = [&](const Object &model, int count)
        {
            std::vector<std::string> names(count);
            std::set<int> ids;
            std::set<std::string> unique;
            for (const auto &entry : array(at(model, "species")))
            {
                const auto &v = object(entry);
                int i = integer(at(v, "id"));
                require(i >= 0 && i < count && ids.insert(i).second, "invalid species identity");
                if (v.count("symbol"))
                {
                    names[i] = string(v.at("symbol"));
                    require(!names[i].empty() && unique.insert(names[i]).second,
                            "invalid element symbol");
                }
            }
            require(ids.size() == std::size_t(count), "missing species identity");
            return names;
        };
        const auto own_symbols = symbols(o, n.species_count);
        const auto &children = object(at(o, "children"));
        auto child = [&](const std::string &role)
        {
            const auto child_id = string(at(children, role));
            auto p = node(child_id);
            require(p->species_count == n.species_count, "child species count mismatch");
            const auto child_symbols = symbols(object(at(nodes, child_id)), p->species_count);
            for (int i = 0; i < n.species_count; ++i)
                require(own_symbols[i].empty() || child_symbols[i].empty() ||
                            own_symbols[i] == child_symbols[i],
                        "child species mapping mismatch");
            return p;
        };
        if (n.type == "mtp" || n.type == "mtp_m" || n.type == "mtp_les")
        {
            require(children.empty(), "MTP must not have children");
            n.mtp = mtp_model(r, o, n.long_range);
            require(n.mtp->species_count == n.species_count, "conflicting MTP species count");
            n.cutoff = n.mtp->cutoff;
        }
        else if (n.type == "mtpnn1")
        {
            require(children.size() == 1, "legacy NN needs one descriptor child");
            auto descriptor = child("descriptor");
            require(descriptor->type == "mtp" &&
                        descriptor->long_range.kernel == LongRange::Kernel::None,
                    "NN descriptor must be short-range MTP");
            n.mtp = std::move(descriptor->mtp);
            legacy_nn(r, object(at(o, "state")), *n.mtp);
            n.cutoff = n.mtp->cutoff;
        }
        else if (n.type == "hmtp" || n.type == "hybrid" || n.type == "hybrid_scale")
        {
            const auto &c = object(at(o, "configuration"));
            const double count = real(string(at(c, "npot")));
            require(count >= 1 && count <= 1024 && std::floor(count) == count &&
                        children.size() == count,
                    "invalid child count");
            if (n.type == "hmtp")
                require(count == 2 || count == 3, "HMTP requires two or three children");
            n.kind = n.type == "hybrid_scale" ? Kind::Scale : Kind::Sum;
            n.cutoff = 0;
            for (int i = 0; i < int(count); ++i)
            {
                auto p = child("pot" + std::to_string(i + 1));
                require(p->long_range.kernel == LongRange::Kernel::None,
                        "long-range composite children are unsupported");
                if (n.type != "hybrid")
                    require(p->type == "mtp", "HMTP/scale requires classic MTP children");
                n.cutoff = std::max(n.cutoff, p->cutoff);
                n.children.push_back(std::move(p));
            }
            if (n.kind == Kind::Scale)
            {
                require(count >= 2 && string(at(c, "transition")) == "smoothstep",
                        "unsupported scale transition");
                auto f = string(at(c, "feature"));
                require(f == "min_distance" || f == "smooth_coordination",
                        "unsupported scale feature");
                n.minimum_distance = f == "min_distance";
                n.r0 = real(string(at(c, "feature_r0")));
                n.r1 = real(string(at(c, "feature_r1")));
                if (!n.minimum_distance)
                {
                    require(n.r0 >= 0 && n.r1 > n.r0, "invalid coordination radii");
                    n.cutoff = std::max(n.cutoff, n.r1);
                }
                for (int i = 1; i < count; ++i)
                {
                    std::istringstream in(string(at(c, "boundary" + std::to_string(i))));
                    double a, b;
                    std::string tail;
                    require(bool(in >> a >> b) && !(in >> tail) && std::isfinite(a) &&
                                std::isfinite(b) && a < b,
                            "invalid scale boundary");
                    require(n.boundaries.empty() || n.boundaries.back()[1] <= a,
                            "overlapping scale boundaries");
                    n.boundaries.push_back({a, b});
                }
            }
        }
        else if (n.type == "zbl")
        {
            n.kind = Kind::ZBL;
            require(children.empty(), "ZBL must not have children");
            const auto &c = object(at(o, "configuration"));
            n.atomic_numbers = sized(r, at(c, "z"), n.species_count);
            n.r0 = scalar(r, c, "r0");
            n.r1 = scalar(r, c, "r1");
            for (auto z : n.atomic_numbers)
                require(z > 0 && z <= INT32_MAX && std::floor(z) == z, "invalid ZBL atomic number");
            require(n.r0 > 0 && n.r1 > n.r0, "invalid ZBL radii");
            n.cutoff = n.r1;
        }
        else
            require(false, "standalone does not support this GPM model type: " + n.type);
        require(std::isfinite(n.cutoff) && n.cutoff > 0, "invalid model cutoff");
        active.erase(id);
        return result;
    }
};
}

bool is_gpm(const std::string &bytes)
{
    return bytes.size() >= 8 && bytes.compare(0, 8, "GPMLMODL") == 0;
}

bool same_moment_graph(const mlip &a, const mlip &b)
{
    auto shape = [](const mlip &m)
    {
        return std::tie(m.species_count, m.rb_size, m.radial_func_count, m.radial_coeffs_count,
                        m.alpha_moments_count, m.alpha_index_basic_count, m.alpha_index_times_count,
                        m.pair_radial_basis_count, m.max_mu, m.max_alpha_index_basic, m.cutoff,
                        m.min_dist, m.max_dist, m.rb, m.scaling, m.sub_r, m.plus_r, m.mult, m.rmult,
                        m.irpi, m.p0, m.pp, m.rbcalc);
    };
    if (shape(a) != shape(b) || a.type_mapping != b.type_mapping)
        return false;
    auto basis = [](const mlip::radial_basis_t &r)
    {
        return std::tie(r.rb, r.cutoff, r.transform, r.size, r.min_dist, r.max_dist, r.scaling,
                        r.inverse_range, r.cosine_frequency, r.cutoff_parameter,
                        r.transform_parameter, r.one_minus_chebyshev, r.cutoff_r1, r.cutoff_r2,
                        r.transform_scale_parameter, r.polynomial_matrix,
                        r.polynomial_normalizations);
    };
    for (int i = 0; i < a.pair_radial_basis_count; ++i)
        if (basis(a.pair_radial_bases[i]) != basis(b.pair_radial_bases[i]))
            return false;
    for (int i = 0; i < a.radial_coeffs_count; ++i)
        if (a.radial_coeffs[i] != b.radial_coeffs[i])
            return false;
    for (int i = 0; i < a.alpha_index_basic_count; ++i)
    {
        const auto &x = a.alpha_index_basic[i], &y = b.alpha_index_basic[i];
        if (std::tie(x.mu, x.b1, x.b2, x.b3) != std::tie(y.mu, y.b1, y.b2, y.b3))
            return false;
    }
    for (int i = 0; i < a.alpha_index_times_count; ++i)
    {
        const auto &x = a.alpha_index_times[i], &y = b.alpha_index_times[i];
        if (std::tie(x.l1, x.l2, x.c, x.id) != std::tie(y.l1, y.l2, y.c, y.id))
            return false;
    }
    return true;
}

namespace
{
template <class T> std::size_t vector_bytes(const std::vector<T> &v)
{
    return v.capacity() * sizeof(T);
}

std::size_t node_bytes(const Node &n)
{
    const auto &lr = n.long_range;
    std::size_t bytes = sizeof(Node) + n.id.capacity() + n.type.capacity() +
                        vector_bytes(n.children) + vector_bytes(n.atomic_numbers) +
                        vector_bytes(n.boundaries) + vector_bytes(lr.species) +
                        vector_bytes(lr.moments) + vector_bytes(lr.weights) +
                        vector_bytes(lr.log_bandwidths);
    if (n.mtp)
    {
        const auto &m = *n.mtp;
        bytes += sizeof(mlip) + std::size_t(m.coeffs_count) * sizeof(double) +
                 std::size_t(m.alpha_index_basic_count) * (sizeof(alpha_basic_t) + sizeof(int)) +
                 std::size_t(m.alpha_index_times_count) * sizeof(alpha_times_t) +
                 std::size_t(m.alpha_scalar_moments) * sizeof(int) +
                 std::size_t(m.pair_radial_basis_count) * sizeof(mlip::radial_basis_t) +
                 vector_bytes(m.type_mapping) + vector_bytes(m.input_mean) +
                 vector_bytes(m.input_inverse_std) + vector_bytes(m.input_species);
        if (m.lev_scalar_nodes)
            bytes += 5ull * (m.max_level + 1) * sizeof(int);
        for (int i = 0; i < m.pair_radial_basis_count; ++i)
            bytes += vector_bytes(m.pair_radial_bases[i].polynomial_matrix) +
                     vector_bytes(m.pair_radial_bases[i].polynomial_normalizations);
    }
    for (const auto &child : n.children)
        bytes += node_bytes(*child);
    return bytes;
}
}

std::size_t model_bytes(const Model &m)
{
    std::size_t bytes =
        sizeof(Model) + m.fingerprint.capacity() + vector_bytes(m.elements) + node_bytes(*m.root);
    for (const auto &element : m.elements)
        bytes += element.capacity();
    return bytes;
}

std::string read_bytes(const char *filename)
{
    std::ifstream in(filename, std::ios::binary);
    if (!in)
        throw std::runtime_error("Cannot open standalone model: " + std::string(filename));
    std::string bytes((std::istreambuf_iterator<char>(in)), {});
    if (in.bad())
        throw std::runtime_error("Cannot read standalone model");
    return bytes;
}

Model load(const std::string &bytes)
{
    Model model;
    model.fingerprint = GPM::hash(bytes);
    if (!is_gpm(bytes))
    {
        std::istringstream in(bytes);
        auto header = MTPMetadata::read_header(in);
        int mapping[1] = {-1};
        double cutoff;
        model.root = std::make_unique<Node>();
        auto &n = *model.root;
        n.id = "root";
        n.type = header.tag.text("type") == "MTP_M" ? "mtp_m" : "mtp";
        n.mtp.reset(setup_from_text(bytes, mapping, &cutoff, 1));
        n.cutoff = cutoff;
        n.species_count = n.mtp->species_count;
        model.elements = header.tag.elements();
        // Family frames already translate LAMMPS types into model species.
        // Match the GPM representation instead of retaining the text reader's
        // unresolved adapter mapping in a device head.
        n.mtp->type_mapping.resize(n.species_count);
        std::iota(n.mtp->type_mapping.begin(), n.mtp->type_mapping.end(), 0);
        return model;
    }
    auto reader = GPM::Reader::from_bytes(bytes);
    const auto &units = GPM::object(GPM::at(reader.manifest, "units"));
    GPM::require(GPM::string(GPM::at(units, "length")) == "angstrom" &&
                     GPM::string(GPM::at(units, "energy")) == "eV" &&
                     GPM::string(GPM::at(units, "charge")) == "e" &&
                     GPM::string(GPM::at(units, "stress")) == "virial_eV",
                 "unsupported GPM units");
    auto id = GPM::string(GPM::at(reader.manifest, "root_model"));
    Loader loader(reader);
    model.root = loader.node(id);
    const auto &root = GPM::object(GPM::at(GPM::object(GPM::at(reader.manifest, "models")), id));
    model.elements.resize(model.root->species_count);
    std::set<int> ids;
    std::set<std::string> names;
    for (const auto &entry : GPM::array(GPM::at(root, "species")))
    {
        const auto &o = GPM::object(entry);
        int i = GPM::integer(GPM::at(o, "id"));
        GPM::require(i >= 0 && i < model.root->species_count && ids.insert(i).second,
                     "invalid species identity");
        if (o.count("symbol"))
        {
            auto name = GPM::string(o.at("symbol"));
            GPM::require(names.insert(name).second && !name.empty(), "invalid element symbol");
            model.elements[i] = name;
        }
    }
    GPM::require(ids.size() == std::size_t(model.root->species_count), "missing species identity");
    return model;
}
} // namespace MLIPCore::Family
