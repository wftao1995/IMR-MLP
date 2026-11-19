#include "property_problem.h"
#include "property_sources.h"
#include "property_checks.h"
#include "tools/picojson.h"
#include "io/gpio.h"
#include "io/gpio_session.h"
#include "tools/constants.h"
#include <filesystem>
#include <fstream>
#include <numbers>
#include <set>

namespace Training::Properties
{
namespace
{
using J = picojson::value;
using O = picojson::object;
using A = picojson::array;

[[noreturn]] void bad(const std::string &s)
{
    throw std::invalid_argument("Properties: " + s);
}

const O &object(const J &v)
{
    if (!v.is<O>())
        bad("expected object");
    return v.get<O>();
}

const A &array(const J &v)
{
    if (!v.is<A>())
        bad("expected array");
    return v.get<A>();
}

const J &required(const O &v, const std::string &key)
{
    auto it = v.find(key);
    if (it == v.end())
        bad("missing " + key);
    return it->second;
}

void keys(const O &v, std::initializer_list<const char *> allowed)
{
    for (const auto &[k, value] : v)
        if (std::none_of(allowed.begin(), allowed.end(),
                         [&](const char *a)
                         {
                             return k == a;
                         }))
            bad("unknown field " + k);
}

std::string str(const J &v)
{
    if (!v.is<std::string>())
        bad("expected string");
    return v.get<std::string>();
}

double num(const J &v)
{
    if (!v.is<double>() || !std::isfinite(v.get<double>()))
        bad("expected finite number");
    return v.get<double>();
}

int integer(const J &v)
{
    double x = num(v);
    if (x != std::floor(x) || x < 0 || x > 100000000)
        bad("expected nonnegative integer");
    return int(x);
}

std::string string_at(const O &o, const char *k, std::string d)
{
    return o.count(k) ? str(o.at(k)) : d;
}

double number_at(const O &o, const char *k, double d)
{
    return o.count(k) ? num(o.at(k)) : d;
}

Eigen::VectorXd vector(const J &v)
{
    const auto &a = array(v);
    Eigen::VectorXd x(a.size());
    for (size_t i = 0; i < a.size(); ++i)
        x[i] = num(a[i]);
    return x;
}

Eigen::MatrixXd matrix(const J &v)
{
    const auto &a = array(v);
    int n = a.empty() ? 0 : array(a[0]).size();
    Eigen::MatrixXd x(a.size(), n);
    for (size_t i = 0; i < a.size(); ++i)
    {
        auto row = vector(a[i]);
        if (row.size() != n)
            bad("ragged matrix");
        x.row(i) = row.transpose();
    }
    return x;
}

struct Unit
{
    Dimension dim;
    double factor;
};

Unit unit(const std::string &s)
{
    static const std::map<std::string, Unit> units = {
        {"1", {{0, 0, 0}, 1}},
        {"eV", {{1, 0, 0}, 1}},
        {"meV", {{1, 0, 0}, .001}},
        {"Angstrom", {{0, 1, 0}, 1}},
        {"Angstrom^2", {{0, 2, 0}, 1}},
        {"Angstrom^3", {{0, 3, 0}, 1}},
        {"eV/Angstrom", {{1, -1, 0}, 1}},
        {"eV/Angstrom^2", {{1, -2, 0}, 1}},
        {"mJ/m^2", {{1, -2, 0}, 1. / 16021.766208}},
        {"eV/Angstrom^3", {{1, -3, 0}, 1}},
        {"GPa", {{1, -3, 0}, 1. / eVA3_to_GPa}},
        {"radian", {{0, 0, 1}, 1}},
        {"degree", {{0, 0, 1}, std::numbers::pi / 180.}}};
    auto it = units.find(s);
    if (it == units.end())
        bad("unsupported unit " + s);
    return it->second;
}

Dimension quantity_dimension(const std::string &q)
{
    if (q == "energy" || q == "enthalpy" || q == "virial")
        return {1, 0, 0};
    if (q == "force")
        return {1, -1, 0};
    if (q == "stress" || q == "pressure")
        return {1, -3, 0};
    if (q == "volume")
        return {0, 3, 0};
    if (q == "area")
        return {0, 2, 0};
    if (q == "length" || q == "position")
        return {0, 1, 0};
    if (q == "angle")
        return {0, 0, 1};
    if (q == "natoms")
        return {};
    bad("unsupported quantity " + q);
}

Expression expression(const J &v, int depth = 0)
{
    if (depth > 32)
        bad("expression nesting exceeds 32");
    const auto &o = object(v);
    Expression e;
    if (o.count("constant"))
    {
        keys(o, {"constant", "unit"});
        auto u = unit(str(required(o, "unit")));
        e.constant = num(o.at("constant")) * u.factor;
        e.dimension = u.dim;
    }
    else if (o.count("quantity"))
    {
        keys(o, {"quantity", "state", "atom", "component"});
        e.kind = Expression::Quantity;
        e.state = str(required(o, "state"));
        e.quantity = str(o.at("quantity"));
        e.dimension = quantity_dimension(e.quantity);
        if (o.count("atom"))
            e.atom = integer(o.at("atom"));
        if (o.count("component"))
            e.component = integer(o.at("component"));
    }
    else if (o.count("sum"))
    {
        keys(o, {"sum"});
        e.kind = Expression::Sum;
        for (const auto &item : array(o.at("sum")))
        {
            const auto &t = object(item);
            keys(t, {"coefficient", "value"});
            e.children.push_back(expression(required(t, "value"), depth + 1));
            e.coefficients.push_back(number_at(t, "coefficient", 1));
            if (e.children.size() == 1)
                e.dimension = e.children.back().dimension;
            if (!(e.dimension == e.children.back().dimension))
                bad("sum has incompatible units");
        }
        if (e.children.empty())
            bad("empty sum");
    }
    else if (o.count("maximum") || o.count("minimum"))
    {
        const char *key = o.count("maximum") ? "maximum" : "minimum";
        keys(o, {key});
        e.kind = o.count("maximum") ? Expression::Maximum : Expression::Minimum;
        for (const auto &child : array(o.at(key)))
        {
            e.children.push_back(expression(child, depth + 1));
            if (e.children.size() == 1)
                e.dimension = e.children.back().dimension;
            if (e.children.back().dimension != e.dimension)
                bad("extremum has incompatible units");
        }
        if (e.children.empty())
            bad("empty extremum");
    }
    else
    {
        keys(o, {"numerator", "denominator"});
        e.kind = Expression::Ratio;
        e.children = {expression(required(o, "numerator"), depth + 1),
                      expression(required(o, "denominator"), depth + 1)};
        const auto a = e.children[0].dimension, b = e.children[1].dimension;
        e.dimension = {a.energy - b.energy, a.length - b.length, a.angle - b.angle};
    }
    return e;
}

void dependencies(const Expression &e, std::set<std::string> &s)
{
    if (e.kind == Expression::Quantity)
        s.insert(e.state);
    for (const auto &c : e.children)
        dependencies(c, s);
}

Dimension validate_expression(const Expression &e,
                              const std::map<std::string, const State *> &states, int depth = 0)
{
    if (depth > 32)
        bad("expression nesting exceeds 32");
    if (e.kind == Expression::Constant && (!std::isfinite(e.constant) || !e.children.empty()))
        bad("invalid constant expression");
    if (e.kind == Expression::Sum &&
        (e.children.empty() || e.coefficients.size() != e.children.size()))
        bad("invalid linear combination");
    for (double coefficient : e.coefficients)
        if (!std::isfinite(coefficient))
            bad("nonfinite combination coefficient");
    if (e.kind == Expression::Ratio && e.children.size() != 2)
        bad("invalid ratio expression");
    if ((e.kind == Expression::Maximum || e.kind == Expression::Minimum) && e.children.empty())
        bad("empty extremum");
    if (e.kind < Expression::Constant || e.kind > Expression::Minimum)
        bad("invalid expression kind");
    if (e.kind == Expression::Quantity)
    {
        if (!e.children.empty())
            bad("quantity cannot have children");
        auto it = states.find(e.state);
        if (it == states.end())
            bad("unknown state " + e.state);
        if ((e.quantity == "force" || e.quantity == "position") &&
            (e.atom < 0 || e.atom >= it->second->atom_count()))
            bad("invalid atom index");
        const int count = e.quantity == "virial" || e.quantity == "stress" ? 9
                          : e.quantity == "energy" || e.quantity == "enthalpy" ||
                                  e.quantity == "volume" || e.quantity == "natoms" ||
                                  e.quantity == "pressure"
                              ? 1
                              : 3;
        if (e.component < 0 || e.component >= count)
            bad("invalid component");
        return quantity_dimension(e.quantity);
    }
    std::vector<Dimension> dimensions;
    for (const auto &c : e.children)
        dimensions.push_back(validate_expression(c, states, depth + 1));
    if (e.kind == Expression::Sum || e.kind == Expression::Maximum || e.kind == Expression::Minimum)
    {
        for (const auto &d : dimensions)
            if (d != dimensions.front())
                bad("unit mismatch in combination");
        return dimensions.front();
    }
    if (e.kind == Expression::Ratio)
        return {dimensions[0].energy - dimensions[1].energy,
                dimensions[0].length - dimensions[1].length,
                dimensions[0].angle - dimensions[1].angle};
    return e.dimension;
}

J numbers(const Eigen::VectorXd &v)
{
    A a;
    for (double x : v)
        a.emplace_back(x);
    return J(a);
}

O evaluation_object(const PropertyProblem &p, const Evaluation &r)
{
    O root;
    root["schema_version"] = J(1.);
    root["loss"] = J(r.loss);
    O execution;
    for (const auto &[key, value] : r.execution)
        execution[key] = J(value);
    execution["memory_scope"] =
        J("estimated managed workspace per rank; excludes model internals and is not process RSS");
    root["execution"] = J(execution);
    A observations, states;
    for (size_t i = 0; i < p.observations.size(); ++i)
    {
        const auto &o = p.observations[i];
        if (r.predictions[i].size() == 0)
            continue;
        O row{{"id", J(o.id)},
              {"role", J(o.role)},
              {"unit", J(o.unit)},
              {"prediction", numbers(r.predictions[i] / o.unit_factor)},
              {"target", numbers(o.targets / o.unit_factor)}};
        const double squared = r.squared_errors.size()
                                   ? r.squared_errors[i]
                                   : (r.predictions[i] - o.targets).squaredNorm();
        const double count = r.component_counts.size() ? r.component_counts[i] : o.targets.size();
        row["squared_error_sum"] = J(squared / (o.unit_factor * o.unit_factor));
        row["component_count"] = J(count);
        row["rmse"] = J(std::sqrt(squared / count) / o.unit_factor);
        row["loss"] = J(o.role == "fit" && o.weight > 0
                            ? o.weight * ((r.predictions[i] - o.targets) / o.scale).squaredNorm() /
                                  o.targets.size()
                            : 0.);
        if (o.lower)
            row["lower_margin"] = J((r.predictions[i].minCoeff() - *o.lower) / o.unit_factor);
        if (o.upper)
            row["upper_margin"] = J((*o.upper - r.predictions[i].maxCoeff()) / o.unit_factor);
        if (o.rmse_max)
            row["rmse_margin"] = J((*o.rmse_max - (r.predictions[i] - o.targets).stableNorm() /
                                                      std::sqrt(double(o.targets.size()))) /
                                   o.unit_factor);
        observations.emplace_back(row);
    }
    for (size_t i = 0; i < r.state_status.size(); ++i)
        states.emplace_back(O{{"id", J(p.state_list()[i].id)},
                              {"status", J(r.state_status[i])},
                              {"stationarity", J(r.stationarity[i])}});
    root["observations"] = J(observations);
    root["states"] = J(states);
    return root;
}
}

double Observation::target(int index) const
{
    if (!global_components)
        return targets[index];
    auto it = std::upper_bound(efs_blocks.begin(), efs_blocks.end(), index,
                               [](int k, const EfsBlock &block)
                               {
                                   return k < block.begin;
                               });
    if (it == efs_blocks.begin())
        throw std::logic_error("Invalid compact target index");
    --it;
    if (it->local_target < 0 || index >= it->begin + it->count)
        throw std::logic_error("Nonowned compact target requested");
    return targets[it->local_target + index - it->begin];
}

Expression Observation::component(int index) const
{
    if (efs_blocks.empty())
        return components.at(index);
    auto it = std::upper_bound(efs_blocks.begin(), efs_blocks.end(), index,
                               [](int k, const EfsBlock &block)
                               {
                                   return k < block.begin;
                               });
    if (it == efs_blocks.begin())
        throw std::out_of_range("Invalid compact EFS component");
    const auto &block = *--it;
    const int k = index - block.begin;
    if (k < 0 || k >= block.count)
        throw std::out_of_range("Invalid compact EFS component");
    Expression e;
    e.kind = Expression::Quantity;
    e.state = block.state;
    e.quantity = block.channel == "energy_per_atom" ? "energy" : block.channel;
    e.component = block.channel == "force" ? k % 3 : k;
    e.atom = block.channel == "force" ? k / 3 : -1;
    e.dimension = quantity_dimension(e.quantity);
    if (block.channel == "energy_per_atom")
    {
        Expression sum;
        sum.kind = Expression::Sum;
        sum.dimension = e.dimension;
        sum.children = {std::move(e)};
        sum.coefficients = {1. / block.atoms};
        return sum;
    }
    return e;
}

PropertyProblem PropertyProblem::from_json(const std::string &text, const std::string &base,
                                           const std::map<std::string, Atoms> &supplied)
{
    J json;
    auto error = picojson::parse(json, text);
    if (!error.empty())
        bad(error);
    const auto &o = object(json);
    keys(o, {"schema_version", "states", "observations", "options", "efs", "datasets"});
    if (integer(required(o, "schema_version")) != 1)
        bad("unsupported schema_version");
    PropertyProblem p;
    using Source = std::pair<std::string, std::string>;
    Detail::PropertySources source_reader;
    const bool compact_sources =
        o.count("options") &&
        (string_at(object(o.at("options")), "solver", "auto") == "subspace_cached" ||
         string_at(object(o.at("options")), "solver", "auto") == "alm_lbfgs");
    const auto set_source = [&](State &state, const auto &key, int frame)
    {
        if (!compact_sources)
            return;
        if (!state.atoms.cartesian)
            state.atoms.to_cartesian();
        state.source_file = key.first;
        state.source_format = key.second;
        state.source_frame = frame;
        state.global_atoms = state.atoms.size();
        state.source_identity = Detail::property_geometry_identity(state.atoms);
    };
    const auto source = [&](const O &item)
    {
        return Source{
            (std::filesystem::path(base) / str(required(item, "file"))).lexically_normal().string(),
            string_at(item, "format", "")};
    };
    std::map<Source, std::vector<size_t>> generated;
    std::map<Source, std::vector<Atoms>> file_cache;
    std::map<std::string, A> datasets;
    if (o.count("datasets"))
        for (const auto &item : array(o.at("datasets")))
        {
            const auto &d = object(item);
            keys(d, {"id", "file", "format"});
            const auto id = str(required(d, "id"));
            if (id.empty() || datasets.count(id))
                bad("duplicate/empty dataset ID");
            const auto key = source(d);
            A ids;
            const auto add = [&](Atoms atoms)
            {
                State state;
                state.id = id + ":" + std::to_string(ids.size());
                state.atoms = std::move(atoms);
                set_source(state, key, ids.size());
                if (compact_sources)
                {
                    decltype(state.atoms.pos_){}.swap(state.atoms.pos_);
                    decltype(state.atoms.chemmap_){}.swap(state.atoms.chemmap_);
                }
                ids.emplace_back(state.id);
                p.states.push_back(std::move(state));
            };
            if (const auto found = generated.find(key); found != generated.end())
                for (size_t index : found->second)
                    add(source_reader.read(p.states[index]));
            else
            {
                GPIO io;
                GPIOReader reader(io, key.first, key.second);
                auto &indices = generated[key];
                while (auto frame = reader.next())
                {
                    indices.push_back(p.states.size());
                    add(std::move(*frame));
                }
            }
            if (ids.empty())
                bad("empty property dataset " + id);
            datasets.emplace(id, std::move(ids));
        }
    const A empty_states;
    for (const auto &item : o.count("states") ? array(o.at("states")) : empty_states)
    {
        const auto &s = object(item);
        keys(s, {"id", "file", "format", "frame", "geometry", "relax"});
        State state;
        state.id = str(required(s, "id"));
        if (int(s.count("file")) + int(s.count("geometry")) + int(supplied.count(state.id)) != 1)
            bad("state must have exactly one geometry source: " + state.id);
        if (supplied.count(state.id))
            state.atoms = supplied.at(state.id);
        else if (s.count("file"))
        {
            const auto key = source(s);
            int frame = s.count("frame") ? integer(s.at("frame")) : 0;
            if (const auto found = generated.find(key); found != generated.end())
            {
                if (frame >= int(found->second.size()))
                    bad("frame outside file");
                state.atoms = source_reader.read(p.states[found->second[frame]]);
            }
            else if (compact_sources)
                state.atoms = source_reader.frame(key.first, key.second, frame);
            else
            {
                if (!file_cache.count(key))
                {
                    GPIO io;
                    if (!io.read(file_cache[key], key.first, key.second))
                        bad("cannot read " + key.first);
                }
                const auto &frames = file_cache.at(key);
                if (frame >= int(frames.size()))
                    bad("frame outside file");
                state.atoms = frames[frame];
            }
            set_source(state, key, frame);
        }
        else
        {
            const auto &g = object(s.at("geometry"));
            keys(g, {"cell", "positions", "types", "pbc"});
            auto cell = matrix(required(g, "cell")), pos = matrix(required(g, "positions"));
            if (cell.rows() != 3 || cell.cols() != 3 || pos.cols() != 3)
                bad("geometry shape");
            state.atoms.cell_ = cell;
            const auto &types = array(required(g, "types"));
            if (types.size() != size_t(pos.rows()))
                bad("type count");
            for (int i = 0; i < pos.rows(); ++i)
            {
                state.atoms.pos_.push_back(pos.row(i));
                state.atoms.chemmap_.push_back(integer(types[i]));
            }
            const auto &pbc = array(required(g, "pbc"));
            if (pbc.size() != 3)
                bad("pbc shape");
            for (int i = 0; i < 3; ++i)
            {
                if (!pbc[i].is<bool>())
                    bad("pbc must be boolean");
                state.atoms.pbc_[i] = pbc[i].get<bool>();
            }
        }
        if (!state.atoms.cartesian)
            state.atoms.to_cartesian();
        if (s.count("relax"))
        {
            const auto &r = object(s.at("relax"));
            keys(r, {"mode", "atoms", "pressure", "tolerance", "step", "iterations", "movable",
                     "constraint_matrix", "constraint_target"});
            state.mode = string_at(r, "mode", "atoms");
            if (r.count("atoms"))
            {
                if (!r.at("atoms").is<bool>())
                    bad("relax.atoms must be boolean");
                state.relax_atoms = r.at("atoms").get<bool>();
            }
            state.pressure = number_at(r, "pressure", 0);
            state.tolerance = number_at(r, "tolerance", state.tolerance);
            state.step = number_at(r, "step", state.step);
            if (r.count("iterations"))
                state.iterations = integer(r.at("iterations"));
            state.movable_specified = r.count("movable");
            if (state.movable_specified)
                for (const auto &x : array(r.at("movable")))
                    state.movable.push_back(integer(x));
            if (r.count("constraint_matrix"))
            {
                state.constraint_matrix = matrix(r.at("constraint_matrix"));
                state.constraint_target = vector(required(r, "constraint_target"));
            }
            else if (r.count("constraint_target"))
                bad("constraint_target without matrix");
        }
        p.states.push_back(std::move(state));
    }
    for (const auto &item : o.count("observations") ? array(o.at("observations")) : empty_states)
    {
        const auto &r = object(item);
        keys(r, {"id", "role", "unit", "components", "target", "scale", "weight", "lower", "upper",
                 "rmse_max", "relative_increase"});
        Observation obs;
        obs.id = str(required(r, "id"));
        obs.role = string_at(r, "role", "fit");
        obs.unit = str(required(r, "unit"));
        const auto u = unit(obs.unit);
        obs.unit_factor = u.factor;
        for (const auto &c : array(required(r, "components")))
        {
            auto e = expression(c);
            if (!(e.dimension == u.dim))
                bad("observation unit mismatch: " + obs.id);
            obs.components.push_back(std::move(e));
        }
        obs.targets = vector(required(r, "target")) * u.factor;
        obs.scale = num(required(r, "scale")) * u.factor;
        obs.weight = number_at(r, "weight", 1);
        if (r.count("lower"))
            obs.lower = num(r.at("lower")) * u.factor;
        if (r.count("upper"))
            obs.upper = num(r.at("upper")) * u.factor;
        if (r.count("rmse_max"))
            obs.rmse_max = num(r.at("rmse_max")) * u.factor;
        if (r.count("relative_increase"))
            obs.relative_increase = num(r.at("relative_increase"));
        p.observations.push_back(std::move(obs));
    }
    // EFS is shorthand for ordinary property observations, with identical units,
    // group means and constraints. Each group names one channel explicitly.
    std::map<std::string, const State *> state_lookup;
    for (const auto &state : p.states)
        if (!state_lookup.emplace(state.id, &state).second)
            bad("duplicate state ID: " + state.id);
    if (o.count("efs"))
        for (const auto &item : array(o.at("efs")))
        {
            const auto &r = object(item);
            keys(r, {"id", "role", "states", "dataset", "channel", "scale", "weight", "rmse_max",
                     "relative_increase"});
            Observation obs;
            obs.id = str(required(r, "id"));
            obs.role = string_at(r, "role", "fit");
            const auto channel = str(required(r, "channel"));
            if (channel != "energy_per_atom" && channel != "force" && channel != "stress")
                bad("invalid EFS channel");
            obs.unit = channel == "energy_per_atom" ? "eV"
                       : channel == "force"         ? "eV/Angstrom"
                                                    : "GPa";
            const auto u = unit(obs.unit);
            obs.unit_factor = u.factor;
            obs.scale = num(required(r, "scale")) * u.factor;
            obs.weight = number_at(r, "weight", 1);
            if (r.count("rmse_max"))
                obs.rmse_max = num(r.at("rmse_max")) * u.factor;
            if (r.count("relative_increase"))
                obs.relative_increase = num(r.at("relative_increase"));
            std::vector<double> targets;
            if (r.count("states") + r.count("dataset") != 1)
                bad("EFS requires exactly one of states or dataset");
            const auto dataset = string_at(r, "dataset", "");
            if (r.count("dataset") && !datasets.count(dataset))
                bad("unknown EFS dataset: " + dataset);
            const auto &state_ids =
                r.count("dataset") ? datasets.at(dataset) : array(r.at("states"));
            for (const auto &id : state_ids)
            {
                auto entry = state_lookup.find(str(id));
                if (entry == state_lookup.end())
                    bad("unknown EFS state");
                const auto *found = entry->second;
                const auto &a = found->atoms;
                const int atoms = found->atom_count();
                if (!found->fixed_geometry())
                    bad("EFS reference labels require fixed states");
                if ((channel == "energy_per_atom" && !a.has_energy()) ||
                    (channel == "force" && a.forces_.size() != size_t(atoms)) ||
                    (channel == "stress" && !a.has_stresses()))
                    bad("missing EFS label");
                int count = channel == "energy_per_atom" ? 1 : channel == "force" ? 3 * atoms : 9;
                const bool compact =
                    o.count("options") &&
                    (string_at(object(o.at("options")), "solver", "auto") == "subspace_cached" ||
                     string_at(object(o.at("options")), "solver", "auto") == "alm_lbfgs");
                if (compact)
                    obs.efs_blocks.push_back(
                        {found->id, channel, int(targets.size()), count, atoms});
                for (int k = 0; k < count; ++k)
                {
                    Expression e;
                    e.kind = Expression::Quantity;
                    e.state = found->id;
                    e.quantity = channel == "energy_per_atom" ? "energy" : channel;
                    e.component = channel == "force" ? k % 3 : k;
                    e.atom = channel == "force" ? k / 3 : -1;
                    e.dimension = quantity_dimension(e.quantity);
                    double target = channel == "energy_per_atom" ? a.energy_ / atoms
                                    : channel == "force"
                                        ? a.forces_[k / 3][k % 3]
                                        : -a.stress_(k / 3, k % 3) / Detail::positive_volume(a);
                    if (channel == "energy_per_atom")
                    {
                        Expression sum;
                        sum.kind = Expression::Sum;
                        sum.dimension = e.dimension;
                        sum.children = {e};
                        sum.coefficients = {1. / atoms};
                        e = sum;
                    }
                    if (!compact)
                        obs.components.push_back(e);
                    targets.push_back(target);
                }
            }
            obs.targets = Eigen::Map<Eigen::VectorXd>(targets.data(), targets.size());
            p.observations.push_back(std::move(obs));
        }
    if (o.count("options"))
    {
        const auto &r = object(o.at("options"));
        keys(r, {"solver", "device", "blocks", "groups", "regularization", "tolerance",
                 "trust_radius", "iterations", "retries", "max_relax_dofs", "memory_mib", "threads",
                 "cache_mode", "cache_mib", "cache_directory"});
        auto &a = p.options;
        a.solver = string_at(r, "solver", a.solver);
        a.device = string_at(r, "device", a.device);
        a.cache_mode = string_at(r, "cache_mode", a.cache_mode);
        a.cache_directory = string_at(r, "cache_directory", "");
        if (!a.cache_directory.empty())
            a.cache_directory = (std::filesystem::path(base) / a.cache_directory).string();
        if (r.count("cache_mib"))
        {
            const int cache_mib = integer(r.at("cache_mib"));
            if (cache_mib <= 0)
                bad("cache_mib must be positive");
            a.cache_mib = cache_mib;
        }
        for (const auto &key : {"blocks", "groups"})
            if (r.count(key))
                for (const auto &x : array(r.at(key)))
                    (std::string(key) == "blocks" ? a.blocks : a.groups).push_back(str(x));
        a.regularization = number_at(r, "regularization", a.regularization);
        a.tolerance = number_at(r, "tolerance", a.tolerance);
        a.trust_radius = number_at(r, "trust_radius", a.trust_radius);
        if (r.count("iterations"))
            a.iterations = integer(r.at("iterations"));
        if (r.count("retries"))
            a.retries = integer(r.at("retries"));
        if (r.count("max_relax_dofs"))
            a.max_relax_dofs = integer(r.at("max_relax_dofs"));
        if (r.count("threads"))
            a.threads = integer(r.at("threads"));
        if (r.count("memory_mib"))
            a.memory_mib = integer(r.at("memory_mib"));
    }
    p.validate();
    if (compact_sources)
        for (auto &state : p.states)
            if (!state.source_file.empty())
            {
                decltype(state.atoms.pos_){}.swap(state.atoms.pos_);
                decltype(state.atoms.chemmap_){}.swap(state.atoms.chemmap_);
                decltype(state.atoms.forces_){}.swap(state.atoms.forces_);
            }
    return p;
}

void PropertyProblem::validate() const
{
    if (state_list().empty() || observations.empty())
        bad("empty problem");
    if (options.device != "cpu")
        bad("property fitting/evaluation requires CPU");
    if (options.solver != "auto" && options.solver != "convex" && options.solver != "sqp" &&
        options.solver != "subspace" && options.solver != "subspace_cached" &&
        options.solver != "alm_lbfgs")
        bad("unsupported solver");
    if (options.cache_mode != "auto" && options.cache_mode != "memory" &&
        options.cache_mode != "disk" && options.cache_mode != "off")
        bad("unsupported property cache mode");
    if (options.cache_mib > options.memory_mib)
        bad("cache_mib exceeds memory_mib");
    if (!options.blocks.empty() && !options.groups.empty())
        bad("choose blocks or groups");
    if (!std::isfinite(options.regularization) || options.regularization <= 0 ||
        !std::isfinite(options.tolerance) || options.tolerance <= 0 ||
        !std::isfinite(options.trust_radius) || options.trust_radius <= 0 ||
        options.iterations < 1 || options.retries < 0 || options.max_relax_dofs < 1 ||
        !options.memory_mib || options.threads < 1)
        bad("invalid optimizer options");
    std::map<std::string, const State *> ids;
    for (const auto &s : state_list())
    {
        if (s.id.empty() || !ids.emplace(s.id, &s).second)
            bad("duplicate/empty state ID");
        const bool local = !s.global_atoms || s.owner_rank == mpi.rank;
        if (!s.atom_count() ||
            (local && s.source_file.empty() && s.atoms.size() != s.atom_count()) ||
            s.atoms.chemmap_.size() != s.atoms.pos_.size() || !s.atoms.cell_.allFinite())
            bad("invalid geometry");
        for (const auto &x : s.atoms.pos_)
            if (!x.allFinite())
                bad("nonfinite position");
        if (s.mode != "fixed" && s.mode != "atoms" && s.mode != "volume" && s.mode != "strain")
            bad("unsupported relaxation mode");
        if (s.mode != "fixed" &&
            (!std::isfinite(s.tolerance) || s.tolerance <= 0 || !std::isfinite(s.step) ||
             s.step <= 0 || s.iterations < 1 || !std::isfinite(s.pressure)))
            bad("invalid relaxation controls");
        if ((s.mode == "volume" || s.mode == "strain") && !s.atoms.is_fully_periodic())
            bad("cell relaxation requires full periodicity");
        if ((s.restricts_motion() || s.constraint_matrix.size()) &&
            (s.mode != "atoms" || !s.relax_atoms))
            bad("linear/movable constraints require atomic-only relaxation");
        std::set<int> movable;
        for (int k : s.movable)
            if (k < 0 || k >= 3 * s.atom_count() || !movable.insert(k).second)
                bad("invalid movable coordinates");
        if (s.constraint_matrix.size() &&
            (s.constraint_matrix.cols() != 3 * s.atom_count() ||
             s.constraint_matrix.rows() != s.constraint_target.size() ||
             !s.constraint_matrix.allFinite() || !s.constraint_target.allFinite()))
            bad("constraint matrix shape/values");
    }
    std::set<std::string> obsids;
    std::map<std::string, std::string> roles;
    for (const auto &o : observations)
    {
        if (o.id.empty() || !obsids.insert(o.id).second)
            bad("duplicate/empty observation ID");
        if (o.role != "fit" && o.role != "guard" && o.role != "validation" && o.role != "test")
            bad("invalid role");
        if (!o.size() || (o.efs_blocks.empty() && o.size() != int(o.components.size())) ||
            (!o.efs_blocks.empty() && !o.components.empty()) || !o.targets.allFinite() ||
            !std::isfinite(o.scale) || o.scale <= 0 || !std::isfinite(o.weight) || o.weight < 0)
            bad("invalid observation " + o.id);
        if ((o.lower && !std::isfinite(*o.lower)) || (o.upper && !std::isfinite(*o.upper)) ||
            (o.lower && o.upper && *o.lower > *o.upper) ||
            (o.rmse_max && (!std::isfinite(*o.rmse_max) || *o.rmse_max < 0)) ||
            (o.relative_increase &&
             (!std::isfinite(*o.relative_increase) || *o.relative_increase < 0)))
            bad("invalid bounds " + o.id);
        bool bounded = o.lower || o.upper || o.rmse_max || o.relative_increase;
        if (o.role == "guard" && !bounded)
            bad("guard needs a bound");
        if ((o.role == "validation" || o.role == "test") && bounded)
            bad("held-out observations cannot constrain training");
        std::set<std::string> deps;
        const auto declared_unit = unit(o.unit);
        if (!std::isfinite(o.unit_factor) ||
            std::abs(o.unit_factor - declared_unit.factor) > 1e-12 * declared_unit.factor)
            bad("unit conversion factor mismatch " + o.id);
        int compact_count = 0;
        for (const auto &block : o.efs_blocks)
        {
            auto state = ids.find(block.state);
            if (state == ids.end() || !state->second->fixed_geometry() ||
                block.atoms != state->second->atom_count() || block.begin != compact_count ||
                (block.channel != "energy_per_atom" && block.channel != "force" &&
                 block.channel != "stress") ||
                block.count != (block.channel == "energy_per_atom" ? 1
                                : block.channel == "force"         ? 3 * block.atoms
                                                                   : 9))
                bad("invalid compact EFS block");
            compact_count += block.count;
        }
        if (!o.efs_blocks.empty() && compact_count != o.size())
            bad("compact EFS target count mismatch");
        o.visit_dependencies(
            [&](const Expression &e)
            {
                if (validate_expression(e, ids) != declared_unit.dim)
                    bad("unit mismatch " + o.id);
                dependencies(e, deps);
            });
        std::string split = o.role == "guard" ? "fit" : o.role;
        for (const auto &id : deps)
        {
            if (roles.count(id) && roles.at(id) != split)
                bad("state crosses data splits: " + id);
            roles[id] = split;
        }
    }
}

bool affine_expression(const Expression &e, const PropertyProblem &p)
{
    if (e.kind == Expression::Maximum || e.kind == Expression::Minimum)
        return false;
    if (e.kind == Expression::Constant)
        return true;
    if (e.kind == Expression::Quantity)
    {
        auto it = std::find_if(p.state_list().begin(), p.state_list().end(),
                               [&](const State &s)
                               {
                                   return s.id == e.state;
                               });
        return it != p.state_list().end() && it->fixed_geometry();
    }
    if (e.kind == Expression::Sum)
        return std::all_of(e.children.begin(), e.children.end(),
                           [&](const Expression &c)
                           {
                               return affine_expression(c, p);
                           });
    // A denominator is parameter-independent only if it consists of constants or fixed geometry.
    std::function<bool(const Expression &)> constant = [&](const Expression &c)
    {
        if (c.kind == Expression::Constant)
            return true;
        if (c.kind == Expression::Quantity)
            return affine_expression(c, p) &&
                   (c.quantity == "volume" || c.quantity == "area" || c.quantity == "length" ||
                    c.quantity == "angle" || c.quantity == "natoms" || c.quantity == "position");
        return std::all_of(c.children.begin(), c.children.end(), constant);
    };
    return affine_expression(e.children[0], p) && constant(e.children[1]);
}

std::string evaluation_json(const PropertyProblem &p, const Evaluation &r)
{
    return J(evaluation_object(p, r)).serialize(true);
}

std::string result_json(const PropertyProblem &p, const FitResult &r)
{
    auto reporting = p.observation_view();
    reporting.observations = p.observations;
    for (size_t i = 0; i < r.frozen_rmse_limits.size(); ++i)
        if (std::isfinite(r.frozen_rmse_limits[i]))
            reporting.observations[i].rmse_max = r.frozen_rmse_limits[i];
    auto root = evaluation_object(reporting, r.after);
    root["before"] = J(evaluation_object(reporting, r.before));
    root["converged"] = J(r.converged);
    root["feasible"] = J(r.feasible);
    root["verified"] = J(r.verified);
    root["status"] = J(r.status);
    root["stopping_reason"] = J(r.stopping_reason);
    root["solver"] = J(r.solver);
    root["iterations"] = J(double(r.iterations));
    root["maximum_violation"] = J(r.maximum_violation);
    root["optimality"] = std::isfinite(r.optimality) ? J(r.optimality) : J();
    A limits;
    for (size_t i = 0; i < r.frozen_rmse_limits.size(); ++i)
        limits.push_back(std::isfinite(r.frozen_rmse_limits[i])
                             ? J(r.frozen_rmse_limits[i] / p.observations[i].unit_factor)
                             : J());
    root["frozen_rmse_limits"] = J(limits);
    A progress;
    for (const auto &point : r.progress)
        progress.emplace_back(O{{"seconds", J(point[0])},
                                {"objective", J(point[1])},
                                {"loss", J(point[2])},
                                {"maximum_violation", J(point[3])}});
    root["feasible_progress"] = J(progress);
    return J(root).serialize(true);
}
} // namespace Training::Properties
