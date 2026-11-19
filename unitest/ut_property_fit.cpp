#include <catch2/catch_all.hpp>
#include "property_fit_fixture.h"
#include "potentials/potential_mtp.h"

using namespace Training::Properties;
using Catch::Approx;

namespace
{
Expression quantity(const std::string &state, const std::string &q, int component = 0,
                    int atom = -1)
{
    Expression e;
    e.kind = Expression::Quantity;
    e.state = state;
    e.quantity = q;
    e.component = component;
    e.atom = atom;
    return e;
}

Observation observation(std::string id, std::vector<Expression> expressions,
                        std::string unit = "eV")
{
    Observation o;
    o.id = id;
    o.components = std::move(expressions);
    o.targets = Eigen::VectorXd::Zero(o.components.size());
    o.scale = 1;
    o.unit = std::move(unit);
    return o;
}

class Well : public Potentials::AnyPotential
{
  public:
    double center = 2., stiffness = 1.;
    bool volume = false;

    Well(bool v = false) : volume(v)
    {
        cutoff = 4;
        species_count = 1;
        set_inited();
    }

    int get_NL_coeffs_count() const override
    {
        return 2;
    }

    void nl_get_coeffs(double *x) const override
    {
        x[0] = center;
        x[1] = stiffness;
    }

    void nl_set_coeffs(const double *x) override
    {
        center = x[0];
        stiffness = x[1];
    }

    void getEFS(Atoms &a, AnyNeighborhoods &) override
    {
        a.resetEFS();
        a.forces_.assign(a.size(), Eigen::Vector3d::Zero());
        a.stress_.setZero();
        if (volume)
        {
            double v = a.get_volume(), r = v - center;
            a.energy_ = .5 * stiffness * r * r;
            a.stress_.diagonal().setConstant(-stiffness * r * v);
        }
        else
        {
            Eigen::Vector3d d = (a.pos_[1] - a.pos_[0]).transpose();
            double r = d.norm(), t = r - center;
            d /= r;
            a.energy_ = .5 * stiffness * t * t;
            a.forces_[0] = stiffness * t * d;
            a.forces_[1] = -a.forces_[0];
            a.stress_ = -stiffness * t * r * d * d.transpose();
        }
    }

    void AccumulateEFSCombinationGard(Atoms &a, AnyNeighborhoods &, double e,
                                      Eigen::Matrix<double, -1, 3> &f, Eigen::Matrix3d &s,
                                      Eigen::Matrix<double, -1, 3, Eigen::RowMajor> &,
                                      double *g) override
    {
        if (volume)
        {
            double v = a.get_volume(), r = v - center;
            g[0] += -e * stiffness * r + s.trace() * stiffness * v;
            g[1] += e * .5 * r * r - s.trace() * r * v;
        }
        else
        {
            Eigen::Vector3d d = (a.pos_[1] - a.pos_[0]).transpose();
            double r = d.norm(), t = r - center;
            d /= r;
            double df = (f.row(0) - f.row(1)).dot(d),
                   ds = (s.array() * (d * d.transpose()).array()).sum();
            g[0] += -e * stiffness * t - stiffness * df + stiffness * r * ds;
            g[1] += e * .5 * t * t + t * df - t * r * ds;
        }
    }
};

Atoms dimer()
{
    Atoms a;
    a.cell_ = 10 * Eigen::Matrix3d::Identity();
    a.pos_ = {{3, 3, 3}, {5.3, 3, 3}};
    a.chemmap_ = {0, 0};
    a.pbc_ = {false, false, false};
    return a;
}

}

TEST_CASE("Stress labels and expressions require positive cell volume", "[properties]")
{
    const std::string solver = GENERATE("auto", "subspace_cached", "alm_lbfgs");
    Well well;
    auto a = dimer();
    Neighborhoods neighbors(a, well.cutoff);
    well.getEFS(a, neighbors);
    a.have_stress = true;
    const auto spec =
        R"({"schema_version":1,"states":[{"id":"a"}],"efs":[{"id":"S","states":["a"],"channel":"stress","scale":1}],"options":{"solver":")" +
        solver + R"("}})";
    const auto p = PropertyProblem::from_json(spec, ".", {{"a", a}});
    auto result = evaluate_properties(well, p, true);
    REQUIRE(result.predictions[0][0] == Approx(-a.stress_(0, 0) / a.get_volume()));
    REQUIRE(result.predictions[0].isApprox(p.observations[0].targets));
    a.cell_.row(0) *= -1;
    REQUIRE_THROWS_WITH(PropertyProblem::from_json(spec, ".", {{"a", a}}),
                        Catch::Matchers::ContainsSubstring("positive cell volume"));
}

TEST_CASE("Unbounded zero-weight fit groups are report only", "[properties]")
{
    const std::string solver = GENERATE("convex", "subspace_cached");
    Potentials::PotMTP model("unitest/test-data/portable-mtp/les.mtp");
    model.train_init();
    PropertyProblem p;
    State s;
    s.id = "a";
    s.atoms = PropertyFitTest::geometry(1);
    p.states = {s};
    p.options.blocks = {"sr"};
    p.options.solver = solver;
    p.observations = {observation("energy", {quantity("a", "energy")})};
    auto &o = p.observations.front();
    const double initial = evaluate_properties(model, p).predictions.front()[0];
    o.targets[0] = initial + 1.;
    auto disabled = o;
    disabled.id = "disabled";
    disabled.scale = 1e-6;
    disabled.weight = 0;
    p.observations.push_back(disabled);
    auto result = fit_properties(model, p);
    REQUIRE(result.verified);
    REQUIRE(result.after.predictions.size() == 2);
    REQUIRE(result.after.predictions[0][0] == Approx(initial + 1.).margin(1e-6));
    p.observations[1].upper = initial + .25;
    p.observations[1].scale = 1.;
    result = fit_properties(model, p);
    REQUIRE(result.verified);
    REQUIRE(result.after.predictions[1][0] <= initial + .25 + p.options.tolerance);
}

TEST_CASE("An explicit empty movable list fixes every coordinate", "[properties]")
{
    Well well;
    for (bool empty : {true, false})
    {
        const std::string movable = empty ? R"(,"movable":[])" : "";
        auto p = PropertyProblem::from_json(
            R"({"schema_version":1,"states":[{"id":"a","relax":{"mode":"atoms")" + movable +
                R"(}}],"observations":[{"id":"x","unit":"Angstrom","target":[0],"scale":1,"components":[{"state":"a","quantity":"position","atom":1}]}]})",
            ".", {{"a", dimer()}});
        if (empty)
            p.options.max_relax_dofs = 1;
        const auto r = evaluate_properties(well, p, true);
        REQUIRE(r.predictions[0][0] == Approx(empty ? 5.3 : 5.15).margin(1e-7));
        if (empty)
            REQUIRE(r.jacobians[0].isZero());
    }
}

TEST_CASE("Subspace retains improvements below one trillionth of unit loss", "[properties]")
{
    const std::string solver = GENERATE("subspace", "subspace_cached");
    Potentials::PotMTP model("unitest/test-data/portable-mtp/les.mtp");
    model.train_init();
    PropertyProblem p;
    State s;
    s.id = "a";
    s.atoms = PropertyFitTest::geometry(1);
    p.states = {s};
    p.options.blocks = {"sr"};
    p.options.solver = solver;
    p.options.tolerance = 1e-10;
    p.observations = {observation("energy", {quantity("a", "energy")})};
    p.observations[0].targets[0] = evaluate_properties(model, p).predictions[0][0] + 5e-7;
    const auto r = fit_properties(model, p);
    REQUIRE(r.verified);
    REQUIRE(r.after.loss < r.before.loss * 1e-4);
}

TEST_CASE("Dense solver budgets component bounds before assembly", "[properties]")
{
    Potentials::PotMTP model("unitest/test-data/portable-mtp/les.mtp");
    model.train_init();
    PropertyProblem p;
    State s;
    s.id = "a";
    s.atoms = PropertyFitTest::geometry(1);
    p.states = {s};
    p.options.blocks = {"sr"};
    p.options.solver = "convex";
    p.options.memory_mib = 1;
    auto o = observation("bounds", {quantity("a", "energy")});
    o.lower = -1e9;
    o.upper = 1e9;
    p.observations = {o};
    REQUIRE(fit_properties(model, p).verified);
    o.components.resize(1500, o.components.front());
    o.targets.setZero(1500);
    p.observations = {o};
    REQUIRE_THROWS_WITH(fit_properties(model, p),
                        Catch::Matchers::ContainsSubstring("quadratic/subspace workspace"));
}
