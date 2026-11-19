#pragma once

#include "potentials/potential.h"
#include <functional>
#include <array>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace Training::Properties
{
// Dimensional exponents in eV, Angstrom and radians. Stored values are canonical.
struct Dimension
{
    int energy = 0, length = 0, angle = 0;
    bool operator==(const Dimension &) const = default;
};

struct Expression
{
    enum Kind
    {
        Constant,
        Quantity,
        Sum,
        Ratio,
        Maximum,
        Minimum
    } kind = Constant;

    double constant = 0;
    Dimension dimension;
    std::string state, quantity;
    int atom = -1, component = 0;
    std::vector<double> coefficients;
    std::vector<Expression> children;
};

struct State
{
    std::string id, mode = "fixed";
    Atoms atoms;
    bool relax_atoms = true;
    double pressure = 0, tolerance = 1e-7, step = 1e-4;
    int iterations = 1000;
    // Parameter-independent linear constraints on Cartesian atomic coordinates.
    Eigen::MatrixXd constraint_matrix;
    Eigen::VectorXd constraint_target;
    std::vector<int> movable;
    // JSON presence distinguishes all atoms (omitted) from no atoms ([]).
    bool movable_specified = false;

    bool restricts_motion() const
    {
        return movable_specified || !movable.empty();
    }

    bool fixed_geometry() const
    {
        // Explicit equations still need the initial-geometry feasibility check.
        return mode == "fixed" || (mode == "atoms" && movable_specified && movable.empty() &&
                                   !constraint_matrix.size());
    }

    // Internal MPI metadata; nonowners retain no atomic arrays. Not JSON fields.
    int global_atoms = 0, owner_rank = -1;
    // Root-owned, rereadable input index. MPI transfers the referenced frame to
    // its owner, never an unbounded collection of input frames.
    std::string source_file, source_format;
    int source_frame = 0;
    std::uint64_t source_identity = 0;

    int atom_count() const
    {
        return global_atoms ? global_atoms : atoms.size();
    }
};

struct Observation
{
    struct EfsBlock
    {
        std::string state, channel;
        int begin = 0, count = 0, atoms = 0;
        int local_target = -1;
    };

    std::string id, role = "fit", unit;
    std::vector<Expression> components;
    std::vector<EfsBlock> efs_blocks;
    Eigen::VectorXd targets;
    // Remote compact EFS groups retain labels only for their owned states.
    int global_components = 0;

    int size() const
    {
        return global_components ? global_components : targets.size();
    }

    double target(int index) const;
    double scale = 1, weight = 1, unit_factor = 1;
    std::optional<double> lower, upper, rmse_max, relative_increase;
    Expression component(int index) const;

    const Expression &component(int index, Expression &scratch) const
    {
        if (efs_blocks.empty())
            return components.at(index);
        scratch = component(index);
        return scratch;
    }

    template <class F> void visit_dependencies(F &&visit) const
    {
        for (const auto &e : components)
            visit(e);
        for (const auto &block : efs_blocks)
            visit(component(block.begin));
    }
};

struct Options
{
    std::string solver = "auto", device = "cpu";
    std::vector<std::string> blocks, groups;
    double regularization = 1e-8, tolerance = 1e-7, trust_radius = .1;
    int iterations = 200, retries = 12, max_relax_dofs = 1024;
    std::size_t memory_mib = 1024;
    std::string cache_mode = "auto", cache_directory;
    // Zero selects min(256 MiB, memory_mib / 4), independently on each rank.
    std::size_t cache_mib = 0;
    int threads = 1;
};

struct PropertyProblem
{
    std::vector<State> states;
    std::vector<Observation> observations;
    Options options;
    // Internal nonowning view. The source problem must outlive all evaluations.
    // Publicly constructed problems continue to own their states vector.
    const std::vector<State> *borrowed_states = nullptr;
    // Root-owned file frames frozen for regular training. Other ranks keep their local states.
    std::shared_ptr<const std::map<size_t, Atoms>> training_frames;

    const std::vector<State> &state_list() const
    {
        return borrowed_states ? *borrowed_states : states;
    }

    PropertyProblem observation_view() const
    {
        PropertyProblem view;
        view.borrowed_states = &state_list();
        view.options = options;
        view.training_frames = training_frames;
        return view;
    }

    // Paths are resolved against base_directory; supplied states use their IDs.
    static PropertyProblem from_json(const std::string &json,
                                     const std::string &base_directory = ".",
                                     const std::map<std::string, Atoms> &supplied = {});
    void validate() const;
};

struct Evaluation
{
    std::vector<Eigen::VectorXd> predictions;
    std::vector<Eigen::MatrixXd> jacobians; // Rows are components; columns are packed parameters.
    std::vector<Atoms> geometries;
    std::vector<std::string> state_status;
    std::vector<double> stationarity;
    double loss = 0;
    // Global sums and counts, never averages of rank-local RMSEs.
    Eigen::VectorXd squared_errors, component_counts;
    std::map<std::string, double> execution;
};

struct PropertyRowMoments
{
    std::vector<Eigen::MatrixXd> gram;
    std::vector<Eigen::VectorXd> diagonal, rhs;
};

struct PropertyAffineStatistics
{
    // Unscaled selected-parameter derivatives of half the group squared error.
    std::vector<Eigen::VectorXd> residual_gradients;
    std::vector<Eigen::VectorXd> component_gradients;
};

struct FitResult
{
    Evaluation before, after;
    bool converged = false, feasible = false, verified = false;
    std::string solver, status, stopping_reason;
    int iterations = 0;
    double maximum_violation = 0, optimality = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> frozen_rmse_limits;
    // Observed feasible improvements: seconds, regularized objective, data loss,
    // maximum normalized violation. Timings include initialization/cache build.
    std::vector<std::array<double, 4>> progress;
};

// Reduced quadratic convention: x^T h x + 2 b^T x + c.
struct ReducedQuadratic
{
    Eigen::MatrixXd h;
    Eigen::VectorXd b;
    double c = 0;
};

struct ReducedSolution
{
    Eigen::VectorXd best, terminal;
    int iterations = 0;
};

using ReducedPropertyOptimizer = std::function<ReducedSolution(
    const ReducedQuadratic &, const std::vector<ReducedQuadratic> &, int, double)>;

// Each call owns a fresh evaluation context. No geometry/label mutation leaks out.
Evaluation evaluate_properties(Potentials::AnyPotential &, const PropertyProblem &,
                               bool gradients = false, bool include_test = true);

// One parameter point: shared forward states and true reverse-mode pullbacks.
// The model and problem must outlive this object and remain unchanged.
class PropertyEvaluation
{
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int remote_id_ = -1;
    Eigen::VectorXd apply_vjp(const std::vector<Eigen::VectorXd> &cotangents);
    void prepare_affine_projection(const Eigen::VectorXd &scales,
                                   const Eigen::MatrixXd &projection);

  public:
    PropertyEvaluation(Potentials::AnyPotential &, const PropertyProblem &,
                       bool include_test = true, bool retain_geometry = true);
    ~PropertyEvaluation();
    PropertyEvaluation(PropertyEvaluation &&) noexcept;
    const Evaluation &result() const;
    Eigen::VectorXd vjp(const std::vector<Eigen::VectorXd> &cotangents);
    Eigen::VectorXd loss_gradient();
    // Session-local exact affine operator. The returned vector is the weighted
    // column squared norm used by the fitter; rows remain on their owning rank.
    Eigen::VectorXd prepare_affine_cache(const std::vector<int> &parameters);
    void affine_predict(const Eigen::VectorXd &parameter_delta);
    PropertyAffineStatistics affine_statistics(const Eigen::VectorXd &parameter_delta,
                                               const std::vector<int> &component_pairs = {},
                                               const Eigen::MatrixXd &penalties = {});
    PropertyRowMoments affine_moments(const Eigen::VectorXd &scales,
                                      const Eigen::MatrixXd &projection);
    // The reduced fitter consumes one globally summed Gram at a time. The
    // borrowed matrix is valid only until the callback returns.
    void visit_affine_grams(const Eigen::VectorXd &scales, const Eigen::MatrixXd &projection,
                            const std::function<void(size_t, const Eigen::MatrixXd &)> &consume);
    // Borrowed row, valid only in the callback. No complete Jacobian is retained.
    void visit_rows(const std::vector<int> &parameters,
                    const std::function<void(size_t, int, const Eigen::VectorXd &)> &consume,
                    double retained_bytes = 0);
    // Sum local complete rows before communication. Cross-state rows are
    // assembled before their outer product, preserving their cross terms.
    PropertyRowMoments row_moments(const std::vector<int> &parameters,
                                   const Eigen::VectorXd &scales,
                                   const Eigen::MatrixXd &projection = {}, bool diagonal = false,
                                   int only_group = -1);
    std::vector<Eigen::VectorXd> jvp(const std::vector<int> &parameters,
                                     const Eigen::VectorXd &direction);
};

// Cotangents refer to the canonical (unweighted) component predictions.
Eigen::VectorXd property_vjp(Potentials::AnyPotential &, const PropertyProblem &,
                             const std::vector<Eigen::VectorXd> &cotangents);

struct AffinePropertyRows
{
    std::vector<int> parameter_indices;
    std::vector<Eigen::MatrixXd> rows;
    std::vector<Eigen::VectorXd> offsets;
};

// Returns exact affine rows only for model-advertised blocks and fixed affine expressions.
AffinePropertyRows property_affine_rows(Potentials::AnyPotential &, const PropertyProblem &,
                                        const std::vector<std::string> &blocks);
FitResult fit_properties(Potentials::AnyPotential &, const PropertyProblem &,
                         const std::string &output = "");
FitResult fit_properties(Potentials::AnyPotential &, const PropertyProblem &, const std::string &,
                         const ReducedPropertyOptimizer &reduced_optimizer);
std::string evaluation_json(const PropertyProblem &, const Evaluation &);
std::string result_json(const PropertyProblem &, const FitResult &);
bool affine_expression(const Expression &, const PropertyProblem &);
} // namespace Training::Properties
