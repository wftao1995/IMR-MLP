#pragma once

#if __has_include("../cpu/mtp_cpu.h")
#include "../cpu/mtp_cpu.h"
#else
#include "mtp_cpu.h"
#endif
#include <array>
#include <memory>
#include <string>
#include <vector>

namespace MLIPCore::Family
{

enum class Kind
{
    MTP,
    Sum,
    Scale,
    ZBL
};

struct LongRange
{
    enum class Kernel
    {
        None,
        Coulomb,
        SOG
    } kernel = Kernel::None;
    int channels = 0, parity = 1;
    double sigma = 1., dl = 2., taper = .1;
    bool smooth = true, include_zero = true, remove_self = false;
    bool recurrence = true, cache = true;
    std::vector<double> species, moments, weights, log_bandwidths;
};

// Only the loader mutates these records. Executors borrow a const Model;
// no IMR-MLP, Eigen, LAMMPS, or MPI object crosses this boundary.
struct Node
{
    Kind kind = Kind::MTP;
    std::string id, type;
    int species_count = 0;
    double cutoff = 0.;
    Cpu::Model mtp;
    LongRange long_range;
    std::vector<std::unique_ptr<Node>> children;
    std::vector<double> atomic_numbers;
    std::vector<std::array<double, 2>> boundaries;
    bool minimum_distance = false;
    double r0 = 0., r1 = 0.;
};

struct Model
{
    std::unique_ptr<Node> root;
    std::vector<std::string> elements;
    std::string fingerprint;
};

bool is_gpm(const std::string &bytes);
std::string read_bytes(const char *filename);
Model load(const std::string &bytes);
// Exact equality only: head coefficients may differ, radial/moment programs may not.
bool same_moment_graph(const mlip &, const mlip &);
std::size_t model_bytes(const Model &);

} // namespace MLIPCore::Family
