#pragma once

#include "base/neighborhood.h"
#include "base/structures.h"
#include "potentials/potential_mtp.h"
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <locale>
#include <ostream>
#include <stdexcept>
#include <streambuf>
#include <typeinfo>
#include <vector>

namespace Training
{
namespace gpu_validation_fingerprint_detail
{

// Internal cache identity, not a cryptographic digest. Feed explicit scalar
// values rather than object representations: padding, capacity and scratch
// storage must not make equivalent validation inputs differ.
class Hash
{
    std::uint64_t first_ = 0x243f6a8885a308d3ULL;
    std::uint64_t second_ = 0x13198a2e03707344ULL;
    std::uint64_t words_ = 0;

    static std::uint64_t avalanche(std::uint64_t value)
    {
        value ^= value >> 30;
        value *= 0xbf58476d1ce4e5b9ULL;
        value ^= value >> 27;
        value *= 0x94d049bb133111ebULL;
        return value ^ (value >> 31);
    }

  public:
    void word(std::uint64_t value)
    {
        first_ = std::rotl(first_ ^ (value * 0x9e3779b185ebca87ULL), 27) * 0xc2b2ae3d27d4eb4fULL +
                 0x165667b19e3779f9ULL;
        second_ = std::rotl(second_ + (value ^ 0x85ebca77c2b2ae63ULL), 31) * 0x9ddfea08eb382d69ULL;
        ++words_;
    }

    void real(double value)
    {
        word(std::bit_cast<std::uint64_t>(value));
    }

    void integers(const std::vector<int> &values)
    {
        word(values.size());
        for (int value : values)
            word(static_cast<std::uint64_t>(value));
    }

    void reals(const std::vector<double> &values)
    {
        word(values.size());
        for (double value : values)
            real(value);
    }

    template <class Vector> void vectors3(const std::vector<Vector> &values)
    {
        word(values.size());
        for (const auto &value : values)
            for (int axis = 0; axis < 3; ++axis)
                real(value[axis]);
    }

    template <class Derived> void matrix(const Eigen::MatrixBase<Derived> &values)
    {
        word(static_cast<std::uint64_t>(values.rows()));
        word(static_cast<std::uint64_t>(values.cols()));
        for (Eigen::Index row = 0; row < values.rows(); ++row)
            for (Eigen::Index col = 0; col < values.cols(); ++col)
                real(values(row, col));
    }

    std::array<std::uint64_t, 2> finish() const
    {
        return {avalanche(first_ ^ words_), avalanche(second_ ^ (words_ * 0x9e3779b185ebca87ULL))};
    }
};

// Configurable cutoff/shift implementations keep some formula parameters
// private. Their const serializers expose only a few scalar/type lines. Hash
// those lines directly, with no string or whole-model serialization buffer.
class FormulaBuffer final : public std::streambuf
{
    Hash &hash_;
    std::size_t bytes_ = 0;

    void append(char value)
    {
        if (bytes_ == 4096)
            throw std::length_error("GPU validation radial formula descriptor is too large");
        hash_.word(static_cast<unsigned char>(value));
        ++bytes_;
    }

    int_type overflow(int_type value) override
    {
        if (!traits_type::eq_int_type(value, traits_type::eof()))
            append(traits_type::to_char_type(value));
        return traits_type::not_eof(value);
    }

    std::streamsize xsputn(const char *data, std::streamsize count) override
    {
        for (std::streamsize i = 0; i < count; ++i)
            append(data[i]);
        return count;
    }

  public:
    explicit FormulaBuffer(Hash &hash) : hash_(hash) {}

    std::size_t size() const
    {
        return bytes_;
    }
};

template <class Formula> void formula(Hash &hash, const Formula &value)
{
    hash.word(static_cast<std::uint64_t>(value.type()));
    hash.real(value.min_value());
    hash.real(value.max_value());
    FormulaBuffer buffer(hash);
    std::ostream stream(&buffer);
    stream.imbue(std::locale::classic());
    stream.precision(std::numeric_limits<double>::max_digits10);
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    value.SaveToStream(stream);
    hash.word(buffer.size());
}

inline void radial_basis(Hash &hash, const AnyBasis &basis, int expected_size)
{
    if (basis.basis_size != expected_size)
        throw std::invalid_argument(
            "GPU validation radial basis size changed; reinitialize the trainer");
    const BasisType type = basis_name_to_code(basis.name);
    hash.word(static_cast<std::uint64_t>(type));
    hash.word(static_cast<std::uint64_t>(basis.basis_size));
    hash.real(basis.min_val);
    hash.real(basis.max_val);
    hash.real(basis.scaling);
    switch (type)
    {
    case RB_Chebyshev:
    case RB_ChebyCos:
        break;
    case RB_ChebyshevPoly4:
    {
        const auto *typed = dynamic_cast<const RBasis_ChebyshevPoly4 *>(&basis);
        if (!typed)
            throw std::invalid_argument("Invalid GPU validation ChebyshevPoly4 basis");
        hash.real(typed->b);
        break;
    }
    case RB_ChebyshevPoly5:
    {
        const auto *typed = dynamic_cast<const RBasis_ChebyshevPoly5 *>(&basis);
        if (!typed)
            throw std::invalid_argument("Invalid GPU validation ChebyshevPoly5 basis");
        hash.real(typed->b);
        break;
    }
    case RB_PolyB:
    {
        const auto *typed = dynamic_cast<const RBasis_PolyB *>(&basis);
        if (!typed)
            throw std::invalid_argument("Invalid GPU validation PolyB basis");
        hash.matrix(typed->coeffs);
        hash.reals(typed->invNalpha);
        break;
    }
    case RB_PolyBCos:
    {
        const auto *typed = dynamic_cast<const RBasis_PolyBCos *>(&basis);
        if (!typed)
            throw std::invalid_argument("Invalid GPU validation PolyBCos basis");
        hash.matrix(typed->coeffs);
        hash.reals(typed->invNalpha);
        break;
    }
    case RB_ChebyshevConfigurable:
    {
        const auto *typed = dynamic_cast<const RBasis_ChebyshevConfigurable *>(&basis);
        if (!typed)
            throw std::invalid_argument("Invalid GPU validation configurable basis");
        hash.word(static_cast<std::uint64_t>(typed->basis_function_type()));
        formula(hash, typed->cutoff_function());
        formula(hash, typed->shift_function());
        break;
    }
    default:
        throw std::invalid_argument("Unsupported GPU validation radial basis");
    }
}

} // namespace gpu_validation_fingerprint_detail

// Mirror the immutable ordinary-MTP definition uploaded by MTPGpuEvaluator.
// Trainable coefficient values, basis evaluation scratch and unrelated model
// metadata are excluded. Raw mapping arrays must belong to this initialized
// model, as required by the adapter; validate their count relationships before
// reading them. No pointer identity is included, so equivalent model copies
// have the same definition fingerprint.
inline std::array<std::uint64_t, 2>
gpu_validation_model_fingerprint(const Potentials::PotMTP &model)
{
    if (typeid(model) != typeid(Potentials::PotMTP) || !model.inited() || model.radial_mode != 0 ||
        model.species_count <= 0 || model.rb_size <= 0 || model.radial_func_count <= 0 ||
        model.alpha_moments_count <= 0 || model.alpha_index_basic_count <= 0 ||
        model.alpha_index_times_count < 0 || model.alpha_scalar_moments <= 0 ||
        !model.alpha_moment_mapping ||
        model.alpha_index_basic.rows() != model.alpha_index_basic_count ||
        model.alpha_index_basic.cols() != 4 ||
        model.alpha_index_times.rows() != model.alpha_index_times_count ||
        (model.alpha_index_times_count && model.alpha_index_times.cols() != 4))
        throw std::invalid_argument(
            "GPU validation requires an initialized ordinary MTP definition");
    std::uint64_t radial_count = 1;
    for (int factor :
         {model.species_count, model.species_count, model.radial_func_count, model.rb_size})
    {
        if (radial_count > std::uint64_t(std::numeric_limits<int>::max()) / std::uint64_t(factor))
            throw std::length_error("GPU validation model layout exceeds integer indexing");
        radial_count *= std::uint64_t(factor);
    }
    if (radial_count != std::uint64_t(model.radial_coeff_size) ||
        radial_count + std::uint64_t(model.species_count) +
                std::uint64_t(model.alpha_scalar_moments) !=
            std::uint64_t(model.reg_coeff_size))
        throw std::invalid_argument(
            "GPU validation model coefficient layout changed; reinitialize the trainer");

    gpu_validation_fingerprint_detail::Hash hash;
    hash.word(0x4750554d54500001ULL);
    for (int value :
         {model.species_count, model.alpha_moments_count, model.alpha_index_basic_count,
          model.alpha_index_times_count, model.alpha_scalar_moments, model.radial_func_count,
          model.rb_size, model.max_mu, model.max_alpha_index_basic, model.radial_coeff_size})
        hash.word(static_cast<std::uint64_t>(value));
    hash.real(model.cutoff);
    hash.matrix(model.alpha_index_basic);
    hash.matrix(model.alpha_index_times);
    for (int i = 0; i < model.alpha_scalar_moments; ++i)
        hash.word(static_cast<std::uint64_t>(model.alpha_moment_mapping[i]));
    hash.word(model.nu_arr_list != nullptr);
    if (model.nu_arr_list)
        for (int i = 0; i < model.alpha_index_basic_count; ++i)
            hash.word(static_cast<std::uint64_t>(model.nu_arr_list[i]));
    hash.word(model.radial_basis_split);
    if (model.radial_basis_split)
    {
        const auto count = std::uint64_t(model.species_count) * std::uint64_t(model.species_count);
        if (model.p_radical_basis_pair.size() != count)
            throw std::invalid_argument("GPU validation ordered-pair radial basis count changed");
        hash.word(count);
        for (const auto *basis : model.p_radical_basis_pair)
        {
            if (!basis)
                throw std::invalid_argument("GPU validation radial basis is null");
            gpu_validation_fingerprint_detail::radial_basis(hash, *basis, model.rb_size);
        }
    }
    else
    {
        if (!model.p_radical_basis)
            throw std::invalid_argument("GPU validation radial basis is null");
        gpu_validation_fingerprint_detail::radial_basis(hash, *model.p_radical_basis,
                                                        model.rb_size);
    }
    return hash.finish();
}

// The caller validates shapes, initialized neighborhood center types and
// capabilities before using this identity. Arrays are visited independently,
// so mismatched data/neighborhood or per-site array lengths cannot cause an
// out-of-range access here. Settings/model identity and owned-memory budgets
// belong to the caller; unrelated Atoms metadata and builder scratch are not
// consumed by ordinary-MTP EFS/HVP validation and are deliberately omitted.
inline std::array<std::uint64_t, 2>
gpu_validation_fingerprint(const std::vector<Atoms> &atoms,
                           const std::vector<Neighborhoods> &neighbors)
{
    gpu_validation_fingerprint_detail::Hash hash;
    hash.word(0x47505556414c0001ULL); // domain and format version
    hash.word(atoms.size());
    for (const auto &atom : atoms)
    {
        hash.word(0x41544f4dULL);
        hash.matrix(atom.cell_);
        hash.vectors3(atom.pos_);
        hash.integers(atom.chemmap_);
        for (bool periodic : atom.pbc_)
            hash.word(periodic);
        hash.word(atom.cartesian);
        hash.word(atom.have_ghost);
        hash.word(static_cast<std::uint64_t>(atom.nlocal_));
        hash.word(static_cast<std::uint64_t>(atom.nghost_));
        hash.integers(atom.map_ghost_);

        hash.word(atom.has_forces());
        hash.vectors3(atom.forces_);
        hash.word(atom.have_energy);
        if (atom.have_energy)
            hash.real(atom.energy_);
        hash.word(atom.have_stress);
        if (atom.have_stress)
            hash.matrix(atom.stress_);
        hash.matrix(atom.hvp_directions_);
        hash.matrix(atom.hvp_targets_);
        hash.real(atom.fitness);
        hash.word(atom.have_hessian);
        if (atom.have_hessian)
            hash.matrix(atom.hessian_);
    }

    hash.word(0x4e45494748424f52ULL);
    hash.word(neighbors.size());
    for (const auto &structure : neighbors)
    {
        const int sites = structure.size();
        hash.word(static_cast<std::uint64_t>(sites));
        for (int center = 0; center < sites; ++center)
        {
            const auto &site = structure[center];
            hash.word(static_cast<std::uint64_t>(center));
            hash.word(static_cast<std::uint64_t>(site.nbhcount_));
            hash.word(static_cast<std::uint64_t>(site.centertype));
            hash.integers(site.indices_);
            hash.integers(site.chemmap_);
            hash.vectors3(site.pos_);
            hash.reals(site.distances_);
        }
    }
    return hash.finish();
}

} // namespace Training
