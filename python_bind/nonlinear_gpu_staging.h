#pragma once

#include "train/gpu_validation_storage.h"
#include "train/hvp_fit.h"
#include "train/train_nonlinear_potential.h"
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <limits>

// The synchronous binding owns these snapshots before releasing the GIL.
// Caller-owned Python payloads and interpreter bookkeeping are outside the
// accounted C++ cap. Every extra C++ handle, snapshot and neighborhood backing
// below shares the trainer's existing host budget.
namespace PythonGpuTraining
{
namespace py = pybind11;
using Training::gpu_validation_checked_add;
using Training::gpu_validation_checked_mul;

inline std::string device_name(const GPSettings &settings)
{
    std::string device = settings["device"];
    if (device.empty())
        device = "cpu";
    std::transform(device.begin(), device.end(), device.begin(),
                   [](unsigned char c)
                   {
                       return static_cast<char>(std::tolower(c));
                   });
    return std::string(MLIPCore::GpuDirect::canonical_device(device));
}

inline void validate_frame(const Atoms &a, const Potentials::AnyPotential &pot,
                           bool restore_fitness)
{
    const size_t n = a.pos_.size();
    if (!n || n > size_t(std::numeric_limits<int>::max() / 6) || a.chemmap_.size() != n ||
        !a.cell_.allFinite() || a.have_ghost || a.nghost_ != 0 || !a.map_ghost_.empty() ||
        (a.nlocal_ != 0 && size_t(a.nlocal_) != n))
        throw py::value_error(
            "GPU Python training requires complete finite structures without ghosts");
    if (!a.is_nonperiodic() &&
        (!std::isfinite(a.cell_.determinant()) || std::abs(a.cell_.determinant()) <= 1e-14))
        throw py::value_error("GPU Python training requires a nonsingular periodic cell");
    for (const auto &p : a.pos_)
        if (!p.allFinite() || (!a.cartesian && !(p * a.cell_).allFinite()))
            throw py::value_error("GPU Python training requires finite Cartesian positions");
    for (int type : a.chemmap_)
        if (type < 0 || type >= pot.species_count)
            throw py::value_error("chemmap species index is outside the potential's species range");
    if (restore_fitness)
    {
        if (a.hvp_directions_.cols() > std::numeric_limits<int>::max())
            throw py::value_error("GPU Python HVP columns exceed integer range");
        a.validate_hvp();
        Training::validate_hessian_fit_label(a);
    }
    if ((a.has_energy() && !std::isfinite(a.energy_)) ||
        (a.has_stresses() && !a.stress_.allFinite()) || (a.has_forces() && a.forces_.size() != n))
        throw py::value_error("GPU Python EFS labels must have finite values and matching shapes");
    for (const auto &f : a.forces_)
        if (!f.allFinite())
            throw py::value_error("GPU Python force labels must be finite");
    if (!restore_fitness)
        return;
    double fitness = a.fitness;
    if (const auto it = a.global_attribs_d_.find("fitness"); it != a.global_attribs_d_.end())
        fitness = it->second;
    if (!std::isfinite(fitness) || fitness < 0.)
        throw py::value_error("GPU Python fitness must be finite and nonnegative");
    if (const auto it = a.local_attribs_d_.find("atomic_fitness"); it != a.local_attribs_d_.end())
    {
        if (size_t(it->second.size()) != n || !it->second.allFinite() ||
            (it->second.array() < 0.).any())
            throw py::value_error(
                "atomic_fitness must contain one finite nonnegative value per atom");
    }
    else
    {
        if (!a.atomic_fitness.empty() && a.atomic_fitness.size() != n)
            throw py::value_error("atomic_fitness count differs from atom count");
        for (double value : a.atomic_fitness)
            if (!std::isfinite(value) || value < 0.)
                throw py::value_error("atomic_fitness values must be finite and nonnegative");
    }
}

class Staging
{
    TrainNonlinear &trainer_;
    size_t workspace_, peak_ = 0;
    std::array<size_t, 3> atom_bytes_{};
    std::array<size_t, 2> neighbor_bytes_{};

  public:
    std::array<std::vector<Atoms>, 3> atoms;
    std::array<std::vector<Neighborhoods>, 2> neighbors;

    explicit Staging(TrainNonlinear &trainer, int parameters) : trainer_(trainer)
    {
        // Workflow rollback coefficients and the final caller gradient do not
        // overlap, but reserving both avoids reliance on allocator reuse.
        workspace_ = gpu_validation_checked_add(
            4096, gpu_validation_checked_mul(size_t(parameters), 2 * sizeof(double)));
        sync();
    }

    size_t owned_bytes() const
    {
        size_t bytes = workspace_;
        for (size_t n : atom_bytes_)
            bytes = gpu_validation_checked_add(bytes, n);
        for (size_t n : neighbor_bytes_)
            bytes = gpu_validation_checked_add(bytes, n);
        return bytes;
    }

    void approve(size_t bytes)
    {
        trainer_.SetGpuCurvatureExternalHostBytes(bytes);
        peak_ = std::max(peak_, bytes);
    }

    void sync()
    {
        approve(owned_bytes());
    }

    size_t peak_bytes() const
    {
        return peak_;
    }

    void snapshot(const std::array<py::object, 3> &inputs, const Potentials::AnyPotential &pot,
                  double hvp_weight, double hessian_weight)
    {
        std::array<std::vector<py::object>, 3> refs;
        size_t handles = 0;
        for (size_t role = 0; role < refs.size(); ++role)
        {
            auto &list = refs[role];
            for (py::handle item : py::reinterpret_borrow<py::iterable>(inputs[role]))
            {
                // Explicit growth accounts old+new backing before reserve.
                if (list.size() == list.capacity())
                {
                    const size_t capacity =
                        list.capacity() ? gpu_validation_checked_mul(list.capacity(), 2) : 8;
                    if (capacity > size_t(std::numeric_limits<int>::max()))
                        throw py::value_error("GPU Python dataset exceeds integer indexing");
                    const size_t fresh = gpu_validation_checked_mul(capacity, sizeof(py::object));
                    approve(gpu_validation_checked_add(owned_bytes(),
                                                       gpu_validation_checked_add(handles, fresh)));
                    const size_t old =
                        gpu_validation_checked_mul(list.capacity(), sizeof(py::object));
                    list.reserve(capacity);
                    handles = gpu_validation_checked_add(
                        handles - old,
                        gpu_validation_checked_mul(list.capacity(), sizeof(py::object)));
                    approve(gpu_validation_checked_add(owned_bytes(), handles));
                }
                // The public wrapper supplies a generator of bound _Atoms;
                // direct native callers may supply any iterable of _Atoms.
                (void)py::cast<const Atoms &>(item);
                list.emplace_back(py::reinterpret_borrow<py::object>(item));
            }
        }
        if (refs[0].empty())
            throw py::value_error("Nonlinear fitting requires training data");

        size_t pending = 0, outer = 0;
        for (size_t role = 0; role < refs.size(); ++role)
        {
            outer = gpu_validation_checked_add(
                outer, gpu_validation_checked_mul(refs[role].size(), sizeof(Atoms)));
            for (const auto &item : refs[role])
            {
                const auto &a = py::cast<const Atoms &>(item);
                validate_frame(a, pot, role != 2);
                if (role == 0 &&
                    !(a.has_energy() || a.has_forces() || a.has_stresses() ||
                      (hvp_weight > 0. && a.has_hvp()) || (hessian_weight > 0. && a.has_hessian())))
                    throw py::value_error(
                        "Every training structure needs an EFS or positively weighted curvature label");
                pending = gpu_validation_checked_add(
                    pending, Training::gpu_validation_atom_dynamic_bytes(a, true));
            }
        }
        const auto copy_peak = [&](size_t completed)
        {
            return gpu_validation_checked_add(
                workspace_,
                gpu_validation_checked_add(
                    handles, gpu_validation_checked_add(
                                 outer, gpu_validation_checked_add(completed, pending))));
        };
        approve(copy_peak(0)); // All three complete payloads before the first copy.
        for (size_t role = 0; role < refs.size(); ++role)
        {
            const size_t expected = gpu_validation_checked_mul(refs[role].size(), sizeof(Atoms));
            atoms[role].reserve(refs[role].size());
            atom_bytes_[role] = gpu_validation_checked_mul(atoms[role].capacity(), sizeof(Atoms));
            outer = gpu_validation_checked_add(outer - expected, atom_bytes_[role]);
            approve(copy_peak(0));
        }
        size_t completed = 0;
        for (size_t role = 0; role < refs.size(); ++role)
        {
            for (const auto &item : refs[role])
            {
                const auto &source = py::cast<const Atoms &>(item);
                const size_t expected = Training::gpu_validation_atom_dynamic_bytes(source, true);
                atoms[role].emplace_back(source);
                const size_t actual =
                    Training::gpu_validation_atom_dynamic_bytes(atoms[role].back());
                pending -= expected;
                completed = gpu_validation_checked_add(completed, actual);
                atom_bytes_[role] = gpu_validation_checked_add(atom_bytes_[role], actual);
                approve(copy_peak(completed));
            }
        }
        // Destroy handles under the GIL, before independent scientific work.
        for (auto &list : refs)
            std::vector<py::object>().swap(list);
        sync();
        for (size_t role = 0; role < atoms.size(); ++role)
        {
            for (auto &a : atoms[role])
            {
                if (role != 2)
                {
                    if (const auto it = a.local_attribs_d_.find("atomic_fitness");
                        it != a.local_attribs_d_.end())
                    {
                        const size_t old =
                            gpu_validation_checked_mul(a.atomic_fitness.capacity(), sizeof(double));
                        approve(gpu_validation_checked_add(
                            owned_bytes(),
                            gpu_validation_checked_mul(size_t(it->second.size()), sizeof(double))));
                        {
                            std::vector<double> fitness(it->second.data(),
                                                        it->second.data() + it->second.size());
                            const size_t fresh =
                                gpu_validation_checked_mul(fitness.capacity(), sizeof(double));
                            approve(gpu_validation_checked_add(owned_bytes(), fresh));
                            a.atomic_fitness.swap(fitness);
                            atom_bytes_[role] =
                                gpu_validation_checked_add(atom_bytes_[role] - old, fresh);
                        }
                        sync();
                    }
                    if (const auto it = a.global_attribs_d_.find("fitness");
                        it != a.global_attribs_d_.end())
                        a.fitness = it->second;
                }
                if (!a.cartesian)
                    a.to_cartesian();
            }
        }
    }

    void build_neighbors(double cutoff)
    {
        for (size_t role = 0; role < neighbors.size(); ++role)
        {
            auto &list = neighbors[role];
            approve(gpu_validation_checked_add(
                owned_bytes(),
                gpu_validation_checked_mul(atoms[role].size(), sizeof(Neighborhoods))));
            // Neighborhoods is not guaranteed noexcept-movable. Allocate the
            // final outer backing once to avoid deep-copying prior topology.
            list.reserve(atoms[role].size());
            neighbor_bytes_[role] =
                gpu_validation_checked_mul(list.capacity(), sizeof(Neighborhoods));
            sync();
            for (const auto &a : atoms[role])
            {
                const size_t bound = Neighborhoods::construction_memory_bound(
                    a, cutoff, trainer_.gpu_curvature_host_available_bytes());
                trainer_.PreflightGpuCurvatureHostWorkspace(bound);
                list.emplace_back(a, cutoff);
                neighbor_bytes_[role] = gpu_validation_checked_add(
                    neighbor_bytes_[role],
                    list.back().owned_memory_bytes() - sizeof(Neighborhoods));
                sync();
            }
        }
    }

    void release_role(size_t role)
    {
        std::vector<Atoms>().swap(atoms[role]);
        atom_bytes_[role] = 0;
        if (role < neighbors.size())
        {
            std::vector<Neighborhoods>().swap(neighbors[role]);
            neighbor_bytes_[role] = 0;
        }
        sync();
    }
};
} // namespace PythonGpuTraining
