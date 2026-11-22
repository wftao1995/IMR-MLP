#include "gpu-direct/gpu_mpi.h"
#include "pair_MLIP_gpu_direct.h"
#include "fix_MLIP_precision.h"
#include "model/family_model.h"
#include "mlip_model_mpi.h"
#include "mlip_restart.h"

#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <sstream>
#include <string>

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "modify.h"
#include "mpi.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "npair.h"
#include "nbin.h"
#include "nstencil.h"
#include "update.h"
#include "utils.h"

using namespace LAMMPS_NS;
using MLIPCore::GpuDirect::MTPNeighborMode;

namespace
{

bool is_option_key(const char *arg)
{
    return std::strcmp(arg, "neighbor_mode") == 0 || std::strcmp(arg, "device") == 0 ||
           std::strcmp(arg, "precision") == 0 || std::strcmp(arg, "force_kernel") == 0 ||
           std::strcmp(arg, "deterministic") == 0 ||
           std::strcmp(arg, "model_specialization") == 0 || std::strcmp(arg, "basic_tile") == 0 ||
           std::strcmp(arg, "neighbor_lanes") == 0 || std::strcmp(arg, "basic_lanes") == 0 ||
           std::strcmp(arg, "propagate_threads") == 0 || std::strcmp(arg, "block_neigh") == 0 ||
           std::strcmp(arg, "block_basic") == 0 || std::strcmp(arg, "block_times") == 0 ||
           std::strcmp(arg, "gpu_id") == 0 || std::strcmp(arg, "centers_per_chunk") == 0 ||
           std::strcmp(arg, "memory_budget_mib") == 0 ||
           std::strcmp(arg, "chunk_size") == 0 || std::strcmp(arg, "chunck_size") == 0;
}

} // namespace

PairMLIPGpuDirect::PairMLIPGpuDirect(LAMMPS *lmp) : Pair(lmp)
{
    restartinfo = 1;
    manybody_flag = 1;
    // Hybrid reads sub-style virial capabilities before loading coefficients.
    no_virial_fdotr_compute = 1;
    single_enable = 0;
    allocated = 0;
    centroidstressflag = CENTROID_NOTAVAIL;
}

PairMLIPGpuDirect::~PairMLIPGpuDirect()
{
    if (copymode)
    {
        return;
    }
    precision_guard(false);
    if (allocated)
    {
        deallocate();
    }
    destroy_core();
}

void PairMLIPGpuDirect::destroy_core()
{
    family_.reset();
    if (p_cpu_buffers != nullptr)
    {
        MLIPCore::destroy_mlip_buffer(p_cpu_buffers);
        p_cpu_buffers = nullptr;
    }
    if (p_mlip != nullptr)
    {
        MLIPCore::destroy_mlip(p_mlip);
        p_mlip = nullptr;
    }
    delete p_gpu;
    p_gpu = nullptr;
    gpu_initialized = false;
    gpu_stats_logged = false;
}

void PairMLIPGpuDirect::settings(int narg, char **arg)
{
    try
    {
        if (metadata_arguments_.defer(narg, arg, narg > 0 && is_option_key(arg[0])))
            return;
    }
    catch (const std::exception &e)
    {
        error->one(FLERR, e.what());
    }
    if (narg == 0)
    {
        error->all(FLERR, "Incorrect pair_style mlip/gpudirect arguments");
    }
    if (std::strlen(arg[0]) >= sizeof(MLIPpot_filename))
    {
        error->all(FLERR, "MLIP settings file name too long");
    }

    destroy_core();
    gpu_precision = MLIPCore::GpuDirect::MTPGpuPrecision::FP64;
    force_kernel = MLIPCore::GpuDirect::MTPGpuForceKernel::Auto;
    deterministic_reduction = false;
    specialize_model = false;
    neighbor_mode = logged_mode = MTPNeighborMode::Host;
    centers_per_chunk = 0;
    memory_budget_bytes = 0;

    std::string model_text;
    MLIPCore::Family::Model family_model;
    int iarg = 1;
    while (iarg < narg && !is_option_key(arg[iarg]))
        ++iarg;
    try
    {
        if (pending_restart_model_text_.empty())
            model_text = MLIPCore::read_model_text_mpi(world, arg[0], true);
        else
        {
            model_text = std::move(pending_restart_model_text_);
            pending_restart_model_text_.clear();
        }
        MTPMetadata::Header header;
        if (MLIPCore::Family::is_gpm(model_text))
        {
            MLIPCore::collective_try(world,
                                     [&]
                                     {
                                         family_model = MLIPCore::Family::load(model_text);
                                     });
            header.species_count = family_model.root->species_count;
            bool named = family_model.elements.size() == std::size_t(header.species_count);
            for (const auto &name : family_model.elements)
                named = named && !name.empty();
            if (named)
                header.tag.set_elements(family_model.elements, header.species_count);
        }
        else
        {
            std::istringstream header_input(model_text);
            header = MTPMetadata::read_header(header_input);
        }
        spmap.assign(static_cast<std::size_t>(iarg), -1);
        metadata_arguments_.load(narg, arg, iarg, spmap.data(), spmap.size(), false, true, &header);
    }
    catch (const std::exception &e)
    {
        error->one(FLERR, e.what());
    }

    for (; iarg < narg; ++iarg)
    {
        if (iarg + 1 >= narg)
        {
            error->all(FLERR, "Missing value for mlip/gpudirect option");
        }
        const char *key = arg[iarg++];
        if (std::strcmp(key, "neighbor_mode") == 0)
        {
            const std::string_view mode(arg[iarg]);
            if (mode == "host")
                neighbor_mode = MTPNeighborMode::Host;
            else if (mode == "auto")
                neighbor_mode = MTPNeighborMode::Auto;
            else if (mode == "resident")
                neighbor_mode = MTPNeighborMode::Resident;
            else if (mode == "tiled")
                neighbor_mode = MTPNeighborMode::Tiled;
            else
                error->all(FLERR,
                           "mlip/gpudirect neighbor_mode must be host, auto, resident or tiled");
        }
        else if (std::strcmp(key, "device") == 0)
        {
            std::string_view requested = arg[iarg];
            if (requested == "0")
                requested = "cpu";
            if (requested == "1")
                requested = MLIPCore::GpuDirect::MTPGpuDirect::backend_name();
            requested = MLIPCore::GpuDirect::canonical_device(requested);
            if (!MLIPCore::GpuDirect::valid_device(requested))
            {
                error->all(FLERR, "mlip/gpudirect device must be cpu, cuda, hip, or dcu");
            }
            if (requested != "cpu" &&
                requested != MLIPCore::GpuDirect::MTPGpuDirect::backend_name())
            {
                error->all(FLERR, "mlip/gpudirect device does not match the compiled backend");
            }
            use_gpu = requested != "cpu";
        }
        else if (std::strcmp(key, "precision") == 0)
        {
            if (!MLIPCore::GpuDirect::parse_precision(arg[iarg], &gpu_precision))
            {
                error->all(
                    FLERR,
                    "mlip/gpudirect precision must be fp64, mixed, mixed-aggressive, mixed-compute, or fp32");
            }
        }
        else if (std::strcmp(key, "force_kernel") == 0)
        {
            if (!MLIPCore::GpuDirect::parse_force_kernel(arg[iarg], &force_kernel))
            {
                error->all(
                    FLERR,
                    "mlip/gpudirect force_kernel must be auto, basic-tile, or center-neighbors");
            }
        }
        else if (std::strcmp(key, "model_specialization") == 0)
        {
            if (std::strcmp(arg[iarg], "yes") == 0)
                specialize_model = true;
            else if (std::strcmp(arg[iarg], "no") == 0)
                specialize_model = false;
            else
                error->all(FLERR, "mlip/gpudirect model_specialization must be yes or no");
        }
        else if (std::strcmp(key, "deterministic") == 0)
        {
            if (std::strcmp(arg[iarg], "yes") == 0 || std::strcmp(arg[iarg], "true") == 0 ||
                std::strcmp(arg[iarg], "1") == 0)
            {
                deterministic_reduction = true;
            }
            else if (std::strcmp(arg[iarg], "no") == 0 || std::strcmp(arg[iarg], "false") == 0 ||
                     std::strcmp(arg[iarg], "0") == 0)
            {
                deterministic_reduction = false;
            }
            else
            {
                error->all(FLERR, "mlip/gpudirect deterministic must be yes or no");
            }
        }
        else if (std::strcmp(key, "gpu_id") == 0)
        {
            if (std::strcmp(arg[iarg], "auto") == 0)
            {
                gpu_id = -1;
            }
            else
            {
                gpu_id = utils::inumeric(FLERR, arg[iarg], false, lmp);
                if (gpu_id < 0)
                {
                    error->all(FLERR, "mlip/gpudirect gpu_id must be auto or non-negative");
                }
            }
        }
        else if (std::strcmp(key, "basic_tile") == 0)
        {
            basic_tile = utils::inumeric(FLERR, arg[iarg], false, lmp);
        }
        else if (std::strcmp(key, "neighbor_lanes") == 0 || std::strcmp(key, "block_neigh") == 0)
        {
            neighbor_lanes = utils::inumeric(FLERR, arg[iarg], false, lmp);
        }
        else if (std::strcmp(key, "basic_lanes") == 0 || std::strcmp(key, "block_basic") == 0)
        {
            basic_lanes = utils::inumeric(FLERR, arg[iarg], false, lmp);
        }
        else if (std::strcmp(key, "propagate_threads") == 0 || std::strcmp(key, "block_times") == 0)
        {
            propagate_threads = utils::inumeric(FLERR, arg[iarg], false, lmp);
        }
        else if (std::strcmp(key, "centers_per_chunk") == 0 ||
                 std::strcmp(key, "chunk_size") == 0 || std::strcmp(key, "chunck_size") == 0)
        {
            centers_per_chunk = utils::inumeric(FLERR, arg[iarg], false, lmp);
            if (centers_per_chunk < 0)
                error->all(FLERR, "mlip/gpudirect centers_per_chunk must be nonnegative");
        }
        else if (std::strcmp(key, "memory_budget_mib") == 0)
        {
            try
            {
                const std::string value(arg[iarg]);
                if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
                    throw std::invalid_argument("invalid budget");
                const auto mib = std::stoull(value);
                if (mib > (std::numeric_limits<std::size_t>::max() >> 20))
                    throw std::out_of_range("budget overflow");
                memory_budget_bytes = static_cast<std::size_t>(mib) << 20;
            }
            catch (const std::exception &)
            {
                error->all(
                    FLERR,
                    "mlip/gpudirect memory_budget_mib must be a nonnegative integer that fits size_t");
            }
        }
        else
        {
            error->all(FLERR, "Unknown mlip/gpudirect option");
        }
    }

    if (basic_tile <= 0 || neighbor_lanes <= 0 || basic_lanes <= 0 || propagate_threads <= 0)
    {
        error->all(FLERR, "mlip/gpudirect tuning parameters must be positive");
    }
    if ((propagate_threads & (propagate_threads - 1)) != 0)
    {
        error->all(FLERR, "mlip/gpudirect propagate_threads must be a power of two");
    }
    if (!use_gpu && (centers_per_chunk || memory_budget_bytes))
        error->all(FLERR, "mlip/gpudirect chunking and GPU memory budgets require a GPU device");
    if (!use_gpu && gpu_precision != MLIPCore::GpuDirect::MTPGpuPrecision::FP64)
    {
        error->all(FLERR, "mlip/gpudirect reduced precision requires a GPU device");
    }
    if (!use_gpu && deterministic_reduction)
    {
        error->all(FLERR, "mlip/gpudirect deterministic yes requires a GPU device");
    }
    if (!use_gpu && specialize_model)
        error->all(FLERR, "mlip/gpudirect model_specialization requires a GPU device");
    if (!use_gpu && force_kernel != MLIPCore::GpuDirect::MTPGpuForceKernel::Auto)
    {
        error->all(FLERR, "mlip/gpudirect force_kernel tuning requires a GPU device");
    }
    if (deterministic_reduction &&
        force_kernel == MLIPCore::GpuDirect::MTPGpuForceKernel::CenterNeighbors)
    {
        error->all(FLERR, "mlip/gpudirect center-neighbors is unavailable with deterministic yes");
    }

    std::strcpy(MLIPpot_filename, arg[0]);
    try
    {
        MLIPCore::collective_try(
            world,
            [&]
            {
                if (family_model.root)
                {
                    cutoff = family_model.root->cutoff;
                    if (!family_model.root->mtp || family_model.root->long_range.kernel !=
                                                       MLIPCore::Family::LongRange::Kernel::None)
                        family_ = std::make_unique<MLIPCore::Family::Adapter>(
                            lmp, std::move(family_model));
                    else
                    {
                        p_mlip = family_model.root->mtp.release();
                        p_mlip->type_mapping = spmap;
                    }
                }
                else
                    p_mlip =
                        MLIPCore::setup_from_text(model_text, spmap.data(), &cutoff, spmap.size());
                if (!use_gpu && !family_ && p_mlip->site_model == MLIPCore::mlip::MODEL_LINEAR)
                {
                    p_mlip->alpha_scalar_moments = MLIPCore::compact_linear_mapping(
                        p_mlip->alpha_moment_mapping, p_mlip->moment_coeffs,
                        p_mlip->alpha_scalar_moments, p_mlip->alpha_moments_count);
                    p_cpu_buffers = MLIPCore::create_mlip_buffer(p_mlip);
                }
            });
    }
    catch (const std::exception &e)
    {
        error->all(FLERR, e.what());
    }
    if (family_ && specialize_model)
        error->all(FLERR, "mlip/gpudirect model_specialization requires an individual MTP");
    if (family_ && gpu_precision != MLIPCore::GpuDirect::MTPGpuPrecision::FP64 &&
        deterministic_reduction)
        error->all(
            FLERR,
            "deterministic reduced precision is supported for individual short-range heads only");
    if (family_ && gpu_precision == MLIPCore::GpuDirect::MTPGpuPrecision::MixedAggressive)
        error->all(FLERR, "mixed-aggressive supports classic MTP only");
    if (!use_gpu && !family_ && p_mlip->site_model != MLIPCore::mlip::MODEL_LINEAR)
    {
        error->all(FLERR, "mlip/gpudirect nonlinear MTP-M models require a GPU device");
    }
    if (use_gpu)
    {
        std::string gpu_error;
        try
        {
            MLIPCore::collective_try(
                world,
                [&]
                {
                    if (!family_)
                        p_gpu = new MLIPCore::GpuDirect::MTPGpuDirect();
                    int device_count = 0;
                    if (!MLIPCore::GpuDirect::MTPGpuDirect::available_device_count(&device_count,
                                                                                   &gpu_error) ||
                        device_count <= 0)
                        throw std::runtime_error(gpu_error.empty()
                                                     ? "No GPU device is visible to mlip/gpudirect"
                                                     : gpu_error);
                });
        }
        catch (const std::exception &e)
        {
            error->all(FLERR, e.what());
        }
        try
        {
            if (!MLIPCore::GpuDirect::select_mpi_device(world, gpu_id, &selected_gpu_id,
                                                        &gpu_error))
                throw std::runtime_error(gpu_error);
        }
        catch (const std::exception &e)
        {
            error->one(FLERR, e.what());
        }
        try
        {
            MLIPCore::collective_try(
                world,
                [&]
                {
                    if (family_)
                    {
                        MLIPCore::Family::GpuOptions options;
                        options.precision = gpu_precision;
                        options.device = selected_gpu_id;
                        options.centers_per_chunk = centers_per_chunk;
                        options.memory_budget_bytes = memory_budget_bytes;
                        options.force_kernel = force_kernel;
                        options.deterministic = deterministic_reduction;
                        options.basic_tile = basic_tile;
                        options.neighbor_lanes = neighbor_lanes;
                        options.basic_lanes = basic_lanes;
                        options.propagate_threads = propagate_threads;
                        family_->gpu_options(options);
                        return;
                    }
                    if (!p_gpu->set_device(selected_gpu_id, &gpu_error))
                        throw std::runtime_error(gpu_error);
                    MLIPCore::GpuDirect::MTPGpuInitializationOptions options;
                    options.precision = gpu_precision;
                    options.memory_budget_bytes = memory_budget_bytes;
                    options.specialize_model = specialize_model;
                    options.lammps_single_head = true;
                    if (!p_gpu->initialize_from_mlip(*p_mlip, options, &gpu_error))
                        throw std::runtime_error(gpu_error);
                });
        }
        catch (const std::exception &e)
        {
            error->all(FLERR, e.what());
        }
        gpu_initialized = true;
        if (comm->me == 0)
        {
            const auto mode = MLIPCore::GpuDirect::precision_name(gpu_precision);
            const auto policy = MLIPCore::GpuDirect::precision_description(gpu_precision);
            if (screen)
                fprintf(screen, "mlip/gpudirect precision=%s %s\n", mode, policy);
            if (logfile)
                fprintf(logfile, "mlip/gpudirect precision=%s %s\n", mode, policy);
            if (p_mlip && p_mlip->site_model != MLIPCore::mlip::MODEL_LINEAR)
            {
                MLIPCore::GpuDirect::MTPGpuDeviceInfo info;
                std::string query_error;
                if (MLIPCore::GpuDirect::MTPGpuDirect::device_info(selected_gpu_id, &info,
                                                                   &query_error))
                {
                    std::ostringstream message;
                    message << "MTP-M device " << info.architecture << " identity " << info.identity
                            << " name " << info.name << "\n";
                    utils::logmesg(lmp, message.str());
                }
            }
        }
        if (comm->me == 0 && !family_)
        {
            const auto stats = p_gpu->potential_stats();
            std::ostringstream message;
            message << "mlip/gpudirect " << MLIPCore::GpuDirect::MTPGpuDirect::backend_name()
                    << " device " << selected_gpu_id << ", precision "
                    << MLIPCore::GpuDirect::precision_name(stats.precision)
                    << ", moment element bytes " << stats.moment_element_bytes
                    << ", adjoint element bytes " << stats.adjoint_element_bytes
                    << ", resident potential bytes " << stats.potential_bytes
                    << ", deterministic reduction " << (deterministic_reduction ? "yes" : "no")
                    << ", force kernel " << MLIPCore::GpuDirect::force_kernel_name(force_kernel)
                    << ", folded reverse entries " << stats.folded_reverse_entries
                    << ", AOT graph matched " << (stats.aot_graph_matched ? "yes" : "no") << "\n";
            utils::logmesg(lmp, message.str());
        }
    }
    restart_model_text_ = std::move(model_text);
    restart_arguments_.assign(arg, arg + narg);
    metadata_arguments_.loaded = true;
}

void PairMLIPGpuDirect::write_restart(FILE *file)
{
    if (comm->me != 0)
        return;
    try
    {
        MLIPCore::RestartState state;
        state.filename = MLIPpot_filename;
        state.model_text = restart_model_text_;
        state.arguments = restart_arguments_;
        MLIPCore::write_restart_state(file, state);
    }
    catch (const std::exception &e)
    {
        error->one(FLERR, e.what());
    }
}

void PairMLIPGpuDirect::read_restart(FILE *file)
{
    try
    {
        auto state = MLIPCore::read_restart_state(file, world);
        pending_restart_model_text_ = std::move(state.model_text);
        std::vector<char *> arguments;
        for (auto &argument : state.arguments)
            arguments.push_back(argument.data());
        metadata_arguments_ = MTPMetadata::PairArguments{};
        settings(static_cast<int>(arguments.size()), arguments.data());
        if (!allocated)
            allocate();
    }
    catch (const std::exception &e)
    {
        error->one(FLERR, e.what());
    }
}

void PairMLIPGpuDirect::coeff(int narg, char **arg)
{
    try
    {
        auto arguments = metadata_arguments_.coefficients(narg, arg, atom->ntypes);
        if (!arguments.empty())
        {
            std::vector<char *> pointers;
            for (auto &value : arguments)
                pointers.push_back(value.data());
            settings(static_cast<int>(pointers.size()), pointers.data());
        }
        metadata_arguments_.validate(atom->ntypes);
    }
    catch (const std::exception &e)
    {
        error->one(FLERR, e.what());
    }
    if (!allocated)
    {
        allocate();
    }
}

void PairMLIPGpuDirect::setup()
{
    if (neighbor_mode == MTPNeighborMode::Host)
        MLIPCore::Family::validate_neighbor_list(lmp, list);
}

void PairMLIPGpuDirect::init_style()
{
    try
    {
        metadata_arguments_.validate(atom->ntypes);
    }
    catch (const std::exception &e)
    {
        error->all(FLERR, e.what());
    }
    MLIPCore::Family::validate_environment(lmp);
    if (p_mlip == nullptr && !family_)
    {
        error->all(FLERR, "Pair style mlip/gpudirect potential is not initialized");
    }
    if (static_cast<std::size_t>(atom->ntypes) >= spmap.size())
        error->all(FLERR, "mlip/gpudirect is missing atom type mappings");
    for (int type = 1; type <= atom->ntypes; ++type)
    {
        if (spmap[type] < 0 ||
            spmap[type] >= (family_ ? family_->model().root->species_count : p_mlip->species_count))
        {
            error->all(FLERR, "mlip/gpudirect is missing a valid species mapping");
        }
    }
    if (!allocated)
    {
        allocate();
    }

    neighbor_cutoff = cutoff;
    const bool fp32 = gpu_precision == MLIPCore::GpuDirect::MTPGpuPrecision::FP32;
    if (fp32)
        refresh_fp32_envelope(true);
    precision_guard(fp32);
    cutoffsq = neighbor_cutoff * neighbor_cutoff;
    const int n = atom->ntypes;
    for (int i = 1; i <= n; ++i)
    {
        for (int j = 1; j <= n; ++j)
        {
            cutsq[i][j] = cutoffsq;
        }
    }

    inited = true;
    if (neighbor_mode != MTPNeighborMode::Host)
    {
        if (!use_gpu || family_ || !p_mlip ||
            (gpu_precision != MLIPCore::GpuDirect::MTPGpuPrecision::FP64 &&
             gpu_precision != MLIPCore::GpuDirect::MTPGpuPrecision::Mixed) ||
            atom->molecular || force->pair != this)
            error->all(
                FLERR,
                "Device neighbor lists require a direct 3D atomic short-range MTP or MTP-M, fp64 or mixed; use neighbor_mode host");
        const char *verify = std::getenv("GPML_VERIFY_DEVICE_NEIGHBORS");
        verify_device_neighbors = verify && std::strcmp(verify, "1") == 0;
    }
    if (neighbor_mode == MTPNeighborMode::Host || verify_device_neighbors)
        neighbor->add_request(this, NeighConst::REQ_FULL);
}

void PairMLIPGpuDirect::allocate()
{
    const int n = atom->ntypes;
    memory->create(cutsq, n + 1, n + 1, "pair:cutsq");
    memory->create(setflag, n + 1, n + 1, "pair:setflag");
    for (int i = 1; i <= n; ++i)
    {
        for (int j = 1; j <= n; ++j)
        {
            setflag[i][j] = 1;
        }
    }
    allocated = 1;
}

void PairMLIPGpuDirect::deallocate()
{
    if (allocated)
    {
        memory->destroy(cutsq);
        memory->destroy(setflag);
    }
    allocated = 0;
}

void PairMLIPGpuDirect::compute(int eflag, int vflag)
try
{
    check_fp32_geometry();
    if (eflag || vflag)
    {
        ev_setup(eflag, vflag);
    }
    else
    {
        eflag = vflag = eflag_global = eflag_atom = vflag_global = vflag_atom = vflag_fdotr = 0;
    }

    if (family_)
    {
        compute_family();
        return;
    }
    double en = 0.0;
    double direct_virial[6] = {};
    double *p_site_en = nullptr;
    double **p_site_virial = nullptr;
    if (eflag_atom)
    {
        p_site_en = &eatom[0];
    }
    if (vflag_atom)
    {
        p_site_virial = vatom;
    }

    if (!use_gpu)
    {
        MLIPCore::compute(p_mlip, p_cpu_buffers, list->ilist, list->numneigh, list->inum,
                          atom->type, atom->x, list->firstneigh, &en, p_site_en, p_site_virial,
                          atom->f, vflag_global ? direct_virial : nullptr);
    }
    else
    {
        if (!gpu_initialized || p_gpu == nullptr)
        {
            error->one(FLERR, "Pair style mlip/gpudirect GPU context is not initialized");
        }
        MLIPCore::GpuDirect::MTPGpuComputeRequest req;
        req.neighbor_mode = neighbor_mode;
        if (neighbor_mode == MTPNeighborMode::Host || verify_device_neighbors)
        {
            req.ilist = list->ilist;
            req.numneigh = list->numneigh;
            req.firstneigh = list->firstneigh;
        }
        req.inum = neighbor_mode == MTPNeighborMode::Host ? list->inum : atom->nlocal;
        // init_one sets the same pair cutoff for every mapped type pair.
        req.neighbor_cutoff_sq = neighbor->cutneighsq[1][1];
        req.neighbor_box_lo = neighbor->bboxlo;
        req.neighbor_box_hi = neighbor->bboxhi;
        req.neighbor_bin_width =
            neighbor->binsizeflag ? neighbor->binsize_user : 0.5 * neighbor->cutneighmax;
        req.nlocal = atom->nlocal;
        req.ntotal = atom->nlocal + atom->nghost;
        req.type = atom->type;
        req.x = atom->x;
        req.force = atom->f;
        req.total_energy = &en;
        req.site_energy = p_site_en;
        req.site_virial = p_site_virial;
        req.global_virial = vflag_global ? direct_virial : nullptr;
        req.inference_only = true;
        req.discard_terminal_moments = true;
        req.centers_per_chunk = centers_per_chunk;
        req.memory_budget_bytes = memory_budget_bytes;
        req.neighbor_index_mask = NEIGHMASK;
        req.accumulate_force = true;
        req.reuse_topology = neighbor->ago != 0 && neighbor->lastcall == last_neighbor_build;
        last_neighbor_build = neighbor->lastcall;
        req.compute_global_energy = eflag_global != 0;
        req.compute_site_energy = eflag_atom != 0;
        req.deterministic_reduction = deterministic_reduction;
        req.force_kernel = force_kernel;
        req.basic_tile = basic_tile;
        req.neighbor_lanes = neighbor_lanes;
        req.basic_lanes = basic_lanes;
        req.propagate_threads = propagate_threads;

        std::string gpu_error;
        if (!p_gpu->compute_lammps(req, &gpu_error))
        {
            error->one(FLERR, gpu_error.c_str());
        }
        if (neighbor_mode != MTPNeighborMode::Host)
        {
            const auto stats = p_gpu->runtime_stats();
            const bool last_step = update->whichflag == 1 && !update->setupflag &&
                                   update->ntimestep == update->laststep;
            if (logged_mode != stats.neighbor_mode || !gpu_stats_logged || last_step)
            {
                logged_mode = stats.neighbor_mode;
                MLIPCore::GpuDirect::MTPGpuDeviceInfo info;
                std::string detail;
                if (!MLIPCore::GpuDirect::MTPGpuDirect::device_info(selected_gpu_id, &info,
                                                                    &detail))
                    error->one(FLERR, detail);
                std::ostringstream line;
                line << "mlip/gpudirect rank " << comm->me << " device neighbors "
                     << (logged_mode == MTPNeighborMode::Resident ? "resident" : "tiled")
                     << (neighbor_mode == MTPNeighborMode::Auto ? " (capacity selection)"
                                                                : " (explicit)")
                     << " edges " << stats.neighbor_edges << " chunk "
                     << stats.last_centers_per_chunk << " local " << atom->nlocal << " ghost "
                     << atom->nghost << " build seconds " << stats.neighbor_build_seconds
                     << " builds " << stats.neighbor_builds << " peak tracked bytes "
                     << stats.neighbor_peak_bytes << " device " << info.identity << "\n";
                if (comm->me == 0)
                    utils::logmesg(lmp, line.str());
                else
                    fputs(line.str().c_str(), stderr);
            }
        }
        if (!gpu_stats_logged)
        {
            gpu_stats_logged = true;
            if (comm->me == 0)
            {
                const auto stats = p_gpu->memory_stats();
                const auto runtime = p_gpu->runtime_stats();
                std::ostringstream message;
                message << "mlip/gpudirect allocated GPU bytes: total "
                        << stats.tracked_device_bytes << ", moment " << stats.moment_workspace_bytes
                        << ", adjoint " << stats.adjoint_workspace_bytes << ", input "
                        << stats.input_bytes << ", output " << stats.output_bytes << ", topology "
                        << stats.topology_bytes << ", neural cache " << stats.neural_cache_bytes
                        << ", conversion " << stats.conversion_buffer_bytes << ", parameter copies "
                        << stats.parameter_copy_bytes << "; uploads: topology "
                        << runtime.topology_uploads << "/" << runtime.topology_upload_bytes
                        << " bytes, types " << runtime.type_uploads << "/"
                        << runtime.type_upload_bytes << " bytes, coordinates "
                        << runtime.coordinate_uploads << "/" << runtime.coordinate_upload_bytes
                        << " bytes; force launches: basic-tile "
                        << runtime.basic_tile_force_launches << ", center-neighbors "
                        << runtime.center_neighbors_force_launches << "; centers/chunk "
                        << runtime.last_centers_per_chunk << ", chunks " << runtime.last_chunk_count
                        << ", output bytes " << runtime.output_download_bytes
                        << "; AOT launches: graph " << runtime.aot_graph_launches << ", angular "
                        << runtime.angular_force_launches << ", warp "
                        << runtime.aot_warp_force_launches << ", basic "
                        << runtime.aot_basic_launches << ", transposed "
                        << runtime.aot_transpose_launches << ", overlay "
                        << runtime.aot_overlay_launches << ", radial-direct "
                        << runtime.radial_direct_launches << "\n";
                if (runtime.mtpm_graph_calls)
                {
                    constexpr const char *heads[] = {"linear", "q2", "fs", "n1", "n2", "li"};
                    constexpr const char *li_paths[] = {"generic", "li_aot", "li_fused",
                                                        "li_compact"};
                    const char *executor =
                        runtime.mtpm_classic_li &&
                                gpu_precision == MLIPCore::GpuDirect::MTPGpuPrecision::Mixed
                            ? "classic_mixed"
                            : (runtime.mtpm_reduced ? "reduced" : "fp64");
                    message << "MTP-M head " << heads[runtime.mtpm_head_type] << " executor "
                            << executor << " graph " << runtime.mtpm_graph_calls << " projection "
                            << runtime.mtpm_projection_calls << " head_calls "
                            << runtime.mtpm_head_calls << " specialized "
                            << runtime.mtpm_specialized_calls << " strategy "
                            << (runtime.mtpm_classic_li          ? li_paths[runtime.mtpm_classic_li]
                                : runtime.mtpm_network_calls     ? "network_fused"
                                : runtime.mtpm_fused_calls       ? "fused"
                                : runtime.mtpm_specialized_calls ? "materialized"
                                                                 : "generic")
                            << "\n";
                }
                utils::logmesg(lmp, message.str());
            }
        }
        if (p_mlip && p_mlip->site_model != MLIPCore::mlip::MODEL_LINEAR && comm->me == 0 &&
            update->whichflag == 1 && !update->setupflag && update->ntimestep == update->laststep)
        {
            const auto stats = p_gpu->runtime_stats();
            std::ostringstream message;
            message << "MTP-M run-end step " << update->ntimestep << " graph "
                    << stats.mtpm_graph_calls << " projection " << stats.mtpm_projection_calls
                    << " head_calls " << stats.mtpm_head_calls << " specialized "
                    << stats.mtpm_specialized_calls << "\n";
            utils::logmesg(lmp, message.str());
        }
    }

    if (eflag_global)
    {
        eng_vdwl += en;
    }
    if (vflag_global)
        for (int k = 0; k < 6; ++k)
            virial[k] += direct_virial[k];
    if (vflag_fdotr)
    {
        virial_fdotr_compute();
    }
}
catch (const std::exception &e)
{
    // Force evaluation is rank-local; a barrier here can strand the other ranks
    // in reverse communication after a device or allocation failure.
    error->one(FLERR, e.what());
}

double PairMLIPGpuDirect::init_one(int, int)
{
    return neighbor_cutoff > 0 ? neighbor_cutoff : cutoff;
}

void PairMLIPGpuDirect::check_fp32_geometry()
{
    if (gpu_precision != MLIPCore::GpuDirect::MTPGpuPrecision::FP32)
        return;
    int invalid = 0;
    for (int i = 0; i < atom->nlocal + atom->nghost; ++i)
        for (int d = 0; d < 3; ++d)
            invalid |=
                !std::isfinite(atom->x[i][d]) || std::abs(atom->x[i][d]) > fp32_coordinate_envelope;
    int any = 0;
    MPI_Allreduce(&invalid, &any, 1, MPI_INT, MPI_MAX, world);
    if (any)
        error->all(
            FLERR,
            "FP32 coordinates exceeded the neighbor coverage envelope; reinitialize the pair and rebuild neighbors or use mixed-compute");
}

void PairMLIPGpuDirect::precision_guard(bool enable)
{
    if (!enable)
    {
        if (!precision_guard_id.empty() && modify && modify->get_fix_by_id(precision_guard_id))
            modify->delete_fix(precision_guard_id);
        precision_guard_id.clear();
        return;
    }
    if (precision_guard_id.empty())
        precision_guard_id =
            "mlip_precision_" + std::to_string(reinterpret_cast<std::uintptr_t>(this));
    auto *fix = modify->get_fix_by_id(precision_guard_id);
    if (!fix)
        fix = modify->add_fix(precision_guard_id + " all mlip/precision/guard");
    static_cast<FixMLIPPrecision *>(fix)->owner = this;
}

bool PairMLIPGpuDirect::refresh_fp32_envelope(bool initial)
{
    if (gpu_precision != MLIPCore::GpuDirect::MTPGpuPrecision::FP32)
        return false;
    double bound = 1.;
    // Use current box parameters: triclinic bounding arrays can still describe
    // the preceding step before Domain::reset_box(), and are unset for orthogonal boxes.
    for (int corner = 0; corner < 8; ++corner)
    {
        const int x = corner & 1, y = (corner >> 1) & 1, z = (corner >> 2) & 1;
        const double c[] = {domain->boxlo[0] + x * (domain->boxhi[0] - domain->boxlo[0]) +
                                (domain->triclinic ? y * domain->xy + z * domain->xz : 0.),
                            domain->boxlo[1] + y * (domain->boxhi[1] - domain->boxlo[1]) +
                                (domain->triclinic ? z * domain->yz : 0.),
                            domain->boxlo[2] + z * (domain->boxhi[2] - domain->boxlo[2])};
        for (double v : c)
            bound = std::isfinite(v) ? std::max(bound, std::abs(v))
                                     : std::numeric_limits<double>::infinity();
    }
    for (int i = 0; i < atom->nlocal; ++i)
        for (int d = 0; d < 3; ++d)
        {
            const double v = atom->x[i][d];
            bound = std::isfinite(v) ? std::max(bound, std::abs(v))
                                     : std::numeric_limits<double>::infinity();
        }
    double global = 0.;
    MPI_Allreduce(&bound, &global, 1, MPI_DOUBLE, MPI_MAX, world);
    global += 2 * cutoff + neighbor->skin;
    if (!std::isfinite(global))
        error->all(FLERR, "FP32 coordinate/cutoff envelope is not representable");
    if (!initial && global <= .5 * fp32_coordinate_envelope)
        return false;
    int exponent = 0;
    std::frexp(global, &exponent);
    const double envelope = std::ldexp(1., exponent + 1);
    const double expanded = std::nextafter(cutoff + 128 * std::numeric_limits<float>::epsilon() *
                                                        std::max(cutoff, envelope),
                                           std::numeric_limits<double>::infinity());
    if (!std::isfinite(float(envelope)) || !std::isfinite(float(expanded * expanded)))
        error->all(FLERR, "FP32 coordinate/cutoff envelope is not representable");
    if (!initial && (force->pair != this ||
                     (neighbor->style != Neighbor::NSQ && neighbor->style != Neighbor::BIN)))
        error->all(
            FLERR,
            "FP32 dynamic neighbor coverage requires a direct pair and nsq or bin neighbors; reinitialize before this coordinate change");
    fp32_coordinate_envelope = envelope;
    neighbor_cutoff = expanded;
    cutoffsq = expanded * expanded;
    if (initial)
        return true;
    cutforce = expanded;
    const double search = expanded + neighbor->skin, square = search * search;
    neighbor->cutneighmin = neighbor->cutneighmax = search;
    neighbor->cutneighmaxsq = square;
    for (int i = 1; i <= atom->ntypes; ++i)
    {
        neighbor->cuttype[i] = search;
        neighbor->cuttypesq[i] = square;
        for (int j = 1; j <= atom->ntypes; ++j)
        {
            cutsq[i][j] = cutoffsq;
            neighbor->cutneighsq[i][j] = square;
            neighbor->cutneighghostsq[i][j] = square;
        }
    }
    // Public NPair/NBin/NStencil refresh hooks update their cached cutoff data.
    // The fix refreshes communication before exchange and bins before building.
    for (int i = 0; i < neighbor->nlist; ++i)
        if (auto *pair = neighbor->lists[i]->np)
        {
            pair->copy_neighbor_info();
            if (pair->nb)
                pair->nb->copy_neighbor_info();
            if (pair->ns)
                pair->ns->copy_neighbor_info();
        }
    if (comm->me == 0)
        utils::logmesg(lmp,
                       "mlip/gpudirect: expanded FP32 coverage envelope; rebuilding neighbors\n");
    return true;
}

void PairMLIPGpuDirect::compute_family()
{
    MLIPCore::Family::Request request;
    request.energy = eflag_global;
    request.site_energy = eflag_atom;
    request.virial = vflag_global;
    request.site_virial = vflag_atom;
    request.charges = family_->charge_requested();
    request.latents = family_->latent_requested();
    const auto &out = family_->compute(list, spmap.data(), request, 1,
                                       MLIPCore::Cpu::DerivativeMode::Auto, {});
    if (use_gpu && !gpu_stats_logged)
    {
        gpu_stats_logged = true;
        if (comm->me == 0)
        {
            const auto m = family_->gpu_memory_stats();
            std::ostringstream message;
            message << "mlip/gpudirect family GPU bytes: total " << m.total << ", parameters "
                    << m.parameters << ", parameter copies " << m.parameter_copies << ", moment "
                    << m.moments << ", adjoint " << m.adjoints << ", neural cache " << m.caches
                    << ", geometry " << m.geometry << ", topology " << m.topology
                    << ", output/conversion " << m.outputs << ", composite " << m.composite
                    << ", long-range " << m.long_range << "\n";
            utils::logmesg(lmp, message.str());
        }
    }
    if (eflag_global)
        eng_vdwl += out.energy;
    if (vflag_global)
        for (int d = 0; d < 6; ++d)
            virial[d] += out.virial[d];
    for (int i = 0; i < atom->nlocal + atom->nghost; ++i)
    {
        for (int d = 0; d < 3; ++d)
            atom->f[i][d] += out.forces[3 * i + d];
        if (eflag_atom)
            eatom[i] += out.site_energy[i];
        if (vflag_atom)
            for (int d = 0; d < 6; ++d)
                vatom[i][d] += out.site_virial[6 * i + d];
    }
}

void *PairMLIPGpuDirect::extract(const char *name, int &dimension)
{
    dimension = 0;
    return std::strcmp(name, "mlip_standalone") == 0 ? family_.get() : nullptr;
}
