// Count application C++ allocations after capacities and topology have settled.
// This probe is separate from timed LAMMPS runs. Driver C++ allocations are
// reported separately; malloc inside a driver is outside this probe's scope.
#include "model/family_cpu.h"
#ifdef IMRMLP_GPU
#include "model/family_gpu.h"
#endif
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <map>
#include <new>
#include <numeric>
#include <cmath>
#include <cstring>
#ifdef __unix__
#include <sys/resource.h>
#include <dlfcn.h>
#endif

namespace
{
std::atomic<bool> recording{false};
std::atomic<std::size_t> allocations{0}, bytes{0};
std::atomic<std::size_t> runtime_allocations{0}, runtime_bytes{0};

bool accelerator_runtime(const void *caller)
{
#ifdef __unix__
    Dl_info info{};
    if (!dladdr(caller, &info) || !info.dli_fname)
        return false;
    const char *name = std::strrchr(info.dli_fname, '/');
    name = name ? name + 1 : info.dli_fname;
    // DTK's HIP implementation allocates command objects on every launch and
    // transfer. Attribute only a direct caller in a known accelerator DSO;
    // unknown callers, libstdc++, and application code remain in the gate.
    for (const char *library :
         {"libgalaxyhip.so", "libamdhip64.so", "libhsa-runtime64.so", "libcudart.so", "libcuda.so"})
    {
        const auto length = std::strlen(library);
        if (!std::strncmp(name, library, length) && (name[length] == '\0' || name[length] == '.'))
            return true;
    }
#endif
    return false;
}

void note(std::size_t n, const void *caller)
{
    if (recording.load(std::memory_order_relaxed))
    {
        if (accelerator_runtime(caller))
        {
            ++runtime_allocations;
            runtime_bytes += n;
        }
        else
        {
            ++allocations;
            bytes += n;
        }
    }
}

void *allocate(std::size_t n, const void *caller)
{
    void *p = std::malloc(n ? n : 1);
    if (!p)
        throw std::bad_alloc();
    note(n, caller);
    return p;
}

void *allocate_aligned(std::size_t n, std::align_val_t alignment, const void *caller)
{
    auto a = static_cast<std::size_t>(alignment);
    if (n > SIZE_MAX - a)
        throw std::bad_alloc();
    void *p = std::aligned_alloc(a, ((n ? n : 1) + a - 1) / a * a);
    if (!p)
        throw std::bad_alloc();
    note(n, caller);
    return p;
}
}
#if defined(__GNUC__) || defined(__clang__)
#define ALLOCATION_CALLER __builtin_extract_return_addr(__builtin_return_address(0))
#else
#define ALLOCATION_CALLER nullptr
#endif
void *operator new(std::size_t n)
{
    return allocate(n, ALLOCATION_CALLER);
}

void *operator new[](std::size_t n)
{
    return allocate(n, ALLOCATION_CALLER);
}

void operator delete(void *p) noexcept
{
    std::free(p);
}

void operator delete[](void *p) noexcept
{
    std::free(p);
}

void operator delete(void *p, std::size_t) noexcept
{
    std::free(p);
}

void operator delete[](void *p, std::size_t) noexcept
{
    std::free(p);
}

void *operator new(std::size_t n, std::align_val_t alignment)
{
    return allocate_aligned(n, alignment, ALLOCATION_CALLER);
}

void *operator new[](std::size_t n, std::align_val_t alignment)
{
    return allocate_aligned(n, alignment, ALLOCATION_CALLER);
}

void operator delete(void *p, std::align_val_t) noexcept
{
    std::free(p);
}

void operator delete[](void *p, std::align_val_t) noexcept
{
    std::free(p);
}

void operator delete(void *p, std::size_t, std::align_val_t) noexcept
{
    std::free(p);
}

void operator delete[](void *p, std::size_t, std::align_val_t) noexcept
{
    std::free(p);
}

int main(int argc, char **argv)
{
    namespace F = MLIPCore::Family;
    try
    {
        if (argc < 3 || argc > 8 || (argc == 8 && std::string(argv[7]) != "--check-requests"))
            throw std::runtime_error(
                "Usage: family_allocations cpu|gpu MODEL.gpm [THREADS [FCC_CELLS [BUDGET_MIB [CALLS [--check-requests]]]]]");
        auto model = F::load(F::read_bytes(argv[2]));
        const int cells = argc > 4 ? std::stoi(argv[4]) : 0,
                  calls_count = argc > 6 ? std::stoi(argv[6]) : 10;
        if (cells < 0 || cells > 64 || calls_count < 1)
            throw std::runtime_error("Invalid probe size or call count");
        const int owned = cells ? 4 * cells * cells * cells : 8;
        const double length = cells ? 4.05 * cells : 12.;
        std::vector<std::array<double, 3>> positions;
        std::vector<int> types;
        std::vector<long long> tags;
        if (!cells)
            for (int i = 0; i < owned; ++i)
            {
                positions.push_back(
                    {2. + 3. * (i & 1), 2. + 3. * ((i >> 1) & 1), 2. + 3. * ((i >> 2) & 1)});
                types.push_back(i % model.root->species_count);
                tags.push_back(i + 1);
            }
        std::vector<std::vector<int>> lists(owned);
        if (cells)
        {
            const int side = 2 * cells;
            std::map<std::array<int, 3>, int> indices;
            std::vector<std::array<int, 3>> lattice;
            for (int x = 0; x < side; ++x)
                for (int y = 0; y < side; ++y)
                    for (int z = 0; z < side; ++z)
                        if ((x + y + z) % 2 == 0)
                        {
                            const int i = positions.size();
                            indices[{x, y, z}] = i;
                            lattice.push_back({x, y, z});
                            positions.push_back({2.025 * x, 2.025 * y, 2.025 * z});
                            types.push_back(i % model.root->species_count);
                            tags.push_back(i + 1);
                        }
            const int radius = std::ceil(model.root->cutoff / 2.025);
            for (int i = 0; i < owned; ++i)
                for (int x = -radius; x <= radius; ++x)
                    for (int y = -radius; y <= radius; ++y)
                        for (int z = -radius; z <= radius; ++z)
                        {
                            const double squared = 2.025 * 2.025 * (x * x + y * y + z * z);
                            if ((x + y + z) % 2 || squared == 0. ||
                                squared >= model.root->cutoff * model.root->cutoff)
                                continue;
                            const std::array<int, 3> key{lattice[i][0] + x, lattice[i][1] + y,
                                                         lattice[i][2] + z};
                            auto found = indices.find(key);
                            int j;
                            if (found != indices.end())
                                j = found->second;
                            else
                            {
                                std::array<int, 3> wrapped;
                                for (int d = 0; d < 3; ++d)
                                    wrapped[d] = (key[d] % side + side) % side;
                                const int source = indices.at(wrapped);
                                j = positions.size();
                                indices[key] = j;
                                positions.push_back(
                                    {2.025 * key[0], 2.025 * key[1], 2.025 * key[2]});
                                types.push_back(types[source]);
                                tags.push_back(source + 1);
                            }
                            lists[i].push_back(j);
                        }
        }
        else
            for (int i = 0; i < owned; ++i)
                for (int j = 0; j < owned; ++j)
                    for (int x = -1; x <= 1; ++x)
                        for (int y = -1; y <= 1; ++y)
                            for (int z = -1; z <= 1; ++z)
                            {
                                const std::array<double, 3> r{positions[j][0] + 12 * x,
                                                              positions[j][1] + 12 * y,
                                                              positions[j][2] + 12 * z};
                                double squared = 0;
                                for (int a = 0; a < 3; ++a)
                                    squared += (r[a] - positions[i][a]) * (r[a] - positions[i][a]);
                                if (squared == 0. ||
                                    squared >= model.root->cutoff * model.root->cutoff)
                                    continue;
                                lists[i].push_back(static_cast<int>(positions.size()));
                                positions.push_back(r);
                                types.push_back(types[j]);
                                tags.push_back(j + 1);
                            }
        std::vector<const double *> rows;
        for (auto &r : positions)
            rows.push_back(r.data());
        std::vector<int> counts, centers(owned), mapping(model.root->species_count);
        std::vector<const int *> neighbors;
        std::iota(centers.begin(), centers.end(), 0);
        std::iota(mapping.begin(), mapping.end(), 0);
        for (auto &list : lists)
        {
            counts.push_back(static_cast<int>(list.size()));
            neighbors.push_back(list.data());
        }
        F::Frame frame;
        frame.owned = frame.centers_count = owned;
        frame.total = positions.size();
        frame.centers = centers.data();
        frame.positions = rows.data();
        frame.types = types.data();
        frame.tags = tags.data();
        frame.counts = counts.data();
        frame.neighbors = neighbors.data();
        frame.mapping = mapping.data();
        frame.cell = {length, 0, 0, 0, length, 0, 0, 0, length};
        F::Collectives calls;
        F::Request request;
        request.charges = model.root->long_range.kernel == F::LongRange::Kernel::Coulomb;
        request.latents = model.root->long_range.channels > 0;
        std::unique_ptr<F::CpuExecutor> cpu;
#ifdef IMRMLP_GPU
        std::unique_ptr<F::GpuExecutor> gpu;
        if (std::string(argv[1]) == "gpu")
        {
            F::GpuOptions options;
            if (argc > 5)
            {
                const auto budget = std::stoull(argv[5]);
                if (budget > SIZE_MAX / (1u << 20))
                    throw std::runtime_error("Probe budget overflow");
                options.memory_budget_bytes = budget * (1u << 20);
            }
            gpu = std::make_unique<F::GpuExecutor>(model, options);
        }
        else
#endif
            if (std::string(argv[1]) == "cpu")
        {
            F::CpuOptions options;
            if (argc > 5)
            {
                const auto budget = std::stoull(argv[5]);
                if (budget > SIZE_MAX / (1u << 20))
                    throw std::runtime_error("Probe budget overflow");
                options.memory_budget_bytes = budget * (1u << 20);
            }
            cpu =
                std::make_unique<F::CpuExecutor>(model, argc > 3 ? std::stoi(argv[3]) : 1, options);
        }
        else
            throw std::runtime_error("Requested backend unavailable");
        auto evaluate = [&]() -> const F::Result &
        {
#ifdef IMRMLP_GPU
            if (gpu)
                return gpu->evaluate(frame, request, calls);
#endif
            return cpu->evaluate(frame, request, calls);
        };
        for (int i = 0; i < calls_count; ++i)
            evaluate();
        std::size_t growth = 0, device_bytes = 0, moment_reuses = 0;
        int chunk = 0;
#ifdef IMRMLP_GPU
        if (gpu)
            growth = gpu->device_growth_events();
#endif
        recording = true;
        for (int i = 0; i < calls_count; ++i)
            evaluate();
        recording = false;
#ifdef IMRMLP_GPU
        if (gpu)
        {
            growth = gpu->device_growth_events() - growth;
            device_bytes = gpu->allocated_device_bytes();
            chunk = gpu->minimum_centers_per_chunk();
            moment_reuses = gpu->moment_reuses();
        }
#endif
        long peak_kib = 0;
#ifdef __unix__
        struct rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) == 0)
            peak_kib = usage.ru_maxrss;
#endif
#ifdef __linux__
        // ru_maxrss may retain the parent's pre-exec high-water mark. VmHWM
        // describes this executable's address space on the three Linux sites.
        std::ifstream status("/proc/self/status");
        std::string line;
        while (std::getline(status, line))
            if (line.rfind("VmHWM:", 0) == 0)
            {
                peak_kib = std::stol(line.substr(6));
                break;
            }
#elif defined(__APPLE__)
        peak_kib /= 1024;
#endif
        std::cout << "{\"calls\":" << calls_count << ",\"owned_atoms\":" << owned
                  << ",\"total_atoms\":" << frame.total << ",\"cpp_allocations\":" << allocations
                  << ",\"cpp_bytes\":" << bytes
                  << ",\"accelerator_runtime_cpp_allocations\":" << runtime_allocations
                  << ",\"accelerator_runtime_cpp_bytes\":" << runtime_bytes
                  << ",\"device_growth_events\":" << growth
                  << ",\"tracked_device_bytes\":" << device_bytes
                  << ",\"minimum_centers_per_chunk\":" << chunk
                  << ",\"device_moment_reuses\":" << moment_reuses
                  << ",\"tracked_cpu_bytes\":" << (cpu ? cpu->allocated_bytes() : 0)
                  << ",\"cached_moment_atoms\":" << (cpu ? cpu->cached_moment_atoms() : 0)
                  << ",\"shared_moment_graphs\":" << (cpu ? cpu->shared_moment_graphs() : 0)
                  << ",\"peak_rss_kib\":" << peak_kib << "}\n";
        if (argc == 8)
        {
            F::CpuExecutor reference(model);
            const auto all = reference.evaluate(frame, request, calls);
            const bool charges = request.charges, latents = request.latents;
            int checked = 0;
            auto close = [](double actual, double expected, double atol = 1e-8, double rtol = 2e-9)
            {
                if (!std::isfinite(actual) ||
                    std::abs(actual - expected) > atol + rtol * std::abs(expected))
                    throw std::runtime_error(
                        "independent output request differs from CPU full-output reference");
            };
            for (int output = 0; output < 7; ++output)
            {
                if ((output == 5 && !charges) || (output == 6 && !latents))
                    continue;
                request = {false, false, false, false, false, false, false};
                if (output == 0)
                    request.energy = true;
                if (output == 1)
                    request.forces = true;
                if (output == 2)
                    request.virial = true;
                if (output == 3)
                    request.site_energy = true;
                if (output == 4)
                    request.site_virial = true;
                if (output == 5)
                    request.charges = true;
                if (output == 6)
                    request.latents = true;
                const auto &actual = evaluate();
                close(actual.energy, request.energy ? all.energy : 0.);
                for (int d = 0; d < 6; ++d)
                    close(actual.virial[d], request.virial ? all.virial[d] : 0.);
                auto vector =
                    [&](const auto &got, const auto &expected, bool wanted, bool observable = false)
                {
                    if (got.size() != (wanted ? expected.size() : 0))
                        throw std::runtime_error("independent output shape mismatch");
                    for (std::size_t i = 0; i < got.size(); ++i)
                        close(got[i], expected[i], observable ? 1e-10 : 1e-8,
                              observable ? 1e-9 : 2e-9);
                };
                vector(actual.forces, all.forces, request.forces);
                vector(actual.site_energy, all.site_energy, request.site_energy);
                vector(actual.site_virial, all.site_virial, request.site_virial);
                vector(actual.charges, all.charges, request.charges, true);
                vector(actual.latents, all.latents, request.latents, true);
                ++checked;
            }
            std::cout << "{\"independent_output_requests_passed\":" << checked << "}\n";
        }
        return allocations || growth ? 1 : 0;
    }
    catch (const std::exception &e)
    {
        recording = false;
        std::cerr << e.what() << '\n';
        return 2;
    }
}
