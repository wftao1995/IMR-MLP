// Separate diagnostic interposer: payloads are not network wire-byte counts.
#include <mpi.h>
#include <dlfcn.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace
{
struct Record
{
    std::atomic<unsigned long long> calls{0}, bytes{0}, nanoseconds{0};
};

Record records[3][2]; // standalone/native/LAMMPS or other, scalar/bulk
int rank = -1;
using Clock = std::chrono::steady_clock;

template <class Function> Function symbol(const char *name)
{
    auto result = reinterpret_cast<Function>(dlsym(RTLD_NEXT, name));
    if (!result)
    {
        std::fprintf(stderr, "MPI diagnostic cannot resolve %s\n", name);
        std::abort();
    }
    return result;
}

int origin(void *caller)
{
    Dl_info info{};
    if (!dladdr(caller, &info) || !info.dli_fname)
        return 2;
    if (std::strstr(info.dli_fname, "mtp_standalone_plugin"))
        return 0;
    if (std::strstr(info.dli_fname, "libgpml") || std::strstr(info.dli_fname, "libimrmlp") ||
        std::strstr(info.dli_fname, "mlip_native_plugin"))
        return 1;
    return 2;
}

__attribute__((destructor)) void report()
{
    const char *directory = std::getenv("STANDALONE_MPI_AUDIT");
    if (!directory || rank < 0)
        return;
    char path[4096];
    if (std::snprintf(path, sizeof(path), "%s/rank-%d-mpi.json", directory, rank) >=
        int(sizeof(path)))
        return;
    auto *file = std::fopen(path, "w");
    if (!file)
        return;
    const char *names[] = {"standalone", "native", "lammps_or_other"};
    std::fprintf(
        file,
        "{\"rank\":%d,\"scope\":\"blocking Allreduce; per-rank payload bytes and wall time; separate diagnostic\",\"records\":[",
        rank);
    for (int owner = 0; owner < 3; ++owner)
        for (int bulk = 0; bulk < 2; ++bulk)
        {
            const auto &r = records[owner][bulk];
            std::fprintf(
                file,
                "%s{\"origin\":\"%s\",\"kind\":\"%s\",\"calls\":%llu,\"payload_bytes\":%llu,\"nanoseconds\":%llu}",
                owner || bulk ? "," : "", names[owner], bulk ? "bulk" : "scalar", r.calls.load(),
                r.bytes.load(), r.nanoseconds.load());
        }
    std::fputs("]}\n", file);
    std::fclose(file);
}
}

extern "C" int MPI_Init(int *argc, char ***argv)
{
    static auto real = symbol<decltype(&MPI_Init)>("MPI_Init");
    const int code = real(argc, argv);
    if (code == MPI_SUCCESS)
        PMPI_Comm_rank(MPI_COMM_WORLD, &rank);
    return code;
}

extern "C" int MPI_Init_thread(int *argc, char ***argv, int required, int *provided)
{
    static auto real = symbol<decltype(&MPI_Init_thread)>("MPI_Init_thread");
    const int code = real(argc, argv, required, provided);
    if (code == MPI_SUCCESS)
        PMPI_Comm_rank(MPI_COMM_WORLD, &rank);
    return code;
}

extern "C" int MPI_Allreduce(const void *send, void *receive, int count, MPI_Datatype type,
                             MPI_Op operation, MPI_Comm comm)
{
    static auto real = symbol<decltype(&MPI_Allreduce)>("MPI_Allreduce");
    int size = 0;
    PMPI_Type_size(type, &size);
    const auto bytes = count > 0 && size > 0 ? static_cast<unsigned long long>(count) * size : 0;
    auto &record = records[origin(__builtin_return_address(0))][bytes > 64];
    const auto begin = Clock::now();
    const int code = real(send, receive, count, type, operation, comm);
    const auto elapsed =
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
    record.calls.fetch_add(1, std::memory_order_relaxed);
    record.bytes.fetch_add(bytes, std::memory_order_relaxed);
    record.nanoseconds.fetch_add(elapsed, std::memory_order_relaxed);
    return code;
}
