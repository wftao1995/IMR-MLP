// Diagnostic driver for the FP64 C8, plan-1, block-16 mlip/opt reverse kernel.
#include "mlip.h"
#include "model/family_model.h"
#include "opt/mtp_graph_reverse_plan.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <stdexcept>
#include <string>
#ifdef __linux__
#include <cerrno>
#include <linux/hw_breakpoint.h>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <system_error>
#endif

namespace
{
using namespace MLIPOptGraphCPU;
constexpr int width = 8;

#ifdef __linux__
// Count retired data accesses overlapping one byte of a particular FP64 row.
// Each fd is pinned to this thread. Exclude the kernel, setup and seed reset.
perf_event_attr watch_address(const double *address, bool writes)
{
    perf_event_attr attr{};
    attr.type = PERF_TYPE_BREAKPOINT;
    attr.bp_type = writes ? HW_BREAKPOINT_W : HW_BREAKPOINT_RW;
    attr.bp_addr = reinterpret_cast<std::uintptr_t>(address);
    attr.bp_len = HW_BREAKPOINT_LEN_1;
    return attr;
}

class Counter
{
    int fd;

  public:
    explicit Counter(perf_event_attr attr)
    {
        attr.size = sizeof(attr);
        attr.disabled = attr.pinned = attr.exclude_kernel = attr.exclude_hv = 1;
        attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
        fd = syscall(__NR_perf_event_open, &attr, 0, -1, -1, 0);
        if (fd < 0)
            throw std::system_error(errno, std::generic_category(), "per-thread perf event");
    }

    Counter(const Counter &) = delete;
    Counter &operator=(const Counter &) = delete;

    ~Counter()
    {
        close(fd);
    }

    void enable() const
    {
        if (ioctl(fd, PERF_EVENT_IOC_ENABLE, 0) == -1)
            throw std::system_error(errno, std::generic_category(), "enable perf event");
    }

    std::uint64_t stop() const
    {
        std::uint64_t counts[3]{};
        if (ioctl(fd, PERF_EVENT_IOC_DISABLE, 0) == -1 ||
            read(fd, counts, sizeof(counts)) != sizeof(counts) || !counts[1] ||
            counts[1] != counts[2])
            throw std::runtime_error(
                "counter read failed or event did not run for the full window");
        return counts[0];
    }
};
#endif

void probe(const char *file, const std::string &path, const std::string &mode, unsigned event)
{
    using namespace MLIPCore;
    const auto model = Family::load(Family::read_bytes(file));
    const auto &root = *model.root;
    if (root.kind != Family::Kind::MTP || !root.mtp ||
        root.long_range.kernel != Family::LongRange::Kernel::None)
        throw std::runtime_error("expected a single short-range MTP or MTP-M");
    const auto &m = *root.mtp;
    const bool compact = path == "force";
    if (compact && m.site_model != mlip::MODEL_LINEAR && m.site_model != mlip::MODEL_MTPM_LI)
        throw std::runtime_error("nonlinear heads use the full reverse graph even on force steps");
    std::vector<Rule> packed;
    if (!pack(m.alpha_index_times, m.alpha_index_times_count, m.alpha_moments_count, packed))
        throw std::runtime_error("model cannot use the packed reverse graph");
    ForcePlan force;
    std::vector<int> original(m.alpha_moments_count);
    std::iota(original.begin(), original.end(), 0);
    if (compact)
    {
        const auto leaf = terminals(m.alpha_index_times, m.alpha_index_times_count,
                                    m.alpha_index_basic_count, m.alpha_moments_count);
        // Forward groups and zero lists are unused by reverse_planned.
        force.build(packed, static_cast<const ForcePlan::Group *>(nullptr), 0, leaf, nullptr, 0,
                    m.alpha_moment_mapping, m.moment_coeffs, m.alpha_scalar_moments);
        std::stable_partition(original.begin(), original.end(),
                              [&](int id)
                              {
                                  return !leaf[id];
                              });
    }
    const auto &rules = compact ? force.rules : packed;
    const int active = compact ? force.active_count : m.alpha_moments_count;
    ReversePlan plan;
    constexpr int variant = MTP_OPT_LAB_GRAPH_REVERSE_PLAN;
    constexpr int residency = variant >= 4 ? variant - 3 : 0;
    plan.build(rules, variant, 16, compact ? active : -1);
    std::cout << "{\"model_sha256\":\"" << model.fingerprint << "\",\"graph\":\"" << path
              << "\",\"reverse_plan\":" << (compact ? variant : 1)
              << ",\"column_rules\":" << plan.column_rules
              << ",\"column_reuses\":" << plan.column_reuses << ",\"active\":" << active
              << ",\"width\":" << width;
    if (mode == "graph")
    {
        // The logical replay counts both operands of each original rule.
        // Time, watchpoints and PMU windows execute the selected schedule.
        if (compact && residency)
            plan.build(rules, 1, 16, active);
        std::cout << ",\"original_ids\":[";
        for (std::size_t i = 0; i < original.size(); ++i)
            std::cout << (i ? "," : "") << original[i];
        std::cout << "],\"rules\":[";
        for (std::size_t i = 0; i < rules.size(); ++i)
            std::cout << (i ? ",[" : "[") << rules[i].left << ',' << rules[i].right << ','
                      << rules[i].out << ']';
        std::cout << "],\"blocks\":[";
        for (std::size_t i = 0; i < plan.blocks.size(); ++i)
        {
            const auto &b = plan.blocks[i];
            std::cout << (i ? ",[" : "[") << b.begin << ',' << b.end << ','
                      << (b.kind == ReversePlan::output) << ',' << int(b.terminal) << ']';
        }
        std::cout << "]}\n";
        return;
    }

    std::vector<double> values(active * width), grad(values.size()), initial(values.size());
    for (std::size_t i = 0; i < values.size(); ++i)
    {
        values[i] = .01 + .00001 * (i % 17);
        initial[i] = .002 + .00003 * (i % 13);
    }
    auto execute = [&]
    {
        if constexpr (residency > 0)
            if (compact)
            {
                reverse_planned<double, width, 0, double, residency>(
                    plan, rules.data(), values.data(), grad.data(), &force);
                return;
            }
        reverse_planned<double, width>(plan, rules.data(), values.data(), grad.data(),
                                       compact ? &force : nullptr);
    };
    if (mode == "time")
    {
        using Clock = std::chrono::steady_clock;
        std::cout << ",\"calls_per_round\":128,\"ns_per_batch\":[";
        for (int round = -1; round < 7; ++round)
        {
            double ns = 0;
            for (int i = 0; i < 128; ++i)
            {
                std::copy(initial.begin(), initial.end(), grad.begin());
                const auto start = Clock::now();
                execute();
                ns += std::chrono::duration<double, std::nano>(Clock::now() - start).count();
            }
            if (round >= 0)
                std::cout << (round ? "," : "") << std::setprecision(12) << ns / 128;
        }
        std::cout << "],\"checksum\":" << std::accumulate(grad.begin(), grad.end(), 0.0) << "}\n";
        return;
    }
#ifdef __linux__
    if (mode == "event")
    {
        perf_event_attr attr{};
        attr.type = PERF_TYPE_RAW;
        attr.config = event;
        for (int i = 0; i < 128; ++i)
        {
            std::copy(initial.begin(), initial.end(), grad.begin());
            execute();
        }
        std::cout << ",\"raw_event\":" << event << ",\"calls_per_round\":128";
        for (bool measure : {false, true})
        {
            Counter counter(attr);
            std::cout << (measure ? ",\"kernel_per_batch\":[" : ",\"empty_per_window\":[");
            std::uint64_t previous = 0;
            for (int round = 0; round < 5; ++round)
            {
                std::uint64_t cumulative = 0;
                for (int i = 0; i < 128; ++i)
                {
                    std::copy(initial.begin(), initial.end(), grad.begin());
                    counter.enable();
                    if (measure)
                        execute();
                    cumulative = counter.stop();
                }
                std::cout << (round ? "," : "") << std::setprecision(12)
                          << (cumulative - previous) / 128.0;
                previous = cumulative;
            }
            std::cout << ']';
        }
        std::cout << "}\n";
        return;
    }
    std::vector<bool> used(active);
    for (auto r : rules)
        used[r.left] = used[r.right] = true;
    std::cout << ",\"rows\":[";
    bool first = true;
    for (int id = 0; id < active; ++id)
    {
        if (!used[id])
            continue;
        // Watch both halves independently. An instruction spanning both can
        // trigger both counters, so do not sum them as instruction counts.
        std::uint64_t reads[2], stores[2];
        for (int half = 0; half < 2; ++half)
        {
            const int offset = width * id + half * (width / 2);
            std::copy(initial.begin(), initial.end(), grad.begin());
            Counter input(watch_address(values.data() + offset, false));
            Counter adjoint(watch_address(grad.data() + offset, true));
            input.enable();
            adjoint.enable();
            execute();
            stores[half] = adjoint.stop();
            reads[half] = input.stop();
        }
        std::cout << (first ? "[" : ",[") << original[id] << ',' << reads[0] << ',' << stores[0]
                  << ',' << reads[1] << ',' << stores[1] << ']';
        first = false;
    }
    std::cout << "]}\n";
#else
    throw std::runtime_error("address watchpoints require Linux hardware breakpoint support");
#endif
}
}

int main(int argc, char **argv)
{
    const std::string mode = argc >= 4 ? argv[3] : "";
    if (argc < 4 || (std::string(argv[2]) != "full" && std::string(argv[2]) != "force") ||
        (mode == "event" ? argc != 5
                         : argc != 4 || (mode != "graph" && mode != "time" && mode != "watch")))
    {
        std::cerr
            << "Usage: mtp_reverse_access_probe MODEL full|force graph|time|watch|event [RAW_CONFIG]\n";
        return 2;
    }
    try
    {
        unsigned event = 0;
        if (mode == "event")
        {
            std::size_t used = 0;
            const auto parsed = std::stoul(argv[4], &used, 0);
            if (used != std::strlen(argv[4]) || parsed > 0xffff)
                throw std::invalid_argument("expected a 16-bit raw event and unit mask");
            event = static_cast<unsigned>(parsed);
        }
        probe(argv[1], argv[2], mode, event);
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
