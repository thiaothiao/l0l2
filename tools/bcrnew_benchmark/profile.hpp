#pragma once
#include <array>
#include <chrono>
#include <cstddef>
#include <utility>

namespace bcrnew_benchmark
{
    enum Area : std::size_t
    {
        Inverse,
        Validation,
        Factorization,
        Areas
    };
    struct Statistics
    {
        std::array<double, Areas> milliseconds{};
        std::array<std::size_t, Areas> calls{};
    };
    inline thread_local Statistics statistics;

    template <class Work> auto measure(Area area, Work &&work)
    {
#ifdef BCRNEW_PROFILE
        const auto start = std::chrono::steady_clock::now();
        auto value = std::forward<Work>(work)();
        statistics.milliseconds[area] +=
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start)
                .count();
        ++statistics.calls[area];
        return value;
#else
        (void)area;
        return std::forward<Work>(work)();
#endif
    }
} // namespace bcrnew_benchmark
