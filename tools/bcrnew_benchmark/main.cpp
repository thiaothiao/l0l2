#include "profile.hpp"
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <l0l2/leastsquares/linear/bcrnew.hpp>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>

int main(int argc, char *argv[])
try
{
    namespace ls = l0l2::linearmodel::leastsquares;
    using Path = ls::BCRNEW<double>;
    int repeats = 3;
    if (argc > 2)
        throw std::invalid_argument("expected optional positive repeat count");
    if (argc == 2)
    {
        const std::string_view text(argv[1]);
        const auto parsed =
            std::from_chars(text.data(), text.data() + text.size(), repeats);
        if (parsed.ec != std::errc{} ||
            parsed.ptr != text.data() + text.size() || repeats < 1)
            throw std::invalid_argument("invalid repeat count");
    }
    std::cout << "rows,columns,repeat,total_ms,inverse_ms,validation_ms,lu_ms,"
                 "inverse_checks,raw_gradients,lu_calls,segments,assignments,"
                 "factorizations,updates,cells,checksum\n"
              << std::setprecision(17);
    for (const auto [m, n] : {std::pair{192, 48}, {384, 96}, {3072, 48}})
    {
        l0l2::Matrix<double> a(m, n);
        l0l2::Vector<double> b(m), truth(n);
        for (int j = 0; j < n; ++j)
        {
            truth[j] = double(j % 7 - 3) / 8;
            for (int i = 0; i < m; ++i)
                a(i, j) =
                    double((i * 17 + j * 13 + (i * j) % 23) % 29 - 14) / 16 +
                    (i == j ? 2. : 0.);
        }
        b.noalias() = a * truth;
        for (int i = 0; i < m; ++i)
            b[i] += double(i % 5 - 2) / 8;
        Path::Param p;
        p.beta = .5;
        p.tolerance = 1e-10;
        p.relocation = ls::PathRelocation::Exhaustive;
        for (int repeat = 0; repeat < repeats; ++repeat)
        {
            bcrnew_benchmark::statistics = {};
            const auto start = std::chrono::steady_clock::now();
            const auto result = Path(p).fit(a, b);
            const auto duration = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - start)
                                      .count();
            if (result.status != Path::Status::Complete || !result.fullPath)
                throw std::runtime_error("benchmark path incomplete");
            double checksum = 0;
            for (double delta : {0., .125, .5, 2., 8., 64., 256.})
            {
                const auto point = result.solutionAt(delta);
                if (!point || !point->x.allFinite())
                    throw std::runtime_error("benchmark query unavailable");
                checksum += point->x.squaredNorm() + point->intercept;
            }
            const auto &s = bcrnew_benchmark::statistics;
            std::cout << m << ',' << n << ',' << repeat << ',' << duration;
            for (auto value : s.milliseconds)
                std::cout << ',' << value;
            for (auto value : s.calls)
                std::cout << ',' << value;
            std::cout << ',' << result.segments.size() << ','
                      << result.assignments << ',' << result.factorizations
                      << ',' << result.updates << ',' << result.cells << ','
                      << checksum << '\n';
        }
    }
}
catch (const std::exception &error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
