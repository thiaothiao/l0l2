#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <l0l2/leastsquares/linear/partitioncontinuation.hpp>
#include <stdexcept>
#include <string_view>
#include <system_error>

int main(int argc, char *argv[])
try
{
    int repeats = 5;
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
    namespace ls = l0l2::linearmodel::leastsquares;
    using Path = ls::PartitionBCRKSI<double>;
    using Family = ls::CCDNodeCurvatureFamily;
    l0l2::Matrix<double> a(5, 3);
    a << 1, .4, 0, 0, 1, .3, .2, 0, 1, 1, -.2, .5, .3, .7, -.2;
    l0l2::Vector<double> b(5);
    b << 2, -1, .4, .8, -.3;
    std::cout << "rows,columns,repeat,total_ms,checksum,segments\n"
              << std::setprecision(17);
    for (int repeat = 0; repeat < repeats; ++repeat)
    {
        double checksum = 0;
        std::size_t segments = 0;
        const auto start = std::chrono::steady_clock::now();
        for (auto family :
             {Family::Disabled, Family::ProjectedMaximum,
              Family::ProjectedUniformActive, Family::RidgeMaximum})
            for (auto execution : {ls::PartitionExecution::ExplicitStates,
                                   ls::PartitionExecution::EliminateSelected})
                for (bool intercept : {false, true})
                    for (auto direction :
                         {ls::Strategy::SequentialFromZeroSolution,
                          ls::Strategy::SequentialFromL2Solution})
                        for (unsigned code = 0; code < 27; ++code)
                        {
                            ls::CoordinateStates states(3);
                            unsigned digits = code;
                            for (l0l2::Index j = 0; j < 3; ++j)
                            {
                                states[j] = ls::CoordinateState(digits % 3);
                                digits /= 3;
                            }
                            Path::Options options;
                            options.path.beta = .7;
                            options.path.withIntercept = intercept;
                            options.path.strategy = direction;
                            options.path.tolerance = 1e-10;
                            options.path.relocation =
                                ls::PathRelocation::Exhaustive;
                            options.execution = execution;
                            options.refinement.family = family;
                            options.refinement.shrinkFraction =
                                family == Family::Disabled ? 0. : .05;
                            const auto path = Path(options).fit(a, b, states);
                            if (path.status !=
                                    ls::PartitionPathStatus::Complete ||
                                !path.path.fullPath)
                                throw std::runtime_error(
                                    "partition benchmark incomplete");
                            const auto point = path.solutionAt(.8);
                            if (!point || !point->x.allFinite())
                                throw std::runtime_error(
                                    "partition query unavailable");
                            checksum +=
                                point->x.squaredNorm() + point->intercept;
                            segments += path.path.segments.size();
                        }
        const auto elapsed = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
        std::cout << "5,3," << repeat << ',' << elapsed << ',' << checksum
                  << ',' << segments << '\n';
    }
}
catch (const std::exception &error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
