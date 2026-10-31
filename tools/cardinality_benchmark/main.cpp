#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <l0l2/leastsquares/cardinality/recording.hpp>
#include <l0l2/leastsquares/cardinality/solver.hpp>
#include <new>

// Count global C++ allocations only, not Eigen/CRT direct malloc calls.
std::atomic<std::size_t> allocations = 0;
void *operator new(std::size_t size)
{
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (auto result = std::malloc(size ? size : 1))
        return result;
    throw std::bad_alloc();
}
void *operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void *pointer) noexcept { std::free(pointer); }
void operator delete[](void *pointer) noexcept { std::free(pointer); }
void operator delete(void *pointer, std::size_t) noexcept
{
    std::free(pointer);
}
void operator delete[](void *pointer, std::size_t) noexcept
{
    std::free(pointer);
}

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;
template <class Execution, class Sink>
CardinalityPathResult<double> run(const Matrix<double> &A,
                                  const Vector<double> &b, std::size_t workers,
                                  Sink sink)
{
    CardinalityPathOptions<double> options;
    options.nodeQuantum = 2;
    if constexpr (std::same_as<Execution, CardinalitySequentialExecution>)
    {
        (void)workers;
        CardinalityPath<double, Execution, CardinalityNoProposal<double>,
                        NoCardinalityCompletion, Sink>
            engine(A, b, options, {}, {}, {}, std::move(sink));
        return engine.advance();
    }
    else
    {
        CardinalityPath<double, Execution, CardinalityNoProposal<double>,
                        NoCardinalityCompletion, Sink>
            engine(A, b, options, Execution(workers), {}, {}, std::move(sink));
        return engine.advance();
    }
}
int main(int argc, char **argv)
{
    try
    {
        const auto repeats = argc > 1 ? std::stoul(argv[1]) : 10,
                   workers = argc > 2 ? std::stoul(argv[2]) : 1;
        std::size_t nodes = 0;
        std::uint64_t digest = 1469598103934665603ULL;
        const auto before = allocations.load();
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t trial = 0; trial < repeats; ++trial)
            for (int fixture = 0; fixture < 3; ++fixture)
            {
                Matrix<double> A = Matrix<double>::Identity(5, 5);
                Vector<double> b(5);
                b << 1, 2, 3, 4, 5;
                if (fixture)
                {
                    A << 1, 2, 0, 1, -1, 0, 1, 1, 0, 2, 1, 0, 2, -1, 1, 2, 1, 0,
                        1, 0, 0, 1, 1, 2, 1;
                    if (fixture == 2)
                        A.col(3) = A.col(2);
                }
                CardinalityPathResult<double> result;
#ifdef L0L2_BENCH_RECORDING
                {
                    if (workers == 1)
                        result = run<CardinalitySequentialExecution>(
                            A, b, workers,
                            CardinalityRecordingSink<double>(
                                "cardinality-benchmark-events.txt", 64));
                    else
                        result = run<CardinalityThreadPoolExecution>(
                            A, b, workers,
                            CardinalityRecordingSink<double>(
                                "cardinality-benchmark-events.txt", 64));
                }

#else
                {
                    if (workers == 1)
                        result = run<CardinalitySequentialExecution>(
                            A, b, workers, NullCardinalitySink{});
                    else
                        result = run<CardinalityThreadPoolExecution>(
                            A, b, workers, NullCardinalitySink{});
                }
#endif
                if (!result.pathComplete)
                    throw std::runtime_error("benchmark path incomplete");
                nodes += result.processedValueNodes;
                for (int rho : {0, 1, 2, 4, 100})
                {
                    auto solution = result.solutionAt(CardinalityRational(rho));
                    auto text = (solution->cost + CardinalityRational(rho) *
                                                      solution->indices.size())
                                    .str();
                    for (unsigned char c : text)
                    {
                        digest ^= c;
                        digest *= 1099511628211ULL;
                    }
                }
            }
        const auto end = std::chrono::steady_clock::now();
        const auto count = allocations.load() - before;
        const auto elapsed =
            std::chrono::duration<double, std::milli>(end - start).count();
        std::cout << "{\"milliseconds\":" << elapsed
                  << ",\"global_new_calls\":" << count << ",\"nodes\":" << nodes
                  << ",\"value_digest\":\"" << digest << "\"}\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
