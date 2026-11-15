#include <iostream>
#include <l0l2/leastsquares/cardinality/solver.hpp>
#include <stdexcept>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;

void require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

void checkDomains()
{
    CardinalityPathResult<double> result;
    require(result.mergedSegments().empty(), "empty snapshot changed");
    result.segments = {
        {{0, 1}, 0, 10}, {{1, 2}, 0, 11}, {{2, 3}, 1, 12}, {{3, {}}, 1, 13}};
    auto merged = result.mergedSegments();
    require(merged.size() == 2 && merged[0].domain == CardinalityRegion{0, 2} &&
                merged[1].domain == CardinalityRegion{2, {}},
            "connected intervals or infinite tail not merged");
    require(merged[0].proofs == std::vector<std::size_t>{10, 11} &&
                merged[1].proofs == std::vector<std::size_t>{12, 13},
            "scoped proof provenance lost");
    require(result.segments.size() == 4 &&
                result.segments[0].domain == CardinalityRegion{0, 1},
            "postprocessing mutated raw certificates");
    merged[0].domain.upper = 100;
    require(result.mergedSegments()[0].domain == CardinalityRegion{0, 2},
            "merged view does not own its domains");

    result.segments = {{{0, 1, true, false}, 0, 0},
                       {{1, 2, false, true}, 0, 1}};
    require(result.mergedSegments().size() == 2,
            "excluded shared endpoint was filled");
    result.segments[1].domain.includeLower = true;
    require(result.mergedSegments().size() == 1,
            "included touching endpoint was not merged");
    result.segments = {{{0, 1}, 0, 0}, {{2, 3}, 0, 1}};
    require(result.mergedSegments().size() == 2, "unresolved gap was filled");
    result.segments = {{{0, 1}, 0, 0}, {{1, 2}, 1, 1}};
    require(result.mergedSegments().size() == 2,
            "different representatives were merged");

    result.segments = {{{0, 3, false, false}, 0, 0},
                       {{0, 2}, 0, 1},
                       {{1, 3}, 0, 2},
                       {{2, {}}, 0, 3},
                       {{4, 5}, 0, 4}};
    merged = result.mergedSegments();
    require(merged.size() == 1 && merged[0].domain == CardinalityRegion{0, {}},
            "overlap, endpoint inclusion or containment union incorrect");
    require(merged[0].proofs.size() == 5,
            "contained certificates were discarded");
    result.segments = {
        {{0, 1}, 0, 0}, {{1, 1, true, true, true}, 0, 1}, {{1, 2}, 0, 2}};
    require(result.mergedSegments().size() == 3,
            "explicit empty domain was treated as coverage");
    result.segments = {{{0, 1, true, false}, 0, 0},
                       {{1, 1}, 0, 1},
                       {{1, 2, false, true}, 0, 2}};
    require(result.mergedSegments().size() == 1,
            "singleton certificate failed to connect open intervals");
    std::swap(result.segments[1], result.segments[2]);
    require(result.mergedSegments().size() == 1,
            "later singleton failed to join earlier equal-endpoint groups");
}

template <CardinalityScalar Scalar> void checkExactPath()
{
    CardinalityPathOptions<Scalar> options;
    options.beta = Scalar(0.5);
    CardinalityPath<Scalar, CardinalitySequentialExecution,
                    CardinalityNoProposal<Scalar>>
        engine(Matrix<Scalar>::Identity(3, 3), Vector<Scalar>::Constant(3, 2),
               options);
    const auto partial = engine.advance(0);
    require(!partial.pathComplete && partial.mergedSegments().size() == 2,
            "partial coverage incorrectly merged through unresolved interval");
    const auto result = engine.advance();
    const auto merged = result.mergedSegments();
    const CardinalityRational crossing("8/3");
    require(result.pathComplete && merged.size() == 2 &&
                merged[0].domain == CardinalityRegion{0, crossing} &&
                merged[1].domain == CardinalityRegion{crossing, {}},
            "identity path did not merge to its two exact solution regimes");
    require(result.supports.at(merged[0].support).indices.size() == 3 &&
                result.supports.at(merged[1].support).indices.empty(),
            "merged path changed its representative solutions");
    std::size_t source = 0;
    for (const auto &piece : merged)
        for (auto proof : piece.proofs)
        {
            const auto &original = result.segments.at(source++);
            require(proof == original.proof &&
                        piece.support == original.support &&
                        result.proofs.at(proof).domain == original.domain,
                    "merged view changed source certificate identity or scope");
        }
    require(source == result.segments.size(), "source certificate lost");
    require(result.cardinalities[1].status == CardinalityStatus::Unknown &&
                result.cardinalities[2].status == CardinalityStatus::Unknown,
            "postprocessing changed singleton classification");
}

int main()
{
    try
    {
        checkDomains();
        checkExactPath<float>();
        checkExactPath<double>();
        std::cout << "Cardinality segment postprocessing passed\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
