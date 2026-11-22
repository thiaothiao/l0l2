#include <iostream>
#include <l0l2/leastsquares/linear/ksi.hpp>
#include <l0l2/leastsquares/linear/partitioncontinuation.hpp>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;

void require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

template <class S, class Path> void synthetic()
{
    typename Path::Result result;
    require(result.relocationDeltas().empty() &&
                result.relocationsByDelta().empty() &&
                result.relocationsAt(0).empty(),
            "empty result fabricated relocations");
    typename Path::Segment piece;
    piece.begin = Solution<S>(S(2), Vector<S>::Constant(1, S(.5)));
    piece.end = Solution<S>(S(2), Vector<S>::Zero(1));
    piece.begin.intercept = S(3);
    piece.end.intercept = S(4);
    piece.begin.grad = Vector<S>::Constant(1, S(7));
    piece.xiBegin = 4;
    piece.xiEnd = 5;
    piece.optimalityResidual = S(.001);
    piece.beginEvaluation = CurvatureEvaluation<S>{};
    piece.beginEvaluation->contactGap = S(.25);
    piece.endEvaluation = CurvatureEvaluation<S>{};
    piece.endEvaluation->fenchelGap = S(.125);
    // A fixed-delta ordinary segment is not a relocation.
    result.curve.push_back(piece);
    piece.relocation = true;
    result.curve.push_back(piece);
    piece.begin = piece.end;
    piece.end.x[0] = S(-.5);
    piece.xiBegin = 5;
    piece.xiEnd = 6;
    result.curve.push_back(piece);
    piece.begin.delta = piece.end.delta = 1;
    piece.xiBegin = 2;
    piece.xiEnd = 3;
    result.curve.push_back(piece);
    // Same delta, but disconnected endpoints/xi: retain separate records.
    piece.begin.delta = piece.end.delta = 2;
    piece.begin.x[0] = S(9);
    piece.xiBegin = 10;
    piece.xiEnd = 11;
    result.curve.push_back(piece);
    result.segments.push_back(piece); // Must not double-count both lists.
    result.status = Path::Status::SegmentLimit;
    result.relocations = 99; // Read stored coverage rather than diagnostics.
    const auto deltas = result.relocationDeltas();
    require(deltas == std::vector<S>{1, 2}, "thresholds not sorted/unique");
    auto grouped = result.relocationsByDelta();
    require(grouped.size() == 2 && grouped.at(2).size() == 3 &&
                grouped.at(1).size() == 1,
            "partial relocation records merged or counted twice");
    auto found = result.relocationsAt(2);
    require(found.size() == 3 && found[0].sourceSegment == 1 &&
                found[1].sourceSegment == 2 && found[2].sourceSegment == 4 &&
                found[0].sourceInCurve && !found[0].xiKnown,
            "source order or unknown xi origin lost");
    const auto &saved = found.front().segment;
    require(saved.begin.x[0] == S(.5) && saved.end.x[0] == 0 &&
                saved.begin.intercept == 3 && saved.end.intercept == 4 &&
                saved.begin.grad[0] == 7 && saved.xiBegin == 4 &&
                saved.xiEnd == 5 && saved.optimalityResidual == S(.001) &&
                saved.beginEvaluation->contactGap == S(.25) &&
                saved.endEvaluation->fenchelGap == S(.125),
            "relocation endpoint/diagnostic information lost");
    found[0].segment.begin.x[0] = 100;
    grouped.at(2)[0].segment.beginEvaluation->contactGap = 100;
    require(result.curve[1].begin.x[0] == S(.5) &&
                result.curve[1].beginEvaluation->contactGap == S(.25),
            "relocation records alias result state");
    require(result.relocationsAt(std::nextafter(S(2), S(3))).empty(),
            "query silently grouped distinct thresholds");
    require(result.relocationsAt(0).empty(), "missing threshold fabricated");
    for (S bad : {S(-1), std::numeric_limits<S>::infinity(),
                  std::numeric_limits<S>::quiet_NaN()})
    {
        bool rejected = false;
        try
        {
            (void)result.relocationsAt(bad);
        }
        catch (const std::invalid_argument &)
        {
            rejected = true;
        }
        require(rejected, "invalid relocation query accepted");
    }
    result.segments = result.curve;
    result.curve.clear();
    std::reverse(result.segments.begin(), result.segments.end());
    result.xiOriginKnown = true;
    const auto reversed = result.relocationsAt(2);
    require(reversed.size() == 3 && reversed[0].sourceSegment == 0 &&
                reversed[0].segment.begin.x[0] == 9 &&
                !reversed[0].sourceInCurve && reversed[0].xiKnown,
            "traversal fallback changed source order or provenance");
}

template <class S> void realPaths()
{
    const Matrix<S> a = Matrix<S>::Ones(1, 1);
    const Vector<S> b = Vector<S>::Ones(1);
    const Vector<S> kappa = Vector<S>::Constant(1, S(2));
    using Path = OTRKSI<S>;
    for (Strategy direction : {Strategy::SequentialFromL2Solution,
                               Strategy::SequentialFromZeroSolution})
    {
        typename Path::Param options;
        options.strategy = direction;
        options.relocation = PathRelocation::Exhaustive;
        options.tolerance = std::same_as<S, float> ? S(2e-6) : S(1e-10);
        const auto result = Path(options, OTRKappaModel<S>(kappa)).fit(a, b);
        require(result.fullPath && result.relocationDeltas().size() == 1,
                "flat OTR path relocation missing");
        const S delta = result.relocationDeltas()[0];
        require(std::abs(delta - S(1) / std::sqrt(S(2))) < S(1e-5),
                "wrong analytic flat threshold");
        const auto records = result.relocationsAt(delta);
        require(records.size() == 1 && records[0].xiKnown &&
                    records[0].sourceInCurve &&
                    records[0].segment.begin.x[0] == S(.5) &&
                    records[0].segment.end.x[0] == 0 &&
                    records[0].segment.beginEvaluation &&
                    records[0].segment.endEvaluation,
                "flat path endpoints/evaluations missing");
        require(!result.solutionAt(delta) &&
                    result
                        .evaluateDelta(delta,
                                       Path::Result::Representative::Interval)
                        ->ambiguous,
                "relocation enumeration changed inverse lookup");
    }
    using Partition = PartitionOTRKSI<S>;
    typename Partition::Options options;
    options.path.strategy = Strategy::SequentialFromL2Solution;
    options.path.relocation = PathRelocation::Exhaustive;
    options.path.tolerance = std::same_as<S, float> ? S(2e-6) : S(1e-10);
    const auto node = Partition(options, OTRKappaModel<S>(kappa)).fit(a, b);
    require(node.relocationDeltas() == node.path.relocationDeltas() &&
                node.relocationsByDelta().size() == 1 &&
                node.relocationsAt(node.relocationDeltas()[0]).size() == 1,
            "partition delegation lost relocations");
    const auto ordinary = BCRKSI<S>().fit(a, b);
    require(ordinary.fullPath && ordinary.relocationDeltas().empty(),
            "ordinary breakpoint mistaken for relocation");
}

int main()
{
    try
    {
        synthetic<float, BCRKSI<float>>();
        synthetic<double, BCRKSI<double>>();
        synthetic<float, WBCRKSI<float>>();
        synthetic<double, WBCRKSI<double>>();
        synthetic<float, WBCRKSIQ<float>>();
        synthetic<double, WBCRKSIQ<double>>();
        synthetic<float, OTRKSI<float>>();
        synthetic<double, OTRKSI<double>>();
        realPaths<float>();
        realPaths<double>();
        std::cout << "Inner path relocation queries passed (float/double)\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
