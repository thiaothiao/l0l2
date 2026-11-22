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

template <class S> void close(S a, S b, const char *message)
{
    const S tolerance = std::same_as<S, float> ? S(2e-5) : S(1e-11);
    require(std::isfinite(a) &&
                std::abs(a - b) <= tolerance * (1 + std::abs(b)),
            message);
}

template <class F> void rejects(F action)
{
    bool caught = false;
    try
    {
        action();
    }
    catch (const std::invalid_argument &)
    {
        caught = true;
    }
    require(caught, "invalid cardinality analysis input accepted");
}

template <class S>
Solution<S> point(S delta, std::initializer_list<S> x, S intercept = 0)
{
    Vector<S> coefficients(x.size());
    Index i = 0;
    for (S value : x)
        coefficients[i++] = value;
    Solution<S> result(delta, std::move(coefficients));
    result.intercept = intercept;
    return result;
}

template <class S, class Path> void synthetic()
{
    typename Path::Result path;
    typename Path::Segment segment;
    segment.begin = point<S>(0, {S(-1)});
    segment.end = point<S>(2, {S(1)});
    segment.relocation = false;
    path.curve.push_back(segment);
    const Matrix<S> a = Matrix<S>::Ones(1, 1);
    const Vector<S> b = Vector<S>::Constant(1, S(.5));
    auto groups = path.solutionsByCardinality(a, b);
    require(groups.size() == 2 && groups.contains(0) && groups.contains(1),
            "interior zero crossing lost");
    require(groups.at(1).segments.size() == 2 &&
                groups.at(0).segments.size() == 1,
            "crossing not split into intervals and isolated point");
    require(!groups.at(1).segments[0].endClosed &&
                !groups.at(1).segments[1].beginClosed,
            "wrong crossing endpoint inclusion");
    close(groups.at(0).minimum.loss, S(.25), "isolated point loss");
    close(groups.at(1).minimum.loss, S(0), "interior quadratic minimum missed");
    close(groups.at(1).minimum.solution->x[0], S(.5),
          "wrong minimizing solution");
    close(groups.at(1).maximum.loss, S(2.25), "wrong maximum loss");
    close(groups.at(1).maximum.solution->x[0], S(-1),
          "wrong maximizing solution");
    require(groups.at(1).segments[0].sourceInCurve &&
                groups.at(1).segments[0].sourceSegment == 0,
            "source identity lost");
    close(path.curve[0].begin.x[0], S(-1), "analysis modified source path");

    auto zero = path.solutionsByCardinality(a, Vector<S>::Zero(1));
    require(!zero.at(1).minimum.attained() && !zero.at(1).minimum.solution,
            "unattained cardinality infimum labeled a solution");
    close(zero.at(1).minimum.limit.x[0], S(0), "wrong infimum limit");
    require(zero.at(0).minimum.attained(),
            "isolated zero minimum not attained");

    auto threshold = path.solutionsByCardinality(a, b, S(.25));
    require(threshold.at(0).segments.size() == 1, "tolerance interval missing");
    require(threshold.at(0).segments.front().beginClosed &&
                threshold.at(0).segments.front().endClosed,
            "tolerance equality should be zero");
    close(threshold.at(0).minimum.loss, S(.0625), "tolerance interval minimum");
    close(threshold.at(0).maximum.loss, S(.5625), "tolerance interval maximum");

    path.curve[0].begin = point<S>(3, {S(0)});
    path.curve[0].end = point<S>(3, {S(1)});
    path.curve[0].relocation = true;
    auto relocation =
        path.solutionsByCardinality(a, Vector<S>::Constant(1, S(2)));
    require(!relocation.at(1).maximum.attained(),
            "open relocation supremum fabricated");
    close(relocation.at(1).maximum.loss, S(4), "relocation supremum loss");
    close(relocation.at(1).maximum.limit.delta, S(3),
          "relocation delta changed");
    require(relocation.at(1).segments[0].relocation,
            "relocation identity lost");
    close(relocation.at(1).minimum.loss, S(1), "relocation minimum loss");
    require(relocation.at(1).minimum.attained(),
            "closed relocation minimum not attained");

    rejects([&] { path.solutionsByCardinality(a, b, S(-1)); });
    rejects([&] {
        path.solutionsByCardinality(a, b, std::numeric_limits<S>::quiet_NaN());
    });
    rejects([&] { path.solutionsByCardinality(Matrix<S>::Ones(1, 2), b); });
}

template <class S> void flatAndGaps()
{
    using Path = BCRKSI<S>;
    typename Path::Result path;
    typename Path::Segment segment;
    segment.begin = point<S>(0, {S(0), S(1)});
    segment.end = point<S>(1, {S(1), S(0)});
    path.segments.push_back(segment);
    Matrix<S> a = Matrix<S>::Ones(1, 2);
    Vector<S> b = Vector<S>::Zero(1);
    auto groups = path.solutionsByCardinality(a, b);
    require(groups.at(2).minimum.attained() && groups.at(2).maximum.attained(),
            "flat open interval lost attaining solution");
    close(groups.at(2).minimum.loss, S(1), "flat minimum");
    require((groups.at(2).minimum.solution->x.array() != 0).count() == 2,
            "flat extremum has wrong cardinality");
    require(!groups.at(2).segments[0].sourceInCurve,
            "traversal-only source mislabeled");
    path.segments.clear();
    segment.begin = point<S>(0, {S(0)});
    segment.end = point<S>(1, {S(1)});
    path.segments.push_back(segment);
    segment.begin = point<S>(3, {S(3)});
    segment.end = point<S>(4, {S(4)});
    path.segments.push_back(segment);
    a = Matrix<S>::Ones(1, 1);
    b = Vector<S>::Constant(1, S(2));
    groups = path.solutionsByCardinality(a, b);
    close(groups.at(1).minimum.loss, S(1),
          "analysis bridged an uncomputed gap");
    require(groups.at(1).maximum.attained(),
            "attained tie lost to open supremum");
    for (const auto &piece : groups.at(1).segments)
        require(piece.deltaUpper <= 1 || piece.deltaLower >= 3,
                "slice crosses coverage gap");
    std::reverse(path.segments.begin(), path.segments.end());
    for (auto &piece : path.segments)
        std::swap(piece.begin, piece.end);
    const auto reverse = path.solutionsByCardinality(a, b);
    close(reverse.at(1).minimum.loss, groups.at(1).minimum.loss,
          "reverse minimum mismatch");
    close(reverse.at(1).maximum.loss, groups.at(1).maximum.loss,
          "reverse maximum mismatch");

    path.segments.clear();
    path.ridgePlateau = point<S>(S(.5), {S(1)}, S(2));
    path.zeroPlateau = point<S>(S(2), {S(0)}, S(3));
    groups = path.solutionsByCardinality(a, Vector<S>::Constant(1, S(4)));
    require(std::isinf(groups.at(0).segments[0].deltaUpper),
            "analytic high tail not included");
    close(groups.at(0).minimum.loss, S(1),
          "stored intercept not used in tail loss");
    close(groups.at(1).minimum.loss, S(1), "ridge plateau loss");
    require(groups.at(0).minimum.attained(),
            "constant infinite tail has no finite witness");
    path.zeroPlateau.reset();
    path.ridgePlateau->delta = std::numeric_limits<S>::infinity();
    groups = path.solutionsByCardinality(a, Vector<S>::Constant(1, S(4)));
    require(groups.size() == 1 &&
                std::isinf(groups.at(1).segments[0].deltaUpper),
            "infinite ridge plateau missing");
    path.ridgePlateau.reset();
    path.solution = point<S>(S(1), {S(.5)});
    groups = path.solutionsByCardinality(a, b);
    require(groups.at(1).minimum.attained(),
            "isolated accepted anchor missing");
    path.solution.x.resize(0);
    require(path.solutionsByCardinality(a, b).empty(),
            "empty path fabricated solutions");
}

template <class S> void realPaths()
{
    using Path = PartitionBCRKSI<S>;
    Matrix<S> a(2, 2);
    a << 1, 1, 0, 1;
    Vector<S> b(2);
    b << 1, 3;
    CoordinateStates states(2);
    states << CoordinateState::Nonzero, CoordinateState::Unknown;
    typename Path::Options options;
    options.path.beta = 1;
    options.path.strategy = Strategy::SequentialFromL2Solution;
    options.path.tolerance = std::same_as<S, float> ? S(2e-6) : S(1e-10);
    const auto result = Path(options).fit(a, b, states);
    require(result.path.fullPath, "real partition path incomplete");
    const auto groups = result.solutionsByCardinality(a, b, S(0));
    require(groups.contains(1) && groups.contains(2),
            "selected zero crossing cardinality not found");
    bool crossing = false;
    for (const auto &piece : groups.at(1).segments)
        if (piece.deltaLower == piece.deltaUpper &&
            std::abs(piece.begin.delta - S(2)) < S(.001))
            crossing = piece.begin.x[0] == 0 && piece.begin.x[1] != 0;
    require(crossing,
            "selected coordinate counted as paid instead of actual support");
    for (const auto &[k, group] : groups)
    {
        for (const auto *extremum : {&group.minimum, &group.maximum})
        {
            const auto &witness =
                extremum->solution ? *extremum->solution : extremum->limit;
            close(extremum->loss,
                  (a * witness.x +
                   Vector<S>::Constant(b.size(), witness.intercept) - b)
                      .squaredNorm(),
                  "witness squared residual mismatch");
            if (extremum->attained())
                require((witness.x.array() != 0).count() == k,
                        "attained extremum wrong support");
        }
    }
    // A held-out target can place a loss minimum inside a segment.
    const Vector<S> heldout = Vector<S>::Zero(2);
    const auto validation = result.solutionsByCardinality(a, heldout);
    require(!validation.empty(), "held-out loss target rejected");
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
        flatAndGaps<float>();
        flatAndGaps<double>();
        realPaths<float>();
        realPaths<double>();
        std::cout
            << "Inner path cardinality/loss analysis passed (float/double)\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
