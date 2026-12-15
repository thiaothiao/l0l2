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

template <class S> void regularizedLosses()
{
    using Path = BCRKSI<S>;
    typename Path::Result path;
    path.beta = 1;
    path.extraRidge = 9; // The requested analysis uses the original beta.
    typename Path::Segment segment;
    segment.begin = point<S>(0, {S(1)}, S(2));
    segment.end = point<S>(2, {S(3)}, S(2));
    path.curve.push_back(segment);
    Matrix<S> a = Matrix<S>::Ones(1, 1);
    Vector<S> b = Vector<S>::Constant(1, S(5));
    auto groups = path.solutionsByCardinality(a, b);
    const auto &group = groups.at(1);
    close(group.beta, S(1), "regularized beta metadata");
    close(group.minimum.loss, S(0), "raw loss changed");
    close(group.minimum.solution->x[0], S(3), "raw minimizer changed");
    close(group.minimumRegularized.loss, S(4.5),
          "regularized interior minimum");
    require(group.minimumRegularized.attained(),
            "interior minimum not attained");
    close(group.minimumRegularized.solution->x[0], S(1.5),
          "regularized minimizer");
    close(group.minimumRegularized.solution->delta, S(.5),
          "regularized threshold");
    close(group.maximumRegularized.loss, S(9), "regularized maximum");

    path.curve[0].end = path.curve[0].begin;
    groups = path.solutionsByCardinality(a, b);
    close(groups.at(1).minimumRegularized.loss, S(5),
          "constant regularized minimum");
    close(groups.at(1).maximumRegularized.loss, S(5),
          "constant regularized maximum");
    path.curve[0].begin = point<S>(0, {S(0)});
    path.curve[0].end = point<S>(1, {S(1)});
    b.setZero();
    groups = path.solutionsByCardinality(a, b);
    require(!groups.at(1).minimumRegularized.attained(),
            "open infimum fabricated");
    close(groups.at(1).minimumRegularized.loss, S(0),
          "open regularized infimum");
    close(groups.at(1).maximumRegularized.loss, S(2), "regularized supremum");
    require(groups.at(0).minimumRegularized.attained(),
            "isolated zero missing");

    path.curve[0].begin = point<S>(0, {S(0), S(1)});
    path.curve[0].end = point<S>(1, {S(1), S(0)});
    a = Matrix<S>::Ones(1, 2);
    groups = path.solutionsByCardinality(a, b);
    require(groups.at(2).maximum.attained(), "flat raw maximum lost");
    close(groups.at(2).minimumRegularized.loss, S(1.5),
          "flat raw, curved ridge minimum");
    close(groups.at(2).maximumRegularized.loss, S(2), "open ridge supremum");
    require(!groups.at(2).maximumRegularized.attained(),
            "open ridge maximum fabricated");
    path.beta = 0;
    groups = path.solutionsByCardinality(a, b);
    for (const auto &[k, item] : groups)
    {
        close(item.minimumRegularized.loss, item.minimum.loss,
              "zero ridge minimum");
        close(item.maximumRegularized.loss, item.maximum.loss,
              "zero ridge maximum");
        require(item.minimumRegularized.attained() == item.minimum.attained() &&
                    item.maximumRegularized.attained() ==
                        item.maximum.attained(),
                "zero ridge attainment changed");
    }
    for (S invalid : {S(-1), std::numeric_limits<S>::quiet_NaN(),
                      std::numeric_limits<S>::infinity()})
    {
        path.beta = invalid;
        rejects([&] { path.solutionsByCardinality(a, b); });
    }
    path.beta = 1;
    const S large = S(2) * std::sqrt(std::numeric_limits<S>::max());
    path.curve[0].begin = path.curve[0].end = point<S>(0, {large});
    a = Matrix<S>::Zero(1, 1);
    bool overflow = false;
    try
    {
        path.solutionsByCardinality(a, b);
    }
    catch (const std::overflow_error &)
    {
        overflow = true;
    }
    require(overflow, "unrepresentable regularized loss accepted");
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
        close(group.beta, S(1), "partition evaluation beta");
        for (const auto *extremum :
             {&group.minimumRegularized, &group.maximumRegularized})
        {
            const auto &witness =
                extremum->solution ? *extremum->solution : extremum->limit;
            const S expected =
                (a * witness.x +
                 Vector<S>::Constant(b.size(), witness.intercept) - b)
                    .squaredNorm() +
                witness.x.squaredNorm();
            close(extremum->loss, expected, "regularized partition witness");
            if (extremum->attained())
                require((witness.x.array() != 0).count() == k,
                        "attained regularized extremum wrong support");
        }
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
        regularizedLosses<float>();
        regularizedLosses<double>();
        std::cout
            << "Inner path cardinality/loss analysis passed (float/double)\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
