#include <atomic>
#include <iostream>
#include <l0l2/leastsquares/curvaturebounds.hpp>
#include <l0l2/leastsquares/curvatureselection.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/bcr.hpp>
#include <l0l2/leastsquares/linear/ksi.hpp>
#include <memory>
#include <random>
#include <type_traits>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;
using CCD = DirectQWeightedBCRRegressor<double>;
using Path = WBCRKSIQ<double>;
static_assert(std::same_as<CCD, GenericCyclicCoordinateDescent<
                                    DirectQWeightedBCRImplementation<double>>>);
static_assert(
    DetailedCyclicCoordinateDescentImplementationLike<CCD::Implementation>);
static_assert(LegacyCyclicCoordinateDescentImplementationLike<
              BCRRegressor<double>::Implementation>);
static_assert(!CyclicCoordinateDescentImplementationLike<int>);
static_assert(std::is_copy_assignable_v<CCD> &&
              std::is_move_constructible_v<CCD>);
static_assert(!std::is_convertible_v<CCD::Param, CCD>);
static_assert(
    std::same_as<decltype(&CCD::fit),
                 Solution<double> (CCD::*)(const Matrix<double> &,
                                           const Vector<double> &) const>);
void require(bool ok, const char *message)
{
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void mustThrow(F work)
{
    bool rejected = false;
    try
    {
        work();
    }
    catch (const std::exception &)
    {
        rejected = true;
    }
    require(rejected, "expected rejection");
}
static_assert(CurvatureValidator<DenseCurvatureValidator<double>, double>);
static_assert(CurvatureSelector<FixedCurvatureSelector<double>, double>);
static_assert(CurvatureSelector<ProjectedCurvatureSelector<double>, double>);
static_assert(CurvatureProjector<OrthogonalCurvatureProjector<double>, double>);
static_assert(CurvatureScalarSolver<ExactCurvatureScalarSolver<double>,
                                    ClosestCurvatureTie, double>);
static_assert(!CurvatureValidator<int, double> &&
              !CurvatureProjector<int, double>);
struct NoMotionScalar
{
    template <class Tie>
    CurvatureScalarUpdate<double>
    solve(const CurvatureCoordinate<double> &coordinate, const Tie &) const
    {
        return {coordinate.current, true, false};
    }
};

struct CacheCounts
{
    std::atomic<std::size_t> resets = 0, partials = 0, applies = 0;
};

template <class Scalar> struct ObservedCache : CurvatureResidualCache<Scalar>
{
    std::shared_ptr<CacheCounts> counts;
    explicit ObservedCache(std::shared_ptr<CacheCounts> value)
        : counts(std::move(value))
    {
    }
    void reset(const Matrix<Scalar> &a, const Vector<Scalar> &b,
               const Vector<Scalar> &x)
    {
        ++counts->resets;
        CurvatureResidualCache<Scalar>::reset(a, b, x);
    }
    Scalar partial(const Matrix<Scalar> &a, Index i, Scalar current) const
    {
        ++counts->partials;
        return CurvatureResidualCache<Scalar>::partial(a, i, current);
    }
    void apply(const Matrix<Scalar> &a, Index i, Scalar difference)
    {
        ++counts->applies;
        CurvatureResidualCache<Scalar>::apply(a, i, difference);
    }
};

template <class Scalar> struct RejectZeroCorrelation
{
    template <class Tie>
    CurvatureScalarUpdate<Scalar> solve(const CurvatureCoordinate<Scalar> &in,
                                        const Tie &tie) const
    {
        if (in.correlation == Scalar(0))
            return {0, false, false};
        return ExactCurvatureScalarSolver<Scalar>{}.solve(in, tie);
    }
};

template <class Scalar> void genericDirectQContract()
{
    using Observed =
        DirectQWeightedBCRRegressor<Scalar, ClosestCurvatureTie,
                                    ExactCurvatureScalarSolver<Scalar>,
                                    ObservedCache<Scalar>>;
    const Matrix<Scalar> a = Matrix<Scalar>::Identity(3, 3);
    Vector<Scalar> b(3), expected(3);
    b << 2, 0, Scalar(-.5);
    expected << 1, 0, Scalar(-.25);
    typename Observed::Param options;
    options.q = Vector<Scalar>::Zero(3);
    options.delta = Scalar(.25);
    options.absoluteTolerance = options.relativeTolerance =
        std::is_same_v<Scalar, float> ? Scalar(1e-6) : Scalar(1e-12);
    const auto counts = std::make_shared<CacheCounts>();
    const Observed model(options, {}, {}, ObservedCache<Scalar>{counts});
    const auto solved = model.solve(a, b);
    require(solved.status == Observed::Status::Converged &&
                (solved.solution.x - expected).norm() < Scalar(1e-5),
            "generic direct-q orthogonal expectation");
    require(counts->resets == 1 && counts->partials == 3 * solved.sweeps &&
                counts->applies == counts->partials,
            "shared sweep omitted a zero-change custom cache callback");
    require((model.fit(a, b).x - expected).norm() < Scalar(1e-5),
            "const generic direct-q fit");

    options.strategy = Strategy::Parallel;
    const auto parallelCounts = std::make_shared<CacheCounts>();
    const auto parallel = Observed(options, ClosestCurvatureTie{},
                                   ExactCurvatureScalarSolver<Scalar>{},
                                   ObservedCache<Scalar>{parallelCounts})
                              .solve(a, b);
    require(
        parallelCounts->resets == 2 &&
            parallel.status == Observed::Status::Converged &&
            (parallel.solution.x - expected).norm() < Scalar(1e-5),
        "detailed generic parallel starts did not retain independent caches");

    options.delta = 0;
    const auto ridgeCounts = std::make_shared<CacheCounts>();
    const auto ridge = Observed(options, ClosestCurvatureTie{},
                                ExactCurvatureScalarSolver<Scalar>{},
                                ObservedCache<Scalar>{ridgeCounts})
                           .solve(a, b);
    require(ridgeCounts->resets == 1 && ridge.sweeps == 0 &&
                (ridge.solution.x - b / Scalar(2)).norm() < Scalar(1e-5),
            "forced ridge endpoint launched unnecessary starts or changed "
            "ridge solution");

    using Rejecting =
        DirectQWeightedBCRRegressor<Scalar, ClosestCurvatureTie,
                                    RejectZeroCorrelation<Scalar>>;
    typename Rejecting::Param rejectingOptions;
    rejectingOptions.q = Vector<Scalar>::Zero(3);
    rejectingOptions.delta = Scalar(.25);
    const Rejecting rejecting(rejectingOptions);
    const auto failure = rejecting.solve(a, b);
    require(failure.status == Rejecting::Status::NumericalFailure &&
                failure.sweeps == 0 && failure.solution.x.isZero(0),
            "invalid scalar update published a partial sweep as a completed "
            "solution");
    mustThrow([&] { rejecting.fit(a, b); });
}

double scalarObjective(const CurvatureCoordinate<double> &in, double x)
{
    const long double t = x, u = std::abs(t), z = in.correlation;
    const long double T = static_cast<long double>(in.h) * in.delta;
    return double(u <= T ? (in.diagonal + in.extraRidge - in.q) * t * t -
                               2 * z * t + 2 * in.a * in.delta * u
                         : (in.diagonal + in.beta + in.extraRidge) * t * t -
                               2 * z * t + in.beta * in.delta * in.delta);
}
void scalarTests()
{
    ExactCurvatureScalarSolver<double> solver;
    for (double q : {0.0, .3, 1.0})
        for (double epsilon : {0.0, .2})
            for (double delta : {0.0, .1, 1.0})
                for (double sign : {-1.0, 1.0})
                {
                    const double a = std::sqrt(1 + q), h = 1 / a,
                                 K = 2 + epsilon;
                    for (double magnitude :
                         {0.0, a * delta, .4, 1.2, K * h * delta, 4.0})
                    {
                        const CurvatureCoordinate<double> in{
                            1,    sign * magnitude, .31, 1, epsilon, q, a, h,
                            delta};
                        const auto update =
                            solver.solve(in, ClosestCurvatureTie{});
                        require(update.valid, "scalar update invalid");
                        // Independent convex one-dimensional ternary
                        // minimization.
                        double lo = -8, hi = 8;
                        for (int iteration = 0; iteration < 180; ++iteration)
                        {
                            const double left = (2 * lo + hi) / 3,
                                         right = (lo + 2 * hi) / 3;
                            if (scalarObjective(in, left) <
                                scalarObjective(in, right))
                                hi = right;
                            else
                                lo = left;
                        }
                        require(scalarObjective(in, update.value) <=
                                    scalarObjective(in, (lo + hi) / 2) + 1e-10,
                                "scalar minimum/reference mismatch");
                        require(scalarObjective(in, update.value) <=
                                    scalarObjective(in, in.current) + 1e-12,
                                "scalar objective increased");
                    }
                }
    for (double sign : {-1.0, 1.0})
    {
        CurvatureCoordinate<double> flat{
            1, sign * std::sqrt(2.0), sign * .3,          1, 0,
            1, std::sqrt(2.0),        1 / std::sqrt(2.0), 1};
        require(std::abs(solver.solve(flat, ClosestCurvatureTie{}).value -
                         sign * .3) < 1e-14,
                "closest flat tie");
        require(solver.solve(flat, ZeroCurvatureTie{}).value == 0,
                "zero flat tie");
        require(std::abs(solver.solve(flat, ThresholdCurvatureTie{}).value -
                         sign * flat.h) < 1e-14,
                "threshold flat tie");
        require(std::abs(solver.solve(flat, MidpointCurvatureTie{}).value -
                         sign * flat.h / 2) < 1e-14,
                "midpoint flat tie");
    }
    const double q = std::nextafter(1.0, 0.0), a = std::sqrt(1 + q);
    CurvatureCoordinate<double> tiny{
        1, std::nextafter(a, std::numeric_limits<double>::infinity()),
        0, 1,
        0, q,
        a, 1 / a,
        1};
    // Choose an inner stationary point despite extremely small positive
    // curvature.
    tiny.q = 1 - 1e-14;
    tiny.a = std::sqrt(1 + tiny.q);
    tiny.h = 1 / tiny.a;
    tiny.correlation = tiny.a + (1 - tiny.q) * tiny.h * .4;
    const auto nonflat = solver.solve(tiny, ZeroCurvatureTie{});
    require(nonflat.valid && nonflat.value > 0 && nonflat.value < tiny.h,
            "tiny positive curvature collapsed to flat/zero");
    tiny.q = 1.1;
    require(!solver.solve(tiny, ZeroCurvatureTie{}).valid,
            "negative scalar curvature accepted");
}

void validationTests()
{
    Matrix<double> I = Matrix<double>::Identity(2, 2);
    Vector<double> b(2);
    b << 2, 1;
    const Vector<double> q = Vector<double>::Ones(2);
    const auto valid = DenseCurvatureValidator<double>{}.validate(I, q);
    require(valid.status == CurvatureFeasibility::FeasibleWithinTolerance &&
                valid.minimumEigenvalue == 0 && !valid.mathematicallyCertified,
            "singular PSD validation evidence");
    const auto coefficients = WBCRKSIQModel<double>{q}.coefficients(I, b, 1);
    require(coefficients.q.sum() == 2, "direct q was normalized");
    const Vector<double> flatTargets =
        Vector<double>::Constant(2, std::sqrt(2.0));
    const auto flatModel =
        WBCRKSIQModel<double>{q}.coefficients(I, flatTargets, 1);
    Vector<double> inside(2);
    inside << .2, .6;
    const auto flat = evaluateCurvature(I, flatTargets, flatModel,
                                        Solution<double>(1.0, inside), 1.0);
    require(std::abs(flat.relaxationPrimal - 4) < 1e-12 &&
                flat.normalizedKkt < 1e-12 &&
                std::abs(flat.originalObjective - flat.relaxationPrimal -
                         flat.contactGap) < 1e-12,
            "orthogonal beta=rho=1 exact biconjugate/contact fixture");
    Matrix<double> A(2, 2);
    A << 1, .5, 0, std::sqrt(.75);
    const Vector<double> box = Vector<double>::Constant(2, .75);
    const auto invalid = DenseCurvatureValidator<double>{}.validate(A, box);
    require(invalid.status == CurvatureFeasibility::Infeasible &&
                std::abs(invalid.minimumEigenvalue + .25) < 1e-12,
            "coupled box incorrectly accepted");
    mustThrow([&] { WBCRKSIQModel<double>{box}.coefficients(A, b, 1); });
    Matrix<double> dependent = Matrix<double>::Ones(1, 2);
    Vector<double> one = Vector<double>::Ones(1);
    require(DenseCurvatureValidator<double>{}
                    .validate(dependent, Vector<double>::Zero(2))
                    .status == CurvatureFeasibility::FeasibleWithinTolerance,
            "rank-deficient zero q");
    require(DenseCurvatureValidator<double>{}
                    .validate(dependent, Vector<double>::Constant(2, .1))
                    .status == CurvatureFeasibility::Infeasible,
            "rank-deficient positive q");
    Vector<double> negative(2);
    negative << -.01, 0;
    mustThrow([&] { WBCRKSIQModel<double>{negative}.coefficients(I, b, 1); });
    mustThrow([&] {
        WBCRKSIQModel<double>{Vector<double>::Ones(1)}.coefficients(I, b, 1);
    });
    Matrix<double> zero = Matrix<double>::Zero(2, 2);
    require(DenseCurvatureValidator<double>{}
                .validate(zero, Vector<double>::Zero(2))
                .mathematicallyCertified,
            "zero Gram construction");
}

double originalOptimum(const Matrix<double> &A, const Vector<double> &b,
                       double beta, double rho)
{
    double best = b.squaredNorm();
    for (unsigned mask = 0; mask < (1u << unsigned(A.cols())); ++mask)
    {
        Vector<double> support = Vector<double>::Zero(A.cols());
        for (Index i = 0; i < A.cols(); ++i)
            if (mask & (1u << unsigned(i)))
                support[i] = 1;
        best = std::min(best, refitCurvatureSupport(A, b, support, beta, rho)
                                  .originalUpperEstimate);
    }
    return best;
}

// Independent five-state active-region oracle; strict fixtures have invertible
// reduced matrices, so no continuation/direction machinery is reused here.
double convexOracle(const Matrix<double> &A, const Vector<double> &b,
                    const Vector<double> &q, double delta, double epsilon)
{
    const Matrix<double> Q = A.transpose() * A;
    const Vector<double> c = A.transpose() * b;
    std::vector<int> states(A.cols(), 0);
    bool more = true;
    double best = std::numeric_limits<double>::infinity();
    while (more)
    {
        std::vector<Index> active;
        for (Index i = 0; i < A.cols(); ++i)
            if (states[i])
                active.push_back(i);
        Matrix<double> H(active.size(), active.size());
        Vector<double> rhs(active.size()), x = Vector<double>::Zero(A.cols());
        for (std::size_t i = 0; i < active.size(); ++i)
        {
            const Index index = active[i];
            const double sign = states[index] % 2 ? 1 : -1;
            rhs[i] = c[index] - (states[index] <= 2
                                     ? std::sqrt(1 + q[index]) * delta * sign
                                     : 0);
            for (std::size_t j = 0; j < active.size(); ++j)
                H(i, j) = Q(index, active[j]);
            H(i, i) += epsilon + (states[index] <= 2 ? -q[index] : 1);
        }
        if (!active.empty())
        {
            const Vector<double> reduced = H.fullPivLu().solve(rhs);
            for (std::size_t i = 0; i < active.size(); ++i)
                x[active[i]] = reduced[i];
        }
        const Vector<double> gradient = Q * x - c;
        bool feasible = true;
        double value = (A * x - b).squaredNorm() + epsilon * x.squaredNorm();
        for (Index i = 0; i < A.cols(); ++i)
        {
            const double threshold = delta / std::sqrt(1 + q[i]),
                         u = std::abs(x[i]);
            if (states[i] == 0)
                feasible &=
                    std::abs(gradient[i]) <= std::sqrt(1 + q[i]) * delta + 1e-9;
            else
            {
                const double sign = states[i] % 2 ? 1 : -1;
                feasible &= sign * x[i] >= -1e-9;
                if (states[i] <= 2)
                    feasible &= u <= threshold + 1e-9;
                else
                    feasible &= u >= threshold - 1e-9;
            }
            value += u <= threshold
                         ? 2 * std::sqrt(1 + q[i]) * delta * u - q[i] * u * u
                         : x[i] * x[i] + delta * delta;
        }
        if (feasible)
            best = std::min(best, value);
        std::size_t index = 0;
        for (; index < states.size() && states[index] == 4; ++index)
            states[index] = 0;
        if (index == states.size())
            more = false;
        else
            ++states[index];
    }
    return best;
}

void compare(const Matrix<double> &A, const Vector<double> &b,
             const Vector<double> &q, bool strict = false)
{
    for (auto start : {Strategy::SequentialFromZeroSolution,
                       Strategy::SequentialFromL2Solution})
        for (auto mode : {Path::StoppingMode::FirstPositive,
                          Path::StoppingMode::RegimeOptimal})
            for (unsigned workers : {1u, 3u})
            {
                Path::Param p;
                p.strategy = start;
                p.stopping = mode;
                p.workers = workers;
                p.relocation = PathRelocation::Exhaustive;
                p.tolerance = 1e-10;
                const auto path = Path(p, WBCRKSIQModel<double>{q}).fit(A, b);
                require(path.status == Path::Status::Complete && path.fullPath,
                        "direct-q path incomplete");
                require(path.evaluation &&
                            path.evaluation->modelVersion ==
                                path.modelVersion &&
                            !path.evaluation->certifiedLowerBound,
                        "path model/certificate metadata");
                for (double fraction : {0.0, .1, .37, .8, 1.0, 1.5})
                {
                    const double delta = fraction * path.zeroPlateau->delta;
                    auto value = path.solutionAt(delta);
                    if (!value)
                        value = path.evaluateDelta(
                                        delta,
                                        Path::Result::Representative::Midpoint)
                                    ->value;
                    require(value.has_value(), "direct-q lookup missing");
                    CCD::Param options;
                    options.q = q;
                    options.delta = delta;
                    options.absoluteTolerance = 1e-12;
                    options.relativeTolerance = 1e-12;
                    options.strategy = Strategy::Parallel;
                    const auto ccd = CCD(options).solve(A, b);
                    require(ccd.status == CCD::Status::Converged,
                            "direct-q CCD failed KKT convergence");
                    const auto e =
                        evaluateCurvature(A, b, path.coefficients, *value, 1.0);
                    require(std::abs(e.relaxationPrimal -
                                     ccd.evaluation.relaxationPrimal) <
                                1e-8 * (1 + e.relaxationPrimal),
                            "direct-q path/CCD objective mismatch");
                    require(e.normalizedKkt < 1e-8 &&
                                e.fenchelGap < 1e-8 * (1 + e.relaxationPrimal),
                            "path KKT/Fenchel gap");
                    require(std::abs(e.perturbedOriginalObjective -
                                     e.relaxationPrimal - e.contactGap) <
                                1e-9 * (1 + e.originalObjective),
                            "contact-gap identity");
                    require(!e.certifiedLowerBound &&
                                !ccd.evaluation.certifiedLowerBound,
                            "numerical primal mislabeled as lower bound");
                    const double original =
                        originalOptimum(A, b, 1, delta * delta);
                    require(e.relaxationPrimal <= original + 1e-8 &&
                                e.originalObjective >= original - 1e-8,
                            "original/relaxation bound ordering");
                    if (strict)
                        require(std::abs(e.relaxationPrimal -
                                         convexOracle(A, b, q, delta, 0)) <
                                    1e-8,
                                "independent convex-region oracle mismatch");
                }
            }
}

void legacyAndCache()
{
    Matrix<double> A(4, 2);
    A << 1, .2, .5, 1, -.4, .3, .1, -.8;
    Vector<double> b(4);
    b << 2, 1, -1, .3;
    const Vector<double> weights = Vector<double>::Constant(2, .5);
    const auto legacy = WBCRKSIModel<double>{weights}.coefficients(A, b, 1);
    const auto direct = WBCRKSIQModel<double>{legacy.q}.coefficients(A, b, 1);
    require((direct.a - legacy.a).norm() == 0 &&
                direct.modelVersion == legacy.modelVersion,
            "legacy/direct coefficient regression");
    Path::Param pathOptions;
    pathOptions.delta = .3;
    const auto previousPath =
        Path(pathOptions, WBCRKSIQModel<double>{legacy.q}).fit(A, b);
    const auto changedPath =
        Path(pathOptions, WBCRKSIQModel<double>{Vector<double>::Zero(2)})
            .fit(A, b);
    require(previousPath.modelVersion != changedPath.modelVersion &&
                (previousPath.coefficients.q - legacy.q).norm() == 0,
            "changed q mixed old path state");
    for (double delta : {0.0, .1, .4, 2.0})
    {
        WeightedBCRRegressor<double> old(WeightedBCRRegressor<double>::Param(
            weights, delta, 1, false, Strategy::Parallel, 1e-12));
        CCD::Param p;
        p.q = legacy.q;
        p.delta = delta;
        p.absoluteTolerance = 1e-12;
        p.relativeTolerance = 1e-12;
        const auto reference = old.fit(A, b), value = CCD(p).fit(A, b);
        require((reference.x - value.x).norm() < 1e-8,
                "legacy/direct CCD regression");
    }
    CCD::Param p;
    p.q = legacy.q;
    p.delta = .3;
    auto first = CCD(p).solve(A, b), warm = CCD(p).solve(A, b, &first);
    require(warm.warmStartAccepted && warm.sweeps == 0,
            "same-model warm start");
    p.q.setZero();
    const auto changed = CCD(p).solve(A, b, &first);
    require(changed.modelVersion != first.modelVersion &&
                !changed.warmStartAccepted,
            "changed q reused stale state");
    Matrix<double> other = A;
    other(0, 0) += .1;
    require(!CCD(p).solve(other, b, &changed).warmStartAccepted,
            "changed data reused stale state");
    p.q = legacy.q;
    p.delta = .1;
    p.maximumSweeps = 1;
    p.absoluteTolerance = 1e-16;
    p.relativeTolerance = 1e-16;
    const auto limited = CCD(p).solve(A, b);
    require(limited.status == CCD::Status::SweepLimit &&
                !limited.evaluation.certifiedLowerBound,
            "unconverged CCD certificate/status");
    using Stalled = DirectQWeightedBCRRegressor<double, ClosestCurvatureTie,
                                                NoMotionScalar>;
    Stalled::Param stalled;
    stalled.q = legacy.q;
    stalled.delta = .2;
    require(Stalled(stalled).solve(A, b).status == Stalled::Status::Stagnated,
            "small objective decrease falsely used as convergence");
    CurvatureResidualCache<double> cache;
    Vector<double> x = Vector<double>::Zero(2);
    cache.reset(A, b, x);
    for (int i = 0; i < 50; ++i)
    {
        const Index j = i % 2;
        const double dx = .01 * (i - 20);
        x[j] += dx;
        cache.apply(A, j, dx);
        require((cache.residual - (A * x - b)).norm() < 1e-11,
                "residual cache drift");
    }
    cache.residual.array() += 1;
    require(cache.refresh(A, b, x), "residual refresh detection");
    require((cache.residual - (A * x - b)).norm() == 0,
            "residual refresh product");
}

std::size_t bridgeComparisons = 0;
std::size_t supportNormalizedBridgePoints = 0, zeroCurvatureBridgeFixtures = 0;
double bridgeObjectiveDifference = 0, bridgeMaximumGap = 0;

// Use SVD independently of the legacy QR projection implementation to check
// d_i = min_z ||A_i-A_-i*z||^2 before using the adapter's actual q verbatim.
Vector<double> referenceProjectionCurvatures(const Matrix<double> &A)
{
    Vector<double> d(A.cols());
    for (Index i = 0; i < A.cols(); ++i)
    {
        Vector<double> residual = A.col(i);
        if (A.cols() > 1)
        {
            Matrix<double> other(A.rows(), A.cols() - 1);
            Index column = 0;
            for (Index j = 0; j < A.cols(); ++j)
                if (j != i)
                    other.col(column++) = A.col(j);
            Eigen::JacobiSVD<Matrix<double>> svd(
                other, Eigen::ComputeThinU | Eigen::ComputeThinV);
            svd.setThreshold(1e-12);
            residual -= other * svd.solve(A.col(i));
        }
        d[i] = residual.squaredNorm();
        if (d[i] <= 1e-24 * A.col(i).squaredNorm())
            d[i] = 0;
    }
    return d;
}

std::optional<Vector<double>> nonzeroCurvatureWeights(const Vector<double> &d)
{
    const Index k = (d.array() != 0).count();
    if (k == 0)
        return std::nullopt;
    Vector<double> weights = Vector<double>::Zero(d.size());
    for (Index i = 0; i < d.size(); ++i)
        if (d[i] != 0)
            weights[i] = 1.0 / double(k);
    return weights;
}

template <class Result>
Solution<double> bridgePoint(const Result &path, double delta)
{
    auto value = path.solutionAt(delta);
    if (!value)
    {
        const auto selected =
            path.evaluateDelta(delta, Result::Representative::Midpoint);
        if (selected)
            value = selected->value;
    }
    require(value.has_value(), "legacy/q bridge path coverage");
    return *value;
}

void weightCurvatureBridge(const Matrix<double> &A, const Vector<double> &b,
                           bool intercept = false)
{
    using Legacy = WBCRKSI<double>;
    Matrix<double> geometry = A;
    Vector<double> targets = b;
    if (intercept)
    {
        geometry.rowwise() -= A.colwise().mean();
        targets.array() -= b.mean();
    }
    const Vector<double> d = referenceProjectionCurvatures(geometry);
    std::vector<Vector<double>> choices;
    choices.push_back(
        Vector<double>::Constant(A.cols(), 1.0 / double(A.cols())));
    Vector<double> nonuniform(A.cols());
    for (Index i = 0; i < A.cols(); ++i)
        nonuniform[i] = double(i + 1);
    nonuniform /= nonuniform.sum();
    choices.push_back(nonuniform);
    choices.push_back(Vector<double>::Unit(A.cols(), 0));
    const auto supportWeights = nonzeroCurvatureWeights(d);
    if (supportWeights)
    {
        require(std::abs(supportWeights->sum() - 1) < 1e-14,
                "nonzero-d weights are not normalized");
        const Index k = (d.array() != 0).count();
        for (Index i = 0; i < d.size(); ++i)
            require((*supportWeights)[i] == (d[i] != 0 ? 1.0 / double(k) : 0.0),
                    "nonzero-d uniform weight formula");
        choices.push_back(*supportWeights);
    }
    else
    {
        ++zeroCurvatureBridgeFixtures;
        require(d.isZero(0), "undefined nonzero-d normalization without k=0");
        // Do not manufacture 1/k or an invalid zero-sum simplex vector.
        const auto zero =
            WBCRKSIQModel<double>{Vector<double>::Zero(A.cols())}.coefficients(
                geometry, targets, 1);
        require(zero.q.isZero(0), "k=0 direct curvature fallback");
        mustThrow([&] {
            WBCRKSIModel<double>{Vector<double>::Zero(A.cols())}.coefficients(
                geometry, targets, 1);
        });
    }
    for (const auto &weights : choices)
        for (double beta : {.4, 1.7})
        {
            const auto legacy = WBCRKSIModel<double>{weights}.coefficients(
                geometry, targets, beta);
            const Vector<double> expected = weights.cwiseProduct(d);
            const bool supportNormalized =
                supportWeights && &weights == &choices.back();
            if (supportNormalized)
                require(
                    (expected - d / double((d.array() != 0).count())).norm() <
                        1e-14 * (1 + d.norm()),
                    "q=d/k support normalization");
            require((legacy.q - expected).norm() < 1e-10 * (1 + d.norm()),
                    "q_i = w_i*d_i independent SVD bridge");
            const auto direct = WBCRKSIQModel<double>{legacy.q}.coefficients(
                geometry, targets, beta);
            require((legacy.q - direct.q).norm() == 0 &&
                        (legacy.kappa - direct.kappa).norm() == 0 &&
                        (legacy.a - direct.a).norm() == 0 &&
                        (legacy.h - direct.h).norm() == 0 &&
                        legacy.modelVersion == direct.modelVersion &&
                        legacy.dataIdentity == direct.dataIdentity,
                    "legacy/direct bridge coefficient or identity mismatch");
            Matrix<double> residual = geometry.transpose() * geometry;
            residual.diagonal() -= legacy.q;
            Eigen::SelfAdjointEigenSolver<Matrix<double>> eigen(residual);
            const bool unique =
                eigen.eigenvalues()[0] > 1e-8 * (1 + residual.norm());
            for (auto start : {Strategy::SequentialFromZeroSolution,
                               Strategy::SequentialFromL2Solution})
                for (bool firstPositive : {false, true})
                    for (unsigned workers : {1u, 3u})
                    {
                        Legacy::Param lp;
                        Path::Param qp;
                        lp.beta = qp.beta = beta;
                        lp.strategy = qp.strategy = start;
                        lp.withIntercept = qp.withIntercept = intercept;
                        lp.workers = qp.workers = workers;
                        lp.tolerance = qp.tolerance = 1e-10;
                        lp.relocation = qp.relocation =
                            PathRelocation::Exhaustive;
                        lp.stopping = firstPositive
                                          ? Legacy::StoppingMode::FirstPositive
                                          : Legacy::StoppingMode::RegimeOptimal;
                        qp.stopping = firstPositive
                                          ? Path::StoppingMode::FirstPositive
                                          : Path::StoppingMode::RegimeOptimal;
                        const auto oldPath =
                            Legacy(lp, WBCRKSIModel<double>{weights}).fit(A, b);
                        const auto qPath =
                            Path(qp, WBCRKSIQModel<double>{legacy.q}).fit(A, b);
                        require(oldPath.status == Legacy::Status::Complete &&
                                    qPath.status == Path::Status::Complete,
                                "legacy/direct bridge path incomplete");
                        require(std::abs(oldPath.ridgePlateau->delta -
                                         qPath.ridgePlateau->delta) < 1e-12 &&
                                    std::abs(oldPath.zeroPlateau->delta -
                                             qPath.zeroPlateau->delta) <
                                        1e-12 &&
                                    oldPath.modelVersion == qPath.modelVersion,
                                "bridge endpoint/model metadata mismatch");
                        require(oldPath.curve.size() == qPath.curve.size(),
                                "deterministic bridge segment count");
                        for (std::size_t i = 0; i < oldPath.curve.size(); ++i)
                            require(oldPath.curve[i].relocation ==
                                            qPath.curve[i].relocation &&
                                        std::abs(oldPath.curve[i].end.delta -
                                                 qPath.curve[i].end.delta) <
                                            1e-10 &&
                                        (oldPath.curve[i].end.x -
                                         qPath.curve[i].end.x)
                                                .norm() < 1e-9,
                                    "deterministic legacy/direct bridge "
                                    "segment mismatch");
                        const double delta0 = qPath.zeroPlateau->delta;
                        std::vector<double> thresholds{0,
                                                       .17 * delta0,
                                                       .51 * delta0,
                                                       .89 * delta0,
                                                       delta0,
                                                       1.5 * delta0 + .1};
                        for (const auto &segment : qPath.curve)
                        {
                            thresholds.push_back(segment.begin.delta);
                            thresholds.push_back(
                                (segment.begin.delta + segment.end.delta) / 2);
                            thresholds.push_back(segment.end.delta);
                        }
                        std::sort(thresholds.begin(), thresholds.end());
                        thresholds.erase(
                            std::unique(thresholds.begin(), thresholds.end()),
                            thresholds.end());
                        for (double delta : thresholds)
                        {
                            const auto oldPoint = bridgePoint(oldPath, delta),
                                       qPoint = bridgePoint(qPath, delta);
                            const auto oldEval = evaluateCurvature(
                                A, b, legacy, oldPoint, beta, 0.0, intercept);
                            const auto qEval = evaluateCurvature(
                                A, b, direct, qPoint, beta, 0.0, intercept);
                            WeightedBCRRegressor<double> oldCCD(
                                WeightedBCRRegressor<double>::Param(
                                    weights, delta, beta, intercept, start,
                                    1e-12, 200000, 1e-13));
                            const auto legacyCCD = oldCCD.fit(A, b);
                            CCD::Param cp;
                            cp.q = legacy.q;
                            cp.delta = delta;
                            cp.beta = beta;
                            cp.withIntercept = intercept;
                            cp.strategy = start;
                            cp.absoluteTolerance = cp.relativeTolerance = 1e-12;
                            const auto directCCD = CCD(cp).solve(A, b);
                            require(directCCD.status == CCD::Status::Converged,
                                    "bridge direct CCD convergence");
                            const auto ccdEval = evaluateCurvature(
                                A, b, legacy, legacyCCD, beta, 0.0, intercept);
                            const double scale =
                                1 + std::abs(qEval.relaxationPrimal);
                            for (const auto *value :
                                 {&oldEval, &qEval, &ccdEval,
                                  &directCCD.evaluation})
                            {
                                const double difference =
                                    std::abs(value->relaxationPrimal -
                                             qEval.relaxationPrimal) /
                                    scale;
                                const double gap = value->fenchelGap / scale;
                                require(difference < 1e-8 && gap < 1e-8 &&
                                            value->normalizedKkt < 1e-8,
                                        "legacy/path/direct-q/CCD bridge "
                                        "objective or gap mismatch");
                                require(
                                    std::abs(value->perturbedOriginalObjective -
                                             value->relaxationPrimal -
                                             value->contactGap) <
                                        1e-8 *
                                            (1 + std::abs(
                                                     value->originalObjective)),
                                    "bridge original contact-gap identity");
                                bridgeObjectiveDifference = std::max(
                                    bridgeObjectiveDifference, difference);
                                bridgeMaximumGap =
                                    std::max(bridgeMaximumGap, gap);
                            }
                            if (unique)
                                require(
                                    (qPoint.x - directCCD.solution.x).norm() <
                                            1e-6 * (1 + qPoint.x.norm()) &&
                                        (legacyCCD.x - directCCD.solution.x)
                                                .norm() <
                                            1e-6 * (1 + qPoint.x.norm()),
                                    "unique legacy/direct bridge coefficients "
                                    "mismatch");
                            ++bridgeComparisons;
                            supportNormalizedBridgePoints += supportNormalized;
                        }
                    }
        }
}

void bridgeFixtures()
{
    Matrix<double> A = Matrix<double>::Zero(3, 3);
    A.diagonal() << .5, 1, 2;
    Vector<double> b(3);
    b << 2, -1, .7;
    weightCurvatureBridge(A, b);
    A.resize(1, 1);
    A << 1;
    b.resize(1);
    b << 1;
    weightCurvatureBridge(A, b);
    A.resize(2, 4);
    A << 1, 1, -1, 0, 0, 0, 0, 1;
    b.resize(2);
    b << 2, -1;
    weightCurvatureBridge(A, b);
    // Distinct dependent columns and an explicit zero column.
    A.resize(3, 4);
    A << 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 2, 0;
    b.resize(3);
    b << 1, -2, .4;
    weightCurvatureBridge(A, b);
    weightCurvatureBridge(Matrix<double>::Zero(3, 3), b);
    // k=2<n=5: duplicate columns, two independent columns, and a zero column.
    A = Matrix<double>::Zero(3, 5);
    A(0, 0) = A(0, 1) = 1;
    A(1, 2) = 1;
    A(2, 3) = 2;
    b.resize(3);
    b << 2, -1, .7;
    const auto supported =
        nonzeroCurvatureWeights(referenceProjectionCurvatures(A));
    Vector<double> expectedWeights(5);
    expectedWeights << 0, 0, .5, .5, 0;
    require(supported && (*supported - expectedWeights).norm() == 0,
            "analytic k=2<n support weights");
    weightCurvatureBridge(A, b);
    std::mt19937 rng(184);
    std::normal_distribution<double> normal;
    for (int sample = 0; sample < 4; ++sample)
    {
        A.resize(6, 3);
        b.resize(6);
        for (auto &value : A.reshaped())
            value = normal(rng);
        for (auto &value : b)
            value = normal(rng);
        weightCurvatureBridge(A, b, sample % 2 == 0);
    }
}

void selectionAndBounds()
{
    Matrix<double> A = Matrix<double>::Identity(2, 2);
    Vector<double> b(2);
    b << 2, 1;
    CurvatureSelectionContext<double> context{A, b};
    context.delta = .8;
    context.maximumIterations = 20;
    const auto maximal = OrthogonalCurvatureSelector<double>{}.select(context);
    require(maximal.status == CurvatureSelectionStatus::Selected &&
                maximal.q.sum() == 2,
            "orthogonal maximal selector");
    require(ProjectedCurvatureSelector<double>{}.select(context).status ==
                CurvatureSelectionStatus::Unsupported,
            "missing SDP backend not reported");
    const auto projected =
        ProjectedCurvatureSelector<double,
                                   OrthogonalCurvatureProjector<double>>{}
            .select(context);
    require((projected.status == CurvatureSelectionStatus::Selected ||
             projected.status == CurvatureSelectionStatus::WorkLimit) &&
                projected.inner && !projected.outerOptimumCertified &&
                !projected.exactSupergradient && !projected.certifiedLowerBound,
            "outer numerical evidence");
    require(DenseCurvatureValidator<double>{}.validate(A, projected.q).status ==
                CurvatureFeasibility::FeasibleWithinTolerance,
            "outer selected invalid q");
    Matrix<double> coupled(2, 2);
    coupled << 1, .5, 0, std::sqrt(.75);
    CurvatureSelectionContext<double> coupledContext{coupled, b};
    require(
        OrthogonalCurvatureSelector<double>{}.select(coupledContext).status ==
            CurvatureSelectionStatus::Unsupported,
        "coupled maximal diagonal accepted");
    const Vector<double> proposal = Vector<double>::Ones(2);
    require(OrthogonalCurvatureProjector<double>{}
                    .project({Matrix<double>(coupled.transpose() * coupled),
                              proposal})
                    .status == CurvatureProjectionStatus::Unsupported,
            "box used for coupled projection");
    const auto zero = makeCurvatureCoefficients(
        A, b, Vector<double>(Vector<double>::Zero(2)), 1.0);
    Vector<double> x(2);
    x << .2, 0;
    Solution<double> point(.8, x);
    const auto e = evaluateCurvature(A, b, zero, point, 1.0);
    const auto G = curvatureSupergradient(zero, x, 1.0, .8);
    Vector<double> perturb = Vector<double>::Zero(2);
    perturb[0] = 1e-6;
    const auto shifted = makeCurvatureCoefficients(A, b, perturb, 1.0);
    const double finiteDifference =
        (evaluateCurvature(A, b, shifted, point, 1.0).relaxationPrimal -
         e.relaxationPrimal) /
        1e-6;
    require(std::abs(finiteDifference - G[0]) < 1e-6,
            "q supergradient finite difference");
    const auto refit = refitCurvatureSupport(A, b, x, 1.0, .64);
    require(std::abs(refit.constant - 3) < 1e-12 && refit.cardinality == 1,
            "original beta support refit");
    const auto summary = summarizeCurvatureBounds(e, std::make_optional(refit));
    require(!summary.certifiedLowerBound && !summary.gapRigorouslyCertified &&
                summary.gapEstimate.has_value(),
            "primal promoted to certified original lower bound");
    const auto perturbed = evaluateCurvature(A, b, zero, point, 1.0, .2);
    require(!summarizeCurvatureBounds(perturbed).gapEstimate,
            "perturbed lower target used for unperturbed gap");
    using Sample = CurvatureLowerSample<double>;
    std::vector<Sample> samples;
    for (double rho : {0.0, .25, 1.0, 3.0})
        samples.push_back({rho, originalOptimum(A, b, 1, rho), 1, 0,
                           CurvatureCertificateStatus::ExternallyCertified,
                           "analytic orthogonal fixture"});
    samples.push_back({.25, -1, 1, 0,
                       CurvatureCertificateStatus::ExternallyCertified,
                       "weaker duplicate"});
    CurvatureLowerCurve<double> hull(samples);
    require(!hull.evaluate(4), "lower curve extrapolated");
    for (double rho : {0.0, .1, .25, .7, 1.0, 2.0, 3.0})
    {
        const auto lower = hull.evaluate(rho);
        require(lower && lower->lower <= originalOptimum(A, b, 1, rho) + 1e-12,
                "concave lower hull exceeds original optimum");
    }
    require(hull.evaluate(.1)->status ==
                CurvatureCertificateStatus::NumericalEstimate,
            "floating interpolation falsely certified");
    samples[0].status = CurvatureCertificateStatus::NumericalEstimate;
    mustThrow([&] { CurvatureLowerCurve<double> rejected(samples); });
    Solution<double> tiny(.8, Vector<double>::Constant(2, 1e-300));
    require(evaluateCurvature(A, b, zero, tiny, 1.0).contactGap > 1,
            "near-zero support silently treated as exact zero");
}

void interceptAndExtraRidge()
{
    Matrix<double> A(5, 2);
    A << 1, .2, .5, 1, -.4, .3, .1, -.8, .6, .7;
    Vector<double> b(5);
    b << 2, 1, -1, .3, 1.8;
    const Matrix<double> centered = A.rowwise() - A.colwise().mean();
    const Vector<double> targets = b.array() - b.mean();
    const Vector<double> q = Vector<double>::Constant(2, .05);
    for (double epsilon : {0.0, .2})
        for (double delta : {0.0, .3, 1.0})
            for (auto strategy :
                 {Strategy::SequentialFromZeroSolution,
                  Strategy::SequentialFromL2Solution, Strategy::Parallel})
            {
                CCD::Param p;
                p.q = q;
                p.extraRidge = epsilon;
                p.delta = delta;
                p.withIntercept = true;
                p.strategy = strategy;
                p.absoluteTolerance = 1e-12;
                p.relativeTolerance = 1e-12;
                p.recordHistory = true;
                const auto result =
                    WeightedBCRRegressor<double>::fromCurvature(p).solve(A, b);
                if (result.status != CCD::Status::Converged)
                    std::cerr
                        << "CCD status=" << int(result.status)
                        << " epsilon=" << epsilon << " delta=" << delta
                        << " strategy=" << int(strategy)
                        << " KKT=" << result.evaluation.kktResidual
                        << " scaled=" << result.evaluation.normalizedKkt
                        << " gap=" << result.evaluation.fenchelGap
                        << " near-gap=" << result.evaluation.nearZeroFenchelGap
                        << '\n';
                require(result.status == CCD::Status::Converged,
                        "intercept/extra-ridge KKT convergence");
                require(std::abs((b - A * result.solution.x).mean() -
                                 result.solution.intercept) < 1e-12,
                        "direct-q intercept reconstruction");
                require(std::abs(result.evaluation.relaxationPrimal -
                                 convexOracle(centered, targets, q, delta,
                                              epsilon)) < 1e-8,
                        "extra-ridge independent convex oracle");
                require(result.solution.dualityGap < 1e-9,
                        "extra-ridge Fenchel gap");
                for (std::size_t i = 1; i < result.objectiveHistory.size(); ++i)
                    require(
                        result.objectiveHistory[i] <=
                            result.objectiveHistory[i - 1] +
                                1e-11 *
                                    (1 +
                                     std::abs(result.objectiveHistory[i - 1])),
                        "CCD objective increase");
            }
}

void scaledWarmStart()
{
    const Matrix<double> A = Matrix<double>::Ones(1, 1);
    const Vector<double> b = Vector<double>::Zero(1);
    const auto refit = refitCurvatureSupport(
        A, b, Vector<double>(Vector<double>::Zero(1)), 1e-308, 1e308);
    require(
        std::isfinite(refit.solution.delta),
        "support-refit threshold overflowed an avoidable intermediate ratio");
    CCD::Param p;
    p.q = Vector<double>::Zero(1);
    auto warm = CCD(p).solve(A, b);
    warm.solution.x[0] = 1e-150;
    p.delta = 1e150;
    const auto point = CCD(p).solve(A, b, &warm);
    require(point.warmStartAccepted && point.sweeps > 0 &&
                point.solution.x[0] == 0 &&
                point.status == CCD::Status::Converged,
            "near-zero KKT shortcut ignored material Fenchel gap");
}
int main()
{
    try
    {
        scalarTests();
        validationTests();
        legacyAndCache();
        bridgeFixtures();
        selectionAndBounds();
        interceptAndExtraRidge();
        scaledWarmStart();
        genericDirectQContract<float>();
        genericDirectQContract<double>();
        Matrix<double> I = Matrix<double>::Identity(2, 2);
        Vector<double> b(2);
        b << 2, 1;
        compare(I, b, Vector<double>::Ones(2));
        compare(I, b, Vector<double>::Zero(2), true);
        Matrix<double> coupled(2, 2);
        coupled << 1, .5, 0, std::sqrt(.75);
        compare(coupled, b, Vector<double>::Constant(2, .4), true);
        Matrix<double> dependent = Matrix<double>::Ones(1, 2);
        compare(dependent, Vector<double>::Ones(1), Vector<double>::Zero(2));
        Matrix<double> zero = Matrix<double>::Zero(2, 2);
        compare(zero, b, Vector<double>::Zero(2));
        std::cout << "Direct-q curvature tests passed; weight/q bridge points="
                  << bridgeComparisons << " support-normalized points="
                  << supportNormalizedBridgePoints
                  << " k=0 fixtures=" << zeroCurvatureBridgeFixtures
                  << " max relative objective difference="
                  << bridgeObjectiveDifference
                  << " max normalized Fenchel gap=" << bridgeMaximumGap << '\n';
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
