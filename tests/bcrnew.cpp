#include "../examples/simu.hpp"
#include <iostream>
#include <l0l2/leastsquares/cycliccoordinatedescent/bcr.hpp>
#include <l0l2/leastsquares/linear/bcrnew.hpp>
#include <random>
using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;
using Solver = BCRNEW<double>;
void require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

double maximumContinuationGap = 0, maximumCCDGap = 0,
       maximumObjectiveDifference = 0;
std::size_t comparisons = 0;

// Independent primal and dual objectives. Centering the dual residual makes
// it feasible for an unpenalized intercept, including imperfect CCD iterates.
std::pair<double, double> objectiveAndGap(const Matrix<double> &a,
                                          const Vector<double> &b,
                                          const Solution<double> &s,
                                          double beta, bool intercept)
{
    Vector<double> residual =
        a * s.x + Vector<double>::Constant(b.size(), s.intercept) - b;
    double primal = residual.squaredNorm();
    const double rho = beta * s.delta * s.delta;
    for (double x : s.x)
        primal += std::abs(x) <= s.delta ? 2 * beta * s.delta * std::abs(x)
                                         : beta * x * x + rho;
    if (intercept)
        residual.array() -= residual.mean();
    Vector<double> gradient = a.transpose() * residual;
    double dual = -residual.squaredNorm() - 2 * b.dot(residual);
    for (double g : gradient)
        dual -= std::max(0.0, g * g / beta - rho);
    const double gap = primal - dual;
    require(std::isfinite(primal) && std::isfinite(gap),
            "nonfinite comparison objective/gap");
    require(gap >= -1e-10 * (1 + primal), "weak duality violation");
    return {primal, std::max(0.0, gap) / (primal > 0 ? primal : 1)};
}

void compareSolution(const Matrix<double> &a, const Vector<double> &b,
                     const Solution<double> &continuation, double beta,
                     bool intercept, bool unique)
{
    const auto [objective, gap] =
        objectiveAndGap(a, b, continuation, beta, intercept);
    BCRImplementation<double>::Param parameters(
        continuation.delta, beta, intercept,
        Strategy::SequentialFromZeroSolution, 1e-12, 200000, 1e-13);
    BCRImplementation<double> certificate(parameters);
    const double certified =
        certificate.computeDualityGap(a, b, {}, continuation);
    require(std::isfinite(certified) && certified < 1e-8 && gap < 1e-8,
            "BCRNEW Fenchel gap too large");
    require(std::abs(certified - gap) < 1e-10,
            "BCRNEW independent/certificate gap mismatch");
    maximumContinuationGap = std::max(maximumContinuationGap, gap);
    // Do not read BCRNEW's default Solution::dualityGap as a certificate.
    for (auto strategy :
         {Strategy::SequentialFromZeroSolution,
          Strategy::SequentialFromL2Solution, Strategy::Parallel})
    {
        BCRRegressor<double> ccd(
            BCRRegressor<double>::Param(continuation.delta, beta, intercept,
                                        strategy, 1e-12, 200000, 1e-13));
        const auto reference = ccd.fit(a, b);
        const auto [referenceObjective, referenceGap] =
            objectiveAndGap(a, b, reference, beta, intercept);
        const double difference = std::abs(objective - referenceObjective) /
                                  (1 + std::abs(referenceObjective));
        require(std::isfinite(reference.dualityGap) &&
                    reference.dualityGap < 1e-8 && referenceGap < 1e-8,
                "CCD Fenchel gap too large");
        require(std::abs(referenceGap - reference.dualityGap) < 1e-10,
                "CCD independent/reported gap mismatch");
        require(difference < 1e-8, "BCRNEW/CCD objective mismatch");
        require((a * (continuation.x - reference.x) +
                 Vector<double>::Constant(b.size(), continuation.intercept -
                                                        reference.intercept))
                        .norm() < 1e-6 * (1 + b.norm()),
                "BCRNEW/CCD prediction mismatch");
        if (unique)
        {
            require((continuation.x - reference.x).norm() <
                        1e-6 * (1 + reference.x.norm()),
                    "BCRNEW/CCD coefficient mismatch");
            require(std::abs(continuation.intercept - reference.intercept) <
                        1e-6 * (1 + std::abs(reference.intercept)),
                    "BCRNEW/CCD intercept mismatch");
        }
        maximumCCDGap = std::max(maximumCCDGap, referenceGap);
        maximumObjectiveDifference =
            std::max(maximumObjectiveDifference, difference);
        ++comparisons;
    }
}

void comparePaths(const Matrix<double> &a, const Vector<double> &b,
                  double beta = 1, bool intercept = false)
{
    Matrix<double> centered = a;
    Vector<double> targets = b;
    if (intercept)
    {
        centered.rowwise() -= a.colwise().mean();
        targets.array() -= b.mean();
    }
    const bool unique = centered.colPivHouseholderQr().rank() == a.cols();
    const double delta0 =
        (centered.transpose() * targets).cwiseAbs().maxCoeff() / beta;
    for (auto strategy : {Strategy::SequentialFromZeroSolution,
                          Strategy::SequentialFromL2Solution})
        for (auto mode : {Solver::StoppingMode::FirstPositive,
                          Solver::StoppingMode::RegimeOptimal})
            for (bool avoidGram : {false, true})
                for (unsigned workers : {1u, 3u})
                    for (auto selection : {Solver::Selection::Deterministic,
                                           Solver::Selection::Fast})
                    {
                        Solver::Param p;
                        p.avoidGram = avoidGram;
                        p.extendFirstPositive = avoidGram;
                        p.directionFirst = avoidGram;
                        p.virtualAlternatives = avoidGram;
                        p.beta = beta;
                        p.withIntercept = intercept;
                        p.strategy = strategy;
                        p.stopping = mode;
                        p.workers = workers;
                        p.selection = selection;
                        p.blockingAcceleration = false;
                        p.tolerance = 1e-10;
                        const auto path = Solver(p).fit(a, b);
                        require(path.status == Solver::Status::Complete,
                                "CCD comparison path incomplete");
                        for (const auto &segment : path.segments)
                            for (double t : {0.0, 0.5, 1.0})
                            {
                                Solution<double> s(
                                    (1 - t) * segment.begin.delta +
                                        t * segment.end.delta,
                                    Vector<double>((1 - t) * segment.begin.x +
                                                   t * segment.end.x));
                                s.intercept =
                                    (1 - t) * segment.begin.intercept +
                                    t * segment.end.intercept;
                                const auto lookup = path.solutionAt(s.delta);
                                require(
                                    lookup.has_value(),
                                    "path lookup missing covered threshold");
                                require(lookup->delta == s.delta &&
                                            (lookup->x - s.x).norm() <
                                                1e-12 * (1 + s.x.norm()),
                                        "path lookup interpolation");
                                require(
                                    std::abs(lookup->intercept - s.intercept) <
                                        1e-12 * (1 + std::abs(s.intercept)),
                                    "path lookup intercept");
                                const Vector<double> expectedGradient =
                                    a.transpose() *
                                    (a * lookup->x +
                                     Vector<double>::Constant(
                                         b.size(), lookup->intercept) -
                                     b);
                                require(
                                    (lookup->grad - expectedGradient).norm() <
                                        1e-10 * (1 + expectedGradient.norm()),
                                    "path lookup gradient");
                                compareSolution(a, b, *lookup, beta, intercept,
                                                unique);
                                compareSolution(a, b, s, beta, intercept,
                                                unique);
                            }
                        for (double delta :
                             {0.0, 0.5 * path.ridgePlateau->delta,
                              path.ridgePlateau->delta, delta0, 2 * delta0 + 1})
                        {
                            const auto plateau = path.solutionAt(delta);
                            require(plateau && plateau->delta == delta,
                                    "endpoint plateau threshold metadata");
                            compareSolution(a, b, *plateau, beta, intercept,
                                            unique);
                        }
                        // Query thresholds independently of segment locations,
                        // then compare lookup with fresh target fits and all
                        // three CCD initialization strategies, including both
                        // plateaus.
                        for (double fraction :
                             {0.0, 0.13, 0.37, 0.61, 0.89, 1.0, 1.5})
                        {
                            const double delta = fraction * delta0;
                            const auto lookup = path.solutionAt(delta);
                            require(
                                lookup && lookup->delta == delta,
                                "threshold-grid lookup missing or wrong delta");
                            compareSolution(a, b, *lookup, beta, intercept,
                                            unique);
                            p.delta = delta;
                            const auto target = Solver(p).fit(a, b);
                            require(target.status == Solver::Status::Complete,
                                    "CCD comparison target incomplete");
                            compareSolution(a, b, target.solution, beta,
                                            intercept, unique);
                            const auto [lookupObjective, lookupGap] =
                                objectiveAndGap(a, b, *lookup, beta, intercept);
                            const auto [targetObjective, targetGap] =
                                objectiveAndGap(a, b, target.solution, beta,
                                                intercept);
                            require(
                                std::abs(lookupObjective - targetObjective) <
                                    1e-8 * (1 + std::abs(targetObjective)),
                                "lookup/fresh-target objective mismatch");
                            require(lookupGap < 1e-8 && targetGap < 1e-8,
                                    "lookup/fresh-target gap mismatch");
                            if (unique)
                                require(
                                    (lookup->x - target.solution.x).norm() <
                                        1e-7 * (1 + target.solution.x.norm()),
                                    "lookup/fresh-target coefficient mismatch");
                        }
                    }
}
void check(const Matrix<double> &a, const Vector<double> &b)
{
    for (auto strategy : {Strategy::SequentialFromZeroSolution,
                          Strategy::SequentialFromL2Solution})
        for (auto mode : {Solver::StoppingMode::FirstPositive,
                          Solver::StoppingMode::RegimeOptimal})
            for (bool acceleration : {false, true})
                for (unsigned workers : {1u, 3u})
                    for (auto selection : {Solver::Selection::Deterministic,
                                           Solver::Selection::Fast})
                    {
                        Solver::Param p;
                        p.strategy = strategy;
                        p.stopping = mode;
                        p.blockingAcceleration = acceleration;
                        p.tolerance = 1e-10;
                        p.workers = workers;
                        p.selection = selection;
                        auto result = Solver(p).fit(a, b);
                        if (result.status != Solver::Status::Complete)
                            std::cerr
                                << "status=" << int(result.status)
                                << " strategy=" << int(strategy)
                                << " acceleration=" << acceleration
                                << " delta=" << result.solution.delta
                                << " assignments=" << result.assignments
                                << " singular=" << result.singularAssignments
                                << "\nA=\n"
                                << a << "\nb=" << b.transpose() << '\n';
                        require(result.status == Solver::Status::Complete,
                                "path incomplete");
                        for (std::size_t i = 1; i < result.segments.size(); ++i)
                        {
                            require((result.segments[i - 1].end.x -
                                     result.segments[i].begin.x)
                                            .norm() == 0,
                                    "anchor relocation");
                            require(result.segments[i - 1].end.delta ==
                                        result.segments[i].begin.delta,
                                    "parameter discontinuity");
                        }
                        for (const auto &segment : result.segments)
                        {
                            require(segment.optimalityResidual < 1e-8,
                                    "segment residual");
                            require(
                                (segment.begin.x - segment.end.x).allFinite(),
                                "nonfinite segment");
                            const double d =
                                (segment.begin.delta + segment.end.delta) / 2;
                            const Vector<double> x =
                                (segment.begin.x + segment.end.x) / 2;
                            const Vector<double> g =
                                a.transpose() * (a * x - b);
                            for (Index i = 0; i < x.size(); ++i)
                                require(
                                    std::abs(x[i]) < 1e-8
                                        ? std::abs(g[i]) <= d + 1e-7
                                        : std::abs(
                                              g[i] +
                                              std::copysign(
                                                  std::max(d, std::abs(x[i])),
                                                  x[i])) < 1e-7,
                                    "independent KKT");
                        }
                        p.delta = 0.3;
                        auto target = Solver(p).fit(a, b);
                        require(target.status == Solver::Status::Complete &&
                                    std::abs(target.solution.delta - 0.3) <
                                        1e-9,
                                "target");
                        require(Solver(p).fit(a, b).status ==
                                    Solver::Status::Complete,
                                "repeat fit");
                    }
}
template <std::floating_point Scalar> void checkSmallBetaContinuation()
{
    using Path = BCRNEW<Scalar>;
    Matrix<Scalar> a(2, 2);
    a << 7, 3, 2, 5;
    Vector<Scalar> b(2), expected(2);
    b << 1000, 700;
    // Both coordinates are positive and inside the BCR threshold. Solve the
    // resulting two Lasso stationarity equations independently in closed form.
    expected << Scalar(34 * 8380 - 31 * 6480) / Scalar(841),
        Scalar(53 * 6480 - 31 * 8380) / Scalar(841);
    typename Path::Param param;
    param.beta = Scalar(0.001);
    param.delta = Scalar(20000);
    param.tolerance =
        std::is_same_v<Scalar, float> ? Scalar(1e-6) : Scalar(1e-10);
    const Scalar relativeTolerance =
        std::is_same_v<Scalar, float> ? Scalar(1e-5) : Scalar(1e-10);
    for (bool reuse : {false, true})
    {
        param.reuseDictionary = reuse;
        const auto result = Path(param).fit(a, b);
        require(result.status == Path::Status::Complete &&
                    result.solution.delta == param.delta,
                "small-beta continuation did not reach target");
        require((result.solution.x - expected).norm() <=
                    relativeTolerance * (1 + expected.norm()),
                "small-beta continuation disagrees with analytic solution");
    }
}

void checkDiabetesContinuation()
{
    const auto [a, b] = l0l2::linearmodel::diabetes<double>();
    Solver::Param param;
    param.beta = 0.001;
    param.delta = 20000;
    param.tolerance = 1e-10;
    param.relocation = PathRelocation::Exhaustive;
    for (bool reuse : {false, true})
    {
        param.reuseDictionary = reuse;
        const auto result = Solver(param).fit(a, b);
        require(result.status == Solver::Status::Complete &&
                    result.solution.delta == param.delta,
                "diabetes small-beta continuation did not reach target");
        require(
            objectiveAndGap(a, b, result.solution, param.beta, false).second <
                1e-10,
            "diabetes small-beta continuation has a nonzero Fenchel gap");
        compareSolution(a, b, result.solution, param.beta, false, true);
    }
}

int main()
{
    try
    {
        Solver::Param positional{1,
                                 -1,
                                 1e-10,
                                 Strategy::SequentialFromZeroSolution,
                                 Solver::StoppingMode::RegimeOptimal,
                                 Solver::Selection::Deterministic,
                                 1,
                                 10000,
                                 false,
                                 false,
                                 0,
                                 PathRelocation::Disabled,
                                 PathProgress::Hybrid,
                                 1000000,
                                 100000,
                                 100000,
                                 1,
                                 {}};
        require(!positional.blockingAcceleration && !positional.avoidGram,
                "new controls changed legacy positional parameters");
        checkSmallBetaContinuation<float>();
        checkSmallBetaContinuation<double>();
        checkDiabetesContinuation();
        Matrix<double> a = Matrix<double>::Identity(3, 3);
        Vector<double> b(3);
        b << 2, -0.7, 0.1;
        check(a, b);
        comparePaths(a, b, 0.4);
        const auto lookupPath = Solver().fit(a, b);
        const auto upper = lookupPath.solutionAt(3.0);
        require(upper && upper->delta == 3 && upper->x.isZero(),
                "zero plateau lookup");
        require(!Solver::Result{}.solutionAt(0.0), "empty path lookup");
        const auto exact = lookupPath.solutionAt(lookupPath.solution.delta);
        require(exact && (exact->x - lookupPath.solution.x).norm() == 0,
                "exact endpoint lookup");
        for (double invalidDelta :
             {-1.0, std::numeric_limits<double>::infinity(),
              std::numeric_limits<double>::quiet_NaN()})
        {
            bool threw = false;
            try
            {
                lookupPath.solutionAt(invalidDelta);
            }
            catch (const std::invalid_argument &)
            {
                threw = true;
            }
            require(threw, "lookup threshold validation");
        }
        a.resize(2, 4);
        a << 1, 1, 0, 0, 0, 0, 1, 0;
        b.resize(2);
        b << 2, -1;
        check(a, b);
        comparePaths(a, b, 2.3);
        Solver::Param singular;
        singular.blockingAcceleration = false;
        require(Solver(singular).fit(a, b).singularAssignments > 0,
                "singular branch untested");
        auto serial = Solver(singular).fit(a, b);
        singular.workers = 3;
        for (int repeat = 0; repeat < 3; ++repeat)
        {
            auto parallel = Solver(singular).fit(a, b);
            require(parallel.segments.size() == serial.segments.size(),
                    "deterministic segment count");
            for (std::size_t i = 0; i < serial.segments.size(); ++i)
            {
                require(std::abs(parallel.segments[i].end.delta -
                                 serial.segments[i].end.delta) < 1e-9,
                        "deterministic thresholds");
                require((parallel.segments[i].end.x - serial.segments[i].end.x)
                                .norm() < 1e-9,
                        "deterministic coefficients");
            }
        }
        check(a, Vector<double>::Zero(2));
        comparePaths(a, Vector<double>::Zero(2));
        Solver::Param centered;
        centered.withIntercept = true;
        centered.delta = 0.2;
        Matrix<double> shifted(4, 2);
        shifted << 1, 0, 2, 1, 3, 0, 4, -1;
        Vector<double> target(4);
        target << 5, 6, 8, 9;
        auto centeredResult = Solver(centered).fit(shifted, target);
        comparePaths(shifted, target, 0.7, true);
        require(centeredResult.status == Solver::Status::Complete,
                "intercept fit");
        require(std::abs((target - shifted * centeredResult.solution.x).mean() -
                         centeredResult.solution.intercept) < 1e-10,
                "intercept reconstruction");
        Solver::Param limited;
        limited.maximumSegments = 1;
        require(Solver(limited)
                        .fit(Matrix<double>::Identity(3, 3),
                             Vector<double>::Ones(3))
                        .status == Solver::Status::SegmentLimit,
                "segment limit status");
        const auto partial = Solver(limited).fit(a, b);
        require(partial.status == Solver::Status::SegmentLimit,
                "partial lookup fixture");
        require(partial.solutionAt(partial.solution.delta).has_value(),
                "partial path endpoint lookup");
        require(partial.solutionAt(0).has_value(),
                "partial path ridge plateau");
        const double missing =
            (partial.ridgePlateau->delta + partial.solution.delta) / 2;
        require(missing > partial.ridgePlateau->delta &&
                    !partial.solutionAt(missing),
                "partial path interior extrapolation");
        Solver::Param plateau;
        plateau.delta = 3;
        const auto pointOnly = Solver(plateau).fit(
            Matrix<double>::Identity(3, 3), Vector<double>::Ones(3));
        require(pointOnly.segments.empty() &&
                    pointOnly.solutionAt(3).has_value(),
                "single solution lookup");
        require(pointOnly.solutionAt(0).has_value() &&
                    pointOnly.solutionAt(20)->x.isZero(),
                "target-only endpoint plateaus");
        bool invalid = false;
        try
        {
            Solver::Param bad;
            bad.workers = 0;
            Solver ignored(bad);
        }
        catch (const std::invalid_argument &)
        {
            invalid = true;
        }
        require(invalid, "parameter validation");
        std::mt19937 rng(42);
        std::normal_distribution<double> normal;
        for (int sample = 0; sample < 20; ++sample)
        {
            a.resize(5, 4);
            b.resize(5);
            for (auto &v : a.reshaped())
                v = normal(rng);
            for (auto &v : b)
                v = normal(rng);
            check(a, b);
            comparePaths(a, b, sample % 2 == 0 ? 0.5 : 2.0);
        }
        a.resize(3, 5);
        b.resize(3);
        for (auto &v : a.reshaped())
            v = normal(rng);
        for (auto &v : b)
            v = normal(rng);
        check(a, b);
        comparePaths(a, b);
        // A perturbed iterate must fail the same gap threshold used above.
        Solution<double> perturbed(0.3, Vector<double>::Ones(a.cols()) * 10);
        require(objectiveAndGap(a, b, perturbed, 1, false).second > 1e-3,
                "gap comparison negative control");
        std::cout << "BCRNEW tests passed; CCD comparisons=" << comparisons
                  << " max BCRNEW gap=" << maximumContinuationGap
                  << " max CCD gap=" << maximumCCDGap
                  << " max relative objective difference="
                  << maximumObjectiveDifference << '\n';
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
