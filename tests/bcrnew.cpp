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
            for (unsigned workers : {1u, 3u})
                for (auto selection : {Solver::Selection::Deterministic,
                                       Solver::Selection::Fast})
                {
                    Solver::Param p;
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
                            s.intercept = (1 - t) * segment.begin.intercept +
                                          t * segment.end.intercept;
                            compareSolution(a, b, s, beta, intercept, unique);
                        }
                    // Target fits also cover both plateaus, including an empty
                    // zero path.
                    for (double delta :
                         {0.0, 0.37 * delta0, delta0, 1.5 * delta0})
                    {
                        p.delta = delta;
                        const auto target = Solver(p).fit(a, b);
                        require(target.status == Solver::Status::Complete,
                                "CCD comparison target incomplete");
                        compareSolution(a, b, target.solution, beta, intercept,
                                        unique);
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
int main()
{
    try
    {
        Matrix<double> a = Matrix<double>::Identity(3, 3);
        Vector<double> b(3);
        b << 2, -0.7, 0.1;
        check(a, b);
        comparePaths(a, b, 0.4);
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
