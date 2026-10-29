#include <iostream>
#include <l0l2/leastsquares/linear/ksi.hpp>
#include <random>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;
void require(bool ok, const char *message)
{
    if (!ok)
        throw std::runtime_error(message);
}
static_assert(PathModel<BCRKSIModel<double>, double>);
static_assert(PathModel<WBCRKSIModel<double>, double>);
static_assert(PathStrategyBundle<PathStrategies<double>, double>);
static_assert(!PathModel<int, double>);
static_assert(!PathStrategyBundle<int, double>);

// Deliberately unresolved lowest-order canonical cell. Ordered execution must
// not silently skip it in favor of a later successful outgoing representative.
struct UnresolvedZeroCell
{
    PathLPResult<double> solve(const Matrix<double> &A, const Vector<double> &b,
                               const Vector<double> &c, double tolerance,
                               std::size_t budget, std::stop_token token = {},
                               bool firstPositive = false) const
    {
        if (A(0, 0) == 1 && b[0] == 0)
        {
            PathLPResult<double> result;
            result.status = PathLPStatus::WorkLimit;
            return result;
        }
        return DensePathSimplex<double>{}.solve(A, b, c, tolerance, budget,
                                                token, firstPositive);
    }
};

double objective(const Matrix<double> &A, const Vector<double> &b,
                 const Solution<double> &s, const PathCoefficients<double> &k,
                 double beta, double epsilon)
{
    double f = (A * s.x + Vector<double>::Constant(b.size(), s.intercept) - b)
                   .squaredNorm() +
               epsilon * s.x.squaredNorm();
    for (Index i = 0; i < s.x.size(); ++i)
    {
        const double u = std::abs(s.x[i]);
        f += u <= k.h[i] * s.delta ? 2 * k.a[i] * s.delta * u - k.q[i] * u * u
                                   : beta * (u * u + s.delta * s.delta);
    }
    return f;
}

void scalar()
{
    using W = WBCRKSI<double>;
    Matrix<double> A = Matrix<double>::Ones(1, 1);
    Vector<double> b = Vector<double>::Ones(1);
    const double event = 1 / std::sqrt(2.0);
    for (auto start : {Strategy::SequentialFromZeroSolution,
                       Strategy::SequentialFromL2Solution})
        for (unsigned workers : {1u, 3u})
            for (auto progress :
                 {PathProgress::Hybrid, PathProgress::CertifiedFullCell})
            {
                W::Param p;
                p.strategy = start;
                p.workers = workers;
                p.tolerance = 1e-10;
                auto disabled =
                    W(p, WBCRKSIModel<double>{Vector<double>::Ones(1)})
                        .fit(A, b);
                require(disabled.status == W::Status::RelocationRequired,
                        "scalar disabled relocation must be partial");
                p.relocation = PathRelocation::Exhaustive;
                p.progress = progress;
                const auto path =
                    W(p, WBCRKSIModel<double>{Vector<double>::Ones(1)})
                        .fit(A, b);
                require(path.status == W::Status::Complete && path.fullPath,
                        "scalar weighted path incomplete");
                require(path.relocations == 1,
                        "scalar jump missing relocation");
                require(std::abs(path.xiZero - event - 1) < 1e-9,
                        "xi zero tail offset");
                require(std::abs(path.evaluateXi(event / 2)->x[0] - .5) < 1e-9,
                        "ridge xi plateau");
                require(std::abs(path.evaluateXi(event + .5)->x[0] - .25) <
                            1e-8,
                        "relocation xi midpoint");
                require(path.evaluateXi(event + 2)->x.isZero(1e-9),
                        "zero xi tail");
                require(!path.solutionAt(event),
                        "relocation delta must be ambiguous");
                const auto interval = path.evaluateDelta(
                    event, W::Result::Representative::Interval);
                require(interval && interval->ambiguous && !interval->value &&
                            std::abs(interval->xiEnd - interval->xiBegin - 1) <
                                1e-9,
                        "inverse xi interval");
                const auto left =
                    path.evaluateDelta(event, W::Result::Representative::Left);
                const auto right =
                    path.evaluateDelta(event, W::Result::Representative::Right);
                require(left && right &&
                            std::abs(left->value->x[0] - .5) < 1e-8 &&
                            std::abs(right->value->x[0]) < 1e-8,
                        "relocation representatives");
                for (double xi :
                     {event / 2, event + .25, event + .75, event + 1.5})
                {
                    const auto value = path.evaluateXi(xi);
                    require(value.has_value(), "scalar xi coverage");
                    const double expected = value->delta < event - 1e-9 ? .5
                                            : value->delta > event + 1e-9
                                                ? 0
                                                : value->x[0];
                    require(std::abs(value->x[0] - expected) < 1e-8,
                            "scalar analytic branch");
                    require(std::abs(objective(A, b, *value, path.coefficients,
                                               1, 0) -
                                     (value->delta <= event
                                          ? .5 + value->delta * value->delta
                                          : 1)) < 1e-8,
                            "scalar analytic objective");
                }
                p.extraRidge = .1;
                const auto smooth =
                    W(p, WBCRKSIModel<double>{Vector<double>::Ones(1)})
                        .fit(A, b);
                require(smooth.status == W::Status::Complete &&
                            !smooth.relocations,
                        "extra ridge must remove jump");
                const double lower = std::sqrt(2.0) / 2.1;
                for (double delta :
                     {0.0, lower, (lower + event) / 2, event, event + 1})
                {
                    const auto value = smooth.solutionAt(delta);
                    require(value.has_value(), "smooth scalar delta coverage");
                    const double expected =
                        delta <= lower   ? 1 / 2.1
                        : delta >= event ? 0
                                         : (1 - std::sqrt(2.0) * delta) / .1;
                    require(std::abs(value->x[0] - expected) < 1e-8,
                            "extra ridge scalar analytic branch");
                }
            }
}

void compareWeighted(const Matrix<double> &A, const Vector<double> &b,
                     bool intercept = false, bool certified = false)
{
    using W = WBCRKSI<double>;
    const Vector<double> omega =
        Vector<double>::Constant(A.cols(), 1.0 / A.cols());
    for (auto start : {Strategy::SequentialFromZeroSolution,
                       Strategy::SequentialFromL2Solution})
        for (auto stop :
             {W::StoppingMode::FirstPositive, W::StoppingMode::RegimeOptimal})
            for (unsigned workers : {1u, 3u})
                for (auto selection :
                     {W::Selection::Deterministic, W::Selection::Fast})
                {
                    W::Param p;
                    p.strategy = start;
                    p.stopping = stop;
                    p.workers = workers;
                    p.selection = selection;
                    p.relocation = PathRelocation::Exhaustive;
                    p.progress = certified ? PathProgress::CertifiedFullCell
                                           : PathProgress::Hybrid;
                    p.withIntercept = intercept;
                    p.tolerance = 1e-10;
                    const auto path =
                        W(p, WBCRKSIModel<double>{omega}).fit(A, b);
                    if (path.status != W::Status::Complete)
                        std::cerr << "weighted status=" << int(path.status)
                                  << " delta=" << path.solution.delta
                                  << " cells=" << path.cells << "\nA=\n"
                                  << A << '\n';
                    require(path.status == W::Status::Complete,
                            "coupled weighted path incomplete");
                    for (const auto &segment : path.curve)
                    {
                        if (!(segment.xiEnd > segment.xiBegin))
                            std::cerr
                                << "zero duration start=" << int(start)
                                << " delta=" << segment.begin.delta << " -> "
                                << segment.end.delta
                                << " xi=" << segment.xiBegin << " -> "
                                << segment.xiEnd << " dx="
                                << (segment.begin.x - segment.end.x).norm()
                                << "\nA=\n"
                                << A << '\n';
                        require(segment.xiEnd > segment.xiBegin,
                                "positive xi duration");
                        const auto value = path.evaluateXi(
                            (segment.xiBegin + segment.xiEnd) / 2);
                        require(value.has_value(), "weighted xi query missing");
                        WeightedBCRImplementation<double> certificate(
                            WeightedBCRImplementation<double>::Param(
                                omega, value->delta, 1, intercept));
                        certificate.prepare(A, b);
                        require(certificate.computeDualityGap(A, b, {},
                                                              *value) < 1e-8,
                                "weighted path Fenchel gap");
                        WeightedBCRRegressor<double> ccd(
                            WeightedBCRRegressor<double>::Param(
                                omega, value->delta, 1, intercept,
                                Strategy::SequentialFromZeroSolution, 1e-13,
                                200000, 1e-13));
                        const auto reference = ccd.fit(A, b);
                        const double f =
                            objective(A, b, *value, path.coefficients, 1, 0);
                        const double expected =
                            objective(A, b, reference, path.coefficients, 1, 0);
                        require(reference.dualityGap < 1e-8 &&
                                    std::abs(f - expected) <
                                        1e-8 * (1 + expected),
                                "weighted CCD objective/gap mismatch");
                        // WBCR minimizers can have different fitted values at a
                        // jump.
                    }
                    for (std::size_t i = 1; i < path.curve.size(); ++i)
                    {
                        require(
                            (path.curve[i - 1].end.x - path.curve[i].begin.x)
                                    .norm() < 1e-8,
                            "xi discontinuity");
                        require(std::abs(path.curve[i - 1].xiEnd -
                                         path.curve[i].xiBegin) < 1e-12,
                                "xi parameter gap");
                    }
                }
}

void limitsAndIdentity()
{
    using B = BCRKSI<double>;
    using W = WBCRKSI<double>;
    Matrix<double> A(2, 3);
    A << 1, 1, 0, 0, 0, 1;
    Vector<double> b(2);
    b << 2, -1;
    const Vector<double> omega = (Vector<double>(3) << .5, .5, 0).finished();
    auto original = B().fit(A, b);
    B::Param fromRidge;
    fromRidge.strategy = Strategy::SequentialFromL2Solution;
    const auto nonvertex = B(fromRidge).fit(A, b);
    require(nonvertex.status == B::Status::Complete &&
                nonvertex.singularAssignments > 0,
            "nonvertex anchor must use singular solve");
    auto weighted = W({}, WBCRKSIModel<double>{omega}).fit(A, b);
    require(weighted.coefficients.q.isZero(),
            "zero projected-curvature identity");
    for (double delta : {0.0, .2, .6, 1.0, 3.0})
    {
        auto x = original.solutionAt(delta), y = weighted.solutionAt(delta);
        require(x && y &&
                    std::abs(objective(A, b, *x, original.coefficients, 1, 0) -
                             objective(A, b, *y, weighted.coefficients, 1, 0)) <
                        1e-8,
                "cross-model identity");
    }
    B::Param p;
    p.maximumAssignments = 1;
    require(B(p).fit(A, b).status == B::Status::WorkLimit,
            "assignment budget status");
    std::stop_source source;
    source.request_stop();
    p.cancellation = source.get_token();
    require(B(p).fit(A, b).status == B::Status::Cancelled,
            "cancellation status");
    W::Param wp;
    wp.relocation = PathRelocation::Exhaustive;
    wp.progress = PathProgress::CertifiedFullCell;
    wp.maximumCells = 1;
    require(W(wp, WBCRKSIModel<double>{Vector<double>::Ones(1)})
                    .fit(Matrix<double>::Ones(1, 1), Vector<double>::Ones(1))
                    .status == W::Status::WorkLimit,
            "cell budget status");
    using SerialStrategies =
        PathStrategies<double, EigenPathFactorization<double>,
                       DensePathSimplex<double>, SerialPathExecutor>;
    using SerialB = BCRKSI<double, SerialStrategies>;
    auto serial = SerialB().fit(A, b);
    require(serial.status == SerialB::Status::Complete,
            "static serial executor");
    Matrix<double> coupled(4, 3);
    coupled << 1, .2, -.4, .2, 1, .3, 1, -.3, .7, -.5, .1, 1;
    Vector<double> target(4);
    target << 2, -1, .5, 1;
    B::Param cold;
    cold.reuseDictionary = false;
    auto fresh = B(cold).fit(coupled, target), warm = B().fit(coupled, target);
    require(fresh.status == B::Status::Complete &&
                warm.status == B::Status::Complete,
            "warm/cold completion");
    require(warm.factorizations <= fresh.factorizations && warm.updates > 0,
            "dictionary reuse accounting");
    for (double delta : {0.0, .1, .4, .8, 2.0})
        require(
            (fresh.solutionAt(delta)->x - warm.solutionAt(delta)->x).norm() <
                1e-8,
            "warm/cold solve comparison");
    bool rejected = false;
    try
    {
        W({}, WBCRKSIModel<double>{Vector<double>::Ones(3)}).fit(A, b);
    }
    catch (const std::invalid_argument &)
    {
        rejected = true;
    }
    require(rejected, "invalid simplex weights");
    DensePathSimplex<double> lp;
    Matrix<double> inequalities(2, 1);
    inequalities << 1, -1;
    Vector<double> bounds(2);
    bounds << 0, -1;
    require(lp.solve(inequalities, bounds, Vector<double>::Ones(1), 1e-10, 100)
                    .status == PathLPStatus::Infeasible,
            "LP phase-I infeasibility");
    bounds << 2, -1;
    const auto feasible =
        lp.solve(inequalities, bounds, Vector<double>::Ones(1), 1e-10, 100);
    require(feasible.status == PathLPStatus::Optimal &&
                std::abs(feasible.x[0] - 2) < 1e-9,
            "LP phase-I feasible optimum");
    require(lp.solve(inequalities, bounds, Vector<double>::Ones(1), 1e-10, 1)
                    .status == PathLPStatus::WorkLimit,
            "LP pivot budget");
    const Matrix<double> one = Matrix<double>::Ones(1, 1);
    const Vector<double> ones = Vector<double>::Ones(1);
    const auto k = WBCRKSIModel<double>{ones}.coefficients(one, ones, 1);
    const auto unresolved = CanonicalPathSearch<double>{}.search(
        one, ones, k, 1, 0, 1 / std::sqrt(2.0), 1, 1 / std::sqrt(2.0),
        UnresolvedZeroCell{}, 1e-10, 100, 100, 5, true, {});
    require(unresolved.status == PathLPStatus::WorkLimit &&
                unresolved.step == 0 && !unresolved.exhaustive,
            "ordered search skipped lower unresolved candidate");
    B::Param partial;
    partial.maximumSegments = 1;
    const auto unfinished = B(partial).fit(coupled, target);
    require(!unfinished.fullPath && !unfinished.xiOriginKnown,
            "partial xi coverage metadata");
    require(
        !unfinished.evaluateXi(
            (unfinished.ridgePlateau->delta + unfinished.solution.delta) / 2),
        "partial xi interpolation across missing coverage");
}

void extraRidgeReference()
{
    using W = WBCRKSI<double>;
    Matrix<double> A(4, 3);
    A << 1, .2, -.4, .2, 1, .3, 1, -.3, .7, -.5, .1, 1;
    Vector<double> b(4);
    b << 2, -1, .5, 1;
    const Vector<double> omega = Vector<double>::Constant(3, 1.0 / 3);
    for (auto start : {Strategy::SequentialFromZeroSolution,
                       Strategy::SequentialFromL2Solution})
    {
        W::Param p;
        p.extraRidge = .2;
        p.strategy = start;
        p.tolerance = 1e-10;
        const auto path = W(p, WBCRKSIModel<double>{omega}).fit(A, b);
        require(path.status == W::Status::Complete && !path.relocations,
                "coupled extra-ridge path");
        const auto &k = path.coefficients;
        for (const auto &segment : path.curve)
        {
            const double delta = (segment.begin.delta + segment.end.delta) / 2;
            const auto value = path.solutionAt(delta);
            require(value.has_value(), "coupled extra-ridge query");
            // Independent scalar coordinate minimization with FIXED
            // construction coefficients. Augmenting A would incorrectly change
            // projected d_i.
            Vector<double> x = Vector<double>::Zero(3), residual = -b;
            bool converged = false;
            for (unsigned sweep = 0; sweep < 200000; ++sweep)
            {
                double change = 0;
                for (Index i = 0; i < 3; ++i)
                {
                    const double z = A.col(i).squaredNorm(),
                                 u = z * x[i] - A.col(i).dot(residual);
                    const double updated =
                        std::abs(u) <= k.a[i] * delta ? 0
                        : std::abs(u) >= (z + 1.2) * k.h[i] * delta
                            ? u / (z + 1.2)
                            : (u - std::copysign(k.a[i] * delta, u)) /
                                  (z + .2 - k.q[i]);
                    change = std::max(change, std::abs(updated - x[i]));
                    residual += A.col(i) * (updated - x[i]);
                    x[i] = updated;
                }
                if (change < 1e-13)
                {
                    converged = true;
                    break;
                }
            }
            require(converged && (x - value->x).norm() < 1e-8,
                    "coupled extra-ridge CCD reference");
            const Vector<double> v =
                -A.transpose() * (A * value->x - b) +
                (k.q.array() - .2).matrix().cwiseProduct(value->x);
            double gap = 0;
            for (Index i = 0; i < 3; ++i)
            {
                const double t = value->x[i], u = std::abs(t),
                             rho = delta * delta;
                const double h = u <= k.h[i] * delta ? 2 * k.a[i] * delta * u
                                                     : k.kappa[i] * t * t + rho;
                gap += std::max(
                    0.0, h + std::max(0.0, v[i] * v[i] / k.kappa[i] - rho) -
                             2 * v[i] * t);
            }
            require(gap / std::max(1.0, objective(A, b, *value, k, 1, .2)) <
                        1e-9,
                    "extra-ridge independent Fenchel gap");
        }
    }
}

int main()
{
    try
    {
        scalar();
        extraRidgeReference();
        limitsAndIdentity();
        Matrix<double> A = Matrix<double>::Identity(3, 3);
        Vector<double> b(3);
        b << 2, 2, -1;
        compareWeighted(A, b);
        A.resize(2, 4);
        A << 1, 1, -1, 0, 0, 0, 0, 1;
        b.resize(2);
        b << 2, -1;
        compareWeighted(A, b);
        std::mt19937 random(71);
        std::normal_distribution<double> normal;
        for (int sample = 0; sample < 8; ++sample)
        {
            A.resize(5, 3);
            b.resize(5);
            for (auto &v : A.reshaped())
                v = normal(random);
            for (auto &v : b)
                v = normal(random);
            compareWeighted(A, b, sample % 2 == 0);
            if (sample < 2)
                compareWeighted(A, b, sample % 2 == 0, true);
        }
        std::cout << "KSI tests passed\n";
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
