#include <iostream>
#include <l0l2/leastsquares/cycliccoordinatedescent/bcr.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/weightedbcr.hpp>
#include <l0l2/leastsquares/otrsaddle.hpp>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;
namespace
{
    void require(bool ok, const char *message)
    {
        if (!ok)
            throw std::runtime_error(message);
    }
    template <class F> void rejects(F f)
    {
        try
        {
            f();
        }
        catch (const std::invalid_argument &)
        {
            return;
        }
        throw std::runtime_error("expected partition/domain rejection");
    }
    // Independent original-node optimum: enumerate undecided supports and
    // solve augmented least squares with QR, charging every selected
    // coordinate.
    double originalMinimum(Matrix<double> a, Vector<double> b,
                           const CoordinateStates &states, double beta,
                           double delta, bool intercept)
    {
        if (intercept)
        {
            a.rowwise() -= a.colwise().mean().eval();
            b.array() -= b.mean();
        }
        const CoordinatePartition p(states, a.cols());
        double best = std::numeric_limits<double>::infinity();
        for (unsigned mask = 0; mask < (1U << p.undecided.size()); ++mask)
        {
            auto support = p.selected;
            for (std::size_t j = 0; j < p.undecided.size(); ++j)
                if (mask & (1U << j))
                    support.push_back(p.undecided[j]);
            Vector<double> x = Vector<double>::Zero(a.cols());
            if (!support.empty())
            {
                Matrix<double> design = Matrix<double>::Zero(
                    a.rows() + Index(support.size()), support.size());
                Vector<double> response = Vector<double>::Zero(design.rows());
                response.head(b.size()) = b;
                for (std::size_t j = 0; j < support.size(); ++j)
                {
                    design.col(Index(j)).head(a.rows()) = a.col(support[j]);
                    design(a.rows() + Index(j), Index(j)) = std::sqrt(beta);
                }
                const Vector<double> y =
                    design.colPivHouseholderQr().solve(response);
                for (std::size_t j = 0; j < support.size(); ++j)
                    x[support[j]] = y[Index(j)];
            }
            best = std::min(best,
                            (a * x - b).squaredNorm() + beta * x.squaredNorm() +
                                beta * delta * delta * double(support.size()));
        }
        return best;
    }

    template <class T> void partitions()
    {
        using CCD = DirectQWeightedBCRRegressor<T>;
        const T beta = T(.7), delta = T(.6);
        const T tolerance = std::is_same_v<T, float> ? T(2e-6) : T(1e-10);
        const T comparison = std::is_same_v<T, float> ? T(3e-4) : T(2e-7);
        Matrix<T> a(5, 3);
        a << 1, 0, 2, 0, 1, -1, 2, -1, 0, -1, 2, 1, 1, 1, -2;
        Vector<T> b(5);
        b << 2, -1, 1, 3, -2;
        Vector<T> weights(3);
        weights << T(.2), T(.3), T(.5);
        for (bool intercept : {false, true})
        {
            WeightedBCRGeometry<T> projection(
                {weights, delta, beta, intercept});
            projection.prepare(a, b);
            for (int assignment = 0; assignment < 27; ++assignment)
            {
                CoordinateStates states(3);
                int code = assignment;
                for (Index j = 0; j < 3; ++j)
                {
                    states[j] = static_cast<CoordinateState>(code % 3);
                    code /= 3;
                }
                typename CCD::Param options;
                options.q = Vector<T>::Zero(3);
                options.beta = beta;
                options.delta = delta;
                options.withIntercept = intercept;
                options.absoluteTolerance = options.relativeTolerance =
                    tolerance;
                const auto direct =
                    CCD(options).solve(a, b, nullptr, nullptr, states);
                const BCRRegressor<T> baseline(
                    {delta, beta, intercept,
                     Strategy::SequentialFromZeroSolution, tolerance});
                const auto bcr = baseline.solve(a, b, nullptr, nullptr, states);
                require(direct.status == CCD::Status::Converged,
                        "partition direct-q did not converge");
                require(std::abs(direct.evaluation.relaxationPrimal -
                                 bcr.evaluation.primal) <
                            comparison * (1 + std::abs(bcr.evaluation.primal)),
                        "q=0 node differs from state-aware BCR");
                require(!direct.evaluation.certifiedLowerBound,
                        "numerical node dual was promoted to a certificate");
                require(
                    direct.evaluation.gapDivisor ==
                        std::max(T(1),
                                 std::abs(direct.evaluation.relaxationPrimal)),
                    "node gap divisor lost paid offset");
                const double optimum = originalMinimum(
                    a.template cast<double>(), b.template cast<double>(),
                    states, double(beta), double(delta), intercept);
                require(
                    direct.evaluation.numericalDualEstimate <=
                        T(optimum) + comparison * (1 + T(optimum)),
                    "node lower estimate exceeds original support enumeration");
                require(direct.evaluation.originalObjective <=
                            direct.evaluation.paidOriginalObjective +
                                comparison,
                        "selected zero lost candidate/node distinction");
                Vector<T> residual = a * direct.solution.x - b;
                residual.array() += direct.solution.intercept;
                require(
                    (direct.solution.grad - a.transpose() * residual).norm() <
                        comparison * (1 + direct.solution.grad.norm()),
                    "partition loss gradient is stale or reduced");
                for (Index j = 0; j < 3; ++j)
                    if (states[j] == CoordinateState::Zero)
                        require(direct.solution.x[j] == 0,
                                "fixed-zero coordinate moved");
                options.q = projection.q;
                const auto fixed =
                    CCD(options).solve(a, b, nullptr, nullptr, states);
                const WeightedBCRRegressor<T> weighted(
                    {weights, delta, beta, intercept,
                     Strategy::SequentialFromZeroSolution, tolerance});
                const auto adapted =
                    weighted.solve(a, b, nullptr, nullptr, states);
                require(adapted.status == decltype(adapted.status)::Converged,
                        "weighted node did not converge");
                require(
                    std::abs(fixed.evaluation.relaxationPrimal -
                             adapted.evaluation.relaxationPrimal) <
                        comparison *
                            (1 + std::abs(fixed.evaluation.relaxationPrimal)),
                    "weighted/direct-q partition mismatch");
                require(
                    fixed.evaluation.numericalDualEstimate <=
                        T(optimum) + comparison * (1 + T(optimum)),
                    "weighted lower estimate exceeds original node optimum");
            }
        }
        a = Matrix<T>::Identity(3, 3);
        b = Vector<T>::Constant(3, T(2));
        typename CCD::Param options;
        options.q = Vector<T>::Zero(3);
        options.beta = beta;
        options.delta = delta;
        options.absoluteTolerance = options.relativeTolerance = tolerance;
        const auto root = CCD(options).solve(a, b);
        CoordinateStates child(3);
        child << CoordinateState::Zero, CoordinateState::Nonzero,
            CoordinateState::Unknown;
        const auto warm = CCD(options).solve(a, b, &root, nullptr, child);
        require(
            warm.warmStartAccepted && warm.solution.x[0] == 0 &&
                warm.nodeIdentity != root.nodeIdentity,
            "parent-to-child primal warm transition or node identity failed");
        require(std::abs(warm.solution.grad[0] + T(2)) < comparison,
                "excluded gradient was silently replaced by zero");
        b.setZero();
        const CoordinateStates selected =
            CoordinateStates::Constant(3, CoordinateState::Nonzero);
        const auto paid = CCD(options).solve(a, b, nullptr, nullptr, selected);
        require(paid.solution.x.isZero(T(0)) &&
                    paid.evaluation.originalObjective == 0 &&
                    std::abs(paid.evaluation.relaxationPrimal -
                             T(3) * beta * delta * delta) < comparison,
                "selected zero coefficients lost unconditional rho charges");
        const CoordinatePartition map(child, 3);
        require(map.allowed == std::vector<Index>({1, 2}) &&
                    map.originalToAllowed == std::vector<Index>({-1, 0, 1}) &&
                    map.undecided == std::vector<Index>({2}),
                "partition maps use reduced instead of original indices");
        rejects([&] {
            CoordinatePartition bad(
                CoordinateStates::Constant(2, CoordinateState::Unknown), 3);
        });
        CoordinateStates invalid = child;
        invalid[0] = static_cast<CoordinateState>(99);
        rejects([&] { CoordinatePartition bad(invalid, 3); });
        Matrix<T> singular = Matrix<T>::Ones(1, 2);
        Vector<T> response = Vector<T>::Constant(1, T(1.5));
        options.q.resize(0);
        options.kappa.resize(2);
        options.kappa << T(2), T(-5);
        options.beta = 1;
        options.delta = 1;
        CoordinateStates excluded(2);
        excluded << CoordinateState::Unknown, CoordinateState::Zero;
        const auto boundary =
            CCD(options).solve(singular, response, nullptr, nullptr, excluded);
        require(
            boundary.status == CCD::Status::Converged &&
                boundary.solution.x[1] == 0,
            "allowed PSD boundary was checked against excluded coordinates");
        options.kappa[0] = T(3);
        rejects([&] {
            CCD(options).solve(singular, response, nullptr, nullptr, excluded);
        });
        options.delta = 0;
        const auto noPenalty =
            CCD(options).solve(singular, response, nullptr, nullptr, excluded);
        require(noPenalty.status == CCD::Status::Converged &&
                    std::abs(noPenalty.solution.x[0] - T(.75)) < comparison,
                "rho=0 incorrectly required curvature feasibility");
        options.delta = 1;
        options.kappa[0] = T(1.5);
        excluded[1] = CoordinateState::Nonzero;
        const auto range =
            CCD(options).solve(singular, response, nullptr, nullptr, excluded);
        require(range.status == CCD::Status::Converged &&
                    std::isfinite(range.evaluation.numericalDualEstimate),
                "singular node quadratic dual range handling failed");
        OTRInnerProblem<T> problem{singular, response, T(1),
                                   T(1),     T(0),     excluded};
        OTRMinimizationRequest<T> request;
        request.kappa = options.kappa;
        request.absoluteTolerance = request.relativeTolerance = tolerance;
        typename OTRCCDMinimizer<T>::Workspace workspace;
        const auto inner =
            OTRCCDMinimizer<T>{}.solve(problem, request, workspace);
        require(inner.status == OTRInnerStatus::Converged &&
                    inner.evaluation.partitionIdentity != 0,
                "OTR CCD ignored node states");
        typename OTRPathMinimizer<T>::Workspace pathWorkspace;
        require(OTRPathMinimizer<T>{}
                        .solve(problem, request, pathWorkspace)
                        .status == OTRInnerStatus::UnsupportedPartition,
                "path oracle silently ignored unsupported partitions");
        // Wide all-zero-curvature roots and all-selected nodes use A-products,
        // not a feature-by-feature Gram matrix. Reference is a 3-by-3 row
        // solve.
        Matrix<T> wide(3, 3072);
        for (Index j = 0; j < wide.cols(); ++j)
        {
            wide(0, j) = T(j % 7 - 3) / T(7);
            wide(1, j) = T(j % 11 - 5) / T(11);
            wide(2, j) = T(j % 13 - 6) / T(13);
        }
        const Vector<T> target = (Vector<T>(3) << 1, T(-2), T(.5)).finished();
        options.beta = 1;
        options.delta = 1;
        options.kappa = Vector<T>::Zero(wide.cols());
        const auto widePoint = CCD(options).solve(wide, target);
        Matrix<T> row = wide * wide.transpose();
        row.diagonal().array() += 1;
        const Vector<T> expected = wide.transpose() * row.ldlt().solve(target);
        require(widePoint.status == CCD::Status::Converged &&
                    (widePoint.solution.x - expected).norm() < comparison,
                "matrix-free wide ridge/dual result differs from row-space "
                "reference");
    }
} // namespace
int main()
{
    try
    {
        partitions<float>();
        partitions<double>();
        std::cout << "CCD partition regressions passed\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
