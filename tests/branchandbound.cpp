#include <atomic>
#include <iostream>
#include <l0l2/leastsquares/branchandbound/solver.hpp>
#include <random>
using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;
void require(bool value, const char *message)
{
    if (!value)
        throw std::runtime_error(message);
}
template <class F> void rejects(F operation)
{
    bool rejected = false;
    try
    {
        operation();
    }
    catch (const std::exception &)
    {
        rejected = true;
    }
    require(rejected, "expected rejection");
}
static_assert(NodeBoundStrategy<BBStateBCRBound<double>, double>);
static_assert(NodeBoundStrategy<BBStateCurvatureBound<double>, double>);
static_assert(
    !CertifiedNodeBoundStrategy<BBStateCurvatureBound<double>, double>);
static_assert(NodeBoundStrategy<BBReducedBound<double>, double>);
static_assert(NodeBoundStrategy<BBOTRBound<double>, double>);
static_assert(NodeReductionStrategy<BBDenseReducer<double>, double>);
static_assert(!CertifiedNodeBoundStrategy<BBReducedBound<double>, double>);
static_assert(!IncrementalNodeBoundStrategy<BBReducedBound<double>, double>);

double original(const Matrix<double> &A, const Vector<double> &b,
                const Solution<double> &x, double beta, double delta)
{
    return (A * x.x + Vector<double>::Constant(b.size(), x.intercept) - b)
               .squaredNorm() +
           beta * x.x.squaredNorm() +
           beta * delta * delta * (x.x.array() != 0).count();
}
double exhaustive(Matrix<double> A, Vector<double> b, double beta, double delta,
                  bool intercept)
{
    if (intercept)
    {
        A.rowwise() -= A.colwise().mean().eval();
        b.array() -= b.mean();
    }
    double best = b.squaredNorm();
    for (unsigned mask = 0; mask < (1U << A.cols()); ++mask)
    {
        std::vector<Index> indices;
        for (Index j = 0; j < A.cols(); ++j)
            if (mask & (1U << j))
                indices.push_back(j);
        Matrix<double> B(A.rows(), indices.size());
        for (std::size_t j = 0; j < indices.size(); ++j)
            B.col(j) = A.col(indices[j]);
        Vector<double> x = Vector<double>::Zero(A.cols());
        if (indices.size())
        {
            Matrix<double> G = B.transpose() * B;
            G.diagonal().array() += beta;
            const Vector<double> y = G.ldlt().solve(B.transpose() * b);
            for (std::size_t j = 0; j < indices.size(); ++j)
                x[indices[j]] = y[j];
        }
        best =
            std::min(best, (A * x - b).squaredNorm() + beta * x.squaredNorm() +
                               beta * delta * delta * (x.array() != 0).count());
    }
    return best;
}
struct WeakBound
{
    struct Workspace
    {
    };
    BBNodeBoundResult<double> solve(const BBNodeContext<double> &c,
                                    const BBBoundRequest<double> &,
                                    Workspace &) const
    {
        auto r = bbBoundResult(c);
        if (!c.reduced.free.empty())
        {
            r.status = BBBoundStatus::Inconclusive;
            r.primal = c.reduced.targets.squaredNorm() + c.reduced.offset;
            r.numericalLower = 0;
        }
        return r;
    }
};
struct FailedBound
{
    struct Workspace
    {
    };
    BBNodeBoundResult<double> solve(const BBNodeContext<double> &,
                                    const BBBoundRequest<double> &,
                                    Workspace &) const
    {
        throw std::runtime_error("intentional inner failure");
    }
};
struct WrongTargetBound
{
    struct Workspace
    {
    };
    BBNodeBoundResult<double> solve(const BBNodeContext<double> &c,
                                    const BBBoundRequest<double> &,
                                    Workspace &) const
    {
        auto r = bbBoundResult(c);
        r.targetIdentity++;
        r.status = BBBoundStatus::Converged;
        r.primal = 100;
        r.numericalLower = 100;
        return r;
    }
};
struct SpyKappaValidator
{
    std::shared_ptr<std::atomic<int>> calls;
    CurvatureValidation<double> validate(const Matrix<double> &A,
                                         const Vector<double> &k,
                                         double beta) const
    {
        ++*calls;
        return DenseKappaValidator<double>{}.validate(A, k, beta);
    }
};
struct ThrowingExecutor
{
    std::vector<BBWork<double>>
    run(const std::vector<std::function<BBWork<double>()>> &) const
    {
        throw std::runtime_error("intentional worker launch failure");
    }
};
struct WrongInner
{
    using Workspace = OTRCCDMinimizer<double>::Workspace;
    OTRMinimizationResult<double> solve(const OTRInnerProblem<double> &p,
                                        const OTRMinimizationRequest<double> &r,
                                        Workspace &w) const
    {
        auto result = OTRCCDMinimizer<double>{}.solve(p, r, w);
        result.evaluation.extraRidge = .1;
        return result;
    }
};
struct BelowRidge
{
    Vector<double> select(const BBNodeContext<double> &context) const
    {
        return Vector<double>::Constant(context.reduced.free.size(),
                                        .5 * context.problem.beta);
    }
};
void certificates()
{
    Matrix<double> A = Matrix<double>::Zero(2, 2);
    Vector<double> b = Vector<double>::Zero(2);
    CoordinateStates states =
        CoordinateStates::Constant(2, CoordinateState::Zero);
    states[0] = CoordinateState::Nonzero;
    Solution<double> zero(.5, Vector<double>::Zero(2));
    for (double beta : {.1, 1.0, 10.0})
    {
        BCRImplementation<double> bcr({.5, beta});
        const auto evidence = bcr.computeCertificate(A, b, states, zero);
        require(evidence.primal == beta * .25 && evidence.absoluteGap == 0 &&
                    evidence.numericalDualEstimate == evidence.primal,
                "paid selected zero certificate");
        require(bcr.computeDualityGap(A, b, states, zero) == 0,
                "relative paid gap");
        b[0] = .2;
        const auto at = bcr.computeCertificate(A, b, states, zero);
        require(std::abs(at.primal - (.04 + beta * .25)) < 1e-14,
                "explicit primal mismatch");
        b.setZero();
    }
    A = Matrix<double>::Identity(2, 2);
    b << .3, -.2;
    states.setConstant(CoordinateState::Unknown);
    for (double scale : {0.0, .1, 1.0, 10.0})
    {
        const Vector<double> response = b * scale;
        BCRImplementation<double> bcr({.7, 1});
        const auto evidence = bcr.computeCertificate(A, response, states, zero);
        const double normalized =
            bcr.computeDualityGap(A, response, states, zero);
        require(std::abs(evidence.absoluteGap -
                         normalized * (evidence.primal > 0 ? evidence.primal
                                                           : 1)) < 1e-12,
                "BCR absolute-relative normalization");
    }
    auto calls = std::make_shared<std::atomic<int>>(0);
    using CCD = DirectQWeightedBCRRegressor<
        double, ClosestCurvatureTie, ExactCurvatureScalarSolver<double>,
        CurvatureResidualCache<double>, CurvatureKKTStopping,
        DenseCurvatureValidator<double>, SpyKappaValidator>;
    CCD::Param p;
    p.kappa = Vector<double>::Constant(2, .5);
    p.delta = .4;
    CCD(p, {}, {}, {}, {}, {}, SpyKappaValidator{calls}).solve(A, b);
    require(*calls == 1, "canonical validator injection bypassed");
    p.kappa.setConstant(3);
    rejects([&] {
        CCD(p, {}, {}, {}, {}, {}, SpyKappaValidator{calls}).solve(A, b);
    });
    Matrix<double> coupled(2, 2);
    coupled << 1, .9, .9, 1;
    for (double scale : {0.0, .1, 1.0, 10.0})
    {
        DirectQWeightedBCRRegressor<double>::Param controls;
        controls.beta = .7;
        controls.delta = .02;
        controls.maximumSweeps = 1;
        controls.q = Vector<double>::Zero(2);
        const auto result = DirectQWeightedBCRRegressor<double>(controls).solve(
            coupled, Vector<double>(b * scale));
        const auto &e = result.evaluation;
        require(std::abs(result.solution.dualityGap -
                         e.fenchelGap /
                             std::max(1.0, std::abs(e.relaxationPrimal))) <
                    1e-12,
                "weighted gap normalization");
        require(std::abs(e.numericalDualEstimate -
                         (e.relaxationPrimal - e.fenchelGap)) < 1e-12,
                "weighted explicit dual estimate");
    }
}
void reductions()
{
    std::mt19937 rng(37);
    std::normal_distribution<double> normal;
    for (bool intercept : {false, true})
        for (int trial = 0; trial < 24; ++trial)
        {
            Matrix<double> A(5, 4);
            Vector<double> b(5);
            for (double &v : A.reshaped())
                v = normal(rng);
            for (double &v : b)
                v = normal(rng) + 3;
            if (trial % 3 == 0)
                A.col(2) = A.col(1);
            if (trial % 4 == 0)
                A.col(0).setConstant(2);
            if (trial % 5 == 0)
                A.col(3).setZero();
            BBProblem<double> p(A, b, .7, .6, intercept);
            BBDenseReducer<double> reducer;
            BBDenseReducer<double>::Workspace workspace;
            for (int partition = 0; partition < 81; ++partition)
            {
                BBNode<double> node;
                node.id = partition;
                node.states.resize(4);
                int bits = partition;
                for (Index j = 0; j < 4; ++j)
                {
                    const int digit = bits % 3;
                    bits /= 3;
                    node.states[j] = digit == 0   ? CoordinateState::Unknown
                                     : digit == 1 ? CoordinateState::Nonzero
                                                  : CoordinateState::Zero;
                }
                const auto r = reducer.reduce(p, node, workspace);
                Vector<double> y(r.free.size());
                for (double &v : y)
                    v = normal(rng);
                const auto x = r.reconstruct(p, y);
                double paid =
                    (A * x.x + Vector<double>::Constant(b.size(), x.intercept) -
                     b)
                        .squaredNorm() +
                    p.beta * x.x.squaredNorm() + r.offset;
                paid += p.rho * (y.array() != 0).count();
                const double quadratic = r.constant + y.dot(r.hessian * y) -
                                         2 * r.correlation.dot(y) +
                                         p.rho * (y.array() != 0).count();
                const double equivalent =
                    (r.data * y - r.targets).squaredNorm() +
                    p.beta * y.squaredNorm() + r.offset +
                    p.rho * (y.array() != 0).count();
                require(std::abs(paid - quadratic) < 1e-8 * (1 + paid) &&
                            std::abs(equivalent - paid) < 1e-8 * (1 + paid),
                        "reduction/offset/reconstruction discrepancy");
                for (Index j = 0; j < 4; ++j)
                    if (node.states[j] == CoordinateState::Zero)
                        require(x.x[j] == 0, "excluded reconstruction");
                BCRImplementation<double> bcr({p.delta, p.beta, intercept});
                const auto full = bcr.computeCertificate(A, b, node.states, x);
                if (y.size())
                {
                    const Vector<double> q = Vector<double>::Zero(y.size());
                    const auto coefficients =
                        makeCurvatureCoefficients(r.data, r.targets, q, p.beta);
                    const auto reduced =
                        evaluateCurvature(r.data, r.targets, coefficients,
                                          Solution<double>(p.delta, y), p.beta);
                    require(std::abs(full.primal - reduced.relaxationPrimal -
                                     r.offset) < 1e-8 * (1 + paid),
                            "reduced/unreduced BCR objective");
                }
            }
            BBNode<double> node{
                CoordinateStates::Constant(4, CoordinateState::Unknown), 999, 0,
                0};
            node.states[0] = CoordinateState::Nonzero;
            reducer.reduce(p, node, workspace);
            const auto count = workspace.factorizations;
            node.states[1] = CoordinateState::Zero;
            reducer.reduce(p, node, workspace);
            require(workspace.factorizations == count && workspace.reuses > 0,
                    "excluded child did not reuse selected factorization");
        }
}
void bookkeeping()
{
    BBBestBoundQueue<double> queue;
    queue.push(
        {CoordinateStates::Constant(2, CoordinateState::Unknown), 1, 0, 0});
    queue.push(
        {CoordinateStates::Constant(2, CoordinateState::Unknown), 2, 0, 0});
    require(queue.snapshot().size() == 2, "equal-bound siblings lost");
    rejects([&] {
        queue.push({{}, 3, std::numeric_limits<double>::quiet_NaN(), 0});
    });
    const Matrix<double> A = Matrix<double>::Zero(2, 2);
    const Vector<double> b = Vector<double>::Ones(2);
    BBOptions<double> options;
    options.absoluteTolerance = options.relativeTolerance = 0;
    options.recordHistory = true;
    options.delta = 0;
    const auto all = BranchAndBound<double, WeakBound>{}.solve(A, b, options);
    require(all.generated == 7 && all.processed == 7 && all.branched == 3,
            "fallback/equal siblings did not enumerate complete binary tree");
    options.maximumNodes = 1;
    const auto limited =
        BranchAndBound<double, WeakBound>{}.solve(A, b, options);
    require(limited.status == BBSearchStatus::NodeLimit &&
                limited.processed == 1 && limited.frontier.size() == 2 &&
                limited.lower == 0,
            "budget frontier lost children");
    options.maximumNodes = 0;
    options.withIntercept = true;
    const auto initial = BranchAndBound<double>{}.solve(A, b, options);
    require(initial.solution.intercept == 1 && initial.upper == 0 &&
                initial.solution.x.isZero(0),
            "intercept incumbent inconsistent");
    options.withIntercept = false;
    options.maximumNodes = 3;
    options.stopOnFailure = true;
    const auto failed =
        BranchAndBound<double, FailedBound>{}.solve(A, b, options);
    require(failed.status == BBSearchStatus::BoundFailure &&
                failed.frontier.size() == 1 && failed.lower == 0,
            "failed active node lost");
    const auto mismatch =
        BranchAndBound<double, WrongTargetBound>{}.solve(A, b, options);
    require(mismatch.failures == 1 && mismatch.lower == 0 &&
                mismatch.frontier.size() == 1,
            "mismatched target pruned a node");
    options.stopOnFailure = false;
    options.maximumNodes = 100;
    const auto fallback =
        BranchAndBound<double, FailedBound>{}.solve(A, b, options);
    require(fallback.upper == all.upper && fallback.frontier.empty() &&
                fallback.failures == 3 && fallback.leaves == 4,
            "failed inner oracle prevented direct paid-ridge leaf resolution");
    options.stopOnFailure = true;
    options.maximumNodes = 3;
    BranchAndBound<double, WeakBound, BBDenseReducer<double>,
                   BBFirstFractionalBranch<double>, BBCandidatePolicy<double>,
                   BBMixedGapStop<double>, BBEvidencePolicy<double>,
                   BBBestBoundQueue<double>, ThrowingExecutor>
        launchFailure;
    const auto launch = launchFailure.solve(A, b, options);
    require(launch.status == BBSearchStatus::BoundFailure &&
                launch.frontier.size() == 1 && launch.processed == 0 &&
                launch.lower == 0,
            "worker launch failure lost in-flight node");
    options.stopOnFailure = false;
    options.maximumNodes = 100;
    options.reliability = BBReliability::Strict;
    const auto strict =
        BranchAndBound<double, WeakBound>{}.solve(A, b, options);
    require(strict.status == BBSearchStatus::StrictUnresolvedLeaves &&
                !strict.frontier.empty() && !strict.rigorouslyCertified &&
                strict.lower == 0,
            "strict mode promoted numerical leaf evidence");
    options.workers = 3;
    options.reliability = BBReliability::Numerical;
    const auto parallel =
        BranchAndBound<double, WeakBound>{}.solve(A, b, options);
    require(parallel.processed == 7 && parallel.generated == 7 &&
                parallel.upper == all.upper,
            "parallel nodes lost");
    options.maximumNodes = 2;
    const auto parallelBudget =
        BranchAndBound<double, WeakBound>{}.solve(A, b, options);
    require(parallelBudget.processed == 2 &&
                parallelBudget.frontier.size() == 3 &&
                parallelBudget.lower == 0,
            "parallel budget accounting");
}
template <class Solver>
void checkSearch(const Solver &solver, const Matrix<double> &A,
                 const Vector<double> &b, BBOptions<double> options,
                 double reference)
{
    options.recordHistory = true;
    const auto result = solver.solve(A, b, options);
    require(result.failures == 0,
            "unexpected reduction or node-bound failure in comparison");
    require(std::abs(result.upper - reference) < 2e-7 * (1 + reference),
            "BB/support-enumeration optimum discrepancy");
    require(std::abs(result.upper - original(A, b, result.solution,
                                             options.beta, options.delta)) <
                1e-9 * (1 + reference),
            "incumbent vector and objective disagree");
    require(result.lower <= reference + 2e-7 * (1 + reference) &&
                !result.rigorouslyCertified,
            "invalid lower bound or certificate promotion");
    double previous = 0;
    for (const auto &progress : result.history)
    {
        require(progress.lower >= previous - 1e-10 &&
                    progress.lower <= reference + 2e-7 * (1 + reference),
                "global lower history invalid");
        previous = progress.lower;
    }
}
void comparisons()
{
    std::mt19937 rng(91);
    std::normal_distribution<double> normal;
    std::size_t comparisons = 0;
    for (bool intercept : {false, true})
        for (int trial = 0; trial < 20; ++trial)
        {
            Matrix<double> A(6, 4);
            Vector<double> b(6);
            for (double &v : A.reshaped())
                v = normal(rng);
            for (double &v : b)
                v = normal(rng) + 2;
            if (trial % 4 == 0)
                A.col(2) = A.col(1);
            if (trial % 5 == 0)
                A.col(0).setConstant(1);
            if (trial % 6 == 0)
                A.col(3).setZero();
            BBOptions<double> options;
            options.beta = .6;
            options.delta = trial % 7 == 0 ? 0 : .8;
            options.withIntercept = intercept;
            const double reference =
                exhaustive(A, b, options.beta, options.delta, intercept);
            checkSearch(BranchAndBound<double>{}, A, b, options, reference);
            ++comparisons;
            checkSearch(BranchAndBound<double, BBStateBCRBound<double>>{}, A, b,
                        options, reference);
            ++comparisons;
            checkSearch(BranchAndBound<double, BBStateCurvatureBound<double>>{},
                        A, b, options, reference);
            ++comparisons;
            BranchAndBound<double,
                           BBReducedBound<double, BBFixedQCurvature<double>>>
                weighted;
            weighted.bound.curvature.q = Vector<double>::Zero(4);
            checkSearch(weighted, A, b, options, reference);
            ++comparisons;
            if (trial < 5)
            {
                BranchAndBound<double, BBOTRBound<double>> otr;
                otr.bound.options.maximumIterations = 5;
                checkSearch(otr, A, b, options, reference);
                ++comparisons;
                options.workers = 3;
                checkSearch(otr, A, b, options, reference);
                ++comparisons;
                checkSearch(BranchAndBound<double>{}, A, b, options, reference);
                ++comparisons;
                checkSearch(
                    BranchAndBound<double,
                                   BBReducedBound<double, BelowRidge>>{},
                    A, b, options, reference);
                ++comparisons;
                if (trial == 1)
                {
                    checkSearch(
                        BranchAndBound<
                            double,
                            BBReducedBound<double, BBBCRCurvature<double>,
                                           OTRPathMinimizer<double>>>{},
                        A, b, options, reference);
                    ++comparisons;
                }
            }
            SimpleBranchAndBound<double> legacy(
                {{options.delta, options.beta, intercept,
                  Strategy::SequentialFromZeroSolution, 1e-10},
                 1e-8,
                 1.0});
            const auto old = legacy.fitDetailed(A, b);
            require(std::abs(old.upper - reference) < 2e-7 * (1 + reference),
                    "compatibility BB optimum discrepancy");
            require(std::abs(legacy.objectiveValue(A, b, old.solution) -
                             old.upper) < 1e-9 * (1 + reference),
                    "legacy original evaluator mismatch");
            ++comparisons;
        }
    Matrix<double> A = 2 * Matrix<double>::Identity(3, 3);
    Vector<double> b(3);
    b << 2, .1, -3;
    BBOptions<double> options;
    options.delta = .7;
    BranchAndBound<double, BBReducedBound<double, BBFixedQCurvature<double>>>
        weighted;
    weighted.bound.curvature.q = Vector<double>::Constant(3, 1);
    checkSearch(weighted, A, b, options, exhaustive(A, b, 1, .7, false));
    ++comparisons;
    weighted.bound.curvature.q.setConstant(5);
    BBProblem<double> p(A, b, 1, .7);
    BBNode<double> node{CoordinateStates::Constant(3, CoordinateState::Unknown),
                        0, 0, 0};
    BBDenseReducer<double>::Workspace rw;
    const auto reduced = BBDenseReducer<double>{}.reduce(p, node, rw);
    typename decltype(weighted.bound)::Workspace bw;
    rejects([&] { weighted.bound.solve({p, node, reduced}, {}, bw); });
    BBOTRBound<double> perturbed;
    perturbed.options.extraRidge = .1;
    BBOTRBound<double>::Workspace ow;
    rejects([&] { perturbed.solve({p, node, reduced}, {}, ow); });
    BBReducedBound<double, BBBCRCurvature<double>, WrongInner> wrongInner;
    decltype(wrongInner)::Workspace iw;
    rejects([&] { wrongInner.solve({p, node, reduced}, {}, iw); });
    const Vector<double> tiny = (Vector<double>(3) << 1e-12, 0, 0).finished();
    const auto candidates = BBCandidatePolicy<double>{}.generate(p, tiny, 1e-8);
    require(candidates[1][0] == 0 &&
                p.objective(tiny) > p.objective(candidates[1]),
            "threshold candidate was not actually zeroed");
    std::cout << "BB/support enumeration comparisons: " << comparisons
              << "; reduction partitions: 3888\n";
}
void floatSelectedReduction()
{
    const Matrix<float> A = Matrix<float>::Identity(3, 3);
    Vector<float> b(3);
    b << 2, -.7f, .1f;
    BBProblem<float> problem(A, b, .7f, .6f);
    BBDenseReducer<float> reducer;
    BBDenseReducer<float>::Workspace workspace;
    for (unsigned mask = 0; mask < 8; ++mask)
    {
        BBNode<float> node{
            CoordinateStates::Constant(3, CoordinateState::Unknown), mask, 0,
            0};
        for (Index j = 0; j < 3; ++j)
            if (mask & (1U << j))
                node.states[j] = CoordinateState::Nonzero;
        const auto reduced = reducer.reduce(problem, node, workspace);
        require(std::isfinite(reduced.constant),
                "precision-aware selected reduction failed");
    }
    BBOptions<float> options;
    options.beta = .7f;
    options.delta = .6f;
    options.innerTolerance = 3e-5f;
    options.absoluteTolerance = options.relativeTolerance = 5e-4f;
    const auto result = BranchAndBound<float>{}.solve(A, b, options);
    require(
        result.failures == 0 && result.status != BBSearchStatus::BoundFailure,
        "float selected-system backward check used double precision tolerance");
}
int main()
{
    try
    {
        certificates();
        reductions();
        bookkeeping();
        comparisons();
        floatSelectedReduction();
        std::cout << "Branch-and-bound tests passed\n";
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
