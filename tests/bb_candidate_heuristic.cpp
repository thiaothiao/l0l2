#include <iostream>
#include <l0l2/leastsquares/branchandbound/engine.hpp>
#include <random>
using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;
void require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}
// A genuinely disabled policy needs neither a Workspace nor a run contract.
struct Disabled
{
    static constexpr bool enabled = false;
};
struct BaselineSpy
{
    static constexpr bool enabled = true;
}; // Must never instantiate its missing Workspace.
template <class S> struct WorkspaceSpy : BCRCandidateHeuristic<S>
{
    inline static int constructions = 0;
    struct Workspace : BCRCandidateHeuristic<S>::Workspace
    {
        Workspace() { ++constructions; }
    };
};
template <class S> struct InvalidProposal
{
    static constexpr bool enabled = true;
    bool recordStatistics = true;
    bool wrongTarget = false;
    struct Workspace
    {
    };
    template <class Publisher>
    HeuristicOutcome run(const BBAuxiliaryContext<S> &c, Workspace &,
                         Publisher &publish) const
    {
        Vector<S> x = Vector<S>::Zero(c.problem.data.cols());
        if (!wrongTarget)
            x[0] = std::numeric_limits<S>::quiet_NaN();
        publish(BBAuxiliaryCandidate<S>{
            c.problem.identity + (wrongTarget ? 1 : 0), c.node.id, x});
        return {};
    }
};
template <class S> struct WeakPrimary
{
    struct Workspace
    {
    };
    BBNodeBoundResult<S> solve(const BBNodeContext<S> &c,
                               const BBBoundRequest<S> &, Workspace &) const
    {
        auto out = bbBoundResult(c);
        out.status = BBBoundStatus::Inconclusive;
        out.primal = c.problem.targets.squaredNorm() + c.reduced.offset;
        out.numericalLower = c.reduced.offset;
        return out;
    }
};
template <class S> S exhaustive(const BBProblem<S> &p)
{
    S best = p.targets.squaredNorm();
    for (unsigned mask = 0; mask < (1U << p.data.cols()); ++mask)
    {
        std::vector<Index> indices;
        for (Index j = 0; j < p.data.cols(); ++j)
            if (mask & (1U << j))
                indices.push_back(j);
        Matrix<S> augmented =
            Matrix<S>::Zero(p.data.rows() + indices.size(), indices.size());
        Vector<S> rhs = Vector<S>::Zero(augmented.rows());
        rhs.head(p.targets.size()) = p.targets;
        for (std::size_t j = 0; j < indices.size(); ++j)
        {
            augmented.col(j).head(p.data.rows()) = p.data.col(indices[j]);
            augmented(p.data.rows() + Index(j), Index(j)) = std::sqrt(p.beta);
        }
        Vector<S> x = Vector<S>::Zero(p.data.cols());
        if (!indices.empty())
        {
            const Vector<S> y = augmented.colPivHouseholderQr().solve(rhs);
            for (std::size_t j = 0; j < indices.size(); ++j)
                x[indices[j]] = y[Index(j)];
        }
        best = std::min(best, p.objective(x));
    }
    return best;
}
template <class S> void test()
{
    const S tol = std::is_same_v<S, float> ? S(4e-4) : S(2e-8);
    Matrix<S> A(5, 3);
    A << 1, .9, 0, 0, .2, 1, 1, 1, 0, -.2, 0, 1, .3, .4, -.2;
    Vector<S> b(5);
    b << 2, -1, 2, -.8, .1;
    BBOptions<S> options;
    options.beta = S(.7);
    options.delta = S(.6);
    options.innerTolerance = tol / 10;
    options.absoluteTolerance = options.relativeTolerance = tol;
    options.recordHistory = true;
    options.maximumNodes = 1;
    BranchAndBound<S, WeakPrimary<S>> primary;
    primary.candidates.refit = false;
    auto disabled = primary.withAuxiliary(Disabled{}).solve(A, b, options);
    const auto plain = primary.solve(A, b, options);
    require(disabled.upper == plain.upper && disabled.lower == plain.lower &&
                disabled.processed == plain.processed &&
                disabled.auxiliaryHistory.empty(),
            "disabled behavior changed");
    BCRCandidateHeuristic<S> h;
    h.maximumSweeps = 100;
    h.maximumRefits = 2;
    h.checkpointSweeps = 1;
    h.recordStatistics = true;
    h.start = BCRCandidateStart::Zero;
    const auto improved = primary.withAuxiliary(h).solve(A, b, options);
    require(improved.upper < plain.upper && improved.lower == plain.lower,
            "candidate must improve only upper channel");
    require(improved.auxiliaryHistory.size() == 1 &&
                improved.auxiliaryHistory[0].improvements > 0,
            "missing candidate provenance");
    const BBProblem<S> target(A, b, options.beta, options.delta);
    require(std::abs(target.objective(improved.solution.x) - improved.upper) <=
                tol,
            "witness/value mismatch");
    require(improved.auxiliaryHistory[0].refits <= 2 &&
                improved.auxiliaryHistory[0].sweeps <= 100,
            "budget overrun");
    h.maximumSweeps = 0;
    const auto zero = primary.withAuxiliary(h).solve(A, b, options);
    require(zero.upper == plain.upper && zero.auxiliaryHistory.empty(),
            "zero budget did work");
    WorkspaceSpy<S> spy;
    spy.recordStatistics = true;
    WorkspaceSpy<S>::constructions = 0;
    primary.withAuxiliary(spy).solve(A, b, options);
    require(WorkspaceSpy<S>::constructions == 0,
            "zero budget constructed auxiliary state");
    spy.maximumSweeps = 1;
    primary.withAuxiliary(spy).solve(A, b, options);
    require(WorkspaceSpy<S>::constructions == 1,
            "workspace was not lazy per worker");
    for (bool wrong : {false, true})
    {
        InvalidProposal<S> invalid;
        invalid.wrongTarget = wrong;
        const auto rejected =
            primary.withAuxiliary(invalid).solve(A, b, options);
        require(
            rejected.upper == plain.upper && rejected.lower == plain.lower &&
                rejected.processed == plain.processed &&
                rejected.auxiliaryHistory.size() == 1 &&
                rejected.auxiliaryHistory[0].status == HeuristicStatus::Failed,
            "invalid proposal changed search evidence");
    }
    // Static baseline suppression does not instantiate even an enabled
    // numerical type.
    const auto base =
        BranchAndBound<S>{}.withAuxiliary(BaselineSpy{}).solve(A, b, options);
    require(base.auxiliaryHistory.empty(), "duplicate baseline solve");
    BranchAndBound<S, BBStateCurvatureBound<S>> stateBaseline;
    const auto statePlain = stateBaseline.solve(A, b, options);
    const auto stateAux = stateBaseline.withAuxiliary(spy).solve(A, b, options);
    require(stateAux.auxiliaryHistory.empty() &&
                stateAux.upper == statePlain.upper &&
                stateAux.processed == statePlain.processed,
            "q=0 duplicate baseline solve");
    h.maximumSweeps = 1;
    const auto early = primary.withAuxiliary(h).solve(A, b, options);
    require(early.upper <= plain.upper && !early.rigorouslyCertified,
            "unfinished candidate promoted to certificate");

    // All 27 paid partitions: exact excluded zeros, selected zeros and
    // raw/refit accounting.
    for (unsigned code = 0; code < 27; ++code)
    {
        BBNode<S> node{CoordinateStates(3), 0, 0, 0};
        unsigned bits = code;
        for (Index j = 0; j < 3; ++j)
        {
            node.states[j] = CoordinateState(bits % 3);
            bits /= 3;
        }
        std::optional<Vector<S>> point = Vector<S>::Constant(3, S(1e-10));
        Vector<S> incumbent = Vector<S>::Zero(3);
        typename BCRCandidateHeuristic<S>::Workspace workspace;
        S best = target.objective(*point);
        std::size_t count = 0;
        auto publish = [&](BBAuxiliaryCandidate<S> proposal) {
            Vector<S> x = std::move(proposal.x);
            require(x.size() == 3 && x.allFinite(), "invalid proposal");
            for (Index j = 0; j < 3; ++j)
                if (node.states[j] == CoordinateState::Zero)
                    require(x[j] == 0, "excluded coordinate escaped");
            ++count;
            const S value = target.objective(x);
            const bool improve = value < best;
            best = std::min(best, value);
            return improve;
        };
        h.maximumSweeps = 2;
        h.start = BCRCandidateStart::Primary;
        const auto outcome = h.run(
            {target, node, point, incumbent, S(1e-8), tol}, workspace, publish);
        require(outcome.candidates == count &&
                    outcome.refits <= h.maximumRefits,
                "partition work accounting");
        require(outcome.status != HeuristicStatus::Failed,
                "partition heuristic failed");
    }
    typename BCRCandidateHeuristic<S>::Workspace work;
    BBNode<S> node{CoordinateStates::Constant(3, CoordinateState::Unknown), 0,
                   0, 0};
    std::optional<Vector<S>> point;
    Vector<S> incumbent = Vector<S>::Zero(3);
    auto publish = [](BBAuxiliaryCandidate<S>) { return false; };
    h.cancelled = [] { return true; };
    const auto cancelled =
        h.run({target, node, point, incumbent, 0, tol}, work, publish);
    require(cancelled.status == HeuristicStatus::Cancelled &&
                !cancelled.sweeps && !cancelled.candidates,
            "cancelled work executed");
    h.cancelled = {};
    auto reject = [](BBAuxiliaryCandidate<S>) -> bool {
        throw std::runtime_error("rejected proposal");
    };
    require(
        h.run({target, node, point, incumbent, 0, tol}, work, reject).status ==
            HeuristicStatus::Failed,
        "publisher failure lost");
    unsigned checkpoints = 0;
    h.maximumSweeps = 100;
    h.cancelled = [&] { return ++checkpoints > 5; };
    const auto partial =
        h.run({target, node, point, incumbent, 0, tol}, work, publish);
    require(partial.status == HeuristicStatus::Cancelled &&
                partial.candidates > 0,
            "cancelled run lost validated candidates");
    h.cancelled = {};
    h.maximumSeconds = std::numeric_limits<double>::denorm_min();
    require(
        h.run({target, node, point, incumbent, 0, tol}, work, publish).status ==
            HeuristicStatus::BudgetStopped,
        "time budget not honored");
    h.maximumSeconds = 0;

    // Correlated/rank-deficient targets, both centering modes and worker
    // counts.
    for (bool intercept : {false, true})
        for (unsigned workers : {1U, 2U})
        {
            Matrix<S> design = A;
            if (workers == 2)
                design.col(2) = design.col(0);
            options.withIntercept = intercept;
            options.workers = workers;
            options.maximumNodes = 1000;
            BBProblem<S> p(design, b, options.beta, options.delta, intercept);
            const S optimum = exhaustive(p);
            BranchAndBound<S, BBReducedBound<S, BBFixedQCurvature<S>>> weighted;
            weighted.bound.curvature.q = Vector<S>::Zero(3);
            weighted.bound.curvature.q[1] =
                S(1e-4); // Unique column, even when the other columns coincide.
            h.maximumSweeps = 3;
            h.nodePeriod = 1;
            const auto result =
                weighted.withAuxiliary(h).solve(design, b, options);
            if (std::abs(result.upper - optimum) >= 10 * tol ||
                result.lower > optimum + 10 * tol || result.failures)
                std::cerr << "weighted: precision=" << sizeof(S)
                          << " intercept=" << intercept
                          << " workers=" << workers << " upper=" << result.upper
                          << " lower=" << result.lower << " exact=" << optimum
                          << " failures=" << result.failures << '\n';
            require(std::abs(result.upper - optimum) < 10 * tol &&
                        result.lower <= optimum + 10 * tol && !result.failures,
                    "weighted exhaustive support mismatch");
            for (const auto &progress : result.history)
                require(progress.lower <= optimum + 10 * tol,
                        "invalid pruning bound");
            const auto residual =
                design * result.solution.x +
                Vector<S>::Constant(b.size(), result.solution.intercept) - b;
            const S cost = residual.squaredNorm() +
                           options.beta * result.solution.x.squaredNorm() +
                           p.rho * S((result.solution.x.array() != 0).count());
            require(std::abs(cost - result.upper) < 10 * tol,
                    "centered witness inconsistent");
            BranchAndBound<S, BBOTRBound<S>> otr;
            otr.bound.options.maximumIterations = 2;
            const auto envelope =
                otr.withAuxiliary(h).solve(design, b, options);
            require(std::abs(envelope.upper - optimum) < 10 * tol &&
                        !envelope.failures,
                    "OTR exhaustive mismatch");
        }
}
int main()
{
    try
    {
        test<float>();
        test<double>();
        std::cout << "BCR candidate heuristic tests passed\n";
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
