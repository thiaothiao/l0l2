#include <iostream>
#include <l0l2/leastsquares/linear/partitioncontinuation.hpp>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;

template <class S> struct FailingAdvance
{
    PathStrategies<S> strategies;
    struct Workspace
    {
        typename PartitionRegimeAdvance<S>::Workspace kernel;
        unsigned calls = 0;
    };
    PartitionAdvanceResult<S> advance(const PartitionRegimeSystem<S> &system,
                                      const PartitionAdvanceRequest<S> &request,
                                      Workspace &workspace) const
    {
        if (++workspace.calls == 2)
            throw std::runtime_error("injected numerical kernel failure");
        return PartitionRegimeAdvance<S>{strategies}.advance(system, request,
                                                             workspace.kernel);
    }
};

void require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

template <class S> void close(S a, S b, S tolerance, const char *message)
{
    require(std::isfinite(a) &&
                std::abs(a - b) <= tolerance * (1 + std::abs(b)),
            message);
}

template <class S> void partitions()
{
    using Path = PartitionContinuation<S, OTRKappaModel<S>>;
    using CCD = DirectQWeightedBCRRegressor<S>;
    const S tolerance = std::same_as<S, float> ? S(.002) : S(2e-7);
    Matrix<S> A(5, 3);
    A << 1, .4, 0, 0, 1, .3, .2, 0, 1, 1, -.2, .5, .3, .7, -.2;
    Vector<S> b(5);
    b << 2, -1, .4, .8, -.3;
    for (bool intercept : {false, true})
        for (bool zero : {false, true})
            for (unsigned code = 0; code < 27; ++code)
            {
                CoordinateStates states(3);
                unsigned digits = code;
                for (Index j = 0; j < 3; ++j)
                {
                    states[j] = CoordinateState(digits % 3);
                    digits /= 3;
                }
                Vector<S> kappa =
                    (Vector<S>(3) << S(.4), S(.6), zero ? S(0) : S(.3))
                        .finished();
                for (auto execution : {PartitionExecution::ExplicitStates,
                                       PartitionExecution::EliminateSelected})
                    for (auto direction :
                         {Strategy::SequentialFromL2Solution,
                          Strategy::SequentialFromZeroSolution})
                        for (bool extend : {false, true})
                        {
                            typename Path::Options options;
                            options.path.extendFirstPositive = extend;
                            options.path.directionFirst = extend;
                            options.path.virtualAlternatives = extend;
                            if (extend)
                                options.path.stopping =
                                    Path::Native::StoppingMode::FirstPositive;
                            options.path.beta = S(.7);
                            options.path.withIntercept = intercept;
                            options.path.strategy = direction;
                            options.path.tolerance =
                                std::same_as<S, float> ? S(2e-6) : S(1e-10);
                            options.execution = execution;
                            Path solver(options, OTRKappaModel<S>{kappa});
                            const auto path = solver.fit(A, b, states);
                            if (path.status != PartitionPathStatus::Complete)
                            {
                                std::cerr << "partition " << code << " zero "
                                          << zero << " intercept " << intercept
                                          << " execution " << int(execution)
                                          << " direction " << int(direction)
                                          << " status " << int(path.status)
                                          << " delta "
                                          << path.path.solution.delta << '\n';
                            }
                            require(path.status ==
                                            PartitionPathStatus::Complete &&
                                        path.path.fullPath &&
                                        path.unresolved.empty(),
                                    "complete partition path missing");
                            for (S delta :
                                 {S(0), S(.01), S(.2), S(.7), S(1.5), S(4)})
                            {
                                const auto point = path.solutionAt(delta);
                                require(bool(point),
                                        "covered parameter missing");
                                typename CCD::Param p;
                                p.beta = options.path.beta;
                                p.delta = delta;
                                p.kappa = kappa;
                                p.withIntercept = intercept;
                                p.absoluteTolerance = p.relativeTolerance =
                                    options.path.tolerance;
                                const auto reference = CCD(p).solve(
                                    A, b, nullptr, nullptr, states);
                                const auto evaluation =
                                    solver.evaluateAt(A, b, path, delta);
                                require(bool(evaluation),
                                        "covered evidence missing");
                                close(evaluation->relaxationPrimal,
                                      reference.evaluation.relaxationPrimal,
                                      tolerance, "path/CCD value");
                                require(
                                    evaluation->normalizedKkt < tolerance &&
                                        evaluation->fenchelGap <
                                            tolerance *
                                                (1 +
                                                 std::abs(
                                                     evaluation
                                                         ->relaxationPrimal)),
                                    "path KKT/gap");
                                for (Index j = 0; j < 3; ++j)
                                    if (states[j] == CoordinateState::Zero)
                                        require(point->x[j] == 0,
                                                "excluded coordinate changed");
                            }
                        }
            }
}

template <class S> void endpointsAndRelocation()
{
    using Path = PartitionContinuation<S, OTRKappaModel<S>>;
    const S tolerance = std::same_as<S, float> ? S(.002) : S(2e-7);
    typename Path::Options options;
    options.path.beta = 1;
    options.path.tolerance = std::same_as<S, float> ? S(2e-6) : S(1e-10);
    Matrix<S> A(2, 2);
    A << 1, 1, 0, 1;
    Vector<S> b(2);
    b << 1, 3;
    const Vector<S> kappa = Vector<S>::Ones(2);
    CoordinateStates states(2);
    states << CoordinateState::Nonzero, CoordinateState::Unknown;
    for (auto execution : {PartitionExecution::ExplicitStates,
                           PartitionExecution::EliminateSelected})
    {
        options.execution = execution;
        Path solver(options, OTRKappaModel<S>{kappa});
        const auto result = solver.fit(A, b, states);
        require(result.status == PartitionPathStatus::Complete,
                "selected sign-change path");
        require(result.solutionAt(S(1.9))->x[0] < 0 &&
                    result.solutionAt(S(2.1))->x[0] > 0,
                "selected sign crossing was lost");
        close(result.solutionAt(S(2))->x[0], S(0), tolerance,
              "selected zero must remain paid");
        close(result.path.zeroPlateau->delta, S(3.5), tolerance,
              "selected high seed formula");
        close(result.solutionAt(S(20))->x[0], S(.5), tolerance,
              "nonzero high tail");
        const auto evaluation = solver.evaluateAt(A, b, result, S(20));
        close(evaluation->selectedOffset, S(400), tolerance,
              "paid analytic tail cost");
        for (std::size_t j = 0; j < result.path.segments.size(); ++j)
        {
            const auto &segment = result.path.segments[j];
            if (segment.relocation)
                continue;
            const auto &value = result.values[j];
            require(value.valid, "missing value polynomial");
            for (S fraction : {S(.17), S(.63)})
            {
                const S delta = (1 - fraction) * segment.begin.delta +
                                fraction * segment.end.delta;
                const auto point = solver.evaluateAt(A, b, result, delta);
                const S offset = delta - value.origin;
                close(value.value + value.linear * offset +
                          value.quadratic * offset * offset,
                      point->relaxationPrimal, tolerance,
                      "paid quadratic segment value");
            }
        }
    }
    const Matrix<S> scalar = Matrix<S>::Ones(1, 1);
    const Vector<S> response = Vector<S>::Ones(1),
                    curvature = Vector<S>::Constant(1, S(2));
    for (auto direction : {Strategy::SequentialFromL2Solution,
                           Strategy::SequentialFromZeroSolution})
    {
        options.path.strategy = direction;
        options.path.relocation = PathRelocation::Disabled;
        const auto stalled =
            Path(options, OTRKappaModel<S>{curvature}).fit(scalar, response);
        require(stalled.status == PartitionPathStatus::DegenerateStall ||
                    stalled.status == PartitionPathStatus::ExhaustedSearch,
                "flat optimum fabricated positive escape");
        require(!stalled.path.fullPath,
                "disconnected representatives reported complete");
        options.path.relocation = PathRelocation::Exhaustive;
        const auto resumed = Path(options, OTRKappaModel<S>{curvature})
                                 .resume(scalar, response, stalled);
        require(resumed.status == PartitionPathStatus::Complete &&
                    resumed.path.fullPath,
                "relocation-enabled resume did not repair a stalled endpoint");
        auto childOptions = options;
        childOptions.path.delta = resumed.path.zeroPlateau->delta;
        const CoordinateStates excluded =
            CoordinateStates::Constant(1, CoordinateState::Zero);
        const auto child = Path(childOptions, OTRKappaModel<S>{curvature})
                               .fitChild(scalar, response, resumed, excluded,
                                         childOptions.path.delta);
        require(child.status == PartitionPathStatus::Complete &&
                    child.corrected && child.path.solution.x[0] == 0,
                "child initialization rejected a covered relocation boundary");
        const auto result =
            Path(options, OTRKappaModel<S>{curvature}).fit(scalar, response);
        if (result.status != PartitionPathStatus::Complete ||
            !result.path.fullPath || !result.path.relocations)
            std::cerr << "flat: precision " << sizeof(S) << " direction "
                      << int(direction) << " status " << int(result.status)
                      << " full " << result.path.fullPath << " relocations "
                      << result.path.relocations << " segments "
                      << result.path.segments.size() << " delta "
                      << result.path.solution.delta << '\n';
        require(result.status == PartitionPathStatus::Complete &&
                    result.path.fullPath && result.path.relocations > 0,
                "flat optimum relocation path");
        const S boundary = S(1) / std::sqrt(S(2));
        const auto inverse = result.path.evaluateDelta(
            boundary, Path::Native::Result::Representative::Interval);
        // Use the actual stored threshold to avoid an independently rounded
        // square-root value selecting a neighboring plateau.
        const auto stored = result.path.evaluateDelta(
            result.path.zeroPlateau->delta,
            Path::Native::Result::Representative::Interval);
        require(bool(inverse) && bool(stored) && stored->ambiguous &&
                    !stored->value,
                "relocation inverse interval");
        require(!result.solutionAt(result.path.zeroPlateau->delta),
                "ambiguous relocation lookup fabricated a point");
        for (const auto &segment : result.path.curve)
            if (segment.relocation)
            {
                const auto middle = result.path.evaluateXi(
                    (segment.xiBegin + segment.xiEnd) / 2);
                close(middle->x[0], S(.25), tolerance,
                      "fixed-delta joining segment");
            }
    }
    // A feasible singular prescribed regime is blocked, not infeasible.
    const auto coefficients =
        makeKappaCoefficients(scalar, response, curvature, S(1));
    const auto system = PartitionRegimeBuilder<S>{}.build(
        scalar, response, coefficients, S(1), {1});
    PartitionAdvanceRequest<S> request;
    request.anchor = Vector<S>::Constant(1, S(.25));
    request.delta = S(1) / std::sqrt(S(2));
    request.bound = 1;
    request.tolerance = options.path.tolerance;
    request.rankTolerance = options.path.tolerance;
    typename PartitionRegimeAdvance<S>::Workspace workspace;
    const auto blocked =
        PartitionRegimeAdvance<S>{}.advance(system, request, workspace);
    require(blocked.singular && blocked.status == PathLPStatus::Optimal &&
                blocked.step <= tolerance,
            "singular feasible regime mislabeled infeasible");
    options.path.stopping = Path::Native::StoppingMode::FirstPositive;
    const auto early =
        Path(options, OTRKappaModel<S>{curvature}).fit(scalar, response);
    require(early.status == PartitionPathStatus::Complete &&
                early.path.relocations > 0,
            "FirstPositive singular continuation failed");
    using Disabled = PartitionContinuation<
        S, OTRKappaModel<S>, PathStrategies<S>, PartitionRegimeBuilder<S>,
        PartitionRegimeAdvance<S>, PartitionPathCCDCorrection<S>,
        NoPartitionPathRelocation>;
    typename Disabled::Options disabled;
    disabled.path.strategy = Strategy::SequentialFromL2Solution;
    disabled.path.relocation = PathRelocation::Exhaustive;
    const auto off =
        Disabled(disabled, OTRKappaModel<S>{curvature}).fit(scalar, response);
    require(off.status == PartitionPathStatus::DegenerateStall &&
                !off.path.fullPath,
            "NoRelocation policy relocated a representative");
}

template <class S> void parallelAndResume()
{
    using Path = PartitionContinuation<S, OTRKappaModel<S>>;
    const S tolerance = std::same_as<S, float> ? S(.002) : S(2e-7);
    const Matrix<S> A = Matrix<S>::Identity(3, 3);
    const Vector<S> b = (Vector<S>(3) << S(1), S(1), S(2)).finished();
    const Vector<S> kappa = Vector<S>::Ones(3);
    typename Path::Options options;
    options.path.beta = 1;
    options.path.strategy = Strategy::SequentialFromL2Solution;
    options.path.tolerance = std::same_as<S, float> ? S(2e-6) : S(1e-10);
    options.path.blockingAcceleration = false;
    const auto reference = Path(options, OTRKappaModel<S>{kappa}).fit(A, b);
    for (auto selection : {Path::Native::Selection::Fast,
                           Path::Native::Selection::Deterministic})
    {
        options.path.selection = selection;
        options.path.workers = 2;
        const auto result = Path(options, OTRKappaModel<S>{kappa}).fit(A, b);
        require(result.status == PartitionPathStatus::Complete,
                "parallel boundary enumeration");
        for (S delta : {S(.2), S(.5), S(.7), S(1), S(2)})
            require(
                (result.solutionAt(delta)->x - reference.solutionAt(delta)->x)
                        .norm() <= tolerance,
                "serial/parallel path disagreement");
    }
    options.path.maximumSegments = 1;
    Path solver(options, OTRKappaModel<S>{kappa});
    auto partial = solver.fit(A, b);
    require(partial.status == PartitionPathStatus::SegmentLimit &&
                !partial.unresolved.empty(),
            "segment budget lost unresolved coverage");
    options.path.maximumSegments = 100;
    Path resumedSolver(options, OTRKappaModel<S>{kappa});
    const auto result = resumedSolver.resume(A, b, partial);
    require(result.status == PartitionPathStatus::Complete &&
                result.path.fullPath && result.unresolved.empty(),
            "resume did not join accepted coverage");
    for (S delta : {S(.1), S(.8), S(1.7), S(4)})
        require((result.solutionAt(delta)->x - reference.solutionAt(delta)->x)
                        .norm() <= tolerance,
                "resumed point mismatch");
    CoordinateStates child =
        CoordinateStates::Constant(3, CoordinateState::Unknown);
    child[0] = CoordinateState::Zero;
    child[1] = CoordinateState::Nonzero;
    options.path.delta = S(.7);
    Path query(options, OTRKappaModel<S>{kappa});
    const auto childResult = query.fitChild(A, b, result, child, S(.7));
    require(childResult.status == PartitionPathStatus::Complete &&
                childResult.corrected &&
                childResult.identity != result.identity,
            "child correction/provenance");
    require(childResult.path.solution.x[0] == 0,
            "child exclusion was not projected");
    const auto e = query.evaluateAt(A, b, childResult, S(.7));
    require(e->normalizedKkt < tolerance && e->fenchelGap < tolerance,
            "corrected child optimality");
    auto changed = A;
    changed(0, 0) += S(.1);
    bool rejected = false;
    try
    {
        resumedSolver.resume(changed, b, partial);
    }
    catch (const std::invalid_argument &)
    {
        rejected = true;
    }
    require(rejected, "resume accepted changed data");
    typename Path::Options limited;
    limited.path.strategy = Strategy::SequentialFromL2Solution;
    limited.path.relocation = PathRelocation::Exhaustive;
    limited.path.progress = PathProgress::CertifiedFullCell;
    limited.path.maximumCells = 1;
    limited.path.tolerance = options.path.tolerance;
    const auto budget = Path(limited, OTRKappaModel<S>{kappa}).fit(A, b);
    require(budget.status == PartitionPathStatus::WorkLimit &&
                !budget.path.fullPath,
            "cell budget mislabeled exhaustive coverage");
}

template <class S> void contractsAndReferences()
{
    using Path = PartitionOTRKSI<S>;
    const S tolerance = std::same_as<S, float> ? S(.003) : S(3e-7);
    const S innerTolerance = std::same_as<S, float> ? S(2e-6) : S(1e-10);
    Matrix<S> A = Matrix<S>::Identity(3, 3);
    Vector<S> b = (Vector<S>(3) << S(1), S(1), S(2)).finished();
    const Vector<S> kappa = Vector<S>::Ones(3);
    typename Path::Options options;
    options.path.tolerance = innerTolerance;
    options.path.strategy = Strategy::SequentialFromL2Solution;
    options.path.relocation = PathRelocation::Exhaustive;
    Path solver(options, OTRKappaModel<S>{kappa});
    const auto result = solver.fit(A, b);
    const auto reference =
        typename Path::Native(options.path, OTRKappaModel<S>{kappa}).fit(A, b);
    require(reference.status == Path::Native::Status::Complete,
            "unpartitioned reference failed");
    for (S delta : {S(.1), S(.7), S(1.9), S(3)})
        require((result.solutionAt(delta)->x - reference.solutionAt(delta)->x)
                        .norm() <= tolerance,
                "all-undecided native continuation regression");
    std::size_t observed = 0;
    const auto streamed = solver.fitObserved(
        A, b, {}, [&](const typename Path::Segment &segment) {
            require(segment.begin.x.size() == 3,
                    "observer saw a reduced vector");
            ++observed;
        });
    require(observed == streamed.path.segments.size(),
            "disabled/enabled observation coverage differs");
    options.path.reuseDictionary = false;
    const auto cold = Path(options, OTRKappaModel<S>{kappa}).fit(A, b);
    require(cold.path.factorizations >= result.path.factorizations &&
                result.path.updates + result.factorReuses > 0,
            "factor reuse/update controls were ineffective");
    options.path.reuseDictionary = true;
    options.execution = PartitionExecution::EliminateSelected;
    typename Path::Workspace workspace;
    CoordinateStates states(3);
    states << CoordinateState::Nonzero, CoordinateState::Unknown,
        CoordinateState::Unknown;
    const auto parent = Path(options, OTRKappaModel<S>{kappa})
                            .fitAt(A, b, S(.7), states, nullptr, &workspace);
    const auto factors = workspace.reduction.factorizations;
    const auto previousIdentity = workspace.advanceIdentity;
    states[2] = CoordinateState::Zero;
    const auto child = Path(options, OTRKappaModel<S>{kappa})
                           .fitAt(A, b, S(.7), states, nullptr, &workspace);
    require(factors > 0 && workspace.reduction.factorizations == factors &&
                child.reductionFactorizations == 0 &&
                workspace.advanceIdentity != previousIdentity,
            "excluded child did not preserve selected factors/invalidate "
            "regime geometry");
    Vector<S> masked = kappa;
    masked[0] = S(100);
    const auto restricted =
        Path(options, OTRKappaModel<S>{masked}).fit(A, b, states);
    require(restricted.status == PartitionPathStatus::Complete,
            "selected curvature was subtracted");
    const auto invalid = Path(options, OTRKappaModel<S>{masked}).fit(A, b);
    require(invalid.status == PartitionPathStatus::InvalidCurvature &&
                !invalid.curvatureFeasible,
            "invalid curvature accepted");
    bool rejected = false;
    try
    {
        Path(options, OTRKappaModel<S>{S(.9) * kappa})
            .evaluateAt(A, b, result, S(.7));
    }
    catch (const std::invalid_argument &)
    {
        rejected = true;
    }
    require(rejected, "changed curvature accepted for stored evaluation");
    Matrix<S> coupled(2, 2);
    coupled << 1, 1, 0, 1;
    Vector<S> response(2);
    response << 1, 3;
    Solution<S> seed(S(.7),
                     Vector<S>((Vector<S>(2) << S(100), S(-100)).finished()));
    auto correctionOptions = options;
    correctionOptions.maximumCorrectionSweeps = 1;
    const auto failedCorrection =
        Path(correctionOptions, OTRKappaModel<S>{Vector<S>::Ones(2)})
            .fitAt(coupled, response, S(.7), {}, &seed);
    require(failedCorrection.status == PartitionPathStatus::CorrectionFailed,
            "uncorrected primal seed accepted");
    std::stop_source stop;
    stop.request_stop();
    options.path.cancellation = stop.get_token();
    const auto cancelled = Path(options, OTRKappaModel<S>{kappa}).fit(A, b);
    require(cancelled.status == PartitionPathStatus::Cancelled,
            "cancellation ignored");
    options.path.cancellation = {};
    const auto restarted =
        Path(options, OTRKappaModel<S>{kappa}).resume(A, b, cancelled);
    require(restarted.status == PartitionPathStatus::Complete,
            "cancelled endpoint initialization could not restart");
    // An empty low-seed minimum is an analytic all-delta constant point.
    A.diagonal() << S(1), S(2), S(0);
    b << S(2), S(-3), S(4);
    Vector<S> mixed = (Vector<S>(3) << S(1), S(0), S(1)).finished();
    states << CoordinateState::Nonzero, CoordinateState::Unknown,
        CoordinateState::Unknown;
    Path constantSolver(options, OTRKappaModel<S>{mixed});
    const auto constant = constantSolver.fit(A, b, states);
    require(constant.status == PartitionPathStatus::Complete &&
                constant.path.fullPath &&
                std::isinf(constant.path.ridgePlateau->delta) &&
                constant.path.zeroPlateau->delta == 0,
            "empty endpoint min/max semantics");
    close(constantSolver.evaluateAt(A, b, constant, S(7))->relaxationPrimal,
          S(19.8) + S(49), tolerance, "constant ridge path paid value");
    // Compare the legacy fixed-weight adapter with direct q=w*d.
    A = Matrix<S>::Identity(3, 3);
    const Vector<S> weights = Vector<S>::Constant(3, S(1) / S(3));
    using Weighted = PartitionWBCRKSI<S>;
    typename Weighted::Options weightedOptions;
    weightedOptions.path.tolerance = innerTolerance;
    weightedOptions.path.relocation = PathRelocation::Exhaustive;
    const auto weighted =
        Weighted(weightedOptions, WBCRKSIModel<S>{weights}).fit(A, b);
    const Vector<S> canonical = (weights.array() + S(1)).matrix();
    const auto direct = Path(options, OTRKappaModel<S>{canonical}).fit(A, b);
    require(weighted.status == PartitionPathStatus::Complete &&
                direct.status == PartitionPathStatus::Complete,
            "fixed-weight adapter path failed");
    for (S delta : {S(.1), S(.8), S(2)})
        require((weighted.solutionAt(delta)->x - direct.solutionAt(delta)->x)
                        .norm() < tolerance,
                "fixed-weight/canonical bridge");
}

template <class S> void affineKernel()
{
    const S tolerance = std::same_as<S, float> ? S(.0001) : S(1e-10);
    const Matrix<S> data = Matrix<S>::Identity(3, 3);
    const Vector<S> target = (Vector<S>(3) << S(1), S(-1), S(2)).finished();
    const Vector<S> kappa = (Vector<S>(3) << S(1), S(1), S(0)).finished();
    const auto coefficients = makeKappaCoefficients(data, target, kappa, S(1));
    PartitionRegimeBuilder<S> builder;
    const auto system =
        builder.build(data, target, coefficients, S(1), {1, 2, 5});
    require(system.matrix.rows() == 3 && system.inequalities.rows() == 4,
            "regime dimensions inherited unpartitioned constraints");
    PartitionAdvanceRequest<S> request;
    request.anchor = (Vector<S>(3) << S(.4), S(-.4), S(1)).finished();
    request.delta = S(.6);
    request.bound = 1;
    request.tolerance = tolerance;
    request.eventTolerance = tolerance;
    typename PartitionRegimeAdvance<S>::Workspace workspace;
    PartitionRegimeAdvance<S> advance;
    const auto segment = advance.advance(system, request, workspace);
    require(!segment.singular && segment.blockers.size() == 2,
            "simultaneous pre-switch blockers missing");
    close(segment.step, S(.4), tolerance, "analytic affine regime event");
    for (S t : {S(0), S(.13), S(.71), S(1)})
    {
        const S delta = request.delta + t * segment.step;
        const Vector<S> x = (1 - t) * request.anchor + t * segment.endpoint;
        close(x[0], S(1) - delta, tolerance,
              "positive small affine coordinate");
        close(x[1], S(-1) + delta, tolerance,
              "negative small affine coordinate");
        close(x[2], S(1), tolerance, "unrestricted affine coordinate");
        require(
            (system.inequalities * x + system.parameter * delta - system.upper)
                    .maxCoeff() <= tolerance,
            "reported affine interval violates a regime inequality");
    }
    request.anchor << S(.5), S(-.5), S(1);
    request.delta = S(.5);
    request.direction = -1;
    request.bound = S(.5);
    const auto large =
        builder.build(data, target, coefficients, S(1), {3, 4, 5});
    const auto updated = advance.advance(large, request, workspace);
    require(updated.updates == 2 && updated.factorizations == 0,
            "localized diagonal changes refactored instead of updating");
    require((updated.endpoint - request.anchor).norm() <= tolerance,
            "large-coordinate ridge plateau drifted");
}

template <class S> void failuresRemainExplicit()
{
    using Path =
        PartitionContinuation<S, OTRKappaModel<S>, PathStrategies<S>,
                              PartitionRegimeBuilder<S>, FailingAdvance<S>>;
    typename Path::Options options;
    options.path.strategy = Strategy::SequentialFromL2Solution;
    const Matrix<S> data = Matrix<S>::Identity(3, 3);
    const Vector<S> target = (Vector<S>(3) << S(1), S(1), S(2)).finished();
    const Vector<S> kappa = Vector<S>::Ones(3);
    const auto result =
        Path(options, OTRKappaModel<S>{kappa}).fit(data, target);
    require(
        result.status == PartitionPathStatus::NumericalFailure &&
            result.message.find("injected") != std::string::npos &&
            !result.path.segments.empty() && !result.unresolved.empty() &&
            result.solutionAt(S(.7)) && !result.solutionAt(S(1.5)),
        "numerical failure discarded accepted coverage or fabricated progress");
    using Regular = PartitionOTRKSI<S>;
    typename Regular::Options regular;
    regular.path.strategy = Strategy::SequentialFromL2Solution;
    bool propagated = false;
    try
    {
        Regular(regular, OTRKappaModel<S>{kappa})
            .fitObserved(data, target, {},
                         [](const typename Regular::Segment &) {
                             throw std::runtime_error("observer failure");
                         });
    }
    catch (const std::runtime_error &error)
    {
        propagated = std::string(error.what()) == "observer failure";
    }
    require(propagated,
            "observer exception was swallowed as a numerical status");
    const Matrix<S> huge =
        Matrix<S>::Constant(1, 1, std::numeric_limits<S>::max() / S(4));
    const Vector<S> one = Vector<S>::Ones(1);
    const auto overflow =
        Regular(regular, OTRKappaModel<S>{one}).fit(huge, one);
    require(overflow.status == PartitionPathStatus::NumericalFailure &&
                !overflow.message.empty() && !overflow.path.solution.x.size(),
            "overflow returned a plausible endpoint instead of a diagnostic");
}

template <class S> void smallRidgeSeeds()
{
    using Path = PartitionOTRKSI<S>;
    Matrix<S> data(5, 3);
    data << 1, .4, 0, 0, 1, .3, .2, 0, 1, 1, -.2, .5, .3, .7, -.2;
    Vector<S> targets(5);
    targets << 2, -1, .4, .8, -.3;
    for (S beta : {S(.01), S(2)})
        for (auto execution : {PartitionExecution::ExplicitStates,
                               PartitionExecution::EliminateSelected})
            for (auto direction : {Strategy::SequentialFromL2Solution,
                                   Strategy::SequentialFromZeroSolution})
            {
                typename Path::Options options;
                options.path.beta = beta;
                options.path.strategy = direction;
                options.path.tolerance =
                    std::same_as<S, float> ? S(2e-6) : S(1e-10);
                options.path.relocation = PathRelocation::Exhaustive;
                options.execution = execution;
                const Vector<S> kappa =
                    (Vector<S>(3) << S(.5) * beta, S(0), S(.7) * beta)
                        .finished();
                const Path solver(options, OTRKappaModel<S>{kappa});
                const auto result = solver.fit(data, targets);
                require(result.status == PartitionPathStatus::Complete &&
                            result.path.fullPath,
                        "sample-space ridge seed lost small-beta accuracy");
                for (const auto &segment : result.path.segments)
                    for (S t : {S(0), S(.37), S(1)})
                    {
                        const S delta = (1 - t) * segment.begin.delta +
                                        t * segment.end.delta;
                        const auto evaluation =
                            solver.evaluateAt(data, targets, result, delta);
                        typename DirectQWeightedBCRRegressor<S>::Param p;
                        p.beta = beta;
                        p.delta = delta;
                        p.kappa = kappa;
                        p.absoluteTolerance = p.relativeTolerance =
                            options.path.tolerance;
                        const auto reference =
                            DirectQWeightedBCRRegressor<S>(p).solve(data,
                                                                    targets);
                        require(bool(evaluation), "segment query missing");
                        close(evaluation->relaxationPrimal,
                              reference.evaluation.relaxationPrimal,
                              std::same_as<S, float> ? S(.003) : S(3e-7),
                              "small-beta segment disagrees with CCD");
                    }
            }
}

template <class S> void wideWeightedPreprocessing()
{
    // A dense double Gram would require 3.2 GB before eigensolver workspace.
    constexpr Index n = 20'000;
    Matrix<S> data = Matrix<S>::Zero(2, n);
    data(0, 0) = 1;
    data.row(1).tail(n - 1).setOnes();
    Vector<S> weights = Vector<S>::Zero(n);
    weights[0] = 1; // Only one projection is required, with d_0=1.
    using Path = PartitionWBCRKSI<S>;
    const auto result =
        Path({}, WBCRKSIModel<S>{weights}).fit(data, Vector<S>::Zero(2));
    require(
        result.status == PartitionPathStatus::Complete &&
            result.path.fullPath &&
            result.path.coefficients.validation.usesSampleInertia &&
            result.sourceKappa[0] == S(2) &&
            result.solutionAt(S(5))->x.isZero(S(0)),
        "wide weighted preprocessing formed or required a dense feature Gram");
}

// A minimum-norm particular direction (1,0) violates the active constraint,
// but the kernel correction (0,1) makes this assignment feasible.
template <class S> void normalizedDirectionContracts()
{
    const S tol = std::same_as<S, float> ? S(2e-6) : S(1e-10);
    PartitionRegimeSystem<S> system;
    system.columns = 2;
    system.active = {0, 1};
    system.matrix = Matrix<S>::Zero(2, 2);
    system.matrix(0, 0) = 1;
    system.linear = (Vector<S>(2) << -1, 0).finished();
    system.correlation = system.linear;
    system.inequalities = Matrix<S>::Zero(1, 2);
    system.inequalities(0, 1) = -1;
    system.parameter = Vector<S>::Ones(1);
    system.upper = Vector<S>::Ones(1);
    system.owners = {1};
    PartitionAdvanceRequest<S> r;
    r.anchor = Vector<S>::Zero(2);
    r.delta = 1;
    r.bound = 1;
    r.tolerance = r.rankTolerance = r.eventTolerance = tol;
    r.directionFirst = true;
    PartitionRegimeAdvance<S> advance;
    typename PartitionRegimeAdvance<S>::Workspace work;
    auto solved = advance.advance(system, r, work);
    require(
        solved.status == PathLPStatus::Optimal && solved.step == 1 &&
            std::abs(solved.endpoint[0] - 1) < tol * 20 &&
            solved.endpoint[1] >= 1 - tol * 20,
        "singular particular direction suppressed feasible kernel correction");
    r.maximumPivots = 0;
    require(advance.advance(system, r, work).status == PathLPStatus::WorkLimit,
            "normalized feasibility lost its pivot budget status");
    r.maximumPivots = 100000;
    system.inequalities.conservativeResize(2, 2);
    system.inequalities.row(1) << 0, 1;
    system.parameter.conservativeResize(2);
    system.parameter[1] = 0;
    system.upper.conservativeResize(2);
    system.upper[1] = 0;
    system.owners.push_back(1);
    require(advance.advance(system, r, work).status == PathLPStatus::Infeasible,
            "infeasible singular direction was accepted");
    system.linear[1] = 1;
    system.correlation[1] = 1;
    require(advance.advance(system, r, work).status == PathLPStatus::Infeasible,
            "inconsistent differentiated equalities were accepted");
    system.matrix.setIdentity();
    system.linear.setZero();
    system.correlation.setZero();
    system.parameter.setZero();
    system.upper.setOnes();
    r.direction = -1;
    solved = advance.advance(system, r, work);
    require(
        solved.step == 1 && solved.endpoint.isZero(S(0)),
        "constant coefficient plateau rejected normalized parameter progress");
    r.bound = 0;
    require(advance.advance(system, r, work).step == 0,
            "zero remaining distance was treated as positive progress");
    r.bound = 1;
    std::stop_source stop;
    stop.request_stop();
    r.cancellation = stop.get_token();
    require(advance.advance(system, r, work).status == PathLPStatus::Cancelled,
            "normalized direction cancellation lost its status");
}

template <class S> void longDirectionSegments()
{
    Matrix<S> a(5, 3);
    a << 1, S(.4), 0, 0, 1, S(.3), S(.2), 0, 1, 1, S(-.2), S(.5), S(.3), S(.7),
        S(-.2);
    Vector<S> b(5);
    b << 2, -1, S(.4), S(.8), S(-.3);
    using Path = PartitionOTRKSI<S>;
    for (S beta : {S(.01), S(2)})
        for (auto execution : {PartitionExecution::ExplicitStates,
                               PartitionExecution::EliminateSelected})
            for (auto strategy : {Strategy::SequentialFromL2Solution,
                                  Strategy::SequentialFromZeroSolution})
            {
                typename Path::Options options;
                options.path.beta = beta;
                options.path.tolerance =
                    std::same_as<S, float> ? S(2e-6) : S(1e-10);
                options.path.directionFirst = true;
                options.path.virtualAlternatives = true;
                options.path.stopping =
                    Path::Native::StoppingMode::FirstPositive;
                options.path.strategy = strategy;
                options.path.relocation = PathRelocation::Exhaustive;
                options.execution = execution;
                const Vector<S> kappa =
                    (Vector<S>(3) << beta * S(.5), 0, beta * S(.7)).finished();
                const auto result =
                    Path(options, OTRKappaModel<S>{kappa}).fit(a, b);
                require(result.status == PartitionPathStatus::Complete,
                        "long direction ray failed independent gap validation");
                for (const auto &segment : result.path.segments)
                    for (const auto &point : {segment.begin, segment.end})
                    {
                        const auto e = evaluateCurvature(
                            a, b, result.path.coefficients, point, beta);
                        require(e.fenchelGap <=
                                    S(100) * options.path.tolerance *
                                        (1 + std::abs(e.relaxationPrimal)),
                                "reference retry bypassed Fenchel validation");
                    }
            }
}

int main()
{
    try
    {
        longDirectionSegments<float>();
        longDirectionSegments<double>();
        normalizedDirectionContracts<float>();
        normalizedDirectionContracts<double>();
        partitions<float>();
        partitions<double>();
        endpointsAndRelocation<float>();
        endpointsAndRelocation<double>();
        parallelAndResume<float>();
        parallelAndResume<double>();
        contractsAndReferences<float>();
        contractsAndReferences<double>();
        affineKernel<float>();
        affineKernel<double>();
        failuresRemainExplicit<float>();
        failuresRemainExplicit<double>();
        smallRidgeSeeds<float>();
        smallRidgeSeeds<double>();
        wideWeightedPreprocessing<float>();
        wideWeightedPreprocessing<double>();
        std::cout
            << "Partition continuation comparisons passed (float/double)\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
