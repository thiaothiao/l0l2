/** @file
 * @brief Shared regression--Procrustes SPCA loop with explicit fixed-objective
 * acceptance.
 */
#pragma once
#include <functional>
#include <future>
#include <l0l2/pca/envelope.hpp>

namespace l0l2::linearmodel
{
    /** @brief Nonconvex alternating-solve termination, never a global SPCA
     * certificate. */
    enum class SPCAStatus
    {
        Converged, ///< Numerical objective and block residual criteria passed.
        IterationLimit, ///< Exact outer iteration budget reached.
        Stagnated,    ///< Small block motion/objective change without requested
                      ///< stationarity.
        InnerFailure, ///< An inner solve did not attain requested numerical
                      ///< accuracy.
        UnsupportedRecovery, ///< Envelope primal recovery was not verified.
        UnsupportedBoundary, ///< The selected loading solver does not support
                             ///< the requested curvature boundary.
        NumericalFailure ///< A backend, evaluation or orthogonal update failed.
    };
    /** @brief Common SPCA controls, independent of the loading engine.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCAOptions
    {
        Scalar beta = 1;      ///< Strictly positive loading ridge.
        Scalar delta = 0;     ///< Nonnegative fixed sparsity threshold.
        Index components = 2; ///< Component count in [1,n], including wide-data
                              ///< null directions.
        std::size_t maximumIterations =
            200; ///< Exact number of permitted loading/Procrustes sweeps; zero
                 ///< returns initialization.
        std::size_t maximumInnerWork = 10000; ///< Finite per-column work cap.
        unsigned workers = 1; ///< Parallel independent components; inner
                              ///< parallel starts are disabled.
        Scalar innerTolerance =
            Scalar(1e-9); ///< Numerical loading/recovery request.
        Scalar absoluteTolerance =
            Scalar(1e-9); ///< Objective change absolute tolerance.
        Scalar relativeTolerance =
            Scalar(1e-8); ///< Objective change relative tolerance.
        Scalar blockTolerance =
            Scalar(1e-7); ///< Fresh loading and Procrustes residual tolerance.
        Scalar acceptanceTolerance =
            Scalar(1e-10); ///< Numerical relative descent allowance.
        Scalar rankTolerance =
            Scalar(1e-9); ///< Relative numerical rank threshold for updates and
                          ///< span metrics.
        Scalar orthogonalityTolerance =
            Scalar(1e-7); ///< Numerical orthogonality allowance.
        bool normalizedDisplay =
            false; ///< Produce a separate display view without altering raw B.
        Matrix<Scalar> initialU; ///< Optional supplied orthonormal
                                 ///< reconstruction directions.
        Matrix<Scalar> initialB; ///< Optional supplied raw loadings, never
                                 ///< rotated for alignment.
        SPCAPSDPolicy<Scalar>
            psdPolicy; ///< Supplied-Gram acceptance/repair convention.
    };
    /** @brief Completed outer sweep diagnostics, including both accepted block
     * objectives.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCAIteration
    {
        std::size_t iteration = 0; ///< One-based completed sweep number.
        Scalar before = 0; ///< Previous numerical objective upper estimate.
        Scalar afterLoading =
            0; ///< Numerical objective upper after loading acceptance.
        Scalar afterOrthogonal =
            0; ///< Numerical objective upper after orthogonal acceptance.
        Scalar objectiveLower =
            0; ///< Numerical lower evaluation of the same current objective.
        Scalar loadingChange = 0; ///< Frobenius change in raw B.
        Scalar loadingResidual =
            0; ///< Maximum fresh loading block residual after updating U.
        Scalar orthogonality = 0; ///< Norm of U' U-I.
        Scalar procrustesResidual =
            0;                ///< Normalized tangent/skew block residual.
        Index updateRank = 0; ///< Numerical rank of QB in this update.
    };
    /** @brief Full raw SPCA result and separately labeled display/span metrics.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCAResult
    {
        Matrix<Scalar> U;     ///< Raw orthonormal reconstruction directions.
        Matrix<Scalar> B;     ///< Raw penalized sparse regression loadings.
        Vector<Scalar> means; ///< Original raw-data feature means.
        Scalar lossScale = 1; ///< Explicit loss convention.
        SPCAInputKind inputKind =
            SPCAInputKind::Raw; ///< Raw, Gram or factor interpretation.
        Scalar gramRepairNorm =
            0; ///< Tolerance-level supplied-Gram repair magnitude.
        SPCAStatus status = SPCAStatus::IterationLimit; ///< Explicit nonconvex
                                                        ///< outer termination.
        std::size_t iterations = 0; ///< Completed loading/Procrustes sweeps.
        std::size_t innerWork = 0;  ///< Total reported inner/backend work.
        std::size_t rejectedLoadings =
            0; ///< Failed, unsupported or objective-increasing updates retained
               ///< at the old point.
        std::vector<std::size_t>
            componentCalls; ///< Persistent component workspace call counts.
        std::vector<SPCALoadingResult<Scalar>>
            columns; ///< Last frozen-U column diagnostics; target identities
                     ///< remain explicit.
        std::vector<std::uint64_t>
            modelIdentities; ///< Fixed model/domain identities, unchanged
                             ///< throughout a run.
        std::vector<Scalar>
            objectiveHistory; ///< Initial and completed-sweep objective upper
                              ///< estimates for one fixed model.
        std::vector<SPCAIteration<Scalar>>
            history; ///< Per-sweep objective and residual diagnostics.
        Scalar objectiveLower =
            0; ///< Final numerical pointwise objective lower evaluation.
        Scalar objectiveUpper =
            0; ///< Final numerical pointwise objective upper evaluation.
        Scalar reconstructionLoss = 0; ///< tr(Q)-2 tr(U' QB)+tr(B' QB).
        Scalar originalSparseObjective =
            0; ///< Separate L0/L2 diagnostic, not required to descend.
        Scalar orthogonality = 0; ///< Final norm of U' U-I.
        Scalar loadingResidual =
            0; ///< Fresh final maximum loading block residual.
        Scalar procrustesResidual = 0; ///< Final U tangent/skew residual.
        Scalar spanVariance =
            0; ///< tr(Z' Q Z), with Z an orthonormal basis of span(B).
        Scalar spanVarianceFraction = 0; ///< Span variance divided by tr(Q),
                                         ///< zero for zero total variance.
        Index spanRank = 0;              ///< Rank used for the span metric.
        std::vector<Index>
            supports; ///< Actual exact nonzero count per raw loading.
        std::vector<bool> zeroComponents; ///< Exact raw zero-column flags.
        std::optional<Matrix<Scalar>>
            displayLoadings; ///< Separate optional normalized display columns;
                             ///< zero columns remain zero.
        Matrix<Scalar>
            scaledScores; ///< Effective design times raw B; Gram/factor inputs
                          ///< give factor-space coordinates.
        double setupSeconds =
            0; ///< Backend and fixed loading-geometry preparation time.
        double loadingSeconds = 0; ///< Component solve/acceptance wall time,
                                   ///< including parallel collection.
        double orthogonalSeconds =
            0; ///< Orthogonal block solve/acceptance wall time.
        double evaluationSeconds =
            0; ///< Outer objective and final metric evaluation wall time.
        bool globallyOptimal =
            false; ///< Always false for built-in nonconvex alternation.
        bool rigorous = false; ///< Numerical block/point diagnostics do not
                               ///< establish a rigorous global certificate.
    };
    /** @brief Numerical interval-based descent policy for one unchanged loading
     * objective.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCABoundAcceptance
    {
        /** @brief Accept only compatible current-target point values satisfying
         * numerical nonincrease.
         * @param oldValue Previous point interval.
         * @param newValue Proposed point interval.
         * @param tolerance Relative numerical allowance.
         * @return True when the proposed upper does not exceed the old lower
         * beyond the allowance.
         */
        bool accept(const SPCAValueBounds<Scalar> &oldValue,
                    const SPCAValueBounds<Scalar> &newValue,
                    Scalar tolerance) const
        {
            if (oldValue.modelIdentity != newValue.modelIdentity ||
                oldValue.targetIdentity != newValue.targetIdentity ||
                oldValue.scope != newValue.scope)
                throw std::invalid_argument(
                    "incompatible SPCA objective/domain acceptance");
            return std::isfinite(newValue.lower) &&
                   std::isfinite(newValue.upper) &&
                   newValue.upper >= newValue.lower &&
                   newValue.upper <=
                       oldValue.lower +
                           tolerance * (1 + std::abs(oldValue.lower));
        }
    };
    /** @brief Objective/block-residual stopping policy, with explicit numerical
     * stagnation.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCAResidualStop
    {
        /** @brief Assess a completed outer sweep.
         * @param iteration Actual objective and block diagnostics.
         * @param options Numerical tolerances.
         * @return Converged/stagnated reason or no stop.
         */
        std::optional<SPCAStatus>
        assess(const SPCAIteration<Scalar> &iteration,
               const SPCAOptions<Scalar> &options) const
        {
            const bool small =
                std::abs(iteration.before - iteration.afterOrthogonal) <=
                options.absoluteTolerance +
                    options.relativeTolerance *
                        std::max({Scalar(1), std::abs(iteration.before),
                                  std::abs(iteration.afterOrthogonal)});
            if (small && iteration.loadingResidual <= options.blockTolerance &&
                iteration.procrustesResidual <= options.blockTolerance &&
                iteration.orthogonality <= options.orthogonalityTolerance)
                return SPCAStatus::Converged;
            if (small && iteration.loadingChange <= options.blockTolerance)
                return SPCAStatus::Stagnated;
            return {};
        }
    };
    /** @brief Static initialization capability.
     * @tparam Policy Leading eigenspace or an external deterministic
     * initializer.
     * @tparam Scalar Floating-point type.
     */
    template <class Policy, class Scalar>
    concept SPCAInitialization =
        requires(const Policy &policy, const SPCABackend<Scalar> &backend,
                 Index components) {
            {
                policy.initialize(backend, components)
            } -> std::same_as<Matrix<Scalar>>;
        };
    /** @brief Static loading-update acceptance capability.
     * @tparam Policy Numerical interval or an external proven acceptance
     * policy.
     * @tparam Scalar Floating-point type.
     */
    template <class Policy, class Scalar>
    concept SPCAAcceptance =
        requires(const Policy &policy, const SPCAValueBounds<Scalar> &value,
                 Scalar tolerance) {
            {
                policy.accept(value, value, tolerance)
            } -> std::convertible_to<bool>;
        };
    /** @brief Static outer stopping capability.
     * @tparam Policy Objective/block-residual stopping implementation.
     * @tparam Scalar Floating-point type.
     */
    template <class Policy, class Scalar>
    concept SPCAStopping =
        requires(const Policy &policy, const SPCAIteration<Scalar> &iteration,
                 const SPCAOptions<Scalar> &options) {
            {
                policy.assess(iteration, options)
            } -> std::same_as<std::optional<SPCAStatus>>;
        };
    /** @brief Sequential or bounded-parallel execution of independent frozen-U
     * component jobs.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCAComponentExecutor
    {
        /** @brief Materialized jobs borrow immutable geometry and own distinct
         * component workspaces.
         * @param jobs Independent component calls in component order.
         * @param workers Maximum simultaneous component jobs.
         * @return Results in submission order; launch/solve failures remain
         * explicit numerical failures.
         */
        std::vector<SPCALoadingResult<Scalar>>
        run(const std::vector<std::function<SPCALoadingResult<Scalar>()>> &jobs,
            unsigned workers) const
        {
            if (!workers)
                throw std::invalid_argument(
                    "SPCA requires positive component workers");
            std::vector<SPCALoadingResult<Scalar>> result(jobs.size());
            for (std::size_t first = 0; first < jobs.size(); first += workers)
            {
                const auto last = std::min(jobs.size(), first + workers);
                if (workers == 1)
                {
                    try
                    {
                        result[first] = jobs[first]();
                    }
                    catch (const std::exception &)
                    {
                    }
                }
                else
                {
                    std::vector<std::future<SPCALoadingResult<Scalar>>> futures;
                    try
                    {
                        for (auto j = first; j < last; ++j)
                            futures.push_back(
                                std::async(std::launch::async, jobs[j]));
                    }
                    catch (const std::exception &)
                    {
                    }
                    for (std::size_t j = 0; j < futures.size(); ++j)
                    {
                        try
                        {
                            result[first + j] = futures[j].get();
                        }
                        catch (const std::exception &)
                        {
                        }
                    }
                }
            }
            return result;
        }
    };
    /** @brief Independent component-execution capability.
     * @tparam Policy Sequential/parallel execution implementation.
     * @tparam Scalar Floating-point type.
     */
    template <class Policy, class Scalar>
    concept SPCAExecution = requires(
        const Policy &policy,
        const std::vector<std::function<SPCALoadingResult<Scalar>()>> &jobs,
        unsigned workers) {
        {
            policy.run(jobs, workers)
        } -> std::same_as<std::vector<SPCALoadingResult<Scalar>>>;
    };
    /** @brief One common regression--Procrustes loop for fixed and verified
     * optimized relaxations.
     * @tparam Scalar Floating-point type.
     * @tparam Loading Concrete loading objective/solver with persistent typed
     * workspaces.
     * @tparam Orthogonal Concrete Procrustes strategy.
     * @tparam Initialization Concrete eigenspace/restart initialization.
     * @tparam Acceptance Fixed-objective numerical descent policy.
     * @tparam Stopping Objective/block residual and finite budget policy.
     * @tparam Execution Independent component execution policy.
     */
    template <std::floating_point Scalar,
              class Loading = SPCAFixedLoading<Scalar>,
              class Orthogonal = SPCASVDUpdate<Scalar>,
              class Initialization = SPCALeadingInitialization<Scalar>,
              class Acceptance = SPCABoundAcceptance<Scalar>,
              class Stopping = SPCAResidualStop<Scalar>,
              class Execution = SPCAComponentExecutor<Scalar>>
        requires LoadingSolver<Loading, Scalar> &&
                 OrthogonalUpdate<Orthogonal, Scalar> &&
                 SPCAInitialization<Initialization, Scalar> &&
                 SPCAAcceptance<Acceptance, Scalar> &&
                 SPCAStopping<Stopping, Scalar> &&
                 SPCAExecution<Execution, Scalar>
    struct SPCA
    {
        Loading loading;               ///< Concrete loading strategy prototype.
        Orthogonal orthogonal;         ///< Concrete orthogonal block strategy.
        Initialization initialization; ///< Concrete direction initializer.
        Acceptance acceptance;         ///< Fixed-objective loading acceptance.
        Stopping stopping;             ///< Outer residual/objective stopping.
        Execution execution; ///< Independent frozen-U component execution.
        /** @brief Prepare a tagged input and solve one fixed SPCA objective.
         * @param input Explicit raw, Gram or factor input tag.
         * @param options Fixed target and numerical controls.
         * @return Raw U/B, scoped objective history, diagnostics and separate
         * optional display view.
         * @tparam Input Supported tagged input type.
         */
        template <class Input>
        SPCAResult<Scalar> fit(Input input,
                               const SPCAOptions<Scalar> &options = {}) const
        {
            const auto backend = makeSPCABackend(input, options.psdPolicy);
            return solve(backend, options);
        }
        /** @brief Alternate loading and Procrustes blocks over prepared
         * immutable geometry.
         * @param backend Run-owned effective loss geometry, alive until every
         * component task finishes.
         * @param options Fixed target and finite work controls.
         * @return Actual numerical result, never a global SPCA certificate.
         */
        SPCAResult<Scalar> solve(const SPCABackend<Scalar> &backend,
                                 const SPCAOptions<Scalar> &options = {}) const
        {
            leastsquares::detail::validateRidgeBeta(options.beta);
            const Index n = backend.design.cols(), k = options.components;
            if (!backend.design.rows() || !backend.design.allFinite() ||
                backend.gram.rows() != n || backend.gram.cols() != n ||
                !backend.gram.allFinite() || backend.means.size() != n ||
                !backend.means.allFinite() || !std::isfinite(backend.trace))
                throw std::invalid_argument("invalid prepared SPCA geometry");
            if (k < 1 || k > n || !std::isfinite(options.delta) ||
                options.delta < 0 ||
                !std::isfinite(options.beta * options.delta * options.delta) ||
                !options.workers || !options.maximumInnerWork)
                throw std::invalid_argument("invalid SPCA target/dimensions");
            for (Scalar value :
                 {options.absoluteTolerance, options.relativeTolerance,
                  options.blockTolerance, options.acceptanceTolerance,
                  options.rankTolerance, options.orthogonalityTolerance})
                if (!std::isfinite(value) || value < 0)
                    throw std::invalid_argument("invalid SPCA tolerance");
            if (!std::isfinite(options.innerTolerance) ||
                options.innerTolerance <= 0)
                throw std::invalid_argument("invalid SPCA inner accuracy");
            const auto setupStart = std::chrono::steady_clock::now();
            SPCAResult<Scalar> result;
            result.U = options.initialU.size()
                           ? options.initialU
                           : initialization.initialize(backend, k);
            result.B = options.initialB.size() ? options.initialB
                                               : Matrix<Scalar>::Zero(n, k);
            // TODO find more efficient matrix products
            if (result.U.rows() != n || result.U.cols() != k ||
                result.B.rows() != n || result.B.cols() != k ||
                !result.U.allFinite() || !result.B.allFinite() ||
                (result.U.transpose() * result.U -
                 Matrix<Scalar>::Identity(k, k))
                        .stableNorm() > options.orthogonalityTolerance)
                throw std::invalid_argument("invalid SPCA initial U/B");
            auto workspaces =
                loading.prepare(backend, options.beta, options.delta, k);
            if (workspaces.size() != std::size_t(k))
                throw std::runtime_error(
                    "SPCA loading preparation lost components");
            std::vector<Loading> solvers(std::size_t(k), loading);
            result.columns.resize(std::size_t(k));
            result.componentCalls.resize(std::size_t(k), 0);
            result.means = backend.means;
            result.lossScale = backend.lossScale;
            result.inputKind = backend.inputKind;
            result.gramRepairNorm = backend.repairNorm;
            result.setupSeconds =
                backend.setupSeconds +
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              setupStart)
                    .count();
            auto evaluate = [&](const Matrix<Scalar> &U,
                                const Matrix<Scalar> &B) {
                std::vector<SPCAValueBounds<Scalar>> values;
                values.reserve(std::size_t(k));
                for (Index j = 0; j < k; ++j)
                {
                    const Vector<Scalar> u = U.col(j),
                                         target = backend.design * u,
                                         point = B.col(j);
                    values.push_back(solvers[std::size_t(j)].value(
                        {backend, u, target, options.beta, options.delta},
                        point, workspaces[std::size_t(j)]));
                    if (!std::isfinite(values.back().lower) ||
                        !std::isfinite(values.back().upper) ||
                        values.back().upper < values.back().lower)
                        throw std::runtime_error(
                            "invalid SPCA objective interval");
                    if (result.modelIdentities.size() == std::size_t(k) &&
                        values.back().modelIdentity !=
                            result.modelIdentities[std::size_t(j)])
                        throw std::runtime_error(
                            "SPCA model/domain changed during run");
                }
                return values;
            };
            auto aggregate =
                [&](const Matrix<Scalar> &U,
                    const std::vector<SPCAValueBounds<Scalar>> &values) {
                    // TODO find more efficient matrix products
                    Scalar lower = backend.trace -
                                   (U.transpose() * backend.gram * U).trace(),
                           upper = lower;
                    for (const auto &value : values)
                    {
                        lower += value.lower;
                        upper += value.upper;
                    }
                    return std::pair<Scalar, Scalar>{lower, upper};
                };
            auto values = evaluate(result.U, result.B);
            for (const auto &value : values)
                result.modelIdentities.push_back(value.modelIdentity);
            auto objective = aggregate(result.U, values);
            result.objectiveHistory.push_back(objective.second);
            for (std::size_t iteration = 1;
                 iteration <= options.maximumIterations; ++iteration)
            {
                const Matrix<Scalar> oldB = result.B;
                const Scalar before = objective.second;
                const auto loadingStart = std::chrono::steady_clock::now();
                auto solveColumn = [&](Index j) {
                    SPCALoadingResult<Scalar> out;
                    try
                    {
                        const Vector<Scalar> u = result.U.col(j),
                                             target = backend.design * u;
                        const SPCALoadingProblem<Scalar> problem{
                            backend, u, target, options.beta, options.delta};
                        const SPCALoadingRequest<Scalar> request{
                            Vector<Scalar>(oldB.col(j)), options.innerTolerance,
                            options.maximumInnerWork};
                        out = solvers[std::size_t(j)].solve(
                            problem, request, workspaces[std::size_t(j)]);
                    }
                    catch (const std::exception &)
                    {
                        out.status = SPCALoadingStatus::NumericalFailure;
                    }
                    return out;
                };
                bool failed = false, unsupported = false,
                     unsupportedBoundary = false;
                std::vector<std::function<SPCALoadingResult<Scalar>()>> jobs;
                for (Index j = 0; j < k; ++j)
                    jobs.push_back([&, j] { return solveColumn(j); });
                auto proposed = execution.run(jobs, options.workers);
                if (proposed.size() != std::size_t(k))
                    throw std::runtime_error(
                        "SPCA component executor lost results");
                for (Index j = 0; j < k; ++j)
                {
                    auto &proposal = proposed[std::size_t(j)];
                    ++result.componentCalls[std::size_t(j)];
                    result.innerWork += proposal.work;
                    bool accepted = false;
                    if (proposal.status == SPCALoadingStatus::Converged &&
                        proposal.point.size() == n &&
                        proposal.point.allFinite())
                    {
                        try
                        {
                            const Vector<Scalar> u = result.U.col(j),
                                                 target = backend.design * u;
                            const auto actual = solvers[std::size_t(j)].value(
                                {backend, u, target, options.beta,
                                 options.delta},
                                proposal.point, workspaces[std::size_t(j)]);
                            if (actual.modelIdentity !=
                                    proposal.value.modelIdentity ||
                                actual.targetIdentity !=
                                    proposal.value.targetIdentity ||
                                actual.scope != proposal.value.scope)
                                throw std::runtime_error(
                                    "stale SPCA loading evidence");
                            proposal.value = actual;
                            accepted = acceptance.accept(
                                values[std::size_t(j)], actual,
                                options.acceptanceTolerance);
                        }
                        catch (const std::exception &)
                        {
                            proposal.status =
                                SPCALoadingStatus::NumericalFailure;
                        }
                    }
                    if (accepted)
                    {
                        result.B.col(j) = proposal.point;
                        values[std::size_t(j)] = proposal.value;
                    }
                    else
                    {
                        ++result.rejectedLoadings;
                        failed = true;
                        unsupported |= proposal.status ==
                                       SPCALoadingStatus::UnsupportedRecovery;
                        unsupportedBoundary |=
                            proposal.status ==
                            SPCALoadingStatus::UnsupportedBoundary;
                    }
                    result.columns[std::size_t(j)] = std::move(proposal);
                }
                result.loadingSeconds +=
                    std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - loadingStart)
                        .count();
                const auto loaded = aggregate(result.U, values);
                const auto orthogonalStart = std::chrono::steady_clock::now();
                const Matrix<Scalar> product = backend.multiply(result.B);
                SPCAOrthogonalResult<Scalar> update;
                bool orthogonalFailed = false;
                try
                {
                    update = orthogonal.solve(product, result.U,
                                              options.rankTolerance);
                    // TODO find more efficient matrix products
                    if (update.directions.rows() != n ||
                        update.directions.cols() != k ||
                        !update.directions.allFinite() ||
                        (update.directions.transpose() * update.directions -
                         Matrix<Scalar>::Identity(k, k))
                                .stableNorm() >
                            options.orthogonalityTolerance ||
                        (update.directions.cwiseProduct(product)).sum() <
                            (result.U.cwiseProduct(product)).sum() -
                                options.acceptanceTolerance *
                                    (1 + product.stableNorm()))
                        throw std::runtime_error(
                            "SPCA orthogonal update violated acceptance");
                    result.U = update.directions;
                }
                catch (const std::exception &)
                {
                    orthogonalFailed = true;
                }
                result.orthogonalSeconds +=
                    std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - orthogonalStart)
                        .count();
                const auto evaluationStart = std::chrono::steady_clock::now();
                values = evaluate(result.U, result.B);
                objective = aggregate(result.U, values);
                Scalar residual = 0;
                for (const auto &value : values)
                    residual = std::max(residual, value.residual);
                // TODO find more efficient matrix products
                const Matrix<Scalar> small = result.U.transpose() * product;
                const Scalar procrustes =
                    ((product - result.U * small).stableNorm() +
                     (small - small.transpose()).stableNorm()) /
                    (1 + product.stableNorm());
                const Scalar orthogonality = (result.U.transpose() * result.U -
                                              Matrix<Scalar>::Identity(k, k))
                                                 .stableNorm();
                result.history.push_back(
                    {iteration, before, loaded.second, objective.second,
                     objective.first, (result.B - oldB).stableNorm(), residual,
                     orthogonality, procrustes, update.rank});
                result.objectiveHistory.push_back(objective.second);
                result.iterations = iteration;
                result.evaluationSeconds +=
                    std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - evaluationStart)
                        .count();
                if (orthogonalFailed)
                {
                    result.status = SPCAStatus::NumericalFailure;
                    break;
                }
                if (failed)
                {
                    result.status =
                        unsupportedBoundary ? SPCAStatus::UnsupportedBoundary
                        : unsupported       ? SPCAStatus::UnsupportedRecovery
                                            : SPCAStatus::InnerFailure;
                    break;
                }
                if (const auto status =
                        stopping.assess(result.history.back(), options))
                {
                    result.status = *status;
                    break;
                }
            }
            const auto metricsStart = std::chrono::steady_clock::now();
            result.objectiveLower = objective.first;
            result.objectiveUpper = objective.second;
            // TODO find more efficient matrix products
            const Matrix<Scalar> product = backend.multiply(result.B),
                                 small = result.U.transpose() * product;
            result.reconstructionLoss = backend.trace -
                                        Scalar(2) * small.trace() +
                                        (result.B.cwiseProduct(product)).sum();
            if (result.reconstructionLoss < -Scalar(1e-8) * (1 + backend.trace))
                throw std::runtime_error("negative SPCA reconstruction loss");
            result.reconstructionLoss =
                std::max(Scalar(0), result.reconstructionLoss);
            result.originalSparseObjective =
                result.reconstructionLoss +
                options.beta * result.B.squaredNorm() +
                options.beta * options.delta * options.delta *
                    Scalar((result.B.array() != 0).count());
            // TODO find more efficient matrix products
            result.orthogonality = (result.U.transpose() * result.U -
                                    Matrix<Scalar>::Identity(k, k))
                                       .stableNorm();
            result.procrustesResidual =
                ((product - result.U * small).stableNorm() +
                 (small - small.transpose()).stableNorm()) /
                (1 + product.stableNorm());
            for (const auto &value : values)
                result.loadingResidual =
                    std::max(result.loadingResidual, value.residual);
            if (options.normalizedDisplay)
                result.displayLoadings = result.B;
            for (Index j = 0; j < k; ++j)
            {
                const Scalar norm = result.B.col(j).stableNorm();
                result.zeroComponents.push_back(norm == 0);
                result.supports.push_back(
                    (result.B.col(j).array() != 0).count());
                if (result.displayLoadings && norm > 0)
                    result.displayLoadings->col(j) /= norm;
            }
            // TODO find more efficient matrix products
            if (!result.B.isZero(Scalar(0)))
            {
                Eigen::JacobiSVD<Matrix<Scalar>> span(result.B,
                                                      Eigen::ComputeThinU);
                result.spanRank =
                    (span.singularValues().array() >
                     options.rankTolerance * span.singularValues()[0])
                        .count();
                const Matrix<Scalar> basis =
                    span.matrixU().leftCols(result.spanRank);
                result.spanVariance =
                    (basis.transpose() * backend.gram * basis).trace();
            }
            result.spanVarianceFraction =
                backend.trace > 0 ? result.spanVariance / backend.trace
                                  : Scalar(0);
            result.scaledScores = backend.design * result.B;
            result.evaluationSeconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              metricsStart)
                    .count();
            return result;
        }
    };
} // namespace l0l2::linearmodel
