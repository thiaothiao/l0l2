/** @file
 * @brief Optional, bounded BCR candidate generation independent of node proofs.
 */
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <l0l2/leastsquares/branchandbound/bounds.hpp>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Candidate-only auxiliary termination; never node evidence. */
    enum class HeuristicStatus
    {
        Skipped,       ///< Activation declined or work budget is zero.
        Completed,     ///< Normal convergence or stagnation; not a node
                       ///< certificate.
        BudgetStopped, ///< Sweep or cooperative time limit reached.
        Cancelled,     ///< Cancellation requested at a safe checkpoint.
        Failed ///< Numerical, validation or publication failure; prior commits
               ///< survive.
    };
    /** @brief Primal seed selection; no primary dual or curvature state is
     * copied. */
    enum class BCRCandidateStart
    {
        Primary,   ///< Reconstructed primary primal, otherwise zero.
        Inherited, ///< Compatible last auxiliary primal, otherwise zero.
        Incumbent, ///< Current global incumbent projected onto allowed
                   ///< coordinates.
        Zero       ///< Zero coefficients.
    };
    /** @brief Bounded work diagnostics, allocated only for enabled searches. */
    struct HeuristicOutcome
    {
        HeuristicStatus status =
            HeuristicStatus::Skipped;   ///< Auxiliary termination.
        std::size_t sweeps = 0;         ///< Completed CCD sweeps.
        std::size_t refits = 0;         ///< Charged restricted ridge solves.
        std::size_t candidates = 0;     ///< Independently evaluated proposals.
        std::size_t improvements = 0;   ///< Coordinator incumbent commits.
        std::uint64_t nodeIdentity = 0; ///< Originating node.
        double seconds = 0; ///< Optional measured total auxiliary work.
        double objectiveDecrease =
            0; ///< Coordinator-measured incumbent decrease during this call.
    };
    /** @brief Compile-time disabled policy; requires no numerical workspace. */
    struct NoAuxiliaryCandidateHeuristic
    {
        static constexpr bool enabled =
            false; ///< Removes all auxiliary execution.
    };
    /** @brief Validate only the policy selector, without instantiating disabled
     * work.
     * @tparam H Auxiliary policy.
     */
    template <class H>
    concept AuxiliaryCandidatePolicy =
        requires { typename std::bool_constant<H::enabled>; };
    /** @brief Baseline semantics marker; specialize for additional baseline
     * bounds.
     * @tparam Bound Primary node strategy.
     */
    template <class Bound> inline constexpr bool isBaselineBCRBound = false;
    /** @brief Explicit paid-state BCR is already the baseline objective.
     * @tparam S Floating-point type.
     */
    template <std::floating_point S>
    inline constexpr bool isBaselineBCRBound<BBStateBCRBound<S>> = true;
    /** @brief Reduced BCR primary already provides baseline candidates.
     * @tparam S Floating-point type.
     * @tparam Inner Primary minimization backend.
     */
    template <std::floating_point S, class Inner>
    inline constexpr bool
        isBaselineBCRBound<BBReducedBound<S, BBBCRCurvature<S>, Inner>> = true;
    /** @brief Detect runtime curvature choices equivalent to the baseline
     * objective.
     * @param bound Primary policy.
     * @param beta Original ridge.
     * @return True when an auxiliary BCR solve would duplicate baseline
     * semantics.
     * @tparam Bound Primary policy type.
     * @tparam Scalar Floating-point type.
     */
    template <class Bound, std::floating_point Scalar>
    bool bbUsesBaselineBCR([[maybe_unused]] const Bound &bound,
                           [[maybe_unused]] Scalar beta)
    {
        return isBaselineBCRBound<Bound>;
    }
    /** @brief Detect baseline semantics for the explicit-state curvature
     * backend.
     * @param bound Actual direct-q/canonical primary parameters.
     * @param beta Original ridge.
     * @return True for an original-index zero-q or beta-kappa baseline.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    bool bbUsesBaselineBCR(const BBStateCurvatureBound<Scalar> &bound,
                           Scalar beta)
    {
        if (bound.refinement.enabled())
            return false;
        return (!bound.q.size() && !bound.kappa.size()) ||
               (!bound.kappa.size() && (bound.q.array() == Scalar(0)).all()) ||
               (!bound.q.size() && (bound.kappa.array() == beta).all());
    }
    /** @brief Detect baseline semantics for the fixed-q reduced backend.
     * @param bound Actual original-index q policy.
     * @param beta Original ridge, unused for q=0 detection.
     * @return True for empty or identically zero q.
     * @tparam Scalar Floating-point type.
     * @tparam Inner Primary minimization backend.
     */
    template <std::floating_point Scalar, class Inner>
    bool bbUsesBaselineBCR(
        const BBReducedBound<Scalar, BBFixedQCurvature<Scalar>, Inner> &bound,
        [[maybe_unused]] Scalar beta)
    {
        return !bound.curvature.q.size() ||
               (bound.curvature.q.array() == Scalar(0)).all();
    }

    /** @brief Keep auxiliary BCR available for a refined CCD primary bound.
     * @param bound Actual radial CCD configuration.
     * @param beta Original ridge, unused for family detection.
     * @return True only when node refinement is disabled.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    bool bbUsesBaselineBCR(const BBCCDRefinedBound<Scalar> &bound,
                           [[maybe_unused]] Scalar beta)
    {
        return !bound.curvature.refinement.enabled();
    }

    /** @brief Lazy worker-owned storage; disabled specializations are empty.
     * @tparam H Auxiliary policy.
     * @tparam Active Whether auxiliary numerical state is required.
     */
    template <class H, bool Active> struct BBAuxiliaryStorage
    {
    };
    /** @brief Lazy storage specialization for an enabled non-baseline worker.
     * @tparam H Enabled auxiliary policy.
     */
    template <class H> struct BBAuxiliaryStorage<H, true>
    {
        std::optional<typename H::Workspace>
            workspace; ///< Lazily constructed worker state.
    };
    /** @brief Immutable original-index context, valid only during synchronous
     * run.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBAuxiliaryContext
    {
        const BBProblem<Scalar> &problem; ///< Identical centered target.
        const BBNode<Scalar> &node; ///< Paid selected and excluded states.
        const std::optional<Vector<Scalar>>
            &primary;                    ///< Reconstructed primary point.
        const Vector<Scalar> &incumbent; ///< Current coordinator witness.
        Scalar threshold;                ///< Explicit sparsification magnitude.
        Scalar tolerance;                ///< Auxiliary first-order tolerance.
    };
    /** @brief Owned global incumbent proposal in original coordinate order.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBAuxiliaryCandidate
    {
        std::uint64_t
            targetIdentity; ///< Original beta/rho, data and centering identity.
        std::uint64_t nodeIdentity; ///< Source paid partition identity.
        Vector<Scalar> x; ///< Owned original-index coefficients; selected zeros
                          ///< are feasible globally.
    };
    /** @brief Enabled candidate-only policy capability; publisher exposes no
     * bounds.
     * @tparam H Enabled policy.
     * @tparam Scalar Floating-point type.
     * @tparam Publisher Candidate commit callable.
     */
    template <class H, class Scalar, class Publisher>
    concept AuxiliaryCandidateHeuristic =
        AuxiliaryCandidatePolicy<H> && H::enabled &&
        requires(const H &h, const BBAuxiliaryContext<Scalar> &context,
                 typename H::Workspace &work, Publisher &publish) {
            { h.run(context, work, publish) } -> std::same_as<HeuristicOutcome>;
        };

    /** @brief Partition-aware baseline CCD candidate heuristic; no lower-bound
     * output.
     * @details Runs synchronously after primary publication and pruning. Time
     * limits are cooperative: a sweep, objective evaluation or refit cannot be
     * interrupted.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BCRCandidateHeuristic
    {
        static constexpr bool enabled = true; ///< Enables lazy auxiliary work.
        std::size_t maximumSweeps = 0; ///< Zero skips all auxiliary work.
        std::size_t maximumRefits =
            0; ///< Total raw/threshold support refit cap per call.
        std::size_t nodePeriod =
            0; ///< Zero means root-only; otherwise node ID modulo period.
        std::size_t checkpointSweeps =
            0; ///< Zero publishes final only; positive publishes chunks.
        double maximumSeconds =
            0; ///< Zero disables optional cooperative wall limit.
        bool recordStatistics =
            false; ///< Retain per-call provenance and optional timing.
        BCRCandidateStart start =
            BCRCandidateStart::Primary; ///< Primal initialization.
        std::function<bool()>
            cancelled; ///< Optional safe-checkpoint cancellation.
        /** @brief Private mutable coefficients and reusable column geometry. */
        struct Workspace
        {
            typename BCRImplementation<Scalar>::Prepared
                prepared; ///< Shared immutable per-call geometry.
            Vector<Scalar>
                previous; ///< Last auxiliary primal, projected at next node.
            std::uint64_t targetIdentity =
                0; ///< Prevents cross-target warm starts.
        };
        /** @brief Validate optional controls before search starts. */
        void validate() const
        {
            if (!std::isfinite(maximumSeconds) || maximumSeconds < 0 ||
                (start != BCRCandidateStart::Primary &&
                 start != BCRCandidateStart::Inherited &&
                 start != BCRCandidateStart::Incumbent &&
                 start != BCRCandidateStart::Zero))
                throw std::invalid_argument(
                    "invalid BCR candidate heuristic controls");
        }
        /** @brief Decide activation before allocating a workspace or copying a
         * seed.
         * @param node Current node after primary pruning.
         * @return True for the configured root/periodic schedule and nonzero
         * budget.
         */
        bool shouldRun(const BBNode<Scalar> &node) const
        {
            return maximumSweeps &&
                   (nodePeriod ? node.id % nodePeriod == 0 : node.id == 0) &&
                   (node.states == CoordinateState::Unknown).any();
        }
        /** @brief Run budgeted existing BCR kernels and independently publish
         * candidates.
         * @param context Immutable original target and node snapshot.
         * @param work Worker-private reusable geometry and primal seed.
         * @param publish Coordinator callable taking an owned original-index
         * proposal with target/node identity; returns whether the latest
         * incumbent improved.
         * @return Auxiliary outcome only; failed/budgeted runs retain prior
         * commits.
         * @tparam Publisher Candidate-only commit callable.
         */
        template <class Publisher>
        HeuristicOutcome run(const BBAuxiliaryContext<Scalar> &context,
                             Workspace &work, Publisher &publish) const
        {
            HeuristicOutcome out;
            out.nodeIdentity = context.node.id;
            if (!shouldRun(context.node))
                return out;
            using Clock = std::chrono::steady_clock;
            const bool timed = maximumSeconds > 0 || recordStatistics;
            const auto begun = timed ? Clock::now() : Clock::time_point{};
            auto stop = [&] {
                if (cancelled && cancelled())
                {
                    out.status = HeuristicStatus::Cancelled;
                    return true;
                }
                if (maximumSeconds > 0 &&
                    std::chrono::duration<double>(Clock::now() - begun)
                            .count() >= maximumSeconds)
                {
                    out.status = HeuristicStatus::BudgetStopped;
                    return true;
                }
                return false;
            };
            try
            {
                out.status = HeuristicStatus::BudgetStopped;
                if (!stop())
                {
                    const auto &p = context.problem;
                    detail::validateStates(context.node.states, p.data.cols());
                    if (context.node.states.size() != p.data.cols() ||
                        context.incumbent.size() != p.data.cols() ||
                        !context.incumbent.allFinite() ||
                        (context.primary &&
                         (context.primary->size() != p.data.cols() ||
                          !context.primary->allFinite())))
                        throw std::invalid_argument(
                            "invalid BCR heuristic context");
                    Vector<Scalar> x = Vector<Scalar>::Zero(p.data.cols());
                    if (start == BCRCandidateStart::Primary && context.primary)
                        x = *context.primary;
                    else if (start == BCRCandidateStart::Incumbent)
                        x = context.incumbent;
                    else if (start == BCRCandidateStart::Inherited &&
                             work.targetIdentity == p.identity &&
                             work.previous.size() == x.size() &&
                             work.previous.allFinite())
                        x = work.previous;
                    for (Index j = 0; j < x.size(); ++j)
                        if (context.node.states[j] == CoordinateState::Zero)
                            x[j] = 0;
                    using Model = BCRImplementation<Scalar>;
                    const auto desiredChunk =
                        checkpointSweeps ? checkpointSweeps
                                         : ((maximumSeconds > 0 || cancelled)
                                                ? std::size_t(1)
                                                : maximumSweeps);
                    const auto chunk = std::min<std::size_t>(
                        desiredChunk, std::numeric_limits<unsigned>::max());
                    Model geometry(typename Model::Param(p.delta, p.beta));
                    if (work.targetIdentity != p.identity ||
                        work.prepared.diagonal.size() != x.size())
                        work.prepared = geometry.prepare(p.data, p.targets,
                                                         context.node.states);
                    else
                    {
                        work.prepared.states = context.node.states;
                        work.prepared.stateIdentity =
                            CoordinatePartition(context.node.states, x.size())
                                .identity;
                    }
                    auto offer = [&](const Vector<Scalar> &candidate) {
                        // Always evaluate the raw point, even when a later
                        // refit times out.
                        ++out.candidates;
                        out.improvements +=
                            publish(BBAuxiliaryCandidate<Scalar>{
                                p.identity, context.node.id, candidate})
                                ? 1
                                : 0;
                    };
                    auto checkpoint = [&] {
                        offer(x);
                        if (stop())
                            return;
                        Vector<Scalar> sparse = x;
                        for (Index j = 0; j < sparse.size(); ++j)
                            if (std::abs(sparse[j]) <= context.threshold)
                                sparse[j] = 0;
                        if ((sparse.array() != x.array()).any())
                            offer(sparse);
                        for (const auto *seed : {&x, &sparse})
                        {
                            if (out.refits >= maximumRefits || stop())
                                break;
                            ++out.refits;
                            const auto fitted = refitCurvatureSupport(
                                p.data, p.targets, *seed, p.beta, p.rho);
                            offer(fitted.solution.x);
                            if ((sparse.array() == x.array()).all())
                                break;
                        }
                    };
                    // Keep the initial original candidate as well as observed
                    // iterates.
                    checkpoint();
                    while (out.sweeps < maximumSweeps && !stop())
                    {
                        const auto count =
                            std::min(chunk, maximumSweeps - out.sweeps);
                        Model model(typename Model::Param(
                            p.delta, p.beta, false,
                            Strategy::SequentialFromZeroSolution,
                            context.tolerance, static_cast<unsigned>(count)));
                        const auto point =
                            model.run(work.prepared, p.data, p.targets, false,
                                      nullptr, &x);
                        if (point.solution.x.size() == x.size() &&
                            point.solution.x.allFinite())
                        {
                            x = point.solution.x;
                            if (checkpointSweeps ||
                                out.sweeps + point.sweeps >= maximumSweeps ||
                                point.status != Model::Status::SweepLimit ||
                                stop())
                                checkpoint();
                        }
                        out.sweeps += point.sweeps;
                        if (point.status == Model::Status::NumericalFailure)
                        {
                            out.status = HeuristicStatus::Failed;
                            break;
                        }
                        if (point.status == Model::Status::Converged ||
                            point.status == Model::Status::Stagnated)
                        {
                            if (!stop())
                                out.status = HeuristicStatus::Completed;
                            break;
                        }
                        if (!point.sweeps)
                            break;
                    }
                    work.previous = std::move(x);
                    work.targetIdentity = p.identity;
                }
            }
            catch (const std::exception &)
            {
                out.status = HeuristicStatus::Failed;
            }
            if (timed)
                out.seconds =
                    std::chrono::duration<double>(Clock::now() - begun).count();
            return out;
        }
    };
} // namespace l0l2::linearmodel::leastsquares
