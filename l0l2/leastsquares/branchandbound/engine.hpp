/** @file
 * @brief Policy-composed paid-support branch-and-bound with honest frontier and
 * numerical metadata.
 */
#pragma once
#include <functional>
#include <future>
#include <l0l2/leastsquares/branchandbound/bounds.hpp>
#include <l0l2/leastsquares/branchandbound/heuristic.hpp>
#include <memory>
#include <set>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Which lower evidence may strengthen a node. */
    enum class BBReliability
    {
        Numerical, ///< Use explicitly labeled dual estimates after a
                   ///< conservative numerical allowance.
        Strict     ///< Use only independent certified evidence and structural
                   ///< paid-support bounds.
    };
    /** @brief Search termination, separate from rigorous arithmetic
     * certification. */
    enum class BBSearchStatus
    {
        GapReached, ///< Mixed absolute/relative global criterion reached at the
                    ///< reported reliability.
        FrontierExhausted, ///< All support subtrees resolved under numerical
                           ///< reliability.
        NodeLimit,         ///< Unresolved frontier retained at the node budget.
        BoundFailure,      ///< User requested suspension on failed reduction or
                           ///< bound evidence.
        StrictUnresolvedLeaves ///< Floating-point leaf solves lack
                               ///< independently certified evidence.
    };
    /** @brief Public search controls; beta/delta always describe the original
     * target.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBOptions
    {
        Scalar beta = 1;  ///< Original positive ridge.
        Scalar delta = 0; ///< Original nonnegative threshold.
        bool withIntercept =
            false; ///< Center once and reconstruct original intercept.
        Scalar absoluteTolerance =
            Scalar(1e-8); ///< Global mixed-gap absolute tolerance.
        Scalar relativeTolerance =
            Scalar(1e-8); ///< Global mixed-gap relative tolerance.
        Scalar innerTolerance =
            Scalar(1e-10); ///< Node-oracle accuracy request.
        Scalar numericalAllowance =
            Scalar(1e-10); ///< Relative subtraction from uncertified node dual
                           ///< estimates.
        Scalar candidateThreshold = Scalar(
            1e-8); ///< Actually zero coefficients at or below this magnitude.
        std::size_t maximumNodes =
            1000000; ///< Exact processed-node budget; zero returns the
                     ///< initialized frontier.
        std::size_t maximumInnerWork = 10000; ///< Finite per-node solver work.
        unsigned workers = 1; ///< Independent worker states, batched
                              ///< deterministic application.
        BBReliability reliability =
            BBReliability::Numerical; ///< Lower-evidence acceptance policy.
        bool stopOnFailure =
            false; ///< Suspend failed nodes instead of fallback branching.
        bool recordHistory =
            false; ///< Retain global bounds after each completed batch.
        bool avoidGram =
            false; ///< Optional no-feature-Gram mode for CCD bounds.
        bool avoidHessian =
            false; ///< Omit the reduced Schur Hessian for CCD bounds.
    };
    /** @brief Actual global numerical bounds after a completed batch.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBProgress
    {
        Scalar lower = 0; ///< Minimum over every unresolved node, clipped to
                          ///< the incumbent.
        Scalar upper =
            0; ///< Independently evaluated original candidate objective.
        std::size_t processed = 0;  ///< Completed node evaluations.
        std::size_t unresolved = 0; ///< Active and suspended nodes.
    };
    /** @brief Detailed search result; no built-in floating-point run claims a
     * rigorous global proof.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBResult
    {
        Solution<Scalar> solution; ///< Actual incumbent vector/intercept
                                   ///< consistent with upper.
        Scalar upper = 0; ///< Numerical original-objective incumbent value.
        Scalar lower =
            0; ///< Global lower estimate under the selected reliability.
        BBSearchStatus status =
            BBSearchStatus::NodeLimit; ///< Explicit search termination.
        BBReliability reliability =
            BBReliability::Numerical; ///< Evidence accepted for pruning.
        bool rigorouslyCertified =
            false; ///< False: built-in incumbent and leaf arithmetic are not
                   ///< outward rounded.
        std::uint64_t targetIdentity =
            0;                     ///< Original unperturbed target identity.
        std::size_t processed = 0; ///< Node evaluations charged to the budget.
        std::size_t generated = 1; ///< Total generated nodes, including root.
        std::size_t branched = 0;  ///< Nodes replaced by both children.
        std::size_t pruned = 0;    ///< Nodes pruned against the incumbent.
        std::size_t leaves = 0;    ///< Empty-undecided-set nodes evaluated.
        std::size_t failures =
            0; ///< Reduction, oracle or evidence validation failures.
        std::size_t selectedFactorizations =
            0; ///< Selected-system factorization work across workers.
        std::size_t selectedReuses =
            0; ///< Reused selected-system factorizations across workers.
        std::vector<BBNode<Scalar>>
            frontier; ///< Every unresolved node retained on incomplete exits.
        std::vector<BBProgress<Scalar>>
            history; ///< Optional completed-batch global bound history.
        std::vector<HeuristicOutcome>
            auxiliaryHistory; ///< Requested enabled-only auxiliary provenance;
                              ///< no certificates.
    };
    /** @brief Best-bound multiset container retaining equivalent-bound
     * siblings.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBBestBoundQueue
    {
        std::multiset<BBNode<Scalar>, BBNodeCompare<Scalar>>
            nodes; ///< Owned active nodes; equal keys are preserved.
        /** @brief Insert a finite-bound node.
         * @param node Owned branch restrictions and inherited evidence.
         */
        void push(BBNode<Scalar> node)
        {
            if (!std::isfinite(node.lower) || !std::isfinite(node.safeLower))
                throw std::invalid_argument("nonfinite BB queue bound");
            nodes.insert(std::move(node));
        }
        /** @brief Extract the best-bound node.
         * @return Owned node; caller must include it in in-flight accounting.
         */
        BBNode<Scalar> pop()
        {
            return std::move(nodes.extract(nodes.begin()).value());
        }
        /** @brief Inspect queue emptiness.
         * @return True when no active nodes remain.
         */
        bool empty() const { return nodes.empty(); }
        /** @brief Snapshot every active node for budget/failure bookkeeping.
         * @return Owned copy of active nodes in best-bound order.
         */
        std::vector<BBNode<Scalar>> snapshot() const
        {
            return {nodes.begin(), nodes.end()};
        }
    };
    /** @brief Replaceable node-container capability.
     * @tparam Queue Best-bound or alternative owned frontier.
     * @tparam Scalar Floating-point type.
     */
    template <class Queue, class Scalar>
    concept BBFrontierStrategy = requires(Queue &queue, BBNode<Scalar> node) {
        queue.push(std::move(node));
        { queue.pop() } -> std::same_as<BBNode<Scalar>>;
        { queue.empty() } -> std::convertible_to<bool>;
        { queue.snapshot() } -> std::same_as<std::vector<BBNode<Scalar>>>;
    };
    /** @brief Prefer a fractional coefficient, falling back to the first
     * unknown coordinate.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBFirstFractionalBranch
    {
        /** @brief Choose a complete support-tree split, even without a
         * fractional-looking point.
         * @param problem Original threshold.
         * @param node Coordinate restrictions.
         * @param point Optional reconstructed full point.
         * @return Unknown coordinate index, or -1 only for a leaf.
         */
        Index choose(const BBProblem<Scalar> &problem,
                     const BBNode<Scalar> &node,
                     const std::optional<Vector<Scalar>> &point) const
        {
            Index first = -1, best = -1;
            Scalar magnitude = problem.delta;
            for (Index j = 0; j < node.states.size(); ++j)
                if (node.states[j] == CoordinateState::Unknown)
                {
                    if (first < 0)
                        first = j;
                    if (point && std::abs((*point)[j]) > 0 &&
                        std::abs((*point)[j]) < magnitude)
                    {
                        best = j;
                        magnitude = std::abs((*point)[j]);
                    }
                }
            return best < 0 ? first : best;
        }
    };
    /** @brief Original-target candidate generation with real thresholding and
     * optional support ridge refits.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBCandidatePolicy
    {
        bool refit =
            true; ///< Refit thresholded discovered supports at original beta.
        /** @brief Produce globally feasible original-objective candidates.
         * @param problem Original centered target.
         * @param point Reconstructed full coefficient vector.
         * @param threshold Explicit magnitude threshold.
         * @return Actual vectors to evaluate independently; selected zeros are
         * allowed.
         */
        std::vector<Vector<Scalar>> generate(const BBProblem<Scalar> &problem,
                                             const Vector<Scalar> &point,
                                             Scalar threshold) const
        {
            std::vector<Vector<Scalar>> result{point};
            Vector<Scalar> sparse = point;
            for (Index j = 0; j < sparse.size(); ++j)
                if (std::abs(sparse[j]) <= threshold)
                    sparse[j] = 0;
            result.push_back(sparse);
            if (refit)
                result.push_back(
                    refitCurvatureSupport(problem.data, problem.targets, sparse,
                                          problem.beta, problem.rho)
                        .solution.x);
            return result;
        }
    };
    /** @brief Mixed global gap stopping with no division by the incumbent.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBMixedGapStop
    {
        /** @brief Check a global gap at the requested tolerances.
         * @param lower Global frontier bound.
         * @param upper Actual incumbent objective.
         * @param options Global tolerance controls.
         * @return True when the reported mixed-gap guarantee is met.
         */
        bool reached(Scalar lower, Scalar upper,
                     const BBOptions<Scalar> &options) const
        {
            return upper - lower <=
                   options.absoluteTolerance +
                       options.relativeTolerance *
                           std::max(
                               {Scalar(1), std::abs(lower), std::abs(upper)});
        }
    };
    /** @brief Validate provenance and choose numerical versus independently
     * certified lower evidence.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBEvidencePolicy
    {
        /** @brief Reject target/model mismatches before evidence reaches
         * pruning.
         * @param bound Actual node-oracle evidence.
         * @param context Expected original target and reduced model.
         * @param options Reliability and numerical allowance.
         * @return Optional effective lower estimate, never a relaxation or
         * saddle upper value.
         */
        std::optional<Scalar> lower(const BBNodeBoundResult<Scalar> &bound,
                                    const BBNodeContext<Scalar> &context,
                                    const BBOptions<Scalar> &options) const
        {
            if (bound.targetIdentity != context.problem.identity ||
                bound.nodeIdentity != context.node.id ||
                bound.reductionIdentity != context.reduced.identity ||
                bound.offset != context.reduced.offset || bound.extraRidge != 0)
                throw std::runtime_error("BB bound target/node/model mismatch");
            if (bound.status == BBBoundStatus::Failed)
                return {};
            if (!std::isfinite(bound.primal) ||
                !std::isfinite(bound.absoluteGap) || bound.absoluteGap < 0 ||
                (bound.point &&
                 (bound.point->size() != Index(context.reduced.free.size()) ||
                  !bound.point->allFinite())))
                throw std::runtime_error("invalid BB primal evidence");
            const Scalar allowance =
                options.numericalAllowance * (1 + std::abs(bound.primal));
            for (const auto value :
                 {bound.numericalLower, bound.certifiedLower})
                if (value && (!std::isfinite(*value) ||
                              *value > bound.primal + allowance))
                    throw std::runtime_error("invalid BB lower evidence");
            if (bound.certifiedLower)
                return bound.certifiedLower;
            if (options.reliability == BBReliability::Numerical &&
                bound.numericalLower)
                return *bound.numericalLower - allowance;
            return {};
        }
    };
    /** @brief Optional observation hook; search owns all authoritative
     * accounting.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBNullObserver
    {
        /** @brief Observe a completed batch without modifying search state.
         * @param progress Current global bounds and work counters.
         */
        void observe([[maybe_unused]] const BBProgress<Scalar> &progress) const
        {
        }
    };
    /** @brief Fixed node-accuracy policy, replaceable independently of the
     * search.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBFixedAccuracy
    {
        /** @brief Request finite inner work at the configured numerical
         * accuracy.
         * @param options Original search controls.
         * @param processed Completed search work, available for adaptive
         * replacements.
         * @return Node-local accuracy/work request.
         */
        BBBoundRequest<Scalar>
        request(const BBOptions<Scalar> &options,
                [[maybe_unused]] std::size_t processed) const
        {
            return {options.innerTolerance, options.maximumInnerWork};
        }
    };
    /** @brief Complete branching-policy capability.
     * @tparam Policy Concrete split rule.
     * @tparam Scalar Floating-point type.
     */
    template <class Policy, class Scalar>
    concept BBBranchStrategy =
        requires(const Policy &policy, const BBProblem<Scalar> &problem,
                 const BBNode<Scalar> &node,
                 const std::optional<Vector<Scalar>> &point) {
            { policy.choose(problem, node, point) } -> std::same_as<Index>;
        };
    /** @brief Original-candidate policy capability.
     * @tparam Policy Concrete candidate generator.
     * @tparam Scalar Floating-point type.
     */
    template <class Policy, class Scalar>
    concept BBCandidateStrategy =
        requires(const Policy &policy, const BBProblem<Scalar> &problem,
                 const Vector<Scalar> &point, Scalar threshold) {
            {
                policy.generate(problem, point, threshold)
            } -> std::same_as<std::vector<Vector<Scalar>>>;
        };
    /** @brief Global stopping-policy capability.
     * @tparam Policy Concrete stopping rule.
     * @tparam Scalar Floating-point type.
     */
    template <class Policy, class Scalar>
    concept BBStoppingStrategy = requires(const Policy &policy, Scalar bound,
                                          const BBOptions<Scalar> &options) {
        { policy.reached(bound, bound, options) } -> std::convertible_to<bool>;
    };
    /** @brief Proof-provenance and reliability-policy capability.
     * @tparam Policy Concrete lower-evidence validator.
     * @tparam Scalar Floating-point type.
     */
    template <class Policy, class Scalar>
    concept BBReliabilityStrategy =
        requires(const Policy &policy, const BBNodeBoundResult<Scalar> &bound,
                 const BBNodeContext<Scalar> &context,
                 const BBOptions<Scalar> &options) {
            {
                policy.lower(bound, context, options)
            } -> std::same_as<std::optional<Scalar>>;
        };
    /** @brief Node-accuracy policy capability.
     * @tparam Policy Concrete accuracy scheduler.
     * @tparam Scalar Floating-point type.
     */
    template <class Policy, class Scalar>
    concept BBAccuracyStrategy =
        requires(const Policy &policy, const BBOptions<Scalar> &options,
                 std::size_t work) {
            {
                policy.request(options, work)
            } -> std::same_as<BBBoundRequest<Scalar>>;
        };
    /** @brief Search-observer capability.
     * @tparam Policy Concrete observation hook.
     * @tparam Scalar Floating-point type.
     */
    template <class Policy, class Scalar>
    concept BBObservationStrategy =
        requires(const Policy &policy, const BBProgress<Scalar> &progress) {
            policy.observe(progress);
        };
    /** @brief Per-worker node evaluation output; failures preserve the original
     * unresolved node.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBWork
    {
        std::optional<BBReducedNode<Scalar>>
            reduced; ///< Successful reduction, if any.
        std::optional<BBNodeBoundResult<Scalar>>
            bound;           ///< Node evidence, if any.
        bool failed = false; ///< Reduction or oracle threw or returned failure.
    };
    /** @brief Deterministic batched executor; each job refers to a distinct
     * worker state.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBBatchExecutor
    {
        /** @brief Run independent node jobs and return results in submission
         * order.
         * @param jobs One job per worker, including only nodes charged to the
         * current budget.
         * @return Completed results; the search does not test stopping while
         * these nodes are in flight.
         */
        std::vector<BBWork<Scalar>>
        run(const std::vector<std::function<BBWork<Scalar>()>> &jobs) const
        {
            std::vector<BBWork<Scalar>> result;
            if (jobs.size() == 1)
            {
                result.push_back(jobs[0]());
                return result;
            }
            std::vector<std::future<BBWork<Scalar>>> futures;
            for (const auto &job : jobs)
                futures.push_back(std::async(std::launch::async, job));
            for (auto &future : futures)
                result.push_back(future.get());
            return result;
        }
    };
    /** @brief Worker-executor capability preserving one result per in-flight
     * node.
     * @tparam Policy Concrete serial/parallel executor.
     * @tparam Scalar Floating-point type.
     */
    template <class Policy, class Scalar>
    concept BBExecutionStrategy =
        requires(const Policy &policy,
                 const std::vector<std::function<BBWork<Scalar>()>> &jobs) {
            { policy.run(jobs) } -> std::same_as<std::vector<BBWork<Scalar>>>;
        };
    /** @brief Worker-owned bound and reduction strategies, with their own
     * caches.
     * @tparam Scalar Floating-point type.
     * @tparam Bound Node-bound strategy.
     * @tparam Reducer Selected-variable elimination strategy.
     */
    template <std::floating_point Scalar, class Bound, class Reducer>
    struct BBWorker
    {
        Bound bound;     ///< Worker-private solver policies.
        Reducer reducer; ///< Worker-private reduction policy.
        typename Bound::Workspace
            boundWorkspace; ///< Worker-private inner/outer solver state.
        typename Reducer::Workspace
            reductionWorkspace; ///< Worker-private selected factorization
                                ///< state.
        /** @brief Evaluate one node without mutating the shared frontier or
         * incumbent.
         * @param problem Immutable original target.
         * @param node Immutable current restrictions.
         * @param request Accuracy and finite inner work cap.
         * @return Partial evidence and explicit failure flag.
         */
        BBWork<Scalar> evaluate(const BBProblem<Scalar> &problem,
                                const BBNode<Scalar> &node,
                                const BBBoundRequest<Scalar> &request)
        {
            BBWork<Scalar> out;
            try
            {
                out.reduced = reducer.reduce(problem, node, reductionWorkspace);
                if (out.reduced->targetIdentity != problem.identity ||
                    out.reduced->nodeIdentity != node.id ||
                    out.reduced->selected.size() + out.reduced->free.size() >
                        std::size_t(node.states.size()))
                    throw std::runtime_error(
                        "BB reduction target/node mismatch");
                const BBNodeContext<Scalar> context{problem, node,
                                                    *out.reduced};
                out.bound = out.reduced->free.empty()
                                ? bbBoundResult(context)
                                : bound.solve(context, request, boundWorkspace);
                out.failed = out.bound->status == BBBoundStatus::Failed;
            }
            catch (const std::exception &)
            {
                out.failed = true;
            }
            return out;
        }
    };
    /** @brief Complete finite support-tree engine with composed policies and
     * explicit reliability.
     * @tparam Scalar Floating-point type.
     * @tparam Bound Node lower-bound implementation.
     * @tparam Reducer Reduction backend.
     * @tparam Branching Complete support split policy.
     * @tparam Candidates Original-objective candidate policy.
     * @tparam Stop Global stopping policy.
     * @tparam Evidence Numerical reliability and provenance policy.
     * @tparam Queue Active-node selection/container policy.
     * @tparam Executor Worker execution policy.
     * @tparam Observer Completed-batch observation policy.
     * @tparam Accuracy Node-accuracy scheduling policy.
     * @tparam Auxiliary Optional candidate-only heuristic, disabled by default.
     */
    template <std::floating_point Scalar, class Bound = BBReducedBound<Scalar>,
              class Reducer = BBDenseReducer<Scalar>,
              class Branching = BBFirstFractionalBranch<Scalar>,
              class Candidates = BBCandidatePolicy<Scalar>,
              class Stop = BBMixedGapStop<Scalar>,
              class Evidence = BBEvidencePolicy<Scalar>,
              class Queue = BBBestBoundQueue<Scalar>,
              class Executor = BBBatchExecutor<Scalar>,
              class Observer = BBNullObserver<Scalar>,
              class Accuracy = BBFixedAccuracy<Scalar>,
              class Auxiliary = NoAuxiliaryCandidateHeuristic>
        requires NodeBoundStrategy<Bound, Scalar> &&
                 NodeReductionStrategy<Reducer, Scalar> &&
                 BBFrontierStrategy<Queue, Scalar> &&
                 BBBranchStrategy<Branching, Scalar> &&
                 BBCandidateStrategy<Candidates, Scalar> &&
                 BBStoppingStrategy<Stop, Scalar> &&
                 BBReliabilityStrategy<Evidence, Scalar> &&
                 BBExecutionStrategy<Executor, Scalar> &&
                 BBObservationStrategy<Observer, Scalar> &&
                 BBAccuracyStrategy<Accuracy, Scalar> &&
                 AuxiliaryCandidatePolicy<Auxiliary>
    struct BranchAndBound
    {
        Bound bound; ///< Concrete prototype copied into each worker.
        Reducer
            reducer; ///< Concrete reduction prototype copied into each worker.
        Branching branching;   ///< Complete branch-selection policy.
        Candidates candidates; ///< Global original-objective candidate policy.
        Stop stopping;         ///< Mixed global gap policy.
        Evidence evidence; ///< Numerical/certified evidence validation policy.
        Executor executor; ///< Serial or worker-local batch execution policy.
        Observer observer; ///< Completed-batch observation hook.
        Accuracy accuracy; ///< Node-local accuracy/work scheduling policy.
        [[no_unique_address]] Auxiliary
            auxiliary; ///< Optional concrete candidate strategy.
        /** @brief Compose a concrete auxiliary policy without changing primary
         * policies.
         * @param policy Owned candidate-only strategy.
         * @return Search with identical primary policies and the supplied
         * auxiliary.
         * @tparam H Auxiliary strategy type.
         */
        template <AuxiliaryCandidatePolicy H> auto withAuxiliary(H policy) const
        {
            return BranchAndBound<Scalar, Bound, Reducer, Branching, Candidates,
                                  Stop, Evidence, Queue, Executor, Observer,
                                  Accuracy, H>{
                bound,    reducer,  branching, candidates, stopping,
                evidence, executor, observer,  accuracy,   std::move(policy)};
        }
        /** @brief Solve the original sparse target, preserving every unresolved
         * frontier node.
         * @param A Original finite design.
         * @param b Original finite response.
         * @param options Target, reliability and finite work controls.
         * @return Actual incumbent, global bound, termination and retained
         * frontier.
         */
        BBResult<Scalar> solve(const Matrix<Scalar> &A, const Vector<Scalar> &b,
                               const BBOptions<Scalar> &options = {}) const
        {
            for (Scalar v :
                 {options.absoluteTolerance, options.relativeTolerance,
                  options.numericalAllowance, options.candidateThreshold})
                if (!std::isfinite(v) || v < 0)
                    throw std::invalid_argument("invalid BB tolerance");
            if (!std::isfinite(options.innerTolerance) ||
                options.innerTolerance <= 0 || !options.maximumInnerWork ||
                !options.workers ||
                (options.reliability != BBReliability::Strict &&
                 options.reliability != BBReliability::Numerical))
                throw std::invalid_argument("invalid BB controls");
            if (options.avoidGram)
            {
                if constexpr (requires {
                                  Bound::supportsAvoidGram;
                                  Reducer::supportsAvoidGram;
                              })
                {
                    if constexpr (!Bound::supportsAvoidGram ||
                                  !Reducer::supportsAvoidGram)
                        throw std::invalid_argument(
                            "avoidGram requires a CCD bound and supported "
                            "reducer");
                }
                else
                    throw std::invalid_argument(
                        "avoidGram is unsupported by these BB policies");
            }
            if (options.avoidHessian)
            {
                if constexpr (requires {
                                  Bound::supportsAvoidHessian;
                                  Reducer::supportsAvoidHessian;
                              })
                {
                    if constexpr (!Bound::supportsAvoidHessian ||
                                  !Reducer::supportsAvoidHessian)
                        throw std::invalid_argument(
                            "avoidHessian requires a CCD bound and supported "
                            "reducer");
                }
                else
                    throw std::invalid_argument(
                        "avoidHessian is unsupported by these BB policies");
            }
            const BBProblem<Scalar> problem(
                A, b, options.beta, options.delta, options.withIntercept,
                options.avoidGram, options.avoidHessian);
            constexpr bool auxiliaryEnabled =
                Auxiliary::enabled && !isBaselineBCRBound<Bound>;
            if constexpr (auxiliaryEnabled &&
                          requires { auxiliary.validate(); })
                auxiliary.validate();
            // Disabled and baseline-BCR instantiations contain no auxiliary
            // state.
            using AuxiliaryStorage =
                BBAuxiliaryStorage<Auxiliary, auxiliaryEnabled>;
            [[maybe_unused]] std::vector<AuxiliaryStorage> auxiliaryWorkers;
            [[maybe_unused]] bool duplicateAuxiliary = false;
            if constexpr (auxiliaryEnabled)
            {
                duplicateAuxiliary = bbUsesBaselineBCR(bound, problem.beta);
            }
            BBResult<Scalar> result;
            result.reliability = options.reliability;
            result.targetIdentity = problem.identity;
            result.solution =
                Solution<Scalar>(options.delta, Vector<Scalar>::Zero(A.cols()));
            result.solution.intercept = problem.responseMean;
            result.upper = problem.objective(result.solution.x);
            Queue queue;
            queue.push(
                {CoordinateStates::Constant(A.cols(), CoordinateState::Unknown),
                 0, 0, 0});
            std::vector<BBNode<Scalar>> suspended;
            using Worker = BBWorker<Scalar, Bound, Reducer>;
            std::vector<std::unique_ptr<Worker>> workers;
            for (unsigned j = 0; j < options.workers; ++j)
                workers.push_back(
                    std::make_unique<Worker>(Worker{bound, reducer, {}, {}}));
            std::uint64_t nextId = 1;
            bool abort = false;
            auto account = [&]() {
                result.frontier = queue.snapshot();
                result.frontier.insert(result.frontier.end(), suspended.begin(),
                                       suspended.end());
                result.lower = result.upper;
                for (const auto &node : result.frontier)
                    result.lower = std::min(result.lower, node.lower);
                const BBProgress<Scalar> progress{result.lower, result.upper,
                                                  result.processed,
                                                  result.frontier.size()};
                if (options.recordHistory)
                    result.history.push_back(progress);
                observer.observe(progress);
            };
            account();
            while (true)
            {
                if (result.frontier.empty())
                {
                    result.status = BBSearchStatus::FrontierExhausted;
                    break;
                }
                if (stopping.reached(result.lower, result.upper, options))
                {
                    result.status = BBSearchStatus::GapReached;
                    break;
                }
                if (abort)
                {
                    result.status = BBSearchStatus::BoundFailure;
                    break;
                }
                if (queue.empty())
                {
                    result.status = options.reliability == BBReliability::Strict
                                        ? BBSearchStatus::StrictUnresolvedLeaves
                                        : BBSearchStatus::BoundFailure;
                    break;
                }
                if (result.processed >= options.maximumNodes)
                {
                    result.status = BBSearchStatus::NodeLimit;
                    break;
                }
                std::vector<BBNode<Scalar>> batch;
                while (!queue.empty() && batch.size() < workers.size() &&
                       batch.size() < options.maximumNodes - result.processed)
                    batch.push_back(queue.pop());
                std::vector<std::function<BBWork<Scalar>()>> jobs;
                const auto request =
                    accuracy.request(options, result.processed);
                if (!std::isfinite(request.tolerance) ||
                    request.tolerance <= 0 || !request.maximumWork)
                    throw std::runtime_error("invalid BB accuracy request");
                for (std::size_t j = 0; j < batch.size(); ++j)
                    jobs.push_back([&, j] {
                        return workers[j]->evaluate(problem, batch[j], request);
                    });
                std::vector<BBWork<Scalar>> completed;
                try
                {
                    completed = executor.run(jobs);
                } // Every popped node remains in batch until all jobs complete.
                catch (const std::exception &)
                {
                    ++result.failures;
                    for (auto &node : batch)
                        queue.push(std::move(node));
                    account();
                    result.status = BBSearchStatus::BoundFailure;
                    break;
                }
                if (completed.size() != batch.size())
                {
                    ++result.failures;
                    for (auto &node : batch)
                        queue.push(std::move(node));
                    account();
                    result.status = BBSearchStatus::BoundFailure;
                    break;
                }
                for (std::size_t j = 0; j < batch.size(); ++j)
                {
                    auto node = std::move(batch[j]);
                    const auto &work = completed[j];
                    ++result.processed;
                    bool failed = work.failed;
                    std::optional<Vector<Scalar>> point;
                    if (work.reduced)
                    {
                        const auto &r = *work.reduced;
                        try
                        {
                            if (work.bound)
                            {
                                const auto value = evidence.lower(
                                    *work.bound, {problem, node, r}, options);
                                if (value)
                                    node.lower = std::max(node.lower, *value);
                                if (work.bound->status !=
                                        BBBoundStatus::Failed &&
                                    work.bound->certifiedLower)
                                    node.safeLower =
                                        std::max(node.safeLower,
                                                 *work.bound->certifiedLower);
                            }
                            const Vector<Scalar> y =
                                work.bound && work.bound->point
                                    ? *work.bound->point
                                    : Vector<Scalar>::Zero(r.free.size());
                            point = r.reconstruct(problem, y).x;
                            for (const auto &candidate : candidates.generate(
                                     problem, *point,
                                     options.candidateThreshold))
                            {
                                const Scalar value =
                                    problem.objective(candidate);
                                if (value < result.upper)
                                {
                                    result.upper = value;
                                    result.solution.x = candidate;
                                    result.solution.intercept =
                                        problem.intercept(candidate);
                                }
                            }
                        }
                        catch (const std::exception &)
                        {
                            failed = true;
                            point.reset();
                        }
                    }
                    if (failed)
                    {
                        ++result.failures;
                        if (options.stopOnFailure)
                        {
                            suspended.push_back(std::move(node));
                            abort = true;
                            continue;
                        }
                    }
                    if (node.lower >= result.upper)
                    {
                        ++result.pruned;
                        continue;
                    }
                    if constexpr (auxiliaryEnabled)
                    {
                        bool activate =
                            !duplicateAuxiliary &&
                            (node.states == CoordinateState::Unknown).any();
                        if constexpr (requires { auxiliary.shouldRun(node); })
                            activate = activate && auxiliary.shouldRun(node);
                        if (activate)
                        {
                            if (auxiliaryWorkers.empty())
                                auxiliaryWorkers.resize(options.workers);
                            auto publish =
                                [&](BBAuxiliaryCandidate<Scalar> proposal) {
                                    if (proposal.targetIdentity !=
                                            problem.identity ||
                                        proposal.nodeIdentity != node.id)
                                        throw std::invalid_argument(
                                            "auxiliary BB candidate "
                                            "target/node mismatch");
                                    auto candidate = std::move(proposal.x);
                                    if (candidate.size() !=
                                            problem.data.cols() ||
                                        !candidate.allFinite())
                                        throw std::invalid_argument(
                                            "invalid auxiliary BB candidate");
                                    for (Index k = 0; k < candidate.size(); ++k)
                                        if (node.states[k] ==
                                            CoordinateState::Zero)
                                            candidate[k] = 0;
                                    const Scalar value =
                                        problem.objective(candidate);
                                    if (value >= result.upper)
                                        return false;
                                    const Scalar intercept =
                                        problem.intercept(candidate);
                                    if (!std::isfinite(intercept))
                                        throw std::runtime_error(
                                            "nonfinite auxiliary BB intercept");
                                    result.solution.x = std::move(candidate);
                                    result.solution.intercept = intercept;
                                    result.upper = value;
                                    return true;
                                };
                            static_assert(
                                AuxiliaryCandidateHeuristic<Auxiliary, Scalar,
                                                            decltype(publish)>);
                            auto &storage = auxiliaryWorkers[j].workspace;
                            if (!storage)
                                storage.emplace();
                            const BBAuxiliaryContext<Scalar> context{
                                problem,
                                node,
                                point,
                                result.solution.x,
                                options.candidateThreshold,
                                options.innerTolerance};
                            try
                            {
                                const Scalar previousUpper = result.upper;
                                auto outcome =
                                    auxiliary.run(context, *storage, publish);
                                outcome.objectiveDecrease = static_cast<double>(
                                    previousUpper - result.upper);
                                if constexpr (requires {
                                                  auxiliary.recordStatistics;
                                              })
                                    if (auxiliary.recordStatistics)
                                        result.auxiliaryHistory.push_back(
                                            outcome);
                            }
                            catch (const std::exception &)
                            {
                                // Candidate failure cannot discard unresolved
                                // support regions.
                                if constexpr (requires {
                                                  auxiliary.recordStatistics;
                                              })
                                    if (auxiliary.recordStatistics)
                                    {
                                        HeuristicOutcome outcome;
                                        outcome.status =
                                            HeuristicStatus::Failed;
                                        outcome.nodeIdentity = node.id;
                                        result.auxiliaryHistory.push_back(
                                            outcome);
                                    }
                            }
                            if (node.lower >= result.upper)
                            {
                                ++result.pruned;
                                continue;
                            }
                        }
                    }
                    Index split = branching.choose(problem, node, point);
                    if (split < 0)
                    {
                        ++result.leaves;
                        if (options.reliability == BBReliability::Strict ||
                            failed)
                            suspended.push_back(std::move(node));
                        continue;
                    }
                    if (split >= node.states.size() ||
                        node.states[split] != CoordinateState::Unknown)
                        throw std::runtime_error(
                            "BB branching policy chose a fixed coordinate");
                    ++result.branched;
                    for (auto state :
                         {CoordinateState::Zero, CoordinateState::Nonzero})
                    {
                        auto child = node;
                        child.id = nextId++;
                        child.states[split] = state;
                        const auto count =
                            (child.states == CoordinateState::Nonzero).count();
                        const Scalar paid = std::nextafter(
                            Scalar(static_cast<long double>(problem.rho) *
                                   count),
                            Scalar(0));
                        child.safeLower = std::max(child.safeLower, paid);
                        child.lower = std::max(child.lower, child.safeLower);
                        queue.push(std::move(child));
                        ++result.generated;
                    }
                }
                account();
            }
            result.solution.grad =
                problem.data.transpose() *
                (problem.data * result.solution.x - problem.targets);
            result.solution.dualityGap =
                (result.upper - result.lower) /
                std::max(Scalar(1), std::abs(result.upper));
            for (const auto &worker : workers)
            {
                if constexpr (requires {
                                  worker->reductionWorkspace.factorizations;
                                  worker->reductionWorkspace.reuses;
                              })
                {
                    result.selectedFactorizations +=
                        worker->reductionWorkspace.factorizations;
                    result.selectedReuses += worker->reductionWorkspace.reuses;
                }
            }
            return result;
        }
    };
} // namespace l0l2::linearmodel::leastsquares
