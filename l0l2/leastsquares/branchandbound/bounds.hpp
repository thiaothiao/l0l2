/** @file
 * @brief Composable unreduced BCR, reduced fixed-curvature and OTR node bounds.
 */
#pragma once
#include <l0l2/leastsquares/branchandbound/node.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/bcr.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/nodecurvature.hpp>
#include <l0l2/leastsquares/otrsaddle.hpp>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Bound termination, independent of search completion. */
    enum class BBBoundStatus
    {
        Converged,    ///< Requested inner numerical accuracy achieved.
        Inconclusive, ///< A finite point/bound may exist, but requested work
                      ///< was insufficient.
        Failed        ///< No usable solver evidence.
    };
    /** @brief Node-local accuracy request for the original unperturbed target.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBBoundRequest
    {
        Scalar tolerance = Scalar(1e-10); ///< Requested inner accuracy.
        std::size_t maximumWork = 10000;  ///< Inner work cap.
    };
    /** @brief Immutable node-bound context referencing worker-owned reduction
     * output.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBNodeContext
    {
        const BBProblem<Scalar> &problem;     ///< Original target.
        const BBNode<Scalar> &node;           ///< Paid-support restrictions.
        const BBReducedNode<Scalar> &reduced; ///< Equivalent reduced model.
    };
    /** @brief Explicit node objective and lower-bound evidence; saddle upper
     * estimates have no pruning slot.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBNodeBoundResult
    {
        BBBoundStatus status =
            BBBoundStatus::Failed; ///< Actual local solve outcome.
        std::optional<Vector<Scalar>>
            point; ///< Reduced primal point, never itself a lower bound.
        Scalar primal =
            0; ///< Relaxation primal including paid offset exactly once.
        Scalar absoluteGap = 0;               ///< Numerical absolute inner gap.
        std::optional<Scalar> numericalLower; ///< Numerical dual estimate,
                                              ///< explicitly uncertified.
        std::optional<Scalar>
            certifiedLower;    ///< Independent rigorous lower-bound evidence if
                               ///< supported.
        Scalar offset = 0;     ///< Paid-support additive offset.
        Scalar extraRidge = 0; ///< Must be zero for the original target.
        std::uint64_t targetIdentity = 0; ///< Original target identity.
        std::uint64_t nodeIdentity = 0;   ///< Exact search node.
        std::uint64_t reductionIdentity =
            0; ///< Complete reduced model/state map.
        std::uint64_t parameterIdentity =
            0; ///< Actual curvature model identity when available.
    };
    /** @brief Initialize a node result with matching provenance and paid leaf
     * value.
     * @param context Original target, node and reduction.
     * @return Provenance-filled result; empty-L leaves have a direct paid ridge
     * estimate.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    BBNodeBoundResult<Scalar>
    bbBoundResult(const BBNodeContext<Scalar> &context)
    {
        BBNodeBoundResult<Scalar> out;
        const auto &r = context.reduced;
        out.targetIdentity = context.problem.identity;
        out.nodeIdentity = context.node.id;
        out.reductionIdentity = r.identity;
        out.offset = r.offset;
        if (r.free.empty())
        {
            out.status = BBBoundStatus::Converged;
            out.point = Vector<Scalar>(0);
            out.primal = r.constant;
            out.numericalLower = r.constant;
        }
        return out;
    }
    /** @brief Static node-bound capability with a backend-owned workspace.
     * @tparam Bound Concrete bound implementation.
     * @tparam Scalar Floating-point type.
     */
    template <class Bound, class Scalar>
    concept NodeBoundStrategy =
        requires(Bound &bound, const BBNodeContext<Scalar> &context,
                 const BBBoundRequest<Scalar> &request,
                 typename Bound::Workspace &workspace) {
            {
                bound.solve(context, request, workspace)
            } -> std::same_as<BBNodeBoundResult<Scalar>>;
        };
    /** @brief Capability marker for backends that explicitly produce rigorous
     * lower evidence.
     * @tparam Bound Concrete bound implementation.
     * @tparam Scalar Floating-point type.
     */
    template <class Bound, class Scalar>
    concept CertifiedNodeBoundStrategy =
        NodeBoundStrategy<Bound, Scalar> &&
        requires { requires Bound::providesCertifiedBounds; };
    /** @brief Capability marker for explicit incremental solver work.
     * @tparam Bound Concrete bound implementation.
     * @tparam Scalar Floating-point type.
     */
    template <class Bound, class Scalar>
    concept IncrementalNodeBoundStrategy =
        NodeBoundStrategy<Bound, Scalar> &&
        requires { requires Bound::supportsIncrementalWork; };
    /** @brief Compatibility state-aware BCR bound, using its explicit
     * paid-support certificate.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBStateBCRBound
    {
        static constexpr bool supportsAvoidGram = true; ///< Uses CCD products.
        static constexpr bool supportsAvoidHessian =
            true; ///< Does not consume the reduced Hessian.
        /** @brief No cross-node numerical state is shared. */
        struct Workspace
        {
        };
        /** @brief Solve the original centered state-restricted relaxation.
         * @param context Original target and restrictions.
         * @param request Inner accuracy/work controls.
         * @param workspace Worker-owned empty state.
         * @return Paid objective, absolute gap and numerical dual estimate.
         */
        BBNodeBoundResult<Scalar>
        solve(const BBNodeContext<Scalar> &context,
              const BBBoundRequest<Scalar> &request,
              [[maybe_unused]] Workspace &workspace) const
        {
            auto out = bbBoundResult(context);
            if (context.reduced.free.empty())
                return out;
            const auto &p = context.problem;
            typename BCRImplementation<Scalar>::Param options(
                p.delta, p.beta, false, Strategy::SequentialFromZeroSolution,
                request.tolerance,
                static_cast<unsigned>(std::min(
                    request.maximumWork,
                    std::size_t(std::numeric_limits<unsigned>::max()))));
            const auto point = CyclicCoordinateDescentDetails<
                BCRImplementation<Scalar>>::fitStates(options, p.data,
                                                      p.targets,
                                                      context.node.states);
            const auto evidence =
                BCRImplementation<Scalar>(options).computeCertificate(
                    p.data, p.targets, context.node.states, point);
            Vector<Scalar> y(context.reduced.free.size());
            for (std::size_t j = 0; j < context.reduced.free.size(); ++j)
                y[Index(j)] = point.x[context.reduced.free[j]];
            out.point = std::move(y);
            out.primal = evidence.primal;
            out.absoluteGap = evidence.absoluteGap;
            out.numericalLower = evidence.numericalDualEstimate;
            out.status =
                evidence.absoluteGap <=
                        request.tolerance * (1 + std::abs(evidence.primal))
                    ? BBBoundStatus::Converged
                    : BBBoundStatus::Inconclusive;
            return out;
        }
    };
    /** @brief Explicit-state direct/canonical curvature bound with worker-local
     * primal starts.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBStateCurvatureBound
    {
        static constexpr bool supportsAvoidGram =
            true; ///< Optional sample inertia.
        static constexpr bool supportsAvoidHessian =
            true; ///< Does not consume the reduced Hessian.
        Vector<Scalar>
            q; ///< Fixed original-index q; empty defaults to BCR q=0.
        Vector<Scalar> kappa; ///< Optional original-index canonical curvature;
                              ///< mutually exclusive with q.
        CCDNodeCurvatureRefinement<Scalar> refinement;
        ///< Optional CCD-only radial replacement for fixed q/kappa.
        using CCD =
            DirectQWeightedBCRRegressor<Scalar>; ///< Existing paid-state inner
                                                 ///< model.
        /** @brief Worker-local prior primal; no certificate cache. */
        struct Workspace
        {
            std::optional<typename CCD::Result> previous; ///< Last node point.
        };
        /** @brief Solve the full allowed node and export absolute evidence
         * without adding its offset twice.
         * @param context Original centered node and stable reduced/original
         * maps.
         * @param request Inner accuracy/work request.
         * @param workspace Worker-local prior point.
         * @return Node provenance, reduced undecided point and numerical lower
         * estimate.
         */
        BBNodeBoundResult<Scalar> solve(const BBNodeContext<Scalar> &context,
                                        const BBBoundRequest<Scalar> &request,
                                        Workspace &workspace) const
        {
            refinement.validate();
            if (refinement.enabled() && (q.size() || kappa.size()))
                throw std::invalid_argument(
                    "CCD node refinement conflicts with fixed q/kappa");
            auto out = bbBoundResult(context);
            if (context.reduced.free.empty())
                return out;
            const auto &p = context.problem;
            typename CCD::Param options;
            options.beta = p.beta;
            options.avoidGram = p.avoidGram;
            options.delta = p.delta;
            options.maximumSweeps = request.maximumWork;
            options.absoluteTolerance = options.relativeTolerance =
                request.tolerance;
            options.q = q;
            options.kappa = kappa;
            if (refinement.enabled())
            {
                const auto selected = refinement.select(context.reduced.data,
                                                        p.beta, p.avoidGram);
                options.kappa = Vector<Scalar>::Zero(p.data.cols());
                for (std::size_t j = 0; j < context.reduced.free.size(); ++j)
                    options.kappa[context.reduced.free[j]] =
                        selected.kappa[Index(j)];
                options.allowChangedModelWarmStart = true;
            }
            else if (!q.size() && !kappa.size())
                options.q = Vector<Scalar>::Zero(p.data.cols());
            auto point = CCD(options).solve(
                p.data, p.targets,
                workspace.previous ? &*workspace.previous : nullptr, nullptr,
                context.node.states);
            if (point.status == CCD::Status::NumericalFailure)
            {
                out.status = BBBoundStatus::Failed;
                return out;
            }
            Vector<Scalar> reduced(context.reduced.free.size());
            for (std::size_t j = 0; j < context.reduced.free.size(); ++j)
                reduced[Index(j)] = point.solution.x[context.reduced.free[j]];
            out.point = std::move(reduced);
            out.primal = point.evaluation.relaxationPrimal;
            out.absoluteGap = point.evaluation.fenchelGap;
            out.numericalLower = point.evaluation.numericalDualEstimate;
            out.parameterIdentity = point.nodeIdentity;
            out.status = point.status == CCD::Status::Converged
                             ? BBBoundStatus::Converged
                             : BBBoundStatus::Inconclusive;
            workspace.previous = std::move(point);
            return out;
        }
    };
    /** @brief BCR canonical parameter policy for any reduced model.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBBCRCurvature
    {
        /** @brief Return beta on every undecided coordinate.
         * @param context Reduced target.
         * @return Canonical BCR curvature.
         */
        Vector<Scalar> select(const BBNodeContext<Scalar> &context) const
        {
            return Vector<Scalar>::Constant(context.reduced.free.size(),
                                            context.problem.beta);
        }
    };
    /** @brief Original-coordinate fixed WBCR q, revalidated on each reduced
     * model.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBFixedQCurvature
    {
        Vector<Scalar> q; ///< Global-coordinate q; empty means zero.
        /** @brief Extract and revalidate a fixed q on this node.
         * @param context Reduced target and stable global index map.
         * @return Validated shifted canonical curvature.
         */
        Vector<Scalar> select(const BBNodeContext<Scalar> &context) const
        {
            if (q.size() && q.size() != context.problem.data.cols())
                throw std::invalid_argument("BB global q size mismatch");
            Vector<Scalar> local =
                Vector<Scalar>::Zero(context.reduced.free.size());
            if (q.size())
                for (std::size_t j = 0; j < context.reduced.free.size(); ++j)
                    local[Index(j)] = q[context.reduced.free[j]];
            if (context.problem.avoidGram)
                return makeCurvatureCoefficients(
                           context.reduced.data, context.reduced.targets, local,
                           context.problem.beta,
                           ProductCurvatureValidator<Scalar>{})
                    .kappa;
            return makeCurvatureCoefficients(context.reduced.data,
                                             context.reduced.targets, local,
                                             context.problem.beta)
                .kappa;
        }
    };
    /** @brief Static reduced-curvature selection capability.
     * @tparam Policy BCR, fixed WBCR or an external canonical policy.
     * @tparam Scalar Floating-point type.
     */
    template <class Policy, class Scalar>
    concept BBNodeCurvature =
        requires(const Policy &policy, const BBNodeContext<Scalar> &context) {
            { policy.select(context) } -> std::same_as<Vector<Scalar>>;
        };
    /** @brief Unconstrained reduced inner bound with independently replaceable
     * curvature and minimization strategies.
     * @tparam Scalar Floating-point type.
     * @tparam Curvature Node-local curvature selection policy.
     * @tparam Inner Existing typed minimization oracle.
     */
    template <std::floating_point Scalar,
              class Curvature = BBBCRCurvature<Scalar>,
              class Inner = OTRCCDMinimizer<Scalar>>
        requires BBNodeCurvature<Curvature, Scalar> &&
                 MinimizationSolver<Inner, Scalar>
    struct BBReducedBound
    {
        static constexpr bool supportsAvoidGram =
            std::same_as<Inner, OTRCCDMinimizer<Scalar>>;
        ///< Product mode is limited to the CCD backend.
        static constexpr bool supportsAvoidHessian = supportsAvoidGram;
        ///< Hessian omission is supported for the CCD backend.
        Curvature curvature; ///< Concrete canonical parameter selection.
        Inner inner;         ///< Concrete minimization oracle.
        /** @brief Worker-owned inner state. */
        struct Workspace
        {
            typename Inner::Workspace
                inner; ///< Backend-owned solver workspace.
        };
        /** @brief Solve reduced unconstrained curvature relaxation and add its
         * paid offset once.
         * @param context Original and reduced target.
         * @param request Accuracy/work controls.
         * @param workspace Worker-local inner workspace.
         * @return Explicit objective and lower estimates with original-node
         * provenance.
         */
        BBNodeBoundResult<Scalar> solve(const BBNodeContext<Scalar> &context,
                                        const BBBoundRequest<Scalar> &request,
                                        Workspace &workspace) const
        {
            auto out = bbBoundResult(context);
            if (context.reduced.free.empty())
                return out;
            const auto &r = context.reduced;
            const auto &p = context.problem;
            const OTRInnerProblem<Scalar> problem{r.data, r.targets, p.beta,
                                                  p.delta, 0};
            OTRMinimizationRequest<Scalar> controls;
            controls.kappa = curvature.select(context);
            controls.maximumWork = request.maximumWork;
            controls.absoluteTolerance = controls.relativeTolerance =
                request.tolerance;
            const auto expected =
                p.avoidGram
                    ? makeKappaCoefficients(r.data, r.targets, controls.kappa,
                                            p.beta,
                                            ProductKappaValidator<Scalar>{})
                    : makeKappaCoefficients(r.data, r.targets, controls.kappa,
                                            p.beta);
            const auto point = [&] {
                if constexpr (std::same_as<Inner, OTRCCDMinimizer<Scalar>>)
                {
                    auto configured = inner;
                    configured.avoidGram = p.avoidGram;
                    return configured.solve(problem, controls, workspace.inner);
                }
                else
                    return inner.solve(problem, controls, workspace.inner);
            }();
            if (point.coefficients.modelVersion != expected.modelVersion ||
                point.coefficients.dataIdentity != expected.dataIdentity ||
                point.point.delta != p.delta || point.point.intercept != 0 ||
                point.evaluation.beta != p.beta ||
                point.evaluation.delta != p.delta ||
                point.evaluation.extraRidge != 0)
                throw std::runtime_error("BB inner target/curvature mismatch");
            const auto evaluation = evaluateCurvature(
                r.data, r.targets, expected, point.point, p.beta);
            out.point = point.point.x;
            out.primal = evaluation.relaxationPrimal + r.offset;
            out.absoluteGap = evaluation.fenchelGap;
            out.numericalLower = evaluation.numericalDualEstimate + r.offset;
            if (point.certifiedLowerBound)
                out.certifiedLower = *point.certifiedLowerBound + r.offset;
            out.parameterIdentity = point.coefficients.modelVersion;
            out.status =
                point.status == OTRInnerStatus::Converged
                    ? BBBoundStatus::Converged
                : point.status == OTRInnerStatus::NumericalFailure ||
                        point.status == OTRInnerStatus::UnsupportedBoundary ||
                        point.status == OTRInnerStatus::UnsupportedPartition
                    ? BBBoundStatus::Failed
                    : BBBoundStatus::Inconclusive;
            return out;
        }
    };
    /** @brief Radial reduced-node selection for the CCD bound adapter.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBCCDNodeCurvature
    {
        CCDNodeCurvatureRefinement<Scalar> refinement;
        ///< Explicit radial family; disabled means baseline BCR.
        /** @brief Select only undecided curvature using the Schur-reduced data.
         * @param context Original target and selected-eliminated node.
         * @return Canonical local curvature, validated by the CCD bound.
         */
        Vector<Scalar> select(const BBNodeContext<Scalar> &context) const
        {
            return refinement
                .select(context.reduced.data, context.problem.beta,
                        context.problem.avoidGram)
                .kappa;
        }
    };
    /** @brief Fixed radial refinement composed exclusively with CCD
     * minimization.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    using BBCCDRefinedBound = BBReducedBound<Scalar, BBCCDNodeCurvature<Scalar>,
                                             OTRCCDMinimizer<Scalar>>;
    /** @brief Node-local OTR outer optimization; only achieved inner lower
     * evidence enters pruning.
     * @tparam Scalar Floating-point type.
     * @tparam Outer Existing complete OTR outer strategy.
     */
    template <std::floating_point Scalar, class Outer = OTRVertexSolver<Scalar>>
        requires OTROuterAlgorithm<Outer, Scalar>
    struct BBOTRBound
    {
        Outer outer; ///< Concrete outer algorithm, with independently composed
                     ///< inner policies.
        OTROptions<Scalar> options; ///< Node-local OTR controls; imported q
                                    ///< must already match each reduced model.
        /** @brief No master state is shared across nodes. */
        struct Workspace
        {
        };
        /** @brief Optimize a reduced node's curvature without changing its
         * target.
         * @param context Original and reduced target.
         * @param request Inner accuracy/work cap.
         * @param workspace Worker-owned empty master state.
         * @return Best achieved lower estimate, even if the saddle solve
         * remains incomplete.
         */
        BBNodeBoundResult<Scalar>
        solve(const BBNodeContext<Scalar> &context,
              const BBBoundRequest<Scalar> &request,
              [[maybe_unused]] Workspace &workspace) const
        {
            if (options.extraRidge != 0)
                throw std::invalid_argument(
                    "BB lower bound cannot change original ridge");
            auto out = bbBoundResult(context);
            if (context.reduced.free.empty())
                return out;
            auto controls = options;
            controls.maximumInnerWork = request.maximumWork;
            controls.innerTolerance = request.tolerance;
            const auto &r = context.reduced;
            const auto result =
                outer.solve(r.data, r.targets, context.problem.beta,
                            context.problem.delta, controls);
            if (result.bestPoint && result.lower)
            {
                const auto &retained = *result.bestPoint;
                const auto &inner = retained.inner;
                const auto expected = makeKappaCoefficients(
                    r.data, r.targets, retained.kappa, context.problem.beta);
                auto target = curvatureIdentity(expected.dataIdentity,
                                                context.problem.beta);
                target = curvatureIdentity(target, context.problem.delta);
                target = curvatureIdentity(target, Scalar(0));
                if (inner.coefficients.modelVersion != expected.modelVersion ||
                    inner.coefficients.dataIdentity != expected.dataIdentity ||
                    inner.point.delta != context.problem.delta ||
                    inner.point.intercept != 0 ||
                    inner.evaluation.extraRidge != 0 ||
                    inner.evaluation.beta != context.problem.beta ||
                    inner.evaluation.delta != context.problem.delta ||
                    result.lower->targetVersion != target ||
                    !result.lower->curvature.isApprox(retained.kappa,
                                                      Scalar(0)) ||
                    !result.lower->point.x.isApprox(inner.point.x, Scalar(0)))
                    throw std::runtime_error(
                        "BB outer target/provenance mismatch");
                const auto evaluation =
                    evaluateCurvature(r.data, r.targets, expected, inner.point,
                                      context.problem.beta);
                out.point = inner.point.x;
                out.primal = evaluation.relaxationPrimal + r.offset;
                out.absoluteGap = evaluation.fenchelGap;
                out.numericalLower = result.lower->value + r.offset;
                if (result.lower->certified)
                    out.certifiedLower = result.lower->value + r.offset;
                out.parameterIdentity =
                    result.bestPoint->inner.coefficients.modelVersion;
                out.status = BBBoundStatus::Inconclusive;
                if (result.status == OTRSolveStatus::NumericalGapReached ||
                    result.status == OTRSolveStatus::CertifiedGapReached ||
                    result.status == OTRSolveStatus::ZeroDataCertified)
                    out.status = BBBoundStatus::Converged;
            }
            return out;
        }
    };
} // namespace l0l2::linearmodel::leastsquares
