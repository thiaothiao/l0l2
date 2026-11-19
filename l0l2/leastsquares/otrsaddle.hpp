/** @file
 * @brief Version-one contracted OTR saddle optimization with statically
 * composed inner/outer policies.
 */
#pragma once
#include <l0l2/leastsquares/curvaturebounds.hpp>
#include <l0l2/leastsquares/linear/ksi.hpp>
#include <l0l2/leastsquares/otr.hpp>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Fixed inner target independent of outer parameterization.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRInnerProblem
    {
        const Matrix<Scalar> &data;    ///< Immutable design.
        const Vector<Scalar> &targets; ///< Immutable targets.
        Scalar beta = 1;               ///< Construction ridge.
        Scalar delta = 0;              ///< Fixed threshold.
        Scalar extraRidge =
            0; ///< Explicit target perturbation, not contraction.
        CoordinateStates states; ///< Original-index paid-support partition;
                                 ///< empty at the root.
    };
    /** @brief Inner accuracy and work request.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRMinimizationRequest
    {
        Vector<Scalar> kappa; ///< Actual canonical parameter.
        Scalar absoluteTolerance =
            Scalar(1e-10); ///< Absolute stationarity request.
        Scalar relativeTolerance =
            Scalar(1e-10); ///< Normalized stationarity request.
        std::size_t maximumWork =
            100000;           ///< Sweeps or backend-specific work cap.
        unsigned workers = 1; ///< Independent path/inner concurrency control.
    };
    /** @brief Common inner-oracle termination. */
    enum class OTRInnerStatus
    {
        Converged,           ///< Requested numerical point accuracy achieved.
        WorkLimit,           ///< Requested accuracy unresolved within work.
        UnsupportedBoundary, ///< Exact-zero continuation is not implemented by
                             ///< this oracle.
        NumericalFailure,    ///< Numerical failure or failed validation.
        UnsupportedPartition ///< This backend cannot optimize paid-support
                             ///< states.
    };
    /** @brief Common result; numerical primal success never implies a certified
     * lower bound.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRMinimizationResult
    {
        OTRInnerStatus status =
            OTRInnerStatus::NumericalFailure; ///< Actual inner outcome.
        Solution<Scalar> point;               ///< Actual returned primal point.
        PathCoefficients<Scalar>
            coefficients; ///< Actual canonical model and domain evidence.
        CurvatureEvaluation<Scalar>
            evaluation; ///< Primal, gap and numerical lower estimates.
        std::optional<Scalar>
            certifiedLowerBound; ///< Independent rigorous inner bound if
                                 ///< supported by an injected oracle.
        std::size_t work = 0;    ///< Sweeps or backend work count.
        bool completePath =
            false; ///< Point success is separate from full path completion.
    };
    /** @brief Static minimization-oracle contract with a concrete typed
     * workspace.
     * @tparam Solver CCD, continuation, proximal or external solver adapter.
     * @tparam Scalar Floating-point data type.
     */
    template <class Solver, class Scalar>
    concept MinimizationSolver =
        requires(const Solver &solver, const OTRInnerProblem<Scalar> &problem,
                 const OTRMinimizationRequest<Scalar> &request,
                 typename Solver::Workspace &workspace) {
            {
                solver.solve(problem, request, workspace)
            } -> std::same_as<OTRMinimizationResult<Scalar>>;
        };
    /** @brief Canonical CCD inner adapter sharing the direct-q sweep
     * implementation.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRCCDMinimizer
    {
        bool avoidGram = false; ///< Optional sample-space CCD validation only.
        /** @brief CCD-owned primal warm start; numerical caches are rebuilt for
         * changed curvature. */
        struct Workspace
        {
            std::optional<typename DirectQWeightedBCRRegressor<Scalar>::Result>
                previous; ///< Previous primal result for an explicitly
                          ///< refreshed warm start.
        };
        static constexpr bool supportsZeroCurvature =
            true; ///< Exact-zero scalar kernels are supported.
        static constexpr PartitionCapability partitionCapability =
            PartitionCapability::PaidSupport; ///< Node-state capability.
        /** @brief Solve an actual canonical inner model with requested KKT
         * accuracy.
         * @param problem Fixed target.
         * @param request Canonical parameter and accuracy/work controls.
         * @param workspace CCD-owned previous result, never an outer master
         * workspace.
         * @return Common numerical point/evidence result.
         */
        OTRMinimizationResult<Scalar>
        solve(const OTRInnerProblem<Scalar> &problem,
              const OTRMinimizationRequest<Scalar> &request,
              Workspace &workspace) const
        {
            using CCD = DirectQWeightedBCRRegressor<Scalar>;
            typename CCD::Param options;
            options.kappa = request.kappa;
            options.beta = problem.beta;
            options.delta = problem.delta;
            options.extraRidge = problem.extraRidge;
            options.absoluteTolerance = request.absoluteTolerance;
            options.relativeTolerance = request.relativeTolerance;
            options.maximumSweeps = request.maximumWork;
            options.allowChangedModelWarmStart = true;
            options.avoidGram = avoidGram;
            auto solved = CCD(options).solve(
                problem.data, problem.targets,
                workspace.previous ? &*workspace.previous : nullptr, nullptr,
                problem.states);
            OTRMinimizationResult<Scalar> result;
            result.point = solved.solution;
            result.coefficients = solved.coefficients;
            result.evaluation = solved.evaluation;
            result.work = solved.sweeps;
            result.status = solved.status == CCD::Status::Converged
                                ? OTRInnerStatus::Converged
                            : solved.status == CCD::Status::NumericalFailure
                                ? OTRInnerStatus::NumericalFailure
                                : OTRInnerStatus::WorkLimit;
            workspace.previous = std::move(solved);
            return result;
        }
    };
    /** @brief Positive-kappa continuation inner adapter; zero boundary is an
     * explicit capability limit.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRPathMinimizer
    {
        /** @brief Continuation-owned last point; no bases are reused across
         * changed models. */
        struct Workspace
        {
            std::optional<typename OTRKSI<Scalar>::Result>
                previous; ///< Last continuation output, retained as
                          ///< adapter-owned evidence.
        };
        static constexpr bool supportsZeroCurvature =
            false; ///< Only positive-curvature paths, plus delta=0 ridge
                   ///< points.
        static constexpr PartitionCapability partitionCapability =
            PartitionCapability::Unsupported; ///< Use CCD or selected reduction
                                              ///< for partitions.
        /** @brief Stop continuation at the requested threshold.
         * @param problem Fixed target.
         * @param request Canonical parameter and numerical controls.
         * @param workspace Adapter-owned path output.
         * @return Point accuracy and path-completeness metadata separately.
         */
        OTRMinimizationResult<Scalar>
        solve(const OTRInnerProblem<Scalar> &problem,
              const OTRMinimizationRequest<Scalar> &request,
              Workspace &workspace) const
        {
            using Path = OTRKSI<Scalar>;
            if (CoordinatePartition(problem.states, problem.data.cols())
                    .identity != 0)
            {
                OTRMinimizationResult<Scalar> result;
                result.status = OTRInnerStatus::UnsupportedPartition;
                return result;
            }
            typename Path::Param options;
            options.beta = problem.beta;
            options.delta = problem.delta;
            options.extraRidge = problem.extraRidge;
            options.tolerance =
                std::min(request.absoluteTolerance, request.relativeTolerance) /
                Scalar(100);
            options.maximumSegments = request.maximumWork;
            options.maximumAssignments = request.maximumWork;
            options.maximumPivots = request.maximumWork;
            options.maximumCells = request.maximumWork;
            options.workers = request.workers;
            options.relocation = PathRelocation::Exhaustive;
            auto solved = Path(options, OTRKappaModel<Scalar>{request.kappa})
                              .fit(problem.data, problem.targets);
            OTRMinimizationResult<Scalar> result;
            result.point = solved.solution;
            result.coefficients = solved.coefficients;
            result.completePath = solved.fullPath;
            result.work = solved.assignments + solved.cells;
            if (solved.status == Path::Status::UnsupportedBoundaryPath)
                result.status = OTRInnerStatus::UnsupportedBoundary;
            else if (solved.status == Path::Status::Complete &&
                     solved.evaluation)
            {
                result.evaluation = *solved.evaluation;
                result.status =
                    CurvatureKKTStopping{}.converged(result.evaluation,
                                                     request.absoluteTolerance,
                                                     request.relativeTolerance)
                        ? OTRInnerStatus::Converged
                        : OTRInnerStatus::WorkLimit;
            }
            else
                result.status = solved.status == Path::Status::NumericalFailure
                                    ? OTRInnerStatus::NumericalFailure
                                    : OTRInnerStatus::WorkLimit;
            workspace.previous = std::move(solved);
            return result;
        }
    };
    /** @brief Deterministic Euclidean simplex projection.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRSimplexProjector
    {
        /** @brief Project onto nonnegative coefficients summing to one.
         * @param proposed Finite coefficient vector.
         * @return Numerical Euclidean simplex projection.
         */
        Vector<Scalar> project(const Vector<Scalar> &proposed) const
        {
            if (!proposed.size() || !proposed.allFinite())
                throw std::invalid_argument("invalid OTR simplex proposal");
            std::vector<Scalar> sorted(proposed.data(),
                                       proposed.data() + proposed.size());
            std::sort(sorted.begin(), sorted.end(), std::greater<Scalar>());
            long double sum = 0;
            Scalar threshold = 0;
            for (std::size_t i = 0; i < sorted.size(); ++i)
            {
                sum += sorted[i];
                const Scalar candidate =
                    Scalar((sum - 1) / static_cast<long double>(i + 1));
                if (sorted[i] > candidate)
                    threshold = candidate;
            }
            Vector<Scalar> weights =
                (proposed.array() - threshold).max(Scalar(0));
            const Scalar total = weights.sum();
            if (total <= 0 || !std::isfinite(total))
                throw std::runtime_error("OTR simplex projection failed");
            weights /= total;
            return weights;
        }
    };
    /** @brief Default outer projected-supergradient step.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRProjectedUpdate
    {
        /** @brief Update simplex coordinates on one fixed contracted domain.
         * @param map Canonical parameter map and adjoint.
         * @param lambda Current simplex coefficients.
         * @param gradient Canonical parameter derivative at the inner point.
         * @param iteration Zero-based outer iteration.
         * @param initialStep Positive step scale.
         * @return Projected coefficients with eta_k proportional to
         * (k+1)^(-3/4).
         */
        Vector<Scalar> update(const OTRVertexMap<Scalar> &map,
                              const Vector<Scalar> &lambda,
                              const Vector<Scalar> &gradient,
                              std::size_t iteration, Scalar initialStep) const
        {
            const Scalar step =
                initialStep / std::pow(Scalar(iteration + 1), Scalar(.75));
            return OTRSimplexProjector<Scalar>{}.project(
                Vector<Scalar>(lambda + step * map.adjoint(gradient)));
        }
    };
    /** @brief Static outer-update contract.
     * @tparam Update Concrete outer algorithm step.
     * @tparam Scalar Floating-point data type.
     */
    template <class Update, class Scalar>
    concept OTROuterUpdate =
        requires(const Update &update, const OTRVertexMap<Scalar> &map,
                 const Vector<Scalar> &lambda, const Vector<Scalar> &gradient,
                 std::size_t i, Scalar step) {
            {
                update.update(map, lambda, gradient, i, step)
            } -> std::same_as<Vector<Scalar>>;
        };
    /** @brief Replaceable finite-run accuracy schedule.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRAccuracyPolicy
    {
        /** @brief Tighten requested numerical inner accuracy across outer
         * iterations.
         * @param kappa Actual canonical parameter.
         * @param iteration Zero-based outer iteration.
         * @param base Base absolute/relative KKT tolerance.
         * @param work Per-inner work cap.
         * @param workers Independent-task concurrency.
         * @return Request with an explicit machine-precision floor, not an
         * exact-inner-error certificate.
         */
        OTRMinimizationRequest<Scalar> request(const Vector<Scalar> &kappa,
                                               std::size_t iteration,
                                               Scalar base, std::size_t work,
                                               unsigned workers) const
        {
            const Scalar tolerance =
                std::max(Scalar(128) * std::numeric_limits<Scalar>::epsilon(),
                         base / std::pow(Scalar(iteration + 1), Scalar(1.25)));
            return {kappa, tolerance, tolerance, work, workers};
        }
    };
    /** @brief Static accuracy-policy contract.
     * @tparam Policy Inner accuracy implementation.
     * @tparam Scalar Floating-point data type.
     */
    template <class Policy, class Scalar>
    concept OTRAccuracy =
        requires(const Policy &policy, const Vector<Scalar> &kappa,
                 std::size_t i, Scalar tolerance) {
            {
                policy.request(kappa, i, tolerance, i, 1u)
            } -> std::same_as<OTRMinimizationRequest<Scalar>>;
        };
    /** @brief Tangent-bound strategy with scope-aware support queries.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRTangentBounds
    {
        /** @brief Form a scoped tangent upper estimate, even for an inexact
         * primal point.
         * @param domain Original vertex domain.
         * @param problem Fixed target.
         * @param inner Actual inner parameter/point and diagnostics.
         * @param zeta Current fixed contraction.
         * @param scope Requested support scope.
         * @return Numerical upper estimate with provenance and explicit
         * noncertification.
         */
        OTRScopedBound<Scalar> upper(const OTRPolytope<Scalar> &domain,
                                     const OTRInnerProblem<Scalar> &problem,
                                     const OTRMinimizationResult<Scalar> &inner,
                                     Scalar zeta, OTRDomainScope scope) const
        {
            return otrTangentUpper(
                domain, problem.data, problem.targets, inner.coefficients,
                inner.point, problem.beta, zeta, scope, problem.extraRidge);
        }
    };
    /** @brief Static support/tangent upper-bound capability.
     * @tparam Policy Numerical or externally certified support implementation.
     * @tparam Scalar Floating-point data type.
     */
    template <class Policy, class Scalar>
    concept OTRUpperBounds =
        requires(const Policy &policy, const OTRPolytope<Scalar> &domain,
                 const OTRInnerProblem<Scalar> &problem,
                 const OTRMinimizationResult<Scalar> &inner, Scalar zeta,
                 OTRDomainScope scope) {
            {
                policy.upper(domain, problem, inner, zeta, scope)
            } -> std::same_as<OTRScopedBound<Scalar>>;
        };

    /** @brief Version-one outer controls, separating contraction from extra
     * ridge.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTROptions
    {
        Scalar zeta =
            Scalar(.01); ///< Fixed positive contraction; zero-boundary outer
                         ///< optimization is unsupported.
        Scalar extraRidge =
            0; ///< Additional fixed target ridge, not contraction.
        Scalar initialStep = 1; ///< Projected-supergradient step scale.
        Scalar innerTolerance =
            Scalar(1e-10); ///< Base requested inner KKT accuracy.
        Scalar gapTolerance =
            Scalar(1e-7); ///< Absolute-plus-relative scoped gap target.
        std::size_t maximumIterations = 100; ///< Outer work budget.
        std::size_t maximumInnerWork =
            100000;           ///< Sweeps/backend work per inner request.
        unsigned workers = 1; ///< Independent inner/path workers.
        bool allowNumericalGapStop =
            true; ///< Numerical gap completion stays explicitly uncertified.
        bool retainWBCandidates =
            false; ///< Evaluate imported WBCR/BCR points separately, outside
                   ///< the contracted inclusion claim.
        std::optional<Scalar>
            absoluteContractionBudget; ///< Optional requested bound on
                                       ///< zeta*||b||^2.
        Vector<Scalar>
            initialLambda; ///< Empty selects the BCR vertex; otherwise project
                           ///< this coefficient vector.
        Matrix<Scalar> wbcrQVertices; ///< Optional WBCR q hull imported into
                                      ///< the original OTR polytope.
        OTRSpectralMethod spectralMethod =
            OTRSpectralMethod::Eigen; ///< Radial backend.
        unsigned gramIterations = 8;  ///< Gram products in [0,64].
    };
    /** @brief Outer termination reason and certificate strength. */
    enum class OTRSolveStatus
    {
        NumericalGapReached, ///< Numerical scoped estimates meet the requested
                             ///< gap.
        CertifiedGapReached, ///< Independently certified scoped bounds meet the
                             ///< gap.
        ZeroDataCertified, ///< b=0 gives exact value zero for every curvature.
        WorkLimit,         ///< Finite outer budget exhausted.
        InnerInconclusive, ///< Required inner numerical accuracy unresolved.
        UnsupportedBoundary, ///< Requested zero-curvature outer/boundary
                             ///< capability is unavailable.
        NumericalFailure     ///< Setup, mapping, gradient or certificate
                             ///< diagnostics failed.
    };
    /** @brief Actual retained primal/parameter provenance for a best numerical
     * lower estimate.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRRetainedPoint
    {
        Vector<Scalar> lambda; ///< Actual contracted-hull coefficients.
        Vector<Scalar> kappa;  ///< Actual canonical parameter.
        OTRMinimizationResult<Scalar>
            inner; ///< Corresponding point and target diagnostics.
        std::size_t iteration = 0; ///< Source outer iteration.
    };
    /** @brief Scoped version-one outer result; no restricted upper bound is an
     * original sparse upper bound.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRResult
    {
        OTRSolveStatus status =
            OTRSolveStatus::NumericalFailure; ///< Termination reason.
        OTRPolytope<Scalar> domain; ///< Original implicit vertex domain.
        Scalar zeta = 0; ///< Actual fixed contraction, possibly chosen by an
                         ///< absolute budget.
        Scalar contractionLossBound =
            0; ///< zeta*||b||^2, for this polytope only.
        std::optional<OTRRetainedPoint<Scalar>>
            bestPoint; ///< Parameter/point achieving the retained contracted
                       ///< lower estimate.
        std::optional<OTRScopedBound<Scalar>>
            lower; ///< Best contracted numerical/certified lower bound.
        std::optional<OTRScopedBound<Scalar>>
            upperContracted; ///< Best upper on v_Czeta.
        std::optional<OTRScopedBound<Scalar>>
            upperUncontracted; ///< Best tangent upper on v_C.
        std::optional<OTRScopedBound<Scalar>>
            upperFullOTR; ///< Best full-domain safe-box tangent upper.
        std::optional<OTRScopedBound<Scalar>>
            correctedUpperUncontracted; ///< Contracted upper plus explicit
                                        ///< contraction loss.
        std::vector<OTRMinimizationResult<Scalar>>
            retainedWBCR; ///< Separately evaluated BCR/imported WBCR
                          ///< candidates.
        std::optional<CurvatureSupportRefit<Scalar>>
            originalUpper; ///< Original-beta support-refit upper estimate, not
                           ///< a saddle upper.
        std::size_t iterations =
            0; ///< Completed inner calls in the contracted outer loop.
        std::size_t innerWork = 0;   ///< Accumulated requested-backend work.
        std::size_t setupSolves = 0; ///< H factorization solve count.
        double hSetupSeconds =
            0; ///< H assembly/factorization and conditioning time.
        double vertexSeconds = 0; ///< Vertex construction/validation time.
        double innerSeconds = 0;  ///< Total inner-oracle wall time, including
                                  ///< retained WBCR candidates.
        double outerUpdateSeconds =
            0; ///< Gradient pullback and projected outer-update time.
        double certificateSeconds =
            0; ///< Scoped bounds and original-objective support-refit time.
        bool outerOptimumCertified =
            false; ///< Scoped certificate strength, false for numerical-only
                   ///< stopping.
        bool fullDomainOptimumCertified =
            false; ///< Restricted-domain completion never implies full OTR
                   ///< optimality.
        std::uint64_t contractedDomainVersion =
            0; ///< Contraction-stage identity.
    };

    /** @brief Version-one projected simplex outer algorithm with independent
     * static policy boundaries.
     * @tparam Scalar Floating-point data type.
     * @tparam Inner Typed inner minimization oracle.
     * @tparam Builder H-based vertex constructor.
     * @tparam Update Outer parameter update.
     * @tparam Accuracy Requested inner accuracy schedule.
     * @tparam Bounds Scoped upper-bound/support strategy.
     */
    template <std::floating_point Scalar, class Inner = OTRCCDMinimizer<Scalar>,
              class Builder = DenseOTRPolytopeBuilder<Scalar>,
              class Update = OTRProjectedUpdate<Scalar>,
              class Accuracy = OTRAccuracyPolicy<Scalar>,
              class Bounds = OTRTangentBounds<Scalar>>
        requires MinimizationSolver<Inner, Scalar> &&
                 CurvaturePolytopeBuilder<Builder, Scalar> &&
                 OTROuterUpdate<Update, Scalar> &&
                 OTRAccuracy<Accuracy, Scalar> && OTRUpperBounds<Bounds, Scalar>
    struct OTRVertexSolver
    {
        Inner inner;       ///< Concrete oracle with typed owned workspace.
        Builder builder;   ///< Original-hull construction policy.
        Update update;     ///< Fixed-domain outer step strategy.
        Accuracy accuracy; ///< Per-iteration numerical accuracy request policy.
        Bounds bounds;     ///< Scoped support/tangent-bound policy.
        /** @brief Optimize one fixed contracted hull; a changed zeta requires a
         * new solve.
         * @param data Design.
         * @param targets Targets.
         * @param beta Construction ridge.
         * @param delta Fixed nonnegative threshold.
         * @param options Contraction, target perturbation and numerical/work
         * controls.
         * @param persistentWorkspace Optional caller-owned inner state;
         * target/model identity checks still govern warm reuse.
         * @return Actual retained models, scoped bounds and honest completion
         * metadata.
         */
        OTRResult<Scalar>
        solve(const Matrix<Scalar> &data, const Vector<Scalar> &targets,
              Scalar beta, Scalar delta, OTROptions<Scalar> options = {},
              typename Inner::Workspace *persistentWorkspace = nullptr) const
        {
            detail::validateData(data, targets);
            detail::validateRidgeBeta(beta);
            if (!std::isfinite(delta) || delta < 0 ||
                !std::isfinite(options.extraRidge) || options.extraRidge < 0 ||
                !std::isfinite(options.zeta) || options.zeta <= 0 ||
                options.zeta >= 1 || !std::isfinite(options.initialStep) ||
                options.initialStep <= 0 ||
                !std::isfinite(options.innerTolerance) ||
                options.innerTolerance <= 0 ||
                !std::isfinite(options.gapTolerance) ||
                options.gapTolerance <= 0 || !options.maximumIterations ||
                !options.maximumInnerWork || !options.workers)
                throw std::invalid_argument("invalid OTR outer controls");
            OTRResult<Scalar> result;
            auto built =
                builder.build({data, beta, options.wbcrQVertices,
                               options.spectralMethod, options.gramIterations});
            result.setupSolves = built.factorizationSolves;
            result.domain = std::move(built.polytope);
            result.hSetupSeconds = built.hSetupSeconds;
            result.vertexSeconds = built.vertexSeconds;
            if (built.status != OTRBuildStatus::Built)
                return result;
            const Scalar normB = targets.squaredNorm();
            if (!std::isfinite(normB))
                return result;
            result.zeta = options.zeta;
            if (options.absoluteContractionBudget)
            {
                if (!std::isfinite(*options.absoluteContractionBudget) ||
                    *options.absoluteContractionBudget <= 0)
                    throw std::invalid_argument(
                        "invalid OTR contraction budget");
                if (normB > 0)
                    result.zeta =
                        std::min(result.zeta,
                                 *options.absoluteContractionBudget / normB);
            }
            if (result.zeta <= 0 || result.zeta * beta == 0)
                return result;
            result.contractionLossBound = result.zeta * normB;
            result.contractedDomainVersion = result.domain.identity(
                OTRDomainScope::ContractedPolytope, result.zeta);
            const OTRVertexMap<Scalar> map{result.domain, result.zeta};
            Vector<Scalar> lambda;
            if (options.initialLambda.size())
                lambda = OTRSimplexProjector<Scalar>{}.project(
                    options.initialLambda);
            else
            {
                lambda = Vector<Scalar>::Zero(result.domain.atoms.size());
                for (std::size_t i = 0; i < result.domain.atoms.size(); ++i)
                    if ((result.domain.vertex(i) -
                         Vector<Scalar>::Constant(data.cols(), beta))
                            .isZero(Scalar(0)))
                    {
                        lambda[Index(i)] = 1;
                        break;
                    }
            }
            if (lambda.size() != Index(result.domain.atoms.size()) ||
                std::abs(lambda.sum() - 1) > Scalar(1e-6))
                throw std::invalid_argument("invalid OTR initial coefficients");
            const OTRInnerProblem<Scalar> problem{data, targets, beta, delta,
                                                  options.extraRidge};
            typename Inner::Workspace localWorkspace;
            auto &workspace =
                persistentWorkspace ? *persistentWorkspace : localWorkspace;
            if (options.retainWBCandidates)
                for (Index j = 0; j <= result.domain.importedQ.cols(); ++j)
                {
                    Vector<Scalar> candidate =
                        Vector<Scalar>::Constant(data.cols(), beta);
                    if (j > 0)
                        candidate += result.domain.importedQ.col(j - 1);
                    auto request = accuracy.request(
                        candidate, 0, options.innerTolerance,
                        options.maximumInnerWork, options.workers);
                    const auto innerStart = std::chrono::steady_clock::now();
                    auto point = inner.solve(problem, request, workspace);
                    result.innerSeconds +=
                        std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - innerStart)
                            .count();
                    result.innerWork += point.work;
                    result.retainedWBCR.push_back(std::move(point));
                }
            auto retainUpper = [](std::optional<OTRScopedBound<Scalar>> &best,
                                  OTRScopedBound<Scalar> candidate) {
                if (!best || candidate.value < best->value)
                    best = std::move(candidate);
            };
            for (std::size_t iteration = 0;
                 iteration < options.maximumIterations; ++iteration)
            {
                const Vector<Scalar> kappa = map.toCurvature(lambda);
                if ((kappa.array() <= 0).any() || !kappa.allFinite())
                {
                    result.status = OTRSolveStatus::NumericalFailure;
                    return result;
                }
                const auto request =
                    accuracy.request(kappa, iteration, options.innerTolerance,
                                     options.maximumInnerWork, options.workers);
                const auto innerStart = std::chrono::steady_clock::now();
                auto solved = inner.solve(problem, request, workspace);
                ++result.iterations;
                result.innerWork += solved.work;
                result.innerSeconds +=
                    std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - innerStart)
                        .count();
                if (solved.status == OTRInnerStatus::UnsupportedBoundary ||
                    solved.status == OTRInnerStatus::UnsupportedPartition)
                {
                    result.status = OTRSolveStatus::UnsupportedBoundary;
                    return result;
                }
                if (solved.status == OTRInnerStatus::NumericalFailure ||
                    !solved.point.x.size())
                    return result;
                const auto certificateStart = std::chrono::steady_clock::now();
                auto upper =
                    bounds.upper(result.domain, problem, solved, result.zeta,
                                 OTRDomainScope::ContractedPolytope);
                retainUpper(result.upperContracted, upper);
                retainUpper(result.upperUncontracted,
                            bounds.upper(result.domain, problem, solved,
                                         result.zeta,
                                         OTRDomainScope::UncontractedPolytope));
                retainUpper(result.upperFullOTR,
                            bounds.upper(result.domain, problem, solved,
                                         result.zeta, OTRDomainScope::FullOTR));
                auto corrected = upper;
                corrected.value += result.contractionLossBound;
                corrected.scope = OTRDomainScope::UncontractedPolytope;
                corrected.domainVersion =
                    result.domain.identity(corrected.scope, result.zeta);
                corrected.certified = false;
                retainUpper(result.correctedUpperUncontracted,
                            std::move(corrected));
                const Scalar lowerValue = solved.certifiedLowerBound.value_or(
                    solved.evaluation.numericalDualEstimate);
                if (!result.lower || lowerValue > result.lower->value)
                {
                    result.lower = OTRScopedBound<Scalar>{
                        lowerValue,
                        OTRDomainScope::ContractedPolytope,
                        result.contractedDomainVersion,
                        upper.targetVersion,
                        solved.certifiedLowerBound.has_value(),
                        kappa,
                        solved.point};
                    result.bestPoint = OTRRetainedPoint<Scalar>{
                        lambda, kappa, solved, iteration};
                }
                auto original = refitCurvatureSupport(
                    data, targets, solved.point.x, beta, beta * delta * delta);
                if (!result.originalUpper ||
                    original.originalUpperEstimate <
                        result.originalUpper->originalUpperEstimate)
                    result.originalUpper = std::move(original);
                result.certificateSeconds +=
                    std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - certificateStart)
                        .count();
                if (normB == 0)
                {
                    result.lower->value = 0;
                    result.lower->certified = true;
                    result.upperContracted->value =
                        result.upperUncontracted->value =
                            result.upperFullOTR->value = 0;
                    result.upperContracted->certified =
                        result.upperUncontracted->certified =
                            result.upperFullOTR->certified = true;
                    result.status = OTRSolveStatus::ZeroDataCertified;
                    result.outerOptimumCertified =
                        result.fullDomainOptimumCertified = true;
                    return result;
                }
                if (solved.status != OTRInnerStatus::Converged)
                {
                    result.status = OTRSolveStatus::InnerInconclusive;
                    return result;
                }
                const Scalar gap =
                    otrScopedGap(*result.lower, *result.upperContracted);
                const Scalar scale = Scalar(1) + std::abs(result.lower->value) +
                                     std::abs(result.upperContracted->value);
                if (gap < -Scalar(512) *
                              std::numeric_limits<Scalar>::epsilon() * scale)
                    return result;
                if (gap <= options.gapTolerance * scale &&
                    (options.allowNumericalGapStop ||
                     (result.lower->certified &&
                      result.upperContracted->certified)))
                {
                    result.outerOptimumCertified =
                        result.lower->certified &&
                        result.upperContracted->certified;
                    result.status = result.outerOptimumCertified
                                        ? OTRSolveStatus::CertifiedGapReached
                                        : OTRSolveStatus::NumericalGapReached;
                    return result;
                }
                const auto updateStart = std::chrono::steady_clock::now();
                const Vector<Scalar> gradient = curvatureSupergradient(
                    solved.coefficients, solved.point.x, beta, delta);
                if (!gradient.allFinite())
                    return result;
                lambda = update.update(map, lambda, gradient, iteration,
                                       options.initialStep);
                result.outerUpdateSeconds +=
                    std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - updateStart)
                        .count();
                if (lambda.size() != Index(result.domain.atoms.size()) ||
                    !lambda.allFinite() || lambda.minCoeff() < -Scalar(1e-12) ||
                    std::abs(lambda.sum() - 1) > Scalar(1e-8))
                    return result;
            }
            result.status = OTRSolveStatus::WorkLimit;
            return result;
        }
    };
    /** @brief Complete outer-algorithm capability, enabling full-domain
     * alternatives without changing inner APIs.
     * @tparam Algorithm Vertex, matrix-domain or threshold-domain outer
     * controller.
     * @tparam Scalar Floating-point data type.
     */
    template <class Algorithm, class Scalar>
    concept OTROuterAlgorithm =
        requires(const Algorithm &algorithm, const Matrix<Scalar> &data,
                 const Vector<Scalar> &targets, Scalar beta, Scalar delta,
                 OTROptions<Scalar> options) {
            {
                algorithm.solve(data, targets, beta, delta, options)
            } -> std::same_as<OTRResult<Scalar>>;
        };
    /** @brief Static facade over a complete OTR outer strategy.
     * @tparam Scalar Floating-point data type.
     * @tparam Algorithm Complete outer implementation.
     */
    template <std::floating_point Scalar,
              class Algorithm = OTRVertexSolver<Scalar>>
        requires OTROuterAlgorithm<Algorithm, Scalar>
    struct OTROptimizer
    {
        Algorithm algorithm; ///< Owned concrete outer strategy.
        /** @brief Optimize with a selected static outer controller.
         * @param data Design.
         * @param targets Targets.
         * @param beta Construction ridge.
         * @param delta Fixed threshold.
         * @param options Algorithm controls.
         * @return Scoped actual-parameter/primal/bound result.
         */
        OTRResult<Scalar> solve(const Matrix<Scalar> &data,
                                const Vector<Scalar> &targets, Scalar beta,
                                Scalar delta,
                                OTROptions<Scalar> options = {}) const
        {
            return algorithm.solve(data, targets, beta, delta,
                                   std::move(options));
        }
    };
} // namespace l0l2::linearmodel::leastsquares
