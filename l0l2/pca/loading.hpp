/** @file
 * @brief Fixed-curvature SPCA loading adapters with cached geometry and
 * target-safe warm starts.
 */
#pragma once
#include <l0l2/leastsquares/otrsaddle.hpp>
#include <l0l2/pca/backend.hpp>
#include <memory>

namespace l0l2::linearmodel
{
    /** @brief Scope of one loading objective evaluation. */
    enum class SPCALoadingScope
    {
        FixedCurvature, ///< One fixed canonical curvature.
        FixedEnvelope   ///< Independent column envelope over one immutable
                        ///< domain.
    };
    /** @brief Loading solve outcome, independent of nonconvex outer
     * convergence. */
    enum class SPCALoadingStatus
    {
        Converged, ///< Requested numerical loading accuracy passed.
        WorkLimit, ///< Finite inner or envelope work was insufficient.
        UnsupportedRecovery, ///< No verified envelope primal was recovered.
        UnsupportedBoundary, ///< Selected inner solver cannot handle this exact
                             ///< curvature boundary.
        NumericalFailure     ///< Failed validation or numerical arithmetic.
    };
    /** @brief One frozen-U column regression problem, including its regression
     * constant.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCALoadingProblem
    {
        const SPCABackend<Scalar> &backend; ///< Shared immutable loss geometry.
        const Vector<Scalar>
            &direction; ///< Frozen orthonormal reconstruction direction u_j.
        const Vector<Scalar> &target; ///< Materialized design*u_j.
        Scalar beta = 1;              ///< Original loading ridge.
        Scalar delta = 0;             ///< Fixed sparsity threshold.
    };
    /** @brief Loading request with a primal-only previous point.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCALoadingRequest
    {
        Vector<Scalar> previous; ///< Previous loading; no residual/certificate
                                 ///< is reused across targets.
        Scalar tolerance =
            Scalar(1e-9); ///< Numerical inner and recovery accuracy.
        std::size_t maximumWork = 10000; ///< Inner work cap.
    };
    /** @brief Numerical objective interval at an actual loading and fixed
     * target.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCAValueBounds
    {
        Scalar lower = 0; ///< Fixed primal or lower estimate of envelope value
                          ///< at this point.
        Scalar upper = 0; ///< Fixed primal or tangent upper estimate of
                          ///< envelope value at this point.
        Scalar residual = std::numeric_limits<
            Scalar>::infinity(); ///< Fresh loading KKT/block residual, infinity
                                 ///< if unsupported.
        std::uint64_t modelIdentity =
            0; ///< Fixed curvature/domain and geometry identity.
        std::uint64_t targetIdentity = 0; ///< This frozen-U target identity.
        SPCALoadingScope scope =
            SPCALoadingScope::FixedCurvature; ///< Exact objective scope.
        bool rigorous = false; ///< Built-in intervals are numerical, not
                               ///< outward-rounded certificates.
    };
    /** @brief Actual loading result and scoped point evidence.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCALoadingResult
    {
        Vector<Scalar> point; ///< Actual raw loading, never normalized.
        SPCALoadingStatus status =
            SPCALoadingStatus::NumericalFailure; ///< Local outcome.
        SPCAValueBounds<Scalar>
            value; ///< Objective interval at point, including u_j' Q u_j.
        std::optional<Scalar>
            innerLower; ///< Numerical convex-point or saddle lower estimate,
                        ///< not an SPCA bound.
        Scalar saddleGap = std::numeric_limits<
            Scalar>::infinity(); ///< Numerical primal-envelope minus achieved
                                 ///< saddle lower estimate.
        std::size_t work = 0;    ///< Executed inner/backend work.
    };
    /** @brief Identify a frozen-U target within an immutable loading model.
     * @param problem Actual regression target.
     * @param model Fixed loading-model identity.
     * @return Target-dependent identity that changes when U changes.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    std::uint64_t spcaTargetIdentity(const SPCALoadingProblem<Scalar> &problem,
                                     std::uint64_t model)
    {
        for (Scalar v : problem.direction)
            model = leastsquares::curvatureIdentity(model, v);
        return model;
    }
    /** @brief Immutable cached feasibility evidence for one fixed canonical
     * model.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCACachedKappaValidator
    {
        const Matrix<Scalar> *design =
            nullptr; ///< Immutable validated design, owned by the outer run.
        Vector<Scalar> kappa; ///< Actual validated curvature.
        Scalar beta = 0;      ///< Actual validated ridge.
        leastsquares::CurvatureValidation<Scalar>
            evidence; ///< Cached geometry-only PSD evidence.
        /** @brief Reuse geometry evidence only for an identical design, beta
         * and curvature.
         * @param A Actual solver design.
         * @param value Actual canonical curvature.
         * @param ridge Actual ridge.
         * @return Original geometry evidence; target-dependent fields are
         * assembled afresh by the solver.
         */
        leastsquares::CurvatureValidation<Scalar>
        validate(const Matrix<Scalar> &A, const Vector<Scalar> &value,
                 Scalar ridge) const
        {
            if (!design || ridge != beta || A.rows() != design->rows() ||
                A.cols() != design->cols() || value.size() != kappa.size() ||
                !value.isApprox(kappa, Scalar(0)) ||
                !A.isApprox(*design, Scalar(0)))
                throw std::invalid_argument(
                    "stale SPCA fixed geometry validation");
            return evidence;
        }
    };
    /** @brief Persistent CCD minimizer with explicit primal-only seeds for
     * changing SPCA targets.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCAWarmCCDMinimizer
    {
        using CCD = leastsquares::DirectQWeightedBCRRegressor<
            Scalar, leastsquares::ClosestCurvatureTie,
            leastsquares::ExactCurvatureScalarSolver<Scalar>,
            leastsquares::CurvatureResidualCache<Scalar>,
            leastsquares::CurvatureKKTStopping,
            leastsquares::DenseCurvatureValidator<Scalar>,
            SPCACachedKappaValidator<Scalar>>; ///< Existing
                                               ///< scalar/cache/stopping
                                               ///< implementation.
        /** @brief Persistent component-local solver and primal seed. */
        struct Workspace
        {
            SPCACachedKappaValidator<Scalar>
                validator;             ///< Geometry-only feasibility cache.
            std::optional<CCD> solver; ///< Persistent concrete regressor.
            Vector<Scalar> seed;       ///< Actual previous raw loading.
            Scalar tolerance =
                0; ///< Controls for which the current solver was prepared.
            Scalar relativeTolerance =
                0; ///< Relative stopping request of the current solver.
            Scalar delta =
                0; ///< Threshold of the persistent concrete regressor.
            std::size_t maximumWork = 0; ///< Current solver work cap.
            std::size_t calls = 0;       ///< Per-component solve count.
        };
        /** @brief Prepare immutable fixed geometry once per component.
         * @param backend Shared effective loss geometry.
         * @param coefficients Validated fixed model.
         * @param beta Original loading ridge.
         * @param workspace Owned component state.
         */
        void prepare(const SPCABackend<Scalar> &backend,
                     const leastsquares::PathCoefficients<Scalar> &coefficients,
                     Scalar beta, Workspace &workspace) const
        {
            workspace.validator = {&backend.design, coefficients.kappa, beta,
                                   coefficients.validation};
        }
        /** @brief Solve a fresh target while rebuilding all residual and
         * certificate state.
         * @param problem Current regression target.
         * @param request Fixed curvature and finite accuracy/work controls.
         * @param workspace Component-local regressor and primal seed.
         * @return Existing common convex-point result.
         */
        leastsquares::OTRMinimizationResult<Scalar>
        solve(const leastsquares::OTRInnerProblem<Scalar> &problem,
              const leastsquares::OTRMinimizationRequest<Scalar> &request,
              Workspace &workspace) const
        {
            if (problem.extraRidge != 0)
                throw std::invalid_argument(
                    "SPCA loading cannot change the original ridge");
            workspace.validator.validate(problem.data, request.kappa,
                                         problem.beta);
            if (!workspace.solver ||
                workspace.tolerance != request.absoluteTolerance ||
                workspace.relativeTolerance != request.relativeTolerance ||
                workspace.maximumWork != request.maximumWork ||
                workspace.delta != problem.delta)
            {
                typename CCD::Param options;
                options.kappa = request.kappa;
                options.beta = problem.beta;
                options.delta = problem.delta;
                options.absoluteTolerance = request.absoluteTolerance;
                options.relativeTolerance = request.relativeTolerance;
                options.maximumSweeps = request.maximumWork;
                workspace.solver.emplace(
                    options, leastsquares::ClosestCurvatureTie{},
                    leastsquares::ExactCurvatureScalarSolver<Scalar>{},
                    leastsquares::CurvatureResidualCache<Scalar>{},
                    leastsquares::CurvatureKKTStopping{},
                    leastsquares::DenseCurvatureValidator<Scalar>{},
                    workspace.validator);
                workspace.tolerance = request.absoluteTolerance;
                workspace.relativeTolerance = request.relativeTolerance;
                workspace.maximumWork = request.maximumWork;
                workspace.delta = problem.delta;
            }
            const auto solved = workspace.solver->solve(
                problem.data, problem.targets, nullptr,
                workspace.seed.size() ? &workspace.seed : nullptr);
            ++workspace.calls;
            leastsquares::OTRMinimizationResult<Scalar> out;
            out.point = solved.solution;
            out.coefficients = solved.coefficients;
            out.evaluation = solved.evaluation;
            out.work = solved.sweeps;
            out.status = solved.status == CCD::Status::Converged
                             ? leastsquares::OTRInnerStatus::Converged
                         : solved.status == CCD::Status::NumericalFailure
                             ? leastsquares::OTRInnerStatus::NumericalFailure
                             : leastsquares::OTRInnerStatus::WorkLimit;
            return out;
        }
    };
    /** @brief BCR, fixed WBCR or fixed OTR loading model using the existing
     * minimization contract.
     * @tparam Scalar Floating-point type.
     * @tparam Inner CCD, continuation or an external convex-point oracle.
     */
    template <std::floating_point Scalar,
              class Inner = SPCAWarmCCDMinimizer<Scalar>>
        requires leastsquares::MinimizationSolver<Inner, Scalar>
    struct SPCAFixedLoading
    {
        Matrix<Scalar> kappa; ///< Empty selects BCR; otherwise n-by-1 or n-by-k
                              ///< fixed canonical curvature.
        bool requireWBCR =
            false;   ///< Require every fixed curvature to be at least beta.
        Inner inner; ///< Concrete minimization policy; solver-specific state
                     ///< belongs to each workspace.
        /** @brief One fixed loading model with persistent component state. */
        struct Workspace
        {
            leastsquares::PathCoefficients<Scalar>
                coefficients; ///< Fixed coefficients with geometry-only
                              ///< validation.
            typename Inner::Workspace
                inner; ///< Persistent component-local solver workspace.
            std::uint64_t identity = 0; ///< Fixed geometry/penalty identity,
                                        ///< independent of the current target.
            std::uint64_t geometryIdentity =
                0; ///< Effective immutable loss geometry identity.
            Scalar beta =
                0; ///< Original ridge, preventing target changes within a run.
            Scalar delta = 0; ///< Fixed threshold, preventing objective changes
                              ///< within a run.
            std::size_t calls = 0; ///< Component solve count.
        };
        /** @brief Validate all fixed curvatures and prepare component
         * workspaces once.
         * @param backend Effective loss geometry.
         * @param beta Original loading ridge.
         * @param delta Fixed threshold.
         * @param components Number of independent components.
         * @return Prepared component-local workspaces.
         */
        std::vector<Workspace> prepare(const SPCABackend<Scalar> &backend,
                                       Scalar beta, Scalar delta,
                                       Index components) const
        {
            if (kappa.size() &&
                (kappa.rows() != backend.design.cols() ||
                 (kappa.cols() != 1 && kappa.cols() != components)))
                throw std::invalid_argument(
                    "invalid SPCA curvature dimensions");
            std::vector<Workspace> result;
            result.reserve(std::size_t(components));
            const Vector<Scalar> zero =
                Vector<Scalar>::Zero(backend.design.rows());
            for (Index j = 0; j < components; ++j)
            {
                Workspace w;
                Vector<Scalar> value =
                    kappa.size()
                        ? Vector<Scalar>(kappa.col(kappa.cols() == 1 ? 0 : j))
                        : Vector<Scalar>::Constant(backend.design.cols(), beta);
                if (requireWBCR && (value.array() < beta).any())
                    throw std::invalid_argument(
                        "SPCA WBCR curvature below beta");
                bool reused = false;
                for (const auto &previous : result)
                    if (previous.coefficients.kappa.isApprox(value, Scalar(0)))
                    {
                        w.coefficients = previous.coefficients;
                        reused = true;
                        break;
                    }
                if (!reused)
                    w.coefficients = leastsquares::makeKappaCoefficients(
                        backend.design, zero, value, beta);
                w.beta = beta;
                w.delta = delta;
                w.geometryIdentity = backend.identity;
                w.identity =
                    leastsquares::curvatureIdentity(backend.identity, beta);
                w.identity = leastsquares::curvatureIdentity(w.identity, delta);
                for (Scalar v : value)
                    w.identity = leastsquares::curvatureIdentity(w.identity, v);
                if constexpr (requires {
                                  inner.prepare(backend, w.coefficients, beta,
                                                w.inner);
                              })
                    inner.prepare(backend, w.coefficients, beta, w.inner);
                result.push_back(std::move(w));
            }
            return result;
        }
        /** @brief Evaluate the fixed objective and fresh KKT at an actual
         * loading.
         * @param problem Current frozen-U target.
         * @param point Actual loading vector.
         * @param workspace Fixed validated geometry/model.
         * @return Equal numerical lower/upper point values, including target
         * squared norm.
         */
        SPCAValueBounds<Scalar> value(const SPCALoadingProblem<Scalar> &problem,
                                      const Vector<Scalar> &point,
                                      const Workspace &workspace) const
        {
            if (problem.beta != workspace.beta ||
                problem.delta != workspace.delta ||
                problem.backend.identity != workspace.geometryIdentity)
                throw std::invalid_argument("changed SPCA fixed objective");
            const auto evaluation = leastsquares::evaluateCurvature(
                problem.backend.design, problem.target, workspace.coefficients,
                leastsquares::Solution<Scalar>(problem.delta, point),
                problem.beta);
            return {evaluation.relaxationPrimal,
                    evaluation.relaxationPrimal,
                    evaluation.normalizedKkt,
                    workspace.identity,
                    spcaTargetIdentity(problem, workspace.identity),
                    SPCALoadingScope::FixedCurvature,
                    false};
        }
        /** @brief Solve the current loading target with persistent
         * component-owned state.
         * @param problem Current frozen-U column.
         * @param request Previous primal point and accuracy/work cap.
         * @param workspace Component-local model and minimization workspace.
         * @return Raw loading and numerical fixed-objective diagnostics.
         */
        SPCALoadingResult<Scalar>
        solve(const SPCALoadingProblem<Scalar> &problem,
              const SPCALoadingRequest<Scalar> &request,
              Workspace &workspace) const
        {
            if (problem.beta != workspace.beta ||
                problem.delta != workspace.delta ||
                problem.backend.identity != workspace.geometryIdentity)
                throw std::invalid_argument(
                    "changed SPCA loading target parameters");
            if constexpr (requires { workspace.inner.seed = request.previous; })
                workspace.inner.seed = request.previous;
            leastsquares::OTRMinimizationRequest<Scalar> controls;
            controls.kappa = workspace.coefficients.kappa;
            controls.absoluteTolerance = controls.relativeTolerance =
                request.tolerance;
            controls.maximumWork = request.maximumWork;
            controls.workers = 1;
            const leastsquares::OTRInnerProblem<Scalar> target{
                problem.backend.design, problem.target, problem.beta,
                problem.delta, 0};
            const auto result = inner.solve(target, controls, workspace.inner);
            ++workspace.calls;
            SPCALoadingResult<Scalar> out;
            out.work = result.work;
            if (result.status ==
                leastsquares::OTRInnerStatus::UnsupportedBoundary)
            {
                out.status = SPCALoadingStatus::UnsupportedBoundary;
                return out;
            }
            const auto expected = leastsquares::assembleKappaCoefficients(
                problem.backend.design, problem.target,
                workspace.coefficients.kappa, problem.beta,
                workspace.coefficients.validation);
            if (result.coefficients.dataIdentity != expected.dataIdentity ||
                result.coefficients.modelVersion != expected.modelVersion ||
                result.point.delta != problem.delta ||
                result.point.intercept != 0 ||
                result.evaluation.extraRidge != 0)
                throw std::runtime_error("SPCA inner model/target mismatch");
            out.point = result.point.x;
            out.value = value(problem, out.point, workspace);
            out.innerLower = result.evaluation.numericalDualEstimate;
            out.status =
                result.status == leastsquares::OTRInnerStatus::Converged
                    ? SPCALoadingStatus::Converged
                : result.status ==
                        leastsquares::OTRInnerStatus::NumericalFailure
                    ? SPCALoadingStatus::NumericalFailure
                    : SPCALoadingStatus::WorkLimit;
            return out;
        }
    };
    /** @brief Loading-solver capability with persistent typed workspaces and
     * scoped point evaluations.
     * @tparam Solver Fixed model or optimized envelope strategy.
     * @tparam Scalar Floating-point type.
     */
    template <class Solver, class Scalar>
    concept LoadingSolver = requires(
        const Solver &solver, const SPCABackend<Scalar> &backend, Scalar number,
        Index components, const SPCALoadingProblem<Scalar> &problem,
        const SPCALoadingRequest<Scalar> &request,
        typename Solver::Workspace &workspace, const Vector<Scalar> &point) {
        {
            solver.prepare(backend, number, number, components)
        } -> std::same_as<std::vector<typename Solver::Workspace>>;
        {
            solver.solve(problem, request, workspace)
        } -> std::same_as<SPCALoadingResult<Scalar>>;
        {
            solver.value(problem, point, workspace)
        } -> std::same_as<SPCAValueBounds<Scalar>>;
    };
} // namespace l0l2::linearmodel
