/** @file
 * @brief Fixed-domain optimized SPCA envelopes with explicit numerical primal
 * recovery.
 */
#pragma once
#include <l0l2/pca/loading.hpp>

namespace l0l2::linearmodel
{
    /** @brief Cached immutable vertex geometry for the existing saddle
     * controller.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCACachedPolytopeBuilder
    {
        std::shared_ptr<const leastsquares::OTRPolytope<Scalar>>
            domain; ///< Fixed domain owned by component workspaces.
        const Matrix<Scalar> *design = nullptr; ///< Run-owned effective design.
        /** @brief Return the prevalidated geometry without target-dependent
         * rebuilding.
         * @param context Current design and construction ridge.
         * @return Existing saddle builder result with zero repeated
         * factorization work.
         */
        leastsquares::OTRPolytopeBuildResult<Scalar>
        build(const leastsquares::OTRBuildContext<Scalar> &context) const
        {
            if (!domain || !design || context.beta != domain->beta ||
                context.data.rows() != design->rows() ||
                context.data.cols() != design->cols() ||
                !context.data.isApprox(*design, Scalar(0)) ||
                context.wbcrQVertices.size())
                throw std::invalid_argument("stale SPCA envelope geometry");
            leastsquares::OTRPolytopeBuildResult<Scalar> result;
            result.status = leastsquares::OTRBuildStatus::Built;
            result.polytope = *domain;
            return result;
        }
    };
    /** @brief Numerical pointwise envelope evaluator using concavity and a
     * support-gap upper estimate.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCAEnvelopeEvaluation
    {
        std::size_t maximumIterations =
            300; ///< Finite projected ascent work cap for the curvature maximum
                 ///< at a point.
        Scalar tolerance =
            Scalar(1e-10); ///< Numerical pointwise envelope interval tolerance.
        /** @brief Bound the envelope at an actual loading over one unchanged
         * contracted hull.
         * @param problem Current frozen-U target.
         * @param point Actual raw loading.
         * @param domain Fixed uncontracted geometry.
         * @param zeta Fixed positive contraction.
         * @param modelIdentity Complete fixed-model identity.
         * @return Numerical pointwise lower/upper interval and a conservative
         * block residual.
         */
        SPCAValueBounds<Scalar>
        evaluate(const SPCALoadingProblem<Scalar> &problem,
                 const Vector<Scalar> &point,
                 const leastsquares::OTRPolytope<Scalar> &domain, Scalar zeta,
                 std::uint64_t modelIdentity) const
        {
            if (zeta <= 0 || zeta >= 1 || !std::isfinite(zeta) ||
                !maximumIterations || !std::isfinite(tolerance) ||
                tolerance <= 0 ||
                point.size() != problem.backend.design.cols() ||
                !point.allFinite())
                throw std::invalid_argument(
                    "invalid SPCA envelope point query");
            leastsquares::CurvatureValidation<Scalar> validation;
            validation.status =
                leastsquares::CurvatureFeasibility::FeasibleWithinTolerance;
            const leastsquares::Solution<Scalar> solution(problem.delta, point);
            const auto coefficients = [&](const Vector<Scalar> &curvature) {
                return leastsquares::assembleKappaCoefficients(
                    problem.backend.design, problem.target, curvature,
                    problem.beta, validation);
            };
            Vector<Scalar> lambda = Vector<Scalar>::Constant(
                domain.atoms.size(), Scalar(1) / Scalar(domain.atoms.size()));
            Scalar bestLower = -std::numeric_limits<Scalar>::infinity(),
                   bestUpper = std::numeric_limits<Scalar>::infinity();
            Vector<Scalar> bestCurvature;
            for (std::size_t iteration = 0; iteration < maximumIterations;
                 ++iteration)
            {
                const Vector<Scalar> curvature = domain.map(lambda, zeta);
                const auto model = coefficients(curvature);
                const auto evaluation = leastsquares::evaluateCurvature(
                    problem.backend.design, problem.target, model, solution,
                    problem.beta);
                const Vector<Scalar> gradient =
                    leastsquares::curvatureSupergradient(
                        model, point, problem.beta, problem.delta);
                const Scalar primal = evaluation.relaxationPrimal;
                if (primal > bestLower)
                {
                    bestLower = primal;
                    bestCurvature = curvature;
                }
                const Scalar upper =
                    primal +
                    domain.supportUpper(
                        gradient,
                        leastsquares::OTRDomainScope::ContractedPolytope,
                        zeta) -
                    gradient.dot(curvature);
                bestUpper = std::min(bestUpper, upper);
                if (bestUpper - bestLower <=
                    tolerance * (1 + std::abs(bestLower)))
                    break;
                const Vector<Scalar> scores = domain.adjoint(gradient, zeta);
                Scalar step =
                    Scalar(1) / std::max(Scalar(1), scores.stableNorm());
                bool moved = false;
                for (unsigned search = 0; search < 40; ++search)
                {
                    const Vector<Scalar> next =
                        leastsquares::OTRSimplexProjector<Scalar>{}.project(
                            lambda + step * scores);
                    const auto nextModel = coefficients(domain.map(next, zeta));
                    const Scalar nextValue =
                        leastsquares::evaluateCurvature(
                            problem.backend.design, problem.target, nextModel,
                            solution, problem.beta)
                            .relaxationPrimal;
                    if (nextValue >= primal)
                    {
                        moved =
                            (next - lambda).norm() >
                            Scalar(16) * std::numeric_limits<Scalar>::epsilon();
                        lambda = next;
                        break;
                    }
                    step *= Scalar(.5);
                }
                if (!moved)
                    break;
            }
            if (!std::isfinite(bestLower) || !std::isfinite(bestUpper) ||
                bestUpper <
                    bestLower - Scalar(512) *
                                    std::numeric_limits<Scalar>::epsilon() *
                                    (1 + std::abs(bestLower)))
                throw std::runtime_error("invalid SPCA envelope interval");
            bestUpper = std::max(bestUpper, bestLower);
            const auto best = leastsquares::evaluateCurvature(
                problem.backend.design, problem.target,
                coefficients(bestCurvature), solution, problem.beta);
            const Scalar residual =
                best.normalizedKkt +
                (bestUpper - bestLower) / (1 + std::abs(bestLower));
            return {bestLower,
                    bestUpper,
                    residual,
                    modelIdentity,
                    spcaTargetIdentity(problem, modelIdentity),
                    SPCALoadingScope::FixedEnvelope,
                    false};
        }
    };
    /** @brief Recover only a numerically verified primal envelope candidate; a
     * best outer lower point alone is insufficient.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCAVerifiedSaddleRecovery
    {
        SPCAEnvelopeEvaluation<Scalar>
            evaluator; ///< Independent pointwise curvature
                       ///< maximization/support-gap policy.
        /** @brief Verify scope/provenance and assess a primal-envelope versus
         * saddle-lower gap.
         * @param problem Current column regression target.
         * @param request Numerical recovery tolerance and previous primal
         * point.
         * @param domain Fixed domain geometry.
         * @param zeta Fixed contraction, never changed with the target.
         * @param modelIdentity Fixed SPCA loading identity.
         * @param saddle Existing optimized-curvature output.
         * @return Verified numerical loading candidate or explicit unsupported
         * recovery.
         */
        SPCALoadingResult<Scalar>
        recover(const SPCALoadingProblem<Scalar> &problem,
                const SPCALoadingRequest<Scalar> &request,
                const leastsquares::OTRPolytope<Scalar> &domain, Scalar zeta,
                std::uint64_t modelIdentity,
                const leastsquares::OTRResult<Scalar> &saddle) const
        {
            SPCALoadingResult<Scalar> out;
            out.status = SPCALoadingStatus::UnsupportedRecovery;
            out.work = saddle.innerWork;
            if (!saddle.bestPoint || !saddle.lower)
                return out;
            const auto &retained = *saddle.bestPoint;
            const auto &inner = retained.inner;
            const auto expected = leastsquares::makeKappaCoefficients(
                problem.backend.design, problem.target, retained.kappa,
                problem.beta);
            auto target = leastsquares::curvatureIdentity(expected.dataIdentity,
                                                          problem.beta);
            target = leastsquares::curvatureIdentity(target, problem.delta);
            target = leastsquares::curvatureIdentity(target, Scalar(0));
            if (saddle.lower->scope !=
                    leastsquares::OTRDomainScope::ContractedPolytope ||
                saddle.lower->domainVersion !=
                    domain.identity(
                        leastsquares::OTRDomainScope::ContractedPolytope,
                        zeta) ||
                saddle.lower->targetVersion != target ||
                inner.coefficients.dataIdentity != expected.dataIdentity ||
                inner.coefficients.modelVersion != expected.modelVersion ||
                inner.point.delta != problem.delta ||
                inner.point.intercept != 0 ||
                inner.evaluation.extraRidge != 0 || saddle.zeta != zeta ||
                !saddle.lower->curvature.isApprox(retained.kappa, Scalar(0)) ||
                !saddle.lower->point.x.isApprox(inner.point.x, Scalar(0)))
                throw std::invalid_argument(
                    "stale SPCA saddle domain/target evidence");
            out.point = inner.point.x;
            out.value = evaluator.evaluate(problem, out.point, domain, zeta,
                                           modelIdentity);
            out.innerLower = saddle.lower->value;
            const Scalar gap = out.value.upper - *out.innerLower;
            if (!std::isfinite(gap) ||
                gap < -Scalar(512) * std::numeric_limits<Scalar>::epsilon() *
                          (1 + std::abs(out.value.upper)))
                throw std::runtime_error("invalid SPCA saddle recovery gap");
            out.saddleGap = std::max(Scalar(0), gap);
            if (out.saddleGap <=
                request.tolerance * (1 + std::abs(out.value.upper)))
                out.status = SPCALoadingStatus::Converged;
            return out;
        }
    };
    /** @brief Primal recovery capability independent of the saddle optimizer.
     * @tparam Recovery Concrete recovery/averaging/refinement strategy.
     * @tparam Scalar Floating-point type.
     */
    template <class Recovery, class Scalar>
    concept PrimalRecovery = requires(
        const Recovery &recovery, const SPCALoadingProblem<Scalar> &problem,
        const SPCALoadingRequest<Scalar> &request,
        const leastsquares::OTRPolytope<Scalar> &domain, Scalar zeta,
        std::uint64_t identity, const leastsquares::OTRResult<Scalar> &saddle) {
        {
            recovery.recover(problem, request, domain, zeta, identity, saddle)
        } -> std::same_as<SPCALoadingResult<Scalar>>;
    };
    /** @brief Independent-component OTR or WBCR envelope over one fixed
     * contracted vertex domain.
     * @tparam Scalar Floating-point type.
     * @tparam Recovery Explicit numerical primal recovery policy.
     * @tparam Inner Existing saddle inner minimizer.
     * @tparam Saddle Complete saddle controller over the fixed prepared domain.
     */
    template <std::floating_point Scalar,
              class Recovery = SPCAVerifiedSaddleRecovery<Scalar>,
              class Inner = leastsquares::OTRCCDMinimizer<Scalar>,
              class Saddle = leastsquares::OTRVertexSolver<
                  Scalar, Inner, SPCACachedPolytopeBuilder<Scalar>>>
        requires PrimalRecovery<Recovery, Scalar> &&
                 leastsquares::MinimizationSolver<Inner, Scalar> &&
                 leastsquares::OTROuterAlgorithm<Saddle, Scalar>
    struct SPCAEnvelopeLoading
    {
        bool wbcrOnly = false; ///< Restrict hull vertices to BCR and validated
                               ///< imported WBCR vertices.
        Matrix<Scalar>
            wbcrQVertices; ///< Optional fixed original-feature WBCR q vertices.
        leastsquares::OTROptions<Scalar>
            options;       ///< Fixed contraction and saddle controls; no
                           ///< target-dependent contraction budgets.
        Recovery recovery; ///< Explicit primal-envelope recovery policy.
        Inner inner;       ///< Independent concrete saddle minimizer policy.
        Saddle saddle; ///< Independent complete saddle-controller prototype.
        using Outer = Saddle; ///< Concrete saddle controller type.
        /** @brief Component-local saddle controller over shared immutable
         * geometry. */
        struct Workspace
        {
            std::shared_ptr<const leastsquares::OTRPolytope<Scalar>>
                domain;  ///< Immutable fixed domain.
            Outer outer; ///< Component-private outer/inner policies.
            typename Inner::Workspace
                innerWorkspace; ///< Persistent component-owned inner state,
                                ///< refreshed on target changes.
            std::uint64_t identity = 0; ///< Fixed domain/model identity.
            Scalar beta = 0;            ///< Original ridge.
            Scalar delta = 0;           ///< Original threshold.
            Scalar zeta = 0;            ///< Fixed prepared contraction stage.
            leastsquares::OTRSpectralMethod spectralMethod =
                leastsquares::OTRSpectralMethod::Eigen; ///< Prepared radial
                                                        ///< backend.
            unsigned gramIterations = 8; ///< Prepared Gram budget.
            std::uint64_t geometryIdentity =
                0;                 ///< Effective immutable loss geometry.
            std::size_t calls = 0; ///< Component saddle-call count.
        };
        /** @brief Build a fixed OTR or WBCR hull once and prepare independent
         * component controllers.
         * @param backend Effective loss geometry.
         * @param beta Original loading ridge.
         * @param delta Fixed threshold.
         * @param components Independent component count.
         * @return Persistent per-component workspaces sharing only immutable
         * geometry.
         */
        std::vector<Workspace> prepare(const SPCABackend<Scalar> &backend,
                                       Scalar beta, Scalar delta,
                                       Index components) const
        {
            if (options.extraRidge != 0 || options.absoluteContractionBudget ||
                options.retainWBCandidates || options.wbcrQVertices.size() ||
                !std::isfinite(options.zeta) || options.zeta <= 0 ||
                options.zeta >= 1)
                throw std::invalid_argument(
                    "SPCA envelope requires a fixed positive contraction and "
                    "unperturbed target");
            auto built = leastsquares::DenseOTRPolytopeBuilder<Scalar>{}.build(
                {backend.design, beta, wbcrQVertices, options.spectralMethod,
                 options.gramIterations});
            if (built.status != leastsquares::OTRBuildStatus::Built)
                throw std::runtime_error("SPCA envelope geometry failed");
            auto domain = std::make_shared<leastsquares::OTRPolytope<Scalar>>(
                std::move(built.polytope));
            if (wbcrOnly)
            {
                domain->atoms.clear();
                domain->validations.clear();
                domain->atoms.push_back({leastsquares::OTRAtomKind::BCR, 0,
                                         "SPCA fixed WBCR hull"});
                domain->validations.push_back(
                    leastsquares::DenseKappaValidator<Scalar>{}.validate(
                        backend.design,
                        Vector<Scalar>::Constant(backend.design.cols(), beta),
                        beta));
                for (Index j = 0; j < wbcrQVertices.cols(); ++j)
                {
                    const Vector<Scalar> value =
                        wbcrQVertices.col(j).array() + beta;
                    bool duplicate = false;
                    for (const auto &atom : domain->atoms)
                        duplicate |= (domain->materialize(atom) - value)
                                         .isZero(Scalar(0));
                    if (!duplicate)
                    {
                        domain->atoms.push_back(
                            {leastsquares::OTRAtomKind::ShiftedWBCR, j,
                             "SPCA fixed WBCR imported vertex"});
                        domain->validations.push_back(
                            leastsquares::DenseKappaValidator<Scalar>{}
                                .validate(backend.design, value, beta));
                    }
                }
                domain->domainVersion = leastsquares::curvatureIdentity(
                    domain->domainVersion, Scalar(517));
                for (const auto &atom : domain->atoms)
                    for (Scalar v : domain->materialize(atom))
                        domain->domainVersion = leastsquares::curvatureIdentity(
                            domain->domainVersion, v);
            }
            std::vector<Workspace> result;
            result.reserve(std::size_t(components));
            for (Index j = 0; j < components; ++j)
            {
                Workspace w;
                w.domain = domain;
                w.outer = saddle;
                w.beta = beta;
                w.delta = delta;
                w.zeta = options.zeta;
                w.spectralMethod = options.spectralMethod;
                w.gramIterations = options.gramIterations;
                w.geometryIdentity = backend.identity;
                if constexpr (requires {
                                  w.outer.configure(
                                      std::shared_ptr<const leastsquares::
                                                          OTRPolytope<Scalar>>(
                                          domain),
                                      backend);
                              })
                    w.outer.configure(domain, backend);
                else if constexpr (requires {
                                       w.outer.inner = inner;
                                       w.outer.builder =
                                           SPCACachedPolytopeBuilder<Scalar>{
                                               domain, &backend.design};
                                   })
                {
                    w.outer.inner = inner;
                    w.outer.builder = {domain, &backend.design};
                }
                else
                    static_assert(sizeof(Saddle) == 0,
                                  "SPCA saddle adapter must accept the fixed "
                                  "domain through configure(domain, backend)");
                w.identity = leastsquares::curvatureIdentity(
                    domain->identity(
                        leastsquares::OTRDomainScope::ContractedPolytope,
                        options.zeta),
                    delta);
                result.push_back(std::move(w));
            }
            return result;
        }
        /** @brief Evaluate an actual loading under the same fixed envelope
         * domain.
         * @param problem Current frozen-U target.
         * @param point Actual loading.
         * @param workspace Component's immutable domain.
         * @return Numerical pointwise envelope interval, not just the
         * selected-curvature value.
         */
        SPCAValueBounds<Scalar> value(const SPCALoadingProblem<Scalar> &problem,
                                      const Vector<Scalar> &point,
                                      const Workspace &workspace) const
        {
            if (problem.beta != workspace.beta ||
                problem.delta != workspace.delta ||
                options.zeta != workspace.zeta ||
                options.spectralMethod != workspace.spectralMethod ||
                options.gramIterations != workspace.gramIterations ||
                problem.backend.identity != workspace.geometryIdentity)
                throw std::invalid_argument("changed SPCA envelope objective");
            return SPCAEnvelopeEvaluation<Scalar>{}.evaluate(
                problem, point, *workspace.domain, options.zeta,
                workspace.identity);
        }
        /** @brief Solve the same independent-column envelope for a new target
         * and verify primal recovery.
         * @param problem Current frozen-U target.
         * @param request Recovery accuracy and finite inner work cap.
         * @param workspace Component-private saddle controller.
         * @return Numerically verified recovered loading or explicit
         * unsupported recovery status.
         */
        SPCALoadingResult<Scalar>
        solve(const SPCALoadingProblem<Scalar> &problem,
              const SPCALoadingRequest<Scalar> &request,
              Workspace &workspace) const
        {
            if (problem.beta != workspace.beta ||
                problem.delta != workspace.delta ||
                options.zeta != workspace.zeta ||
                options.spectralMethod != workspace.spectralMethod ||
                options.gramIterations != workspace.gramIterations ||
                problem.backend.identity != workspace.geometryIdentity)
                throw std::invalid_argument(
                    "changed SPCA envelope target parameters");
            auto controls = options;
            controls.maximumInnerWork = request.maximumWork;
            controls.innerTolerance = request.tolerance;
            controls.workers = 1;
            leastsquares::OTRResult<Scalar> result;
            if constexpr (requires {
                              workspace.outer.solve(
                                  problem.backend.design, problem.target,
                                  problem.beta, problem.delta, controls,
                                  &workspace.innerWorkspace);
                          })
                result = workspace.outer.solve(
                    problem.backend.design, problem.target, problem.beta,
                    problem.delta, controls, &workspace.innerWorkspace);
            else
                result = workspace.outer.solve(problem.backend.design,
                                               problem.target, problem.beta,
                                               problem.delta, controls);
            ++workspace.calls;
            return recovery.recover(problem, request, *workspace.domain,
                                    options.zeta, workspace.identity, result);
        }
    };
} // namespace l0l2::linearmodel
