/** @file
 * @brief Independent curvature selectors and optional matrix-domain projection
 * backends.
 */
#pragma once
#include <l0l2/leastsquares/linear/pathmodel.hpp>
#include <vector>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Curvature selection/optimization outcomes, separate from fixed-q
     * solves. */
    enum class CurvatureSelectionStatus
    {
        Selected,    ///< A validated fixed vector is available, without an
                     ///< outer-optimum claim.
        Unsupported, ///< Required matrix-domain projection backend/structure is
                     ///< unavailable.
        Infeasible,  ///< Proposed direct vector violates the matrix domain.
        Indeterminate, ///< Domain/projection numerical evidence is unresolved.
        InnerInconclusive, ///< Required inner KKT accuracy was not achieved.
        WorkLimit ///< Outer iteration budget reached; any retained vector
                  ///< remains explicitly available.
    };
    /** @brief Immutable input to independent curvature selection.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct CurvatureSelectionContext
    {
        const Matrix<Scalar> &data;    ///< Design, already centered if desired.
        const Vector<Scalar> &targets; ///< Corresponding targets.
        Scalar beta = 1;               ///< Construction ridge.
        Scalar delta = 0;              ///< Fixed threshold for outer selection.
        Scalar extraRidge =
            0; ///< Fixed inner perturbation, reported separately.
        Scalar innerTolerance = Scalar(1e-11); ///< Required inner KKT accuracy.
        std::size_t maximumSweeps = 100000;    ///< Per-inner CCD work cap.
        std::size_t maximumIterations = 100;   ///< Outer update cap.
        Scalar initialStep =
            1; ///< Positive projected-supergradient step scale.
    };
    /** @brief Selected model and honest inner/outer evidence.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct CurvatureSelectionResult
    {
        CurvatureSelectionStatus status =
            CurvatureSelectionStatus::Indeterminate; ///< Selection termination
                                                     ///< reason.
        Vector<Scalar>
            q; ///< Actual vector, never silently repaired or normalized.
        PathCoefficients<Scalar>
            coefficients; ///< Revalidated fixed-model coefficients.
        std::optional<CurvatureEvaluation<Scalar>>
            inner; ///< Inner numerical objective/gap information.
        std::optional<Scalar>
            certifiedLowerBound; ///< Empty for built-in floating-point inner
                                 ///< solves.
        std::vector<std::uint64_t>
            modelVersions; ///< Actual fixed-model versions visited by outer
                           ///< iterations.
        std::size_t iterations = 0;         ///< Completed outer inner solves.
        bool exactSupergradient = false;    ///< Built-in approximate CCD cannot
                                            ///< certify an exact supergradient.
        bool outerOptimumCertified = false; ///< No global outer-optimum claim
                                            ///< from a finite numerical run.
    };
    /** @brief Static curvature-selector contract.
     * @tparam Selector Fixed, adapter or projected selection implementation.
     * @tparam Scalar Floating-point data type.
     */
    template <class Selector, class Scalar>
    concept CurvatureSelector =
        requires(const Selector &selector,
                 const CurvatureSelectionContext<Scalar> &context) {
            {
                selector.select(context)
            } -> std::same_as<CurvatureSelectionResult<Scalar>>;
        };

    /** @brief Validate a supplied direct vector without changing it.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct FixedCurvatureSelector
    {
        Vector<Scalar> q; ///< Requested direct curvature.
        /** @brief Select the actual validated direct vector.
         * @param context Fixed problem data and construction beta.
         * @return Validated model or explicit feasibility outcome.
         */
        CurvatureSelectionResult<Scalar>
        select(const CurvatureSelectionContext<Scalar> &context) const
        {
            const auto validation =
                DenseCurvatureValidator<Scalar>{}.validate(context.data, q);
            CurvatureSelectionResult<Scalar> out;
            out.q = q;
            out.coefficients.validation = validation;
            if (validation.status !=
                CurvatureFeasibility::FeasibleWithinTolerance)
            {
                out.status =
                    validation.status == CurvatureFeasibility::Infeasible
                        ? CurvatureSelectionStatus::Infeasible
                        : CurvatureSelectionStatus::Indeterminate;
                return out;
            }
            out.coefficients = makeCurvatureCoefficients(
                context.data, context.targets, q, context.beta);
            out.status = CurvatureSelectionStatus::Selected;
            return out;
        }
    };
    /** @brief Legacy simplex adapter, producing a direct vector once.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct LegacyCurvatureSelector
    {
        Vector<Scalar> omega; ///< Owned validated simplex weights.
        /** @brief Compute legacy projection geometry, then return the direct
         * model.
         * @param context Original/centered problem data.
         * @return Shared direct-q coefficients matching the legacy adapter.
         */
        CurvatureSelectionResult<Scalar>
        select(const CurvatureSelectionContext<Scalar> &context) const
        {
            auto coefficients = WBCRKSIModel<Scalar>{omega}.coefficients(
                context.data, context.targets, context.beta);
            CurvatureSelectionResult<Scalar> out;
            out.status = CurvatureSelectionStatus::Selected;
            out.q = coefficients.q;
            out.coefficients = std::move(coefficients);
            return out;
        }
    };
    /** @brief Orthogonal-design maximal diagonal selection.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OrthogonalCurvatureSelector
    {
        /** @brief Select q=diag(Q) only after checking exact stored
         * off-diagonal zeros.
         * @param context Original/centered problem data.
         * @return Numerically validated maximal vector or Unsupported for a
         * coupled Gram matrix.
         */
        CurvatureSelectionResult<Scalar>
        select(const CurvatureSelectionContext<Scalar> &context) const
        {
            // TODO find more efficient matrix products
            const Matrix<Scalar> Q = context.data.transpose() * context.data;
            for (Index i = 0; i < Q.rows(); ++i)
                for (Index j = 0; j < Q.cols(); ++j)
                    if (i != j && Q(i, j) != 0)
                    {
                        CurvatureSelectionResult<Scalar> out;
                        out.status = CurvatureSelectionStatus::Unsupported;
                        return out;
                    }
            return FixedCurvatureSelector<Scalar>{Q.diagonal()}.select(context);
        }
    };
    /** @brief Explicit matrix-domain projection outcome. */
    enum class CurvatureProjectionStatus
    {
        ProjectedWithinTolerance, ///< Backend returned its numerical
                                  ///< projection.
        Unsupported,  ///< No general SDP-capable backend is configured.
        Indeterminate ///< Backend failed or lacks necessary numerical evidence.
    };
    /** @brief Matrix-domain projection input.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct CurvatureProjectionInput
    {
        const Matrix<Scalar> &gram;     ///< Fixed Gram matrix.
        const Vector<Scalar> &proposed; ///< Proposed q+step*G vector.
    };
    /** @brief Actual projected vector and projection evidence.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct CurvatureProjectionResult
    {
        Vector<Scalar> q; ///< Actual projected vector, revalidated before use.
        CurvatureProjectionStatus status =
            CurvatureProjectionStatus::Unsupported; ///< Backend outcome.
        bool mathematicallyCertified =
            false; ///< Requires an independently certified projection backend.
    };
    /** @brief Static matrix-domain projector contract.
     * @tparam Projector SDP or structure-specific numerical backend.
     * @tparam Scalar Floating-point data type.
     */
    template <class Projector, class Scalar>
    concept CurvatureProjector =
        requires(const Projector &projector,
                 const CurvatureProjectionInput<Scalar> &input) {
            {
                projector.project(input)
            } -> std::same_as<CurvatureProjectionResult<Scalar>>;
        };
    /** @brief Explicit unsupported default; no mandatory SDP dependency.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct NoCurvatureProjector
    {
        /** @brief Report the absence of a matrix-domain projection backend.
         * @param input Requested projection, unused.
         * @return Unsupported status, without substituting clipping or a
         * simplex projection.
         */
        CurvatureProjectionResult<Scalar>
        project([[maybe_unused]] const CurvatureProjectionInput<Scalar> &input)
            const
        {
            return {};
        }
    };
    /** @brief Valid box projection only for an exactly diagonal stored Gram
     * matrix.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OrthogonalCurvatureProjector
    {
        /** @brief Project onto the orthogonal matrix-domain box.
         * @param input Gram matrix and proposed vector.
         * @return Actual clipped vector only when the diagonal-domain identity
         * applies.
         */
        CurvatureProjectionResult<Scalar>
        project(const CurvatureProjectionInput<Scalar> &input) const
        {
            if (input.gram.rows() != input.gram.cols() ||
                input.proposed.size() != input.gram.rows() ||
                !input.gram.allFinite() || !input.proposed.allFinite())
                return {{}, CurvatureProjectionStatus::Indeterminate, false};
            for (Index i = 0; i < input.gram.rows(); ++i)
                for (Index j = 0; j < input.gram.cols(); ++j)
                    if (i != j && input.gram(i, j) != 0)
                        return {};
            if ((input.gram.diagonal().array() < 0).any())
                return {{}, CurvatureProjectionStatus::Indeterminate, false};
            return {input.proposed.cwiseMax(0).cwiseMin(input.gram.diagonal()),
                    CurvatureProjectionStatus::ProjectedWithinTolerance, false};
        }
    };

    /** @brief Optional projected-supergradient selection, independent of
     * threshold continuation.
     * @tparam Scalar Floating-point data type.
     * @tparam Projector Injected matrix-domain projection backend.
     */
    template <std::floating_point Scalar,
              class Projector = NoCurvatureProjector<Scalar>>
        requires CurvatureProjector<Projector, Scalar>
    struct ProjectedCurvatureSelector
    {
        Vector<Scalar> initialQ; ///< Empty selects zero; otherwise validate
                                 ///< this exact initial vector.
        Projector projector; ///< Optional SDP or structure-specific projection
                             ///< implementation.
        /** @brief Run bounded inexact projected-supergradient updates with
         * fresh models.
         * @param context Fixed data, beta/delta/epsilon and inner/outer work
         * controls.
         * @return Best retained numerical model; no exact-supergradient or
         * certified outer optimum claim.
         */
        CurvatureSelectionResult<Scalar>
        select(const CurvatureSelectionContext<Scalar> &context) const
        {
            if (!context.maximumIterations ||
                !std::isfinite(context.initialStep) || context.initialStep <= 0)
                throw std::invalid_argument("invalid outer curvature controls");
            Vector<Scalar> q =
                initialQ.size()
                    ? initialQ
                    : Vector<Scalar>(Vector<Scalar>::Zero(context.data.cols()));
            auto result = FixedCurvatureSelector<Scalar>{q}.select(context);
            if (result.status != CurvatureSelectionStatus::Selected)
                return result;
            // TODO find more efficient matrix products
            const Matrix<Scalar> Q = context.data.transpose() * context.data;
            const auto available = projector.project({Q, q});
            if (available.status !=
                CurvatureProjectionStatus::ProjectedWithinTolerance)
            {
                result.status =
                    available.status == CurvatureProjectionStatus::Unsupported
                        ? CurvatureSelectionStatus::Unsupported
                        : CurvatureSelectionStatus::Indeterminate;
                return result;
            }
            Scalar best = -std::numeric_limits<Scalar>::infinity();
            std::vector<std::uint64_t> versions;
            for (std::size_t iteration = 0;
                 iteration < context.maximumIterations; ++iteration)
            {
                using Inner = DirectQWeightedBCRRegressor<Scalar>;
                typename Inner::Param options;
                options.q = q;
                options.beta = context.beta;
                options.delta = context.delta;
                options.extraRidge = context.extraRidge;
                options.absoluteTolerance = context.innerTolerance;
                options.relativeTolerance = context.innerTolerance;
                options.maximumSweeps = context.maximumSweeps;
                const auto inner =
                    Inner(options).solve(context.data, context.targets);
                versions.push_back(inner.modelVersion);
                if (inner.status != Inner::Status::Converged)
                {
                    result.status = CurvatureSelectionStatus::InnerInconclusive;
                    result.iterations = iteration + 1;
                    result.modelVersions = std::move(versions);
                    return result;
                }
                if (inner.evaluation.numericalDualEstimate > best)
                {
                    best = inner.evaluation.numericalDualEstimate;
                    result.q = q;
                    result.coefficients = inner.coefficients;
                    result.inner = inner.evaluation;
                }
                const Vector<Scalar> G =
                    curvatureSupergradient(inner.coefficients, inner.solution.x,
                                           context.beta, context.delta);
                const Scalar step =
                    context.initialStep /
                    std::pow(Scalar(iteration + 1), Scalar(.75));
                const Vector<Scalar> proposed = q + step * G;
                const auto projection = projector.project({Q, proposed});
                if (projection.status !=
                    CurvatureProjectionStatus::ProjectedWithinTolerance)
                {
                    result.status =
                        projection.status ==
                                CurvatureProjectionStatus::Unsupported
                            ? CurvatureSelectionStatus::Unsupported
                            : CurvatureSelectionStatus::Indeterminate;
                    result.modelVersions = std::move(versions);
                    return result;
                }
                const auto validated =
                    FixedCurvatureSelector<Scalar>{projection.q}.select(
                        context);
                if (validated.status != CurvatureSelectionStatus::Selected)
                {
                    result.status = validated.status;
                    result.modelVersions = std::move(versions);
                    return result;
                }
                if ((projection.q - q).isZero(Scalar(0)))
                {
                    result.status = CurvatureSelectionStatus::Selected;
                    result.iterations = iteration + 1;
                    result.modelVersions = std::move(versions);
                    return result;
                }
                q = projection.q;
            }
            result.status = CurvatureSelectionStatus::WorkLimit;
            result.iterations = context.maximumIterations;
            result.modelVersions = std::move(versions);
            return result;
        }
    };
} // namespace l0l2::linearmodel::leastsquares
