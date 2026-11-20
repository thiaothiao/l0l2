/** @file
 * @brief Matrix-admissible curvature validation, coefficients and shared
 * objectives.
 */
#pragma once
#include <functional>
#include <l0l2/leastsquares/curvaturegeometry.hpp>
#include <l0l2/leastsquares/gramfree.hpp>
#include <l0l2/leastsquares/l2regressor/solver.hpp>
#include <l0l2/leastsquares/partitions.hpp>
#include <l0l2/leastsquares/utils.hpp>
#include <optional>
#include <vector>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Numerical matrix-domain validation outcome. */
    enum class CurvatureFeasibility
    {
        FeasibleWithinTolerance, ///< Residual eigenvalues satisfy the stated
                                 ///< tolerance.
        Infeasible,   ///< A component or residual eigenvalue violates
                      ///< feasibility.
        Indeterminate ///< Eigensolver failure or nonfinite intermediate
                      ///< arithmetic.
    };
    /** @brief Domain evidence; numerical acceptance is not a rigorous
     * certificate.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct CurvatureValidation
    {
        CurvatureFeasibility status =
            CurvatureFeasibility::Indeterminate; ///< Numerical outcome.
        Scalar minimumEigenvalue = std::numeric_limits<
            Scalar>::quiet_NaN(); ///< Estimated eigenvalue or exact
                                  ///< Gram-construction lower bound; NaN for
                                  ///< inertia tests.
        Scalar tolerance = 0; ///< Absolute tolerance in the reported feature
                              ///< or equilibrated sample space.
        bool mathematicallyCertified =
            false;                      ///< True only for an independent exact
                                        ///< construction/certificate.
        bool usesSampleInertia = false; ///< Eigenvalue is unavailable and
                                        ///< tolerance is in sample space.
    };
    /** @brief Dense self-adjoint eigensolver validator, including singular PSD
     * boundaries.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct DenseCurvatureValidator
    {
        Scalar relativeTolerance =
            Scalar(64) *
            std::numeric_limits<Scalar>::epsilon(); ///< Dimension-scaled
                                                    ///< relative tolerance.
        Scalar absoluteTolerance = 0; ///< Explicit additive absolute tolerance.
        /** @brief Validate q>=0 and A.transpose()*A-diag(q)>=0 without
         * modifying q.
         * @param data Finite nonempty design.
         * @param q Finite vector with one component per feature.
         * @return Numerical status, eigenvalue estimate, tolerance and
         * exact-zero construction evidence.
         * @throws std::invalid_argument If dimensions, data or validator
         * controls are invalid.
         */
        CurvatureValidation<Scalar> validate(const Matrix<Scalar> &data,
                                             const Vector<Scalar> &q) const
        {
            if (!data.rows() || !data.cols() || q.size() != data.cols() ||
                !data.allFinite() || !q.allFinite() ||
                !std::isfinite(relativeTolerance) || relativeTolerance < 0 ||
                !std::isfinite(absoluteTolerance) || absoluteTolerance < 0)
                throw std::invalid_argument(
                    "invalid curvature validation input");
            CurvatureValidation<Scalar> result;
            if ((q.array() < 0).any())
            {
                result.status = CurvatureFeasibility::Infeasible;
                return result;
            }
            if (q.isZero(Scalar(0)))
            {
                result.status = CurvatureFeasibility::FeasibleWithinTolerance;
                result.minimumEigenvalue = 0;
                result.mathematicallyCertified = true;
                return result;
            }
            // TODO find more efficient matrix product and eigenvalue compute
            Matrix<Scalar> residual = data.transpose() * data;
            if (!residual.allFinite())
                return result;
            const Scalar scale = residual.stableNorm();
            result.tolerance = absoluteTolerance +
                               relativeTolerance * Scalar(data.cols()) * scale;
            residual.diagonal() -= q;
            residual = ((residual + residual.transpose()) * Scalar(.5)).eval();
            if (!residual.allFinite())
                return result;
            Eigen::SelfAdjointEigenSolver<Matrix<Scalar>> eigen(
                residual, Eigen::EigenvaluesOnly);
            if (eigen.info() != Eigen::Success ||
                !eigen.eigenvalues().allFinite() ||
                !std::isfinite(result.tolerance))
                return result;
            result.minimumEigenvalue = eigen.eigenvalues()[0];
            result.status = result.minimumEigenvalue >= -result.tolerance
                                ? CurvatureFeasibility::FeasibleWithinTolerance
                                : CurvatureFeasibility::Infeasible;
            return result;
        }
    };
    /** @brief PSD validator using sample inertia instead of a feature Gram.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct ProductCurvatureValidator
    {
        Scalar relativeTolerance =
            Scalar(64) * std::numeric_limits<Scalar>::epsilon();
        ///< Relative sample-space eigenvalue allowance.
        Scalar absoluteTolerance = 0; ///< Additive sample-space allowance.
        /** @brief Validate nonnegative q without forming A^T*A.
         * @param data Finite nonempty design.
         * @param q Finite curvature matching the feature count.
         * @return Numerical sample inertia evidence; no minimum eigenvalue
         * estimate except for the exact zero-q construction.
         */
        CurvatureValidation<Scalar> validate(const Matrix<Scalar> &data,
                                             const Vector<Scalar> &q) const
        {
            if (!data.rows() || !data.cols() || q.size() != data.cols() ||
                !data.allFinite() || !q.allFinite() ||
                !std::isfinite(relativeTolerance) || relativeTolerance < 0 ||
                !std::isfinite(absoluteTolerance) || absoluteTolerance < 0)
                throw std::invalid_argument("invalid product curvature inputs");
            if ((q.array() < 0).any() || q.isZero(Scalar(0)))
                return DenseCurvatureValidator<Scalar>{relativeTolerance,
                                                       absoluteTolerance}
                    .validate(data, q);
            const Vector<Scalar> diagonal = -q;
            const auto evidence = detail::diagonalGramInertia(
                data, diagonal, relativeTolerance, absoluteTolerance);
            CurvatureValidation<Scalar> out;
            out.usesSampleInertia = true;
            out.tolerance = evidence.tolerance;
            if (evidence.resolved)
                out.status = evidence.feasible
                                 ? CurvatureFeasibility::FeasibleWithinTolerance
                                 : CurvatureFeasibility::Infeasible;
            return out;
        }
    };
    /** @brief Static domain-validator contract.
     * @tparam Validator Numerical or externally certified validator.
     * @tparam Scalar Floating-point data type.
     */
    template <class Validator, class Scalar>
    concept CurvatureValidator =
        requires(const Validator &validator, const Matrix<Scalar> &data,
                 const Vector<Scalar> &q) {
            {
                validator.validate(data, q)
            } -> std::same_as<CurvatureValidation<Scalar>>;
        };

    /** @brief Full OTR matrix-domain validator; extra ridge does not change
     * this domain.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct DenseKappaValidator
    {
        Scalar relativeTolerance =
            Scalar(64) *
            std::numeric_limits<Scalar>::epsilon(); ///< Dimension-scaled PSD
                                                    ///< tolerance.
        Scalar absoluteTolerance = 0; ///< Explicit additive PSD tolerance.
        /** @brief Validate kappa>=0 and Q+beta*I-diag(kappa)>=0.
         * @param data Original or centered design.
         * @param kappa Actual canonical curvature, including zeros.
         * @param beta Positive construction ridge.
         * @return Numerical domain evidence; tolerance acceptance is not an
         * exact certificate.
         */
        CurvatureValidation<Scalar> validate(const Matrix<Scalar> &data,
                                             const Vector<Scalar> &kappa,
                                             Scalar beta) const
        {
            detail::validateRidgeBeta(beta);
            if (!data.rows() || !data.cols() || kappa.size() != data.cols() ||
                !data.allFinite() || !kappa.allFinite() ||
                !std::isfinite(relativeTolerance) || relativeTolerance < 0 ||
                !std::isfinite(absoluteTolerance) || absoluteTolerance < 0)
                throw std::invalid_argument(
                    "invalid canonical curvature validation input");
            CurvatureValidation<Scalar> out;
            if ((kappa.array() < 0).any())
            {
                out.status = CurvatureFeasibility::Infeasible;
                return out;
            }
            if ((kappa.array() <= beta).all())
            {
                out.status = CurvatureFeasibility::FeasibleWithinTolerance;
                out.minimumEigenvalue = (beta - kappa.array()).minCoeff();
                out.mathematicallyCertified = true;
                return out;
            }
            // TODO find more efficient matrix products and eigenval computes
            Matrix<Scalar> residual = data.transpose() * data;
            residual.diagonal().array() += beta;
            if (!residual.allFinite())
                return out;
            out.tolerance = absoluteTolerance + relativeTolerance *
                                                    Scalar(data.cols()) *
                                                    residual.stableNorm();
            residual.diagonal() -= kappa;
            residual =
                (residual * Scalar(.5) + residual.transpose() * Scalar(.5))
                    .eval();
            Eigen::SelfAdjointEigenSolver<Matrix<Scalar>> eigen(
                residual, Eigen::EigenvaluesOnly);
            if (eigen.info() != Eigen::Success ||
                !eigen.eigenvalues().allFinite() ||
                !std::isfinite(out.tolerance))
                return out;
            out.minimumEigenvalue = eigen.eigenvalues()[0];
            out.status = out.minimumEigenvalue >= -out.tolerance
                             ? CurvatureFeasibility::FeasibleWithinTolerance
                             : CurvatureFeasibility::Infeasible;
            return out;
        }
    };
    /** @brief Canonical PSD validator without a feature Gram matrix.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct ProductKappaValidator
    {
        Scalar relativeTolerance =
            Scalar(64) * std::numeric_limits<Scalar>::epsilon();
        ///< Relative sample-space eigenvalue allowance.
        Scalar absoluteTolerance = 0; ///< Additive sample-space allowance.
        /** @brief Validate A^T*A+beta*I-diag(kappa) using sample inertia.
         * @param data Finite nonempty design.
         * @param kappa Finite canonical curvature matching the feature count.
         * @param beta Original positive ridge.
         * @return Numerical evidence; minimumEigenvalue is NaN for inertia
         * tests.
         */
        CurvatureValidation<Scalar> validate(const Matrix<Scalar> &data,
                                             const Vector<Scalar> &kappa,
                                             Scalar beta) const
        {
            detail::validateRidgeBeta(beta);
            if (!data.rows() || !data.cols() || kappa.size() != data.cols() ||
                !data.allFinite() || !kappa.allFinite() ||
                !std::isfinite(relativeTolerance) || relativeTolerance < 0 ||
                !std::isfinite(absoluteTolerance) || absoluteTolerance < 0)
                throw std::invalid_argument(
                    "invalid product canonical curvature inputs");
            if ((kappa.array() < 0).any() || (kappa.array() <= beta).all())
                return DenseKappaValidator<Scalar>{relativeTolerance,
                                                   absoluteTolerance}
                    .validate(data, kappa, beta);
            const Vector<Scalar> diagonal = (beta - kappa.array()).matrix();
            const auto evidence = detail::diagonalGramInertia(
                data, diagonal, relativeTolerance, absoluteTolerance);
            CurvatureValidation<Scalar> out;
            out.usesSampleInertia = true;
            out.tolerance = evidence.tolerance;
            if (evidence.resolved)
                out.status = evidence.feasible
                                 ? CurvatureFeasibility::FeasibleWithinTolerance
                                 : CurvatureFeasibility::Infeasible;
            return out;
        }
    };
    /** @brief Static canonical-domain validator contract.
     * @tparam Validator OTR domain policy.
     * @tparam Scalar Floating-point data type.
     */
    template <class Validator, class Scalar>
    concept KappaValidator =
        requires(const Validator &validator, const Matrix<Scalar> &data,
                 const Vector<Scalar> &kappa, Scalar beta) {
            {
                validator.validate(data, kappa, beta)
            } -> std::same_as<CurvatureValidation<Scalar>>;
        };

    /** @brief Adapter convention, retained in node provenance independently of
     * effective kappa. */
    enum class CurvatureParameterConvention
    {
        DirectQ,
        CanonicalKappa
    };
    /** @brief Fixed construction coefficients and immutable-model identity.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct PathCoefficients
    {
        CurvatureParameterConvention convention =
            CurvatureParameterConvention::CanonicalKappa; ///< Adapter input
                                                          ///< convention.
        Vector<Scalar>
            q; ///< Derived kappa-beta; WBCR adapters require nonnegativity.
        Vector<Scalar> kappa; ///< Canonical curvature, independent of extra
                              ///< ridge; zeros are explicit.
        Vector<Scalar> a;     ///< sqrt(beta*kappa).
        Vector<Scalar> h;     ///< sqrt(beta/kappa).
        CurvatureValidation<Scalar> validation; ///< Matrix-domain diagnostics.
        std::uint64_t modelVersion =
            0; ///< Fingerprint of the actual q and construction beta.
        std::uint64_t dataIdentity =
            0; ///< Fingerprint of design and targets used by the model.
        bool finitePositiveThresholds =
            true; ///< False for zero kappa or an unrepresentable positive
                  ///< threshold scale; h then uses zero as a sentinel.
    };
    /** @brief Extend a deterministic noncryptographic numerical identity.
     * @param identity Existing fingerprint.
     * @param value Scalar value to incorporate.
     * @return Updated fingerprint; not an adversarial integrity guarantee.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar>
    std::uint64_t curvatureIdentity(std::uint64_t identity, Scalar value)
    {
        return (identity ^ std::uint64_t(std::hash<Scalar>{}(value))) *
               1099511628211ULL;
    }

    /** @brief Assemble one canonical coefficient representation after domain
     * validation.
     * @param data Design used for geometry.
     * @param targets Corresponding targets.
     * @param kappa Actual canonical curvature.
     * @param beta Construction ridge.
     * @param validation Domain-specific evidence.
     * @return Finite coefficients; zero h is an explicit boundary sentinel,
     * never infinity.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar>
    PathCoefficients<Scalar>
    assembleKappaCoefficients(const Matrix<Scalar> &data,
                              const Vector<Scalar> &targets,
                              const Vector<Scalar> &kappa, Scalar beta,
                              CurvatureValidation<Scalar> validation)
    {
        PathCoefficients<Scalar> result;
        result.kappa = kappa;
        result.q = kappa.array() - beta;
        result.a.resize(kappa.size());
        result.h.resize(kappa.size());
        result.validation = validation;
        for (Index i = 0; i < kappa.size(); ++i)
        {
            result.a[i] = std::sqrt(beta) * std::sqrt(kappa[i]);
            if (kappa[i] == 0)
            {
                result.h[i] = 0;
                result.finitePositiveThresholds = false;
            }
            else
            {
                result.h[i] = std::sqrt(beta) / std::sqrt(kappa[i]);
                if (!std::isfinite(result.h[i]))
                {
                    result.h[i] = 0;
                    result.finitePositiveThresholds = false;
                }
            }
        }
        if (!result.a.allFinite() || !result.q.allFinite())
            throw std::overflow_error("nonfinite canonical coefficients");
        result.modelVersion =
            curvatureIdentity<Scalar>(1469598103934665603ULL, beta);
        result.modelVersion = curvatureIdentity(result.modelVersion, Scalar(2));
        for (Scalar value : kappa)
            result.modelVersion = curvatureIdentity(result.modelVersion, value);
        result.dataIdentity = curvatureIdentity<Scalar>(1469598103934665603ULL,
                                                        Scalar(data.rows()));
        result.dataIdentity =
            curvatureIdentity(result.dataIdentity, Scalar(data.cols()));
        for (Scalar value : data.reshaped())
            result.dataIdentity = curvatureIdentity(result.dataIdentity, value);
        for (Scalar value : targets)
            result.dataIdentity = curvatureIdentity(result.dataIdentity, value);
        return result;
    }
    /** @brief Explicitly shrink total curvature toward zero for an interior
     * model.
     *
     * For a feasible input and H=A^T*A+beta*I positive definite, exact
     * arithmetic gives H-diag(result) >= fraction*H. Beta, delta and rho are
     * not changed. This scales the entire kappa, including any beta offset; the
     * derived q=result-beta can be negative and requires the canonical kappa
     * interface. This helper checks components and controls, not matrix
     * admissibility. Revalidate the result with makeKappaCoefficients for the
     * actual design. Ordinary floating-point arithmetic does not provide a
     * spectral certificate.
     * @param kappa Nonempty finite nonnegative total curvature, already
     * feasible.
     * @param fraction Removed fraction in [0,1]; zero preserves the input and
     * one returns zero curvature. Positive fractions must change 1-fraction in
     * Scalar.
     * @return Owned total curvature (1-fraction)*kappa without modifying the
     * input.
     * @throws std::invalid_argument If components or the shrink fraction are
     * invalid.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar>
    Vector<Scalar> shrinkTotalCurvature(const Vector<Scalar> &kappa,
                                        Scalar fraction = Scalar(.01))
    {
        if (!kappa.size() || !kappa.allFinite() || (kappa.array() < 0).any() ||
            !std::isfinite(fraction) || fraction < 0 || fraction > 1)
            throw std::invalid_argument(
                "total curvature must be finite and nonnegative; shrink "
                "fraction must be in [0,1]");
        const Scalar retained = Scalar(1) - fraction;
        if (fraction > 0 && retained == Scalar(1))
            throw std::invalid_argument(
                "shrink fraction is too small for the scalar precision");
        return retained * kappa;
    }

    /** @brief Validate an actual OTR curvature vector without imposing q>=0.
     * @param data Original or centered design.
     * @param targets Corresponding targets.
     * @param kappa Nonnegative canonical curvature.
     * @param beta Positive construction ridge.
     * @param validator Canonical matrix-domain validator.
     * @return Common coefficients with exact-zero boundary markers.
     * @tparam Scalar Floating-point data type.
     * @tparam Validator Static OTR domain policy.
     */
    template <std::floating_point Scalar,
              class Validator = DenseKappaValidator<Scalar>>
        requires KappaValidator<Validator, Scalar>
    PathCoefficients<Scalar> makeKappaCoefficients(
        const Matrix<Scalar> &data, const Vector<Scalar> &targets,
        const Vector<Scalar> &kappa, Scalar beta, Validator validator = {})
    {
        detail::validateData(data, targets);
        const auto validation = validator.validate(data, kappa, beta);
        if (validation.status == CurvatureFeasibility::Infeasible)
            throw std::invalid_argument("kappa violates the OTR matrix domain");
        if (validation.status != CurvatureFeasibility::FeasibleWithinTolerance)
            throw std::runtime_error("indeterminate OTR curvature feasibility");
        return assembleKappaCoefficients(data, targets, kappa, beta,
                                         validation);
    }

    /** @brief Build common coefficients and identify the actual fixed model.
     * @param data Design used for geometry, centered when applicable.
     * @param targets Corresponding targets.
     * @param q Direct curvature; never normalized or converted to weights.
     * @param beta Positive construction ridge.
     * @param validator Domain-validation policy.
     * @return Validated common coefficients and numerical evidence.
     * @throws std::invalid_argument If q is numerically infeasible.
     * @throws std::runtime_error If domain validation is indeterminate.
     * @tparam Scalar Floating-point data type.
     * @tparam Validator Static domain validator.
     */
    template <std::floating_point Scalar,
              class Validator = DenseCurvatureValidator<Scalar>>
        requires CurvatureValidator<Validator, Scalar>
    PathCoefficients<Scalar> makeCurvatureCoefficients(
        const Matrix<Scalar> &data, const Vector<Scalar> &targets,
        const Vector<Scalar> &q, Scalar beta, Validator validator = {})
    {
        detail::validateData(data, targets);
        detail::validateRidgeBeta(beta);
        const auto validation = validator.validate(data, q);
        if (validation.status == CurvatureFeasibility::Infeasible)
            throw std::invalid_argument(
                "q violates the matrix curvature domain");
        if (validation.status != CurvatureFeasibility::FeasibleWithinTolerance)
            throw std::runtime_error("indeterminate curvature feasibility");
        const Vector<Scalar> kappa = q.array() + beta;
        if (!kappa.allFinite())
            throw std::overflow_error("nonfinite WBCR curvature");
        auto result =
            assembleKappaCoefficients(data, targets, kappa, beta, validation);
        result.q =
            q; // Preserve the actual legacy/direct-q input as adapter metadata.
        result.convention = CurvatureParameterConvention::DirectQ;
        return result;
    }

    /** @brief Shared model values and numerical, nonrigorous gap estimates.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct CurvatureEvaluation
    {
        Scalar beta = 0; ///< Construction beta defining the original target.
        Scalar extraRidge =
            0; ///< Explicit perturbation; nonzero changes the target.
        Scalar delta = 0; ///< Coefficient threshold.
        Scalar rho = 0;   ///< Original L0 coefficient beta*delta^2.
        Scalar paidOriginalObjective =
            0; ///< Closed paid-node original objective, without extra ridge.
        Scalar selectedOffset =
            0; ///< Unconditional rho charge for selected coordinates.
        std::uint64_t partitionIdentity = 0; ///< Zero at the unrestricted root.
        std::uint64_t nodeIdentity =
            0; ///< Data, model, partition, rho and centering identity.
        bool withIntercept = false; ///< Actual centering convention.
        GapNormalization gapNormalization =
            GapNormalization::MaxOnePrimal; ///< Compatibility gap divisor
                                            ///< convention.
        Scalar gapDivisor =
            1; ///< Actual divisor used for the compatibility normalized gap.
        std::uint64_t modelVersion = 0; ///< Actual q/beta/extra-ridge identity.
        Scalar relaxationPrimal = 0;    ///< B_q plus configured extra ridge.
        Scalar originalObjective =
            0; ///< Original unperturbed sparse objective, exact floating-point
               ///< support.
        Scalar perturbedOriginalObjective =
            0; ///< Original objective plus extra ridge.
        Scalar contactGap =
            0; ///< Exact-form P-B_q contact gap, excluding extra ridge.
        Scalar kktResidual = 0; ///< Maximum absolute stationarity violation.
        Scalar exactKktResidual =
            0; ///< Stationarity violation with exact floating-point zero tests.
        Scalar branchTolerance =
            0; ///< Actual numerical near-zero KKT classification tolerance.
        Index approximatelyZeroCoordinates =
            0; ///< Nonzero coordinates classified as near-zero for numerical
               ///< KKT only.
        Scalar normalizedKkt =
            0; ///< Stationarity violation divided by problem scale.
        Scalar fenchelGap = 0; ///< Unnormalized numerical convex Fenchel gap.
        Scalar nearZeroFenchelGap =
            0; ///< Contribution from nonzero coordinates classified as
               ///< numerical zeros.
        Scalar numericalDualEstimate =
            0; ///< Primal minus numerical gap; NOT a certified lower bound.
        std::optional<Scalar>
            certifiedLowerBound; ///< Empty unless an independent certified
                                 ///< bound is supplied.
    };
    /** @brief Evaluate common piecewise objectives, KKT and contact/Fenchel
     * gaps.
     * @param data Original design (not implicitly centered).
     * @param targets Original targets.
     * @param coefficients Validated fixed coefficients.
     * @param solution Coefficients, threshold and intercept to inspect.
     * @param beta Construction ridge coefficient.
     * @param extraRidge Additional fixed ridge.
     * @param withIntercept Whether the dual residual must be centered.
     * @param branchTolerance Numerical near-zero KKT tolerance scale; zero
     * requests exact branch classification. Original support is always exact.
     * @param states Original-index paid-support partition; empty means all
     * undecided.
     * @return Separate objective, residual and numerical certificate estimates.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar>
    CurvatureEvaluation<Scalar> evaluateCurvature(
        const Matrix<Scalar> &data, const Vector<Scalar> &targets,
        const PathCoefficients<Scalar> &coefficients,
        const Solution<Scalar> &solution, Scalar beta, Scalar extraRidge = 0,
        bool withIntercept = false,
        Scalar branchTolerance = Scalar(64) *
                                 std::numeric_limits<Scalar>::epsilon(),
        const CoordinateStates &states = {})
    {
        const auto &x = solution.x;
        const Scalar delta = solution.delta;
        if (!data.rows() || data.rows() != targets.size() ||
            data.cols() != x.size() || coefficients.q.size() != x.size() ||
            coefficients.kappa.size() != x.size() ||
            coefficients.a.size() != x.size() ||
            coefficients.h.size() != x.size() || !std::isfinite(beta) ||
            beta <= 0 || !std::isfinite(extraRidge) || extraRidge < 0 ||
            !std::isfinite(delta) || delta < 0 ||
            !std::isfinite(branchTolerance) || branchTolerance < 0)
            throw std::invalid_argument("invalid curvature evaluation input");
        const auto nodeIdentity = [&](std::uint64_t partition) {
            auto identity = curvatureIdentity(coefficients.dataIdentity, beta);
            identity = curvatureIdentity(identity, delta);
            identity = curvatureIdentity(identity, extraRidge);
            identity = curvatureIdentity(identity, Scalar(withIntercept));
            identity =
                curvatureIdentity(identity, Scalar(coefficients.convention));
            return (identity ^ coefficients.modelVersion ^ partition) *
                   1099511628211ULL;
        };
        if (states.size())
        {
            const CoordinatePartition partition(states, x.size());
            if (partition.identity != 0)
            {
                const auto values =
                    evaluatePartitionOriginal(data, targets, solution, beta,
                                              beta * delta * delta, states);
                CurvatureEvaluation<Scalar> out;
                if (!partition.allowed.empty())
                {
                    Matrix<Scalar> allowed(data.rows(),
                                           partition.allowed.size());
                    Solution<Scalar> point(
                        delta, Vector<Scalar>(partition.allowed.size()));
                    point.intercept = solution.intercept;
                    PathCoefficients<Scalar> local;
                    local.validation = coefficients.validation;
                    local.q.resize(point.x.size());
                    local.kappa.resize(point.x.size());
                    local.a.resize(point.x.size());
                    local.h.resize(point.x.size());
                    for (std::size_t j = 0; j < partition.allowed.size(); ++j)
                    {
                        const Index i = partition.allowed[j];
                        allowed.col(Index(j)) = data.col(i);
                        point.x[Index(j)] = x[i];
                        const Scalar k =
                            partition.states[i] == CoordinateState::Nonzero
                                ? Scalar(0)
                                : coefficients.kappa[i];
                        local.kappa[Index(j)] = k;
                        local.q[Index(j)] = k - beta;
                        local.a[Index(j)] = std::sqrt(beta) * std::sqrt(k);
                        local.h[Index(j)] =
                            k > 0 ? std::sqrt(beta) / std::sqrt(k) : Scalar(0);
                    }
                    out = evaluateCurvature(allowed, targets, local, point,
                                            beta, extraRidge, withIntercept,
                                            branchTolerance);
                }
                else
                {
                    Vector<Scalar> residual =
                        Vector<Scalar>::Constant(targets.size(),
                                                 solution.intercept) -
                        targets;
                    out.relaxationPrimal = residual.squaredNorm();
                    const Scalar mean =
                        withIntercept ? residual.mean() : Scalar(0);
                    out.fenchelGap = Scalar(data.rows()) * mean * mean;
                    out.kktResidual = out.exactKktResidual = std::abs(mean);
                    out.normalizedKkt = std::abs(mean);
                    out.numericalDualEstimate =
                        out.relaxationPrimal - out.fenchelGap;
                }
                out.beta = beta;
                out.delta = delta;
                out.extraRidge = extraRidge;
                out.rho = beta * delta * delta;
                out.withIntercept = withIntercept;
                out.partitionIdentity = partition.identity;
                out.nodeIdentity = nodeIdentity(partition.identity);
                out.modelVersion =
                    curvatureIdentity(coefficients.modelVersion, extraRidge);
                out.selectedOffset = values.selectedOffset;
                out.relaxationPrimal += values.selectedOffset;
                out.numericalDualEstimate += values.selectedOffset;
                out.originalObjective = values.originalCandidate;
                out.paidOriginalObjective = values.paidNodeOriginal;
                out.perturbedOriginalObjective =
                    values.originalCandidate + extraRidge * x.squaredNorm();
                out.contactGap = 0;
                for (Index j : partition.undecided)
                    if (x[j] != 0)
                    {
                        const Scalar contact = std::max(
                            Scalar(0), std::sqrt(beta) * delta -
                                           std::sqrt(coefficients.kappa[j]) *
                                               std::abs(x[j]));
                        out.contactGap += contact * contact;
                    }
                out.gapDivisor =
                    std::max(Scalar(1), std::abs(out.relaxationPrimal));
                return out;
            }
        }
        Vector<Scalar> residual =
            data * x +
            Vector<Scalar>::Constant(targets.size(), solution.intercept) -
            targets;
        const Vector<Scalar> gradient = data.transpose() * residual;
        CurvatureEvaluation<Scalar> out;
        out.relaxationPrimal =
            residual.squaredNorm() + extraRidge * x.squaredNorm();
        out.beta = beta;
        out.extraRidge = extraRidge;
        out.delta = delta;
        out.rho = beta * delta * delta;
        out.withIntercept = withIntercept;
        out.nodeIdentity = nodeIdentity(0);
        out.modelVersion =
            curvatureIdentity(coefficients.modelVersion, extraRidge);
        out.branchTolerance = branchTolerance * (1 + x.stableNorm());
        out.originalObjective = residual.squaredNorm() + beta * x.squaredNorm();
        const Scalar rho = beta * delta * delta,
                     rootRho = std::sqrt(beta) * delta;
        Scalar interceptGap = 0;
        if (withIntercept)
        {
            const Scalar mean = residual.mean();
            interceptGap = Scalar(data.rows()) * mean * mean;
            residual.array() -= mean;
        }
        Vector<Scalar> v = -gradient;
        if (withIntercept)
            v.noalias() = -data.transpose() * residual;
        v.array() +=
            (coefficients.kappa.array() - beta - extraRidge) * x.array();
        const bool hasZero = (coefficients.kappa.array() == 0).any();
        Scalar zeroBoundaryDual = 0;
        if (hasZero)
        {
            Matrix<Scalar> centeredData;
            Vector<Scalar> centeredTargets;
            if (withIntercept)
            {
                centeredData = data.rowwise() - data.colwise().mean();
                centeredTargets = targets.array() - targets.mean();
            }
            const Matrix<Scalar> &A = withIntercept ? centeredData : data;
            const Vector<Scalar> &b = withIntercept ? centeredTargets : targets;
            const Vector<Scalar> c = A.transpose() * b;
            std::vector<Index> zeros;
            for (Index i = 0; i < x.size(); ++i)
                if (coefficients.kappa[i] == 0)
                    zeros.push_back(i);
            Matrix<Scalar> zeroColumns;
            const bool allZero = Index(zeros.size()) == x.size();
            if (!allZero)
                zeroColumns.resize(A.rows(), zeros.size());
            Vector<Scalar> seed(zeros.size());
            Vector<Scalar> partial = b;
            if (!allZero)
                partial.noalias() -= A * x;
            for (std::size_t j = 0; j < zeros.size(); ++j)
            {
                if (!allZero)
                    zeroColumns.col(Index(j)) = A.col(zeros[j]);
                seed[Index(j)] = x[zeros[j]];
                if (!allZero)
                    partial += A.col(zeros[j]) * seed[Index(j)];
            }
            const Scalar ridge = beta + extraRidge;
            if (!std::isfinite(ridge))
                throw std::overflow_error("nonfinite dual ridge");
            // Only the zero-kappa block is optimized. The existing PCG routine
            // uses A-products, avoiding an n-by-n Gram matrix.
            const Scalar tolerance =
                std::max(Scalar(16) * std::numeric_limits<Scalar>::epsilon(),
                         Scalar(1e-12));
            const Vector<Scalar> restricted =
                PCGL2Regressor<Scalar>(ridge, false)
                    .fit(allZero ? A : zeroColumns, partial, tolerance, 100000U,
                         Solution<Scalar>(Scalar(0), std::move(seed)))
                    .x;
            Vector<Scalar> reference = x;
            for (std::size_t j = 0; j < zeros.size(); ++j)
                reference[zeros[j]] = restricted[Index(j)];
            const Vector<Scalar> baseReference =
                A.transpose() * (A * reference) +
                (ridge - coefficients.kappa.array())
                    .matrix()
                    .cwiseProduct(reference);
            v = c - baseReference;
            for (Index i : zeros)
                v[i] = 0;
            const Vector<Scalar> compatibility = baseReference - (c - v);
            const Scalar rangeTolerance =
                Scalar(256) * std::numeric_limits<Scalar>::epsilon() *
                Scalar(std::max(Index(1), x.size()));
            if (!baseReference.allFinite() ||
                compatibility.stableNorm() >
                    rangeTolerance *
                        (1 + c.stableNorm() + baseReference.stableNorm()))
                throw std::runtime_error("dual point violates the singular "
                                         "quadratic range condition");
            zeroBoundaryDual = b.squaredNorm() - reference.dot(baseReference);
            for (Index i = 0; i < x.size(); ++i)
                if (coefficients.kappa[i] > 0)
                    zeroBoundaryDual -= std::max(
                        Scalar(0), v[i] * (v[i] / coefficients.kappa[i]) - rho);
        }
        out.fenchelGap = interceptGap;
        for (Index i = 0; i < x.size(); ++i)
        {
            const Scalar k = coefficients.kappa[i], u = std::abs(x[i]),
                         rootK = std::sqrt(k);
            const bool zero = k == 0;
            const bool small = !zero && rootK * u <= rootRho;
            const Scalar lambda = rootRho * rootK;
            const Scalar penalty =
                zero    ? beta * x[i] * x[i]
                : small ? Scalar(2) * lambda * u + (beta - k) * x[i] * x[i]
                        : beta * x[i] * x[i] + rho;
            out.relaxationPrimal += penalty;
            if (x[i] != 0)
            {
                out.originalObjective += rho;
                const Scalar contact = std::max(Scalar(0), rootRho - rootK * u);
                out.contactGap += contact * contact;
            }
            const Scalar error =
                zero ? std::abs(gradient[i] + (beta + extraRidge) * x[i])
                : x[i] == 0
                    ? std::max(Scalar(0), std::abs(gradient[i]) - lambda)
                    : std::abs(gradient[i] +
                               (small ? (beta + extraRidge - k) * x[i] +
                                            lambda * Utils<Scalar>::sign(x[i])
                                      : (beta + extraRidge) * x[i]));
            out.exactKktResidual = std::max(out.exactKktResidual, error);
            const bool nearZero = !zero && u <= out.branchTolerance;
            out.approximatelyZeroCoordinates += nearZero && x[i] != 0;
            out.kktResidual = std::max(
                out.kktResidual,
                nearZero ? std::max(Scalar(0), std::abs(gradient[i]) - lambda)
                         : error);
            const Scalar convexPenalty = zero    ? Scalar(0)
                                         : small ? Scalar(2) * lambda * u
                                                 : k * x[i] * x[i] + rho;
            const Scalar conjugate =
                zero ? Scalar(0) : std::max(Scalar(0), v[i] * (v[i] / k) - rho);
            const Scalar coordinateGap = std::max(
                Scalar(0), convexPenalty + conjugate - Scalar(2) * v[i] * x[i]);
            out.fenchelGap += coordinateGap;
            if (nearZero && x[i] != 0)
                out.nearZeroFenchelGap += coordinateGap;
        }
        if (hasZero)
            out.fenchelGap =
                std::max(Scalar(0), out.relaxationPrimal - zeroBoundaryDual);
        if (withIntercept)
        {
            const Scalar error = std::sqrt(interceptGap / Scalar(data.rows()));
            out.kktResidual = std::max(out.kktResidual, error);
            out.exactKktResidual = std::max(out.exactKktResidual, error);
        }
        const Scalar scale = 1 + gradient.stableNorm() +
                             (beta + extraRidge) * x.stableNorm() +
                             coefficients.a.stableNorm() * delta;
        out.normalizedKkt = out.kktResidual / scale;
        out.perturbedOriginalObjective =
            out.originalObjective + extraRidge * x.squaredNorm();
        out.numericalDualEstimate = out.relaxationPrimal - out.fenchelGap;
        out.paidOriginalObjective = out.originalObjective;
        out.gapDivisor = std::max(Scalar(1), std::abs(out.relaxationPrimal));
        if (!std::isfinite(out.relaxationPrimal) ||
            !std::isfinite(out.originalObjective) ||
            !std::isfinite(out.fenchelGap) ||
            !std::isfinite(out.normalizedKkt) || !std::isfinite(out.contactGap))
            throw std::runtime_error("nonfinite curvature evaluation");
        return out;
    }

    /** @brief Derivative in q; a supergradient only at an exact inner
     * minimizer.
     * @param coefficients Fixed construction coefficients.
     * @param x Point at which to evaluate the derivative.
     * @param beta Construction ridge.
     * @param delta Threshold.
     * @param states Original-index partition; only undecided coordinates have
     * curvature derivatives.
     * @return Nonnegative pointwise q derivative, with zero
     * threshold/zero-coordinate limits.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar>
    Vector<Scalar>
    curvatureSupergradient(const PathCoefficients<Scalar> &coefficients,
                           const Vector<Scalar> &x, Scalar beta, Scalar delta,
                           const CoordinateStates &states = {})
    {
        const PartitionView partition(states, x.size());
        Vector<Scalar> result = Vector<Scalar>::Zero(x.size());
        if (delta == 0)
            return result;
        const Scalar rootRho = std::sqrt(beta) * delta;
        for (Index i = 0; i < x.size(); ++i)
        {
            if (partition[i] != CoordinateState::Unknown)
                continue;
            const Scalar k = coefficients.kappa[i], u = std::abs(x[i]);
            if (k == 0)
            {
                if (x[i] != 0)
                    result[i] = std::numeric_limits<Scalar>::infinity();
                continue;
            }
            const Scalar rootK = std::sqrt(k);
            if (rootK * u <= rootRho)
                result[i] =
                    std::max(Scalar(0), rootRho * u / rootK - x[i] * x[i]);
        }
        return result;
    }
} // namespace l0l2::linearmodel::leastsquares
