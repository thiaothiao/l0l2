/** @file
 * @brief Matrix-admissible curvature validation, coefficients and shared
 * objectives.
 */
#pragma once
#include <functional>
#include <l0l2/leastsquares/utils.hpp>
#include <optional>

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
        Scalar minimumEigenvalue =
            std::numeric_limits<Scalar>::quiet_NaN(); ///< Estimated smallest
                                                      ///< residual eigenvalue.
        Scalar tolerance = 0; ///< Actual absolute eigenvalue tolerance used.
        bool mathematicallyCertified =
            false; ///< True only for an independent exact
                   ///< construction/certificate.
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
            // q=0 is PSD by its Gram construction, independently of rounded
            // eigenvalues.
            result.mathematicallyCertified = q.isZero(Scalar(0));
            if (result.mathematicallyCertified)
                result.status = CurvatureFeasibility::FeasibleWithinTolerance;
            return result;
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

    /** @brief Fixed construction coefficients and immutable-model identity.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct PathCoefficients
    {
        Vector<Scalar> q;     ///< Direct nonnegative diagonal curvature.
        Vector<Scalar> kappa; ///< beta+q, independent of extra ridge.
        Vector<Scalar> a;     ///< sqrt(beta*kappa).
        Vector<Scalar> h;     ///< sqrt(beta/kappa).
        CurvatureValidation<Scalar> validation; ///< Matrix-domain diagnostics.
        std::uint64_t modelVersion =
            0; ///< Fingerprint of the actual q and construction beta.
        std::uint64_t dataIdentity =
            0; ///< Fingerprint of design and targets used by the model.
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
        PathCoefficients<Scalar> result;
        result.q = q;
        result.kappa = q.array() + beta;
        result.a = std::sqrt(beta) * result.kappa.array().sqrt();
        result.h = std::sqrt(beta) / result.kappa.array().sqrt();
        result.validation = validation;
        if (!result.kappa.allFinite() || !result.a.allFinite() ||
            !result.h.allFinite())
            throw std::overflow_error("nonfinite curvature coefficients");
        result.modelVersion =
            curvatureIdentity<Scalar>(1469598103934665603ULL, beta);
        for (Scalar value : q)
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
                                 std::numeric_limits<Scalar>::epsilon())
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
        const Vector<Scalar> v =
            -data.transpose() * residual +
            (coefficients.q.array() - extraRidge).matrix().cwiseProduct(x);
        out.fenchelGap = interceptGap;
        for (Index i = 0; i < x.size(); ++i)
        {
            const Scalar u = std::abs(x[i]),
                         threshold = coefficients.h[i] * delta;
            const Scalar penalty =
                u <= threshold ? Scalar(2) * coefficients.a[i] * delta * u -
                                     coefficients.q[i] * x[i] * x[i]
                               : beta * x[i] * x[i] + rho;
            out.relaxationPrimal += penalty;
            if (x[i] != 0)
            {
                out.originalObjective += rho;
                const Scalar contact = std::max(
                    Scalar(0), rootRho - std::sqrt(coefficients.kappa[i]) * u);
                out.contactGap += contact * contact;
            }
            const Scalar error =
                x[i] == 0
                    ? std::max(Scalar(0), std::abs(gradient[i]) -
                                              coefficients.a[i] * delta)
                    : std::abs(gradient[i] +
                               (u >= threshold
                                    ? (beta + extraRidge) * x[i]
                                    : (extraRidge - coefficients.q[i]) * x[i] +
                                          coefficients.a[i] * delta *
                                              Utils<Scalar>::sign(x[i])));
            out.exactKktResidual = std::max(out.exactKktResidual, error);
            const bool nearZero = u <= out.branchTolerance;
            out.approximatelyZeroCoordinates += nearZero && x[i] != 0;
            out.kktResidual = std::max(
                out.kktResidual,
                nearZero ? std::max(Scalar(0), std::abs(gradient[i]) -
                                                   coefficients.a[i] * delta)
                         : error);
            const Scalar convexPenalty =
                u <= threshold ? Scalar(2) * coefficients.a[i] * delta * u
                               : coefficients.kappa[i] * x[i] * x[i] + rho;
            const Scalar coordinateGap = std::max(
                Scalar(0),
                convexPenalty +
                    std::max(Scalar(0),
                             v[i] * v[i] / coefficients.kappa[i] - rho) -
                    Scalar(2) * v[i] * x[i]);
            out.fenchelGap += coordinateGap;
            if (nearZero && x[i] != 0)
                out.nearZeroFenchelGap += coordinateGap;
        }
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
     * @return Nonnegative pointwise q derivative, with zero
     * threshold/zero-coordinate limits.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar>
    Vector<Scalar>
    curvatureSupergradient(const PathCoefficients<Scalar> &coefficients,
                           const Vector<Scalar> &x, Scalar beta, Scalar delta)
    {
        Vector<Scalar> result = Vector<Scalar>::Zero(x.size());
        for (Index i = 0; i < x.size(); ++i)
            if (std::abs(x[i]) <= coefficients.h[i] * delta)
                result[i] = std::max(Scalar(0),
                                     std::sqrt(beta) * delta * std::abs(x[i]) /
                                             std::sqrt(coefficients.kappa[i]) -
                                         x[i] * x[i]);
        return result;
    }
} // namespace l0l2::linearmodel::leastsquares
