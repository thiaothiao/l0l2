/**
 * @file
 * @brief Fixed-weight BCR projection geometry and coordinate descent regressor.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <stdexcept>
#include <utility>

#include <l0l2/leastsquares/cycliccoordinatedescent/generic.hpp>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Fixed-weight biconjugate relaxation coordinate updates.
     * @details Uses q_j=w_j*d_j and kappa_j=beta+q_j, with d_j computed
     * by rank-revealing projection onto the other feature columns. The penalty
     * is 2*delta*sqrt(beta*kappa_j)*abs(t)-q_j*t*t inside
     * tau_j=delta*sqrt(beta/kappa_j), and beta*(t*t+delta*delta) outside.
     * @see technicalreports/weighted_biconjugate_relaxation_results.pdf
     * @tparam ScalarType Floating-point coefficient and data type.
     */
    template <std::floating_point ScalarType>
    class WeightedBCRImplementation final
        : public ImplementationBase<ScalarType>
    {
      public:
        /** @brief Underlying base implementation type. */
        using Base = ImplementationBase<ScalarType>;
        /** @brief Floating-point scalar type. */
        using typename Base::Scalar;

        /** @brief Owned, immutable parameters; weights lie on the simplex.
         * @details Construction copies lvalue weights and moves rvalue weights.
         * beta must be positive; delta must be nonnegative.
         * @throws std::invalid_argument On invalid weights or scalar parameters.
         */
        struct Param final
        {
            /** @brief Construct validated weighted BCR parameters with owned simplex weights.
             * @param weightsInput Owned nonempty vector of finite, nonnegative weights summing to one.
             * @param deltaInput Finite, nonnegative BCR threshold.
             * @param betaInput Finite, strictly positive squared L2 penalty coefficient.
             * @param hasInterceptInput Whether the model includes an unpenalized intercept.
             * @param strategyInput Initialization or path traversal strategy.
             * @param toleranceInput Finite, positive stopping tolerance for coordinate changes.
             * @param maximumNumberOfIterationsInput Nonzero limit on solver iterations.
             * @param innerEpsilonInput Finite, positive tolerance for ridge initialization.
             * @param innerMaximumNumberOfIterationsInput Nonzero iteration limit for ridge initialization.
             */
            Param(Vector<Scalar> weightsInput, Scalar deltaInput = Scalar(0),
                  Scalar betaInput = Scalar(1), bool hasInterceptInput = false,
                  Strategy strategyInput = Strategy::SequentialFromZeroSolution,
                  Scalar toleranceInput = Scalar(1e-4),
                  unsigned int maximumNumberOfIterationsInput = 10000U,
                  Scalar innerEpsilonInput = Scalar(1e-6),
                  unsigned int innerMaximumNumberOfIterationsInput = 100000U)
                : weights{std::move(weightsInput)}, delta{deltaInput},
                  beta{betaInput}, hasIntercept{hasInterceptInput},
                  strategy{strategyInput}, tolerance{toleranceInput},
                  maximumNumberOfIterations{maximumNumberOfIterationsInput},
                  innerEpsilon{innerEpsilonInput},
                  innerMaximumNumberOfIterations{
                      innerMaximumNumberOfIterationsInput}
            {
                detail::validateControls(tolerance, maximumNumberOfIterations,
                    innerEpsilon, innerMaximumNumberOfIterations, strategy);
                if (!weights.size() || !weights.allFinite() ||
                    (weights.array() < Scalar(0)).any() ||
                    std::abs(weights.sum() - Scalar(1)) >
                        Scalar(100) * std::numeric_limits<Scalar>::epsilon() ||
                    !std::isfinite(delta) || delta < Scalar(0) ||
                    !std::isfinite(beta) || beta <= Scalar(0) ||
                    !std::isfinite(tolerance) || tolerance <= Scalar(0) ||
                    !std::isfinite(innerEpsilon) || innerEpsilon <= Scalar(0) ||
                    !maximumNumberOfIterations ||
                    !innerMaximumNumberOfIterations)
                    throw std::invalid_argument(
                        "invalid fixed-weight BCR parameters");
            }

            /** @brief Owned, validated simplex weights, one per feature. */
            const Vector<Scalar> weights;
            /** @brief Configured BCR threshold, or solver-specific path threshold. */
            const Scalar delta;
            /** @brief Positive squared L2 regularization coefficient. */
            const Scalar beta;
            /** @brief Whether an unpenalized intercept is fitted. */
            const bool hasIntercept;
            /** @brief Selected initialization or path traversal strategy. */
            const Strategy strategy;
            /** @brief Coordinate-change stopping tolerance. */
            const Scalar tolerance;
            /** @brief Maximum permitted outer solver iterations. */
            const unsigned int maximumNumberOfIterations;
            /** @brief Tolerance for iterative ridge initialization. */
            const Scalar innerEpsilon;
            /** @brief Iteration limit for ridge initialization. */
            const unsigned int innerMaximumNumberOfIterations;
        };

        /** @brief Store validated weights and penalty controls for preparation.
         * @param paramInput Validated parameters copied into this implementation.
         */
        explicit WeightedBCRImplementation(const Param &paramInput)
            : param{paramInput}
        {
        }
        using Base::stepIntercept;

        /** @brief Prepare per-coordinate curvature and threshold buffers.
         * @details Borrows the design unless intercept centering is needed.
         * Projection workspaces are reused across columns; zero-weight columns
         * need no projection. Rank-deficient and wide designs are supported.
         * @param matData Design matrix, samples by features.
         * @param vectData Target vector, unused by this preparation.
         */
        void prepare(const Matrix<Scalar> &matData, [[maybe_unused]] const Vector<Scalar> &vectData)
        {
            if (matData.cols() != param.weights.size() || !matData.rows() ||
                !matData.allFinite())
                throw std::invalid_argument("invalid weighted BCR design");
            Matrix<Scalar> centered;
            if (param.hasIntercept)
                centered = matData.rowwise() - matData.colwise().mean();
            const Matrix<Scalar> &a = param.hasIntercept ? centered : matData;
            const Index n = a.cols();
            q.resize(n);
            kappa.resize(n);
            threshold.resize(n);
            tau.resize(n);
            const Scalar rankTolerance =
                Scalar(10) * std::numeric_limits<Scalar>::epsilon() *
                Scalar(std::max(a.rows(), a.cols()));
            const Scalar rootBeta = std::sqrt(param.beta);
            Matrix<Scalar> others(a.rows(), n - 1);
            Vector<Scalar> residual(a.rows()), coefficients(n - 1);
            Eigen::ColPivHouseholderQR<Matrix<Scalar>> qr;
            for (Index j = 0; j < n; ++j)
            {
                residual = a.col(j);
                if (n > 1 && param.weights[j] > Scalar(0))
                {
                    if (j)
                        others.leftCols(j) = a.leftCols(j);
                    if (j + 1 < n)
                        others.rightCols(n - j - 1) = a.rightCols(n - j - 1);
                    qr.compute(others);
                    qr.setThreshold(rankTolerance);
                    coefficients = qr.solve(a.col(j));
                    residual.noalias() -= others * coefficients;
                }
                const Scalar z = a.col(j).squaredNorm();
                Scalar d = residual.squaredNorm();
                if (std::sqrt(d) <= rankTolerance * std::sqrt(z))
                    d = Scalar(0);
                d = std::clamp(d, Scalar(0), z);
                q[j] = param.weights[j] * d;
                kappa[j] = param.beta + q[j];
                const Scalar rootKappa = std::sqrt(kappa[j]);
                threshold[j] = param.delta * rootBeta * rootKappa;
                tau[j] = param.delta * (rootBeta / rootKappa);
            }
            if (!q.allFinite() || !kappa.allFinite() ||
                !threshold.allFinite() || !tau.allFinite())
                throw std::overflow_error("nonfinite weighted BCR curvatures");
        }

        /** @brief Minimize the penalized scalar coordinate subproblem.
         * @param zJ Squared norm of feature column j; must be positive for scalar updates.
         * @param uJ Partial-residual correlation a_j.transpose()*R + zJ*x_j.
         * @param j Zero-based feature index; unused by implementations with uniform penalties.
         * @return Updated coefficient for feature j.
         */
        Scalar stepJ(Scalar zJ, Scalar uJ, Index j) const
        {
            const Scalar magnitude = std::abs(uJ);
            // At zJ=q_j the inner problem is linear. Equality chooses zero
            // from the flat minimizer interval, never dividing by zero.
            if (magnitude <= threshold[j])
                return Scalar(0);
            const Scalar curvature = zJ - q[j];
            if (curvature < Scalar(0))
                throw std::runtime_error(
                    "negative weighted BCR coordinate curvature");
            if (curvature == Scalar(0))
                return uJ / (zJ + param.beta);
            if (magnitude >= (zJ + param.beta) * tau[j])
                return uJ / (zJ + param.beta);
            return (uJ - std::copysign(threshold[j], uJ)) / curvature;
        }

        /** @brief Compute the alternate update for a coordinate on the nonzero branch.
         * @param zJ Squared norm of feature column j; must be positive for scalar updates.
         * @param uJ Partial-residual correlation a_j.transpose()*R + zJ*x_j.
         * @param j Zero-based feature index; unused by implementations with uniform penalties.
         * @return Ridge coordinate update for BCR; zero for the unsupported Lasso/Elastic Net constrained branch.
         */
        Scalar otherJ(Scalar zJ, Scalar uJ, [[maybe_unused]] Index j) const
        {
            return uJ / (zJ + param.beta);
        }

        /** @brief Compute the model-specific normalized optimality certificate.
         * @param a Finite sample-by-feature design matrix.
         * @param b Finite target vector with one entry per sample.
         * @param states Must be empty; weighted BCR does not support coordinate constraints.
         * @param solution Coefficient vector, intercept, and available diagnostics to inspect.
         * @return Nonnegative normalized certificate; see the implementation for its normalization.
         * @throws std::runtime_error If an objective, result, or certificate is nonfinite.
         */
        Scalar computeDualityGap(const Matrix<Scalar> &a,
                                 const Vector<Scalar> &b,
                                 const CoordinateStates &states,
                                 const Solution<Scalar> &solution) const
        {
            if (states.size())
                throw std::invalid_argument(
                    "weighted BCR does not support coordinate constraints");
            Vector<Scalar> residual = a * solution.x - b;
            if (param.hasIntercept)
                residual.array() += solution.intercept;
            Scalar primal = residual.squaredNorm(), gap = Scalar(0);
            if (param.hasIntercept)
            {
                const Scalar mean = residual.mean();
                gap = Scalar(a.rows()) * mean * mean;
                residual.array() -= mean;
            }
            // C=A_c^T*A_c-diag(q) is PSD. Set v=c-C*x, so -2v is
            // in the domain of the quadratic part's conjugate. For
            // h_j=p_j+q_j*t^2, h_j^*(2v)=max(v^2/kappa_j-rho,0).
            // The sum of Fenchel gaps is a primal-dual certificate, even
            // though p_j itself need not be convex.
            const Vector<Scalar> v =
                -a.transpose() * residual + q.cwiseProduct(solution.x);
            const Scalar rho = param.beta * param.delta * param.delta;
            for (Index j = 0; j < solution.x.size(); ++j)
            {
                const Scalar x = solution.x[j], magnitude = std::abs(x);
                const Scalar h = magnitude <= tau[j]
                                     ? Scalar(2) * threshold[j] * magnitude
                                     : kappa[j] * x * x + rho;
                primal += h - q[j] * x * x;
                const Scalar conjugate =
                    std::max(Scalar(0), v[j] * (v[j] / kappa[j]) - rho);
                gap +=
                    std::max(Scalar(0), h + conjugate - Scalar(2) * v[j] * x);
            }
            if (!std::isfinite(primal) || !std::isfinite(gap))
                throw std::runtime_error(
                    "nonfinite weighted BCR objective or certificate");
            return gap / std::max(Scalar(1), std::abs(primal));
        }

        /** @brief Owned immutable implementation parameters. */
        const Param param;
        /** @brief Per-feature projected curvature w_j*d_j. */
        Vector<Scalar> q;
        /** @brief Per-feature curvature beta+q_j. */
        Vector<Scalar> kappa;
        /** @brief Per-feature soft threshold delta*sqrt(beta*kappa_j). */
        Vector<Scalar> threshold;
        /** @brief Per-feature penalty transition delta*sqrt(beta/kappa_j). */
        Vector<Scalar> tau;
    };

    /** @brief Cyclic coordinate descent for the fixed-weight BCR problem.
     * @details Uses the Param/fit/Solution interface of the other regressors.
     * Inputs are borrowed during fit and must not be modified concurrently.
     * Parallel strategy compares two initializations, with independent workspaces.
     * Concurrent fits require separate regressor instances.
     * @tparam ScalarType Floating-point coefficient and data type.
     */
    template <std::floating_point ScalarType>
    class WeightedBCRRegressor final
        : public CyclicCoordinateDescentDetails<
              WeightedBCRImplementation<ScalarType>>
    {
      public:
        /** @brief Concrete numerical implementation type. */
        using Implementation = WeightedBCRImplementation<ScalarType>;
        /** @brief Underlying base implementation type. */
        using Base = CyclicCoordinateDescentDetails<Implementation>;
        /** @brief Floating-point scalar type. */
        using Scalar = ScalarType;
        /** @brief Configuration type accepted by this solver. */
        using Param = typename Implementation::Param;
        /** @brief Construct WeightedBCRRegressor with owned configuration or result storage.
         * @param param Solver parameters copied into the constructed object.
         */
        explicit WeightedBCRRegressor(const Param &param) : Base{param} {}

        /** @brief Fit coefficients and an optional unpenalized intercept.
         * @param a Finite, nonempty design matrix with one column per weight.
         * @param b Finite target vector with one entry per row of a.
         * @return Coefficients, intercept, delta, loss gradient, and normalized
         * Fenchel gap. The gap is divided by max(1, abs(primal objective)).
         * @throws std::invalid_argument On invalid dimensions or nonfinite data.
         */
        Solution<Scalar> fit(const Matrix<Scalar> &a, const Vector<Scalar> &b)
        {
            if (a.cols() != this->m_Param.weights.size())
                throw std::invalid_argument(
                    "invalid weighted BCR weight dimensions");
            return Base::fit(a, b, CoordinateStates{});
        }
    };
} // namespace l0l2::linearmodel::leastsquares
