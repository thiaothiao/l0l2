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
    // Section 3 of
    // technicalreports/weighted_biconjugate_relaxation_results.pdf. B_w =
    // ||Ax-b||^2 + sum p_j(x_j), with q_j=w_j*d_j, kappa_j=beta+q_j,
    // p_j(t)=2*delta*sqrt(beta*kappa_j)*|t|-q_j*t^2 inside
    // tau_j=delta*sqrt(beta/kappa_j), and beta*(t^2+delta^2) outside.
    template <std::floating_point ScalarType>
    class WeightedBCRImplementation final
        : public ImplementationBase<ScalarType>
    {
      public:
        using Base = ImplementationBase<ScalarType>;
        using typename Base::Scalar;

        struct Param final
        {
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

            const Vector<Scalar> weights;
            const Scalar delta, beta;
            const bool hasIntercept;
            const Strategy strategy;
            const Scalar tolerance;
            const unsigned int maximumNumberOfIterations;
            const Scalar innerEpsilon;
            const unsigned int innerMaximumNumberOfIterations;
        };

        explicit WeightedBCRImplementation(const Param &paramInput)
            : param{paramInput}
        {
        }
        using Base::stepIntercept;

        // Rank-revealing projection, including rank-deficient and wide designs.
        // With an unpenalized intercept the constant column must also be
        // projected out; centering before projecting the other features does
        // so.
        void prepare(const Matrix<Scalar> &matData, [[maybe_unused]] const Vector<Scalar> &vectData)
        {
            if (matData.cols() != param.weights.size() || !matData.rows() ||
                !matData.allFinite())
                throw std::invalid_argument("invalid weighted BCR design");
            Matrix<Scalar> a = matData;
            if (param.hasIntercept)
                a.rowwise() -= a.colwise().mean().eval();
            const Index n = a.cols();
            q.resize(n);
            kappa.resize(n);
            threshold.resize(n);
            tau.resize(n);
            const Scalar rankTolerance =
                Scalar(10) * std::numeric_limits<Scalar>::epsilon() *
                Scalar(std::max(a.rows(), a.cols()));
            for (Index j = 0; j < n; ++j)
            {
                Vector<Scalar> residual = a.col(j);
                if (n > 1)
                {
                    Matrix<Scalar> others(a.rows(), n - 1);
                    if (j)
                        others.leftCols(j) = a.leftCols(j);
                    if (j + 1 < n)
                        others.rightCols(n - j - 1) = a.rightCols(n - j - 1);
                    Eigen::ColPivHouseholderQR<Matrix<Scalar>> qr(others);
                    qr.setThreshold(rankTolerance);
                    const Vector<Scalar> coefficients = qr.solve(a.col(j));
                    residual -= others * coefficients;
                }
                const Scalar z = a.col(j).squaredNorm();
                Scalar d = residual.squaredNorm();
                if (residual.norm() <= rankTolerance * a.col(j).norm())
                    d = Scalar(0);
                d = std::clamp(d, Scalar(0), z);
                q[j] = param.weights[j] * d;
                kappa[j] = param.beta + q[j];
                const Scalar rootBeta = std::sqrt(param.beta),
                             rootKappa = std::sqrt(kappa[j]);
                threshold[j] = param.delta * rootBeta * rootKappa;
                tau[j] = param.delta * (rootBeta / rootKappa);
            }
            if (!q.allFinite() || !kappa.allFinite() ||
                !threshold.allFinite() || !tau.allFinite())
                throw std::overflow_error("nonfinite weighted BCR curvatures");
        }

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

        Scalar otherJ(Scalar zJ, Scalar uJ, [[maybe_unused]] Index j) const
        {
            return uJ / (zJ + param.beta);
        }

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

        const Param param;
        Vector<Scalar> q, kappa, threshold, tau;
    };

    // Same Param/fit/Solution pattern as L0L2Regressor. The wrapper validates
    // inputs before initialization and fills delta and the loss gradient.
    template <std::floating_point ScalarType>
    class WeightedBCRRegressor final
        : public CyclicCoordinateDescentDetails<
              WeightedBCRImplementation<ScalarType>>
    {
      public:
        using Implementation = WeightedBCRImplementation<ScalarType>;
        using Base = CyclicCoordinateDescentDetails<Implementation>;
        using Scalar = ScalarType;
        using Param = typename Implementation::Param;
        explicit WeightedBCRRegressor(const Param &param) : Base{param} {}

        Solution<Scalar> fit(const Matrix<Scalar> &a, const Vector<Scalar> &b)
        {
            if (!a.rows() || a.rows() != b.size() ||
                a.cols() != this->m_Param.weights.size() || !a.allFinite() ||
                !b.allFinite())
                throw std::invalid_argument(
                    "invalid weighted BCR data or weight dimensions");
            auto solution = Base::fit(a, b, CoordinateStates{});
            solution.delta = this->m_Param.delta;
            Vector<Scalar> residual = a * solution.x - b;
            if (this->m_Param.hasIntercept)
                residual.array() += solution.intercept;
            solution.grad = a.transpose() * residual;
            return solution;
        }
    };
} // namespace l0l2::linearmodel::leastsquares
