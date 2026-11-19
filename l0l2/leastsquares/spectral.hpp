/** @file
 * @brief Rescaled Gram iteration for numerical spectral-norm upper estimates.
 */
#pragma once
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <stdexcept>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Compute lambda_max(A^T*A), optionally through sigma_max(A)^2.
     * @param input Finite nonempty real design expression; center beforehand
     * if a centered spectrum is required.
     * @param avoidGram Use singular values only, without a feature Gram.
     * @return Numerical largest eigenvalue; not a conservative upper
     * certificate.
     * @throws std::invalid_argument For empty or nonfinite input.
     * @throws std::runtime_error For a failed spectral solve.
     * @throws std::overflow_error For an unrepresentable squared norm.
     * @tparam Derived Floating-point Eigen matrix expression.
     */
    template <class Derived>
        requires std::floating_point<typename Derived::Scalar>
    typename Derived::Scalar
    largestGramEigenvalue(const Eigen::MatrixBase<Derived> &input,
                          bool avoidGram = false)
    {
        using Scalar = typename Derived::Scalar;
        using Dense = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
        if (!input.rows() || !input.cols() || !input.allFinite())
            throw std::invalid_argument("invalid Gram spectrum input");
        Scalar result;
        if (avoidGram)
        {
            const Eigen::JacobiSVD<Dense> svd(input);
            if (svd.info() != Eigen::Success)
                throw std::runtime_error("Gram spectrum SVD failed");
            result = svd.singularValues()[0] * svd.singularValues()[0];
        }
        else
        {
            const Dense gram = input.transpose() * input;
            if (!gram.allFinite())
                throw std::overflow_error("nonfinite Gram spectrum matrix");
            const Eigen::SelfAdjointEigenSolver<Dense> eigen(
                gram, Eigen::EigenvaluesOnly);
            if (eigen.info() != Eigen::Success)
                throw std::runtime_error("Gram spectrum eigensolver failed");
            result = eigen.eigenvalues().tail(1)[0];
        }
        if (!std::isfinite(result))
            throw std::overflow_error("unrepresentable Gram spectrum");
        return result;
    }
    /** @brief Apply Algorithm 2 (Lip_dense), Delattre et al., ICML 2023,
     * page 5.
     *
     * After N Gram products the exact-arithmetic result is the Schatten
     * 2^(N+1)-norm, hence an upper bound on the spectral norm, decreasing to
     * it. For a PSD input this bounds the largest eigenvalue directly; for a
     * design A, square the result to bound lambda_max(A.transpose()*A).
     * Rescaling uses the norm BEFORE each product, accumulated logarithmically.
     * Wide inputs are transposed to keep the Gram matrix on the smaller side.
     * Dense products and storage are still required; this is not matrix-free.
     * A roundoff margin and upward final step are applied, but ordinary Eigen
     * products are not interval arithmetic: this is not a rigorous certificate.
     * @tparam Derived Real floating-point Eigen matrix expression.
     * @param input Nonempty finite matrix, not necessarily square or full rank.
     * @param iterations Number of Gram products in [0,64]; zero uses Frobenius.
     * @return Numerical upper estimate, or exactly zero for the zero matrix.
     * @throws std::invalid_argument If the input or iteration count is invalid.
     * @throws std::overflow_error If no finite upper estimate is representable.
     * @throws std::runtime_error If normalized iteration fails numerically.
     */
    template <class Derived>
        requires std::floating_point<typename Derived::Scalar>
    typename Derived::Scalar
    gramSpectralNormUpperBound(const Eigen::MatrixBase<Derived> &input,
                               unsigned iterations = 8)
    {
        using Scalar = typename Derived::Scalar;
        using Dense = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
        if (!input.rows() || !input.cols() || !input.allFinite() ||
            iterations > 64)
            throw std::invalid_argument("invalid Gram iteration inputs");
        const Scalar scale = input.cwiseAbs().maxCoeff();
        if (scale == 0)
            return 0;
        Dense current;
        if (input.cols() > input.rows())
            current = input.transpose() / scale;
        else
            current = input / scale;
        Dense product;
        long double logBound = 0;
        long double inversePower = 1;
        for (unsigned step = 0;; ++step)
        {
            const Scalar norm = current.stableNorm();
            if (!(norm > 0) || !std::isfinite(norm))
                throw std::runtime_error("Gram normalization failed");
            logBound += inversePower * std::log(static_cast<long double>(norm));
            if (step == iterations)
                break;
            current /= norm;
            product.noalias() = current.transpose() * current;
            current.swap(product);
            inversePower *= .5L;
        }
        // Numerical allowance, not an enclosure of every BLAS/libm operation.
        const long double margin =
            (32.L + 16.L * iterations) *
            std::numeric_limits<Scalar>::epsilon() *
            static_cast<long double>(std::max(input.rows(), input.cols()));
        // Keep the input scale outside the log, including on platforms where
        // long double is double: a small margin can vanish when added to
        // log(max).
        const long double value = static_cast<long double>(scale) *
                                  (std::exp(logBound) * (1 + margin));
        if (!std::isfinite(value) ||
            value >
                static_cast<long double>(std::numeric_limits<Scalar>::max()))
            throw std::overflow_error(
                "Gram upper estimate is not representable");
        const Scalar upper =
            std::nextafter(static_cast<Scalar>(value),
                           std::numeric_limits<Scalar>::infinity());
        if (!std::isfinite(upper))
            throw std::overflow_error(
                "Gram upper estimate is not representable");
        return upper;
    }
} // namespace l0l2::linearmodel::leastsquares
