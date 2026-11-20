/** @file
 * @brief Numerical radial multipliers for projected and ridge curvatures.
 */
#pragma once

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <stdexcept>
#include <vector>

#include <l0l2/leastsquares/curvaturegeometry.hpp>
#include <l0l2/leastsquares/gramfree.hpp>

namespace l0l2::linearmodel::leastsquares
{
    namespace detail
    {
        /** @brief Check that a positive finite radial multiplier is
         * representable in the selected precision.
         * @param value Computed positive multiplier before scalar conversion.
         * @return Finite strictly positive scalar multiplier.
         * @throws std::overflow_error If conversion overflows or rounds to
         * zero.
         * @tparam Scalar Floating-point data type.
         */
        template <std::floating_point Scalar>
        Scalar checkedRadialMultiplier(long double value)
        {
            if (!std::isfinite(value) || value <= 0 ||
                value > static_cast<long double>(
                            std::numeric_limits<Scalar>::max()))
                throw std::overflow_error(
                    "radial multiplier is not representable");
            const Scalar result = static_cast<Scalar>(value);
            if (!std::isfinite(result) || result <= Scalar(0))
                throw std::overflow_error(
                    "radial multiplier is not representable");
            return result;
        }
    } // namespace detail

    /** @brief Estimate the maximum c>=0 with A^T*A-c*diag(d) positive
     * semidefinite, including singular designs.
     *
     * Uses the SVD range of A and the spectral norm of
     * Sigma_r^{-1}*V_r^T*diag(sqrt(d)), without forming A^T*A. A positive
     * direction outside that range has maximum zero. Rank decisions use the
     * projected-curvature relative threshold; near-cutoff singular values and
     * poorly conditioned retained ranges are reported as numerical uncertainty.
     * This floating-point frontier estimate is not a spectral certificate.
     * @param data Nonempty finite design, samples by features.
     * @param d Finite nonnegative direction, one entry per feature; usually
     * computeProjectedCurvature(data, withIntercept).
     * @param withIntercept Center features before computing the radial bound.
     * @return Numerical maximum, zero if no positive multiplier is feasible,
     * or positive infinity for an all-zero direction. Do not multiply infinity
     * by the zero vector; its endpoint is the zero vector.
     * @throws std::invalid_argument If dimensions or components are invalid.
     * @throws std::runtime_error If rank or spectral computation is unresolved.
     * @throws std::overflow_error If centering or a positive maximum is not
     * representable.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar>
    Scalar computeProjectedCMax(const Matrix<Scalar> &data,
                                const Vector<Scalar> &d,
                                bool withIntercept = false)
    {
        if (!data.rows() || !data.cols() || !data.allFinite() ||
            d.size() != data.cols() || !d.allFinite() || (d.array() < 0).any())
            throw std::invalid_argument("invalid projected radial inputs");
        if (d.isZero(Scalar(0)))
            return std::numeric_limits<Scalar>::infinity();
        Matrix<Scalar> centered;
        if (withIntercept)
        {
            centered = data.rowwise() - data.colwise().mean();
            if (!centered.allFinite())
                throw std::overflow_error("nonfinite centered radial design");
        }
        const Matrix<Scalar> &a = withIntercept ? centered : data;
        const Scalar dataScale = a.cwiseAbs().maxCoeff();
        if (dataScale == Scalar(0))
            return Scalar(0);
        Eigen::JacobiSVD<Matrix<Scalar>> svd(a / dataScale,
                                             Eigen::ComputeThinV);
        if (svd.info() != Eigen::Success || !svd.singularValues().allFinite())
            throw std::runtime_error("projected radial SVD failed");
        const Scalar rankTolerance = Scalar(10) *
                                     std::numeric_limits<Scalar>::epsilon() *
                                     Scalar(std::max(a.rows(), a.cols()));
        svd.setThreshold(rankTolerance);
        const Index rank = svd.rank();
        const auto &singular = svd.singularValues();
        const Scalar cutoff = rankTolerance * singular[0];
        for (Scalar value : singular)
            if (value > cutoff / Scalar(4) && value < Scalar(4) * cutoff)
                throw std::runtime_error("projected radial rank is uncertain");
        if (!rank)
            return Scalar(0);
        if (singular[rank - 1] <=
            Scalar(8) * std::sqrt(std::numeric_limits<Scalar>::epsilon()) *
                singular[0])
            throw std::runtime_error(
                "projected radial range is ill-conditioned");
        const auto range = svd.matrixV().leftCols(rank);
        std::vector<Index> active;
        for (Index i = 0; i < d.size(); ++i)
            if (d[i] > Scalar(0))
            {
                const Vector<Scalar> remainder =
                    Vector<Scalar>::Unit(a.cols(), i) -
                    range * range.row(i).transpose();
                if (remainder.stableNorm() > Scalar(8) * rankTolerance)
                    return Scalar(0);
                active.push_back(i);
            }
        Matrix<Scalar> normalized(rank, Index(active.size()));
        for (std::size_t j = 0; j < active.size(); ++j)
            normalized.col(Index(j)) =
                (range.row(active[j]).transpose().array() /
                 singular.head(rank).array()) *
                (std::sqrt(d[active[j]]) / dataScale);
        if (!normalized.allFinite())
            throw std::overflow_error("nonfinite projected radial matrix");
        const Scalar scale = normalized.cwiseAbs().maxCoeff();
        if (scale == Scalar(0))
            throw std::overflow_error("underflowed projected radial matrix");
        normalized /= scale;
        const Eigen::JacobiSVD<Matrix<Scalar>> spectral(normalized);
        if (spectral.info() != Eigen::Success ||
            !spectral.singularValues().allFinite() ||
            spectral.singularValues()[0] <= Scalar(0))
            throw std::runtime_error("projected radial spectral solve failed");
        const long double reciprocal =
            (1.L / static_cast<long double>(scale)) /
            static_cast<long double>(spectral.singularValues()[0]);
        return detail::checkedRadialMultiplier<Scalar>(reciprocal * reciprocal);
    }

    /** @brief Estimate max c>=0 with H-c*diag(eta) positive semidefinite,
     * reusing an existing LDLT of H.
     *
     * Computes 1/lambda_max(diag(sqrt(eta))*H^{-1}*diag(sqrt(eta)))
     * with a factorization solve and a symmetric eigensolver. No dense inverse
     * is formed. This is a numerical frontier estimate, not a certificate or
     * the conservative radial vertex used by DenseOTRPolytopeBuilder.
     * @param factor Computed finite nonempty positive-definite LDLT of H.
     * @param eta Finite nonnegative direction, one entry per coordinate;
     * usually computeRidgeCurvature(factor).
     * @return Finite positive maximum, or positive infinity for an all-zero
     * direction. The latter has zero endpoint, not infinity times zero.
     * @throws std::invalid_argument If the factorization or direction is
     * invalid.
     * @throws std::runtime_error If the factor or eigensolver solve fails.
     * @throws std::overflow_error If intermediate values or the maximum are
     * not representable.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar>
    Scalar computeRidgeCMax(const Eigen::LDLT<Matrix<Scalar>> &factor,
                            const Vector<Scalar> &eta)
    {
        const Index n = factor.rows();
        if (!n || factor.info() != Eigen::Success ||
            !factor.matrixLDLT().allFinite() ||
            (factor.vectorD().array() <= Scalar(0)).any() || eta.size() != n ||
            !eta.allFinite() || (eta.array() < 0).any())
            throw std::invalid_argument("invalid ridge radial inputs");
        if (eta.isZero(Scalar(0)))
            return std::numeric_limits<Scalar>::infinity();
        const Vector<Scalar> roots = eta.cwiseSqrt();
        const Matrix<Scalar> rhs = roots.asDiagonal();
        const Matrix<Scalar> solved = factor.solve(rhs);
        if (!solved.allFinite())
            throw std::runtime_error("ridge radial factorization solve failed");
        Matrix<Scalar> normalized = roots.asDiagonal() * solved;
        normalized =
            (Scalar(.5) * normalized + Scalar(.5) * normalized.transpose())
                .eval();
        if (!normalized.allFinite())
            throw std::overflow_error("nonfinite ridge radial matrix");
        const Scalar scale = normalized.cwiseAbs().maxCoeff();
        if (scale == Scalar(0))
            throw std::runtime_error("underflowed ridge radial matrix");
        normalized /= scale;
        const Eigen::SelfAdjointEigenSolver<Matrix<Scalar>> eigen(
            normalized, Eigen::EigenvaluesOnly);
        if (eigen.info() != Eigen::Success ||
            !eigen.eigenvalues().allFinite() ||
            eigen.eigenvalues()[n - 1] <= Scalar(0))
            throw std::runtime_error("ridge radial eigensolver failed");
        return detail::checkedRadialMultiplier<Scalar>(
            (1.L / static_cast<long double>(scale)) /
            static_cast<long double>(eigen.eigenvalues()[n - 1]));
    }

    /** @brief Estimate the ridge radial maximum from raw data and a supplied
     * eta direction.
     * @param data Nonempty finite design, samples by features.
     * @param eta Finite nonnegative direction matching the feature count.
     * @param beta Finite strictly positive construction ridge.
     * @param withIntercept Center features before forming H=A^T*A+beta*I.
     * @param avoidGram Use sample-space inertia bisection, without a feature
     * Gram or inverse matrix. Unresolved numerical inertia throws.
     * @return Numerical maximum for H-c*diag(eta)>=0, or positive infinity for
     * the zero direction. The default path uses a dense Gram matrix and a
     * single LDLT; avoidGram selects sample-space inertia instead.
     * @throws std::invalid_argument If inputs or the factorization are invalid.
     * @throws std::runtime_error If numerical solves fail.
     * @throws std::overflow_error If centering, H or the maximum is not finite
     * and representable.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar>
    Scalar computeRidgeCMax(const Matrix<Scalar> &data,
                            const Vector<Scalar> &eta, Scalar beta,
                            bool withIntercept = false, bool avoidGram = false)
    {
        if (!data.rows() || !data.cols() || !data.allFinite() ||
            eta.size() != data.cols() || !eta.allFinite() ||
            (eta.array() < 0).any() || !std::isfinite(beta) ||
            beta <= Scalar(0))
            throw std::invalid_argument("invalid ridge radial inputs");
        Matrix<Scalar> centered;
        if (withIntercept)
        {
            centered = data.rowwise() - data.colwise().mean();
            if (!centered.allFinite())
                throw std::overflow_error("nonfinite centered radial design");
        }
        const Matrix<Scalar> &a = withIntercept ? centered : data;
        if (avoidGram)
        {
            if (eta.isZero(Scalar(0)))
                return std::numeric_limits<Scalar>::infinity();
            Scalar upper = std::numeric_limits<Scalar>::infinity();
            for (Index j = 0; j < a.cols(); ++j)
                if (eta[j] > 0)
                    upper = std::min(upper,
                                     (a.col(j).squaredNorm() + beta) / eta[j]);
            if (!(upper > 0) || !std::isfinite(upper))
                throw std::overflow_error(
                    "invalid product ridge radial bracket");
            Scalar lower = 0;
            Vector<Scalar> diagonal(a.cols());
            for (unsigned step = 0; step < 128; ++step)
            {
                const Scalar middle = lower + (upper - lower) / Scalar(2);
                if (middle == lower || middle == upper)
                    break;
                diagonal.array() = beta - middle * eta.array();
                if (!diagonal.allFinite())
                    throw std::overflow_error(
                        "nonfinite product ridge radial shift");
                const auto evidence = detail::diagonalGramInertia(
                    a, diagonal, Scalar(0), Scalar(0));
                if (!evidence.resolved)
                    throw std::runtime_error(
                        "product ridge radial inertia unresolved");
                if (evidence.feasible)
                    lower = middle;
                else
                    upper = middle;
            }
            if (!(lower > 0))
                throw std::runtime_error(
                    "product ridge radial maximum unresolved");
            return lower;
        }
        // TODO find more efficient matrix products
        Matrix<Scalar> hessian = a.transpose() * a;
        hessian.diagonal().array() += beta;
        if (!hessian.allFinite())
            throw std::overflow_error("nonfinite ridge radial Hessian");
        const Eigen::LDLT<Matrix<Scalar>> factor(hessian);
        return computeRidgeCMax(factor, eta);
    }
} // namespace l0l2::linearmodel::leastsquares
