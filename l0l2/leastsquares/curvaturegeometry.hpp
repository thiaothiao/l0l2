/** @file
 * @brief Shared projected and ridge coordinate-curvature geometry.
 */
#pragma once
#include <Eigen/SVD>

#include <l0l2/leastsquares/utils.hpp>

namespace l0l2::linearmodel::leastsquares
{
    namespace detail
    {
        /** @brief Compute leave-one-column-out residual norms with reusable QR
         * storage and the WBCR numerical rank policy.
         * @param data Finite nonempty design, already centered if required.
         * @param weights Optional feature weights; zero weights skip projection
         * and produce zero entries. The caller validates their dimensions.
         * @return Owned unweighted projected curvatures for requested columns.
         * @tparam Scalar Floating-point data type.
         */
        template <std::floating_point Scalar>
        Vector<Scalar>
        projectedCurvature(const Matrix<Scalar> &data,
                           const Vector<Scalar> *weights = nullptr)
        {
            const Index n = data.cols();
            const Scalar rankTolerance =
                Scalar(10) * std::numeric_limits<Scalar>::epsilon() *
                Scalar(std::max(data.rows(), n));
            const Vector<Scalar> norms =
                data.colwise().squaredNorm().transpose();
            if (!norms.allFinite())
                throw std::overflow_error(
                    "nonfinite projected curvature norms");
            Matrix<Scalar> others(data.rows(), n - 1);
            Vector<Scalar> result = Vector<Scalar>::Zero(n);
            Vector<Scalar> residual(data.rows());
            Eigen::ColPivHouseholderQR<Matrix<Scalar>> qr;
            for (Index j = 0; j < n; ++j)
            {
                if (weights && (*weights)[j] == Scalar(0))
                    continue;
                residual = data.col(j);
                if (n > 1)
                {
                    if (j)
                        others.leftCols(j) = data.leftCols(j);
                    if (j + 1 < n)
                        others.rightCols(n - j - 1) = data.rightCols(n - j - 1);
                    qr.compute(others);
                    qr.setThreshold(rankTolerance);
                    const Index rank = qr.rank();
                    if (rank > 0)
                    {
                        // qr.solve() can use more pivots than rank(). Project
                        // using only the orthogonal factors selected by the
                        // numerical rank, without solving for coefficients.
                        residual = qr.householderQ().setLength(rank).adjoint() *
                                   data.col(j);
                        residual.head(rank).setZero();
                    }
                }
                Scalar value = residual.squaredNorm();
                if (!std::isfinite(value))
                    throw std::overflow_error("nonfinite projected curvature");
                if (std::sqrt(value) <= rankTolerance * std::sqrt(norms[j]))
                    value = Scalar(0);
                result[j] = std::clamp(value, Scalar(0), norms[j]);
            }
            return result;
        }
    } // namespace detail

    /** @brief Compute d_i=||(I-P_{A_{-i}})a_i||^2 without assembling A^T*A.
     *
     * Uses the weighted-BCR rank-revealing QR policy: relative threshold
     * 10*epsilon*max(rows,cols), residual snapping at the same relative scale,
     * and clamping to [0,||a_i||^2]. Dependent, zero and wide designs are
     * supported. This is numerical geometry, not an exact rank certificate.
     * @param data Nonempty finite design, samples by features.
     * @param withIntercept Center each feature before projection.
     * @return Owned nonnegative d vector, one entry per feature.
     * @throws std::invalid_argument If the design is empty or nonfinite.
     * @throws std::overflow_error If centering or squared norms are nonfinite.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar>
    Vector<Scalar> computeProjectedCurvature(const Matrix<Scalar> &data,
                                             bool withIntercept = false)
    {
        if (!data.rows() || !data.cols() || !data.allFinite())
            throw std::invalid_argument("invalid projected curvature design");
        if (!withIntercept)
            return detail::projectedCurvature(data);
        const Matrix<Scalar> centered = data.rowwise() - data.colwise().mean();
        if (!centered.allFinite())
            throw std::overflow_error("nonfinite centered curvature design");
        return detail::projectedCurvature(centered);
    }

    /** @brief Compute eta_i=1/(H^{-1})_ii using an existing LDLT factorization.
     *
     * Reuses the factorization and vector solve storage without forming a dense
     * inverse. Positive definiteness and finite solves are checked numerically;
     * no conservative rounding or spectral certificate is implied. In
     * particular, eta is a vector of coordinate intercepts, not generally a
     * simultaneously feasible total curvature.
     * @param factor Computed nonempty finite positive-definite LDLT of H.
     * @return Owned positive eta vector, one entry per coordinate.
     * @throws std::invalid_argument If the factorization is empty, failed,
     * nonfinite or not positive definite.
     * @throws std::runtime_error If an inverse-diagonal solve fails.
     * @throws std::overflow_error If eta cannot be represented finitely.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar>
    Vector<Scalar>
    computeRidgeCurvature(const Eigen::LDLT<Matrix<Scalar>> &factor)
    {
        const Index n = factor.rows();
        if (!n || factor.info() != Eigen::Success ||
            !factor.matrixLDLT().allFinite() ||
            (factor.vectorD().array() <= Scalar(0)).any())
            throw std::invalid_argument(
                "ridge curvature requires a finite positive-definite LDLT");
        Vector<Scalar> eta(n), rhs = Vector<Scalar>::Zero(n), column(n);
        for (Index i = 0; i < n; ++i)
        {
            rhs[i] = Scalar(1);
            column = factor.solve(rhs);
            rhs[i] = Scalar(0);
            if (!column.allFinite() || column[i] <= Scalar(0))
                throw std::runtime_error(
                    "ridge curvature diagonal solve failed");
            eta[i] = Scalar(1) / column[i];
        }
        if (!eta.allFinite() || (eta.array() <= Scalar(0)).any())
            throw std::overflow_error("unrepresentable ridge curvature");
        return eta;
    }

    /** @brief Compute eta_i=1/((A^T*A+beta*I)^{-1})_ii for full OTR geometry.
     *
     * By default builds one dense Gram matrix and reuses its LDLT for all
     * coordinate solves. Use the factorization overload if H is already
     * available. The result is a numerical estimate; the OTR polytope builder
     * separately computes conservative intercepts with solve-error allowances.
     * @param data Nonempty finite design, samples by features.
     * @param beta Finite strictly positive construction ridge.
     * @param withIntercept Center each feature before constructing H.
     * @param avoidGram Use thin SVD and the ridge spectral identity instead of
     * a feature Gram matrix; workspace is O(min(samples,features)*features).
     * @return Owned positive coordinate-intercept vector eta.
     * @throws std::invalid_argument If data, beta or the computed factorization
     * are invalid.
     * @throws std::overflow_error If centering, H or eta is nonfinite.
     * @throws std::runtime_error If an inverse-diagonal solve fails.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar>
    Vector<Scalar>
    computeRidgeCurvature(const Matrix<Scalar> &data, Scalar beta,
                          bool withIntercept = false, bool avoidGram = false)
    {
        if (!data.rows() || !data.cols() || !data.allFinite() ||
            !std::isfinite(beta) || beta <= Scalar(0))
            throw std::invalid_argument("invalid ridge curvature inputs");
        Matrix<Scalar> centered;
        if (withIntercept)
        {
            centered = data.rowwise() - data.colwise().mean();
            if (!centered.allFinite())
                throw std::overflow_error(
                    "nonfinite centered curvature design");
        }
        const Matrix<Scalar> &a = withIntercept ? centered : data;
        if (avoidGram)
        {
            const Eigen::JacobiSVD<Matrix<Scalar>> svd(a, Eigen::ComputeThinV);
            if (svd.info() != Eigen::Success ||
                !svd.singularValues().allFinite())
                throw std::runtime_error("ridge curvature SVD failed");
            Vector<Scalar> eta(a.cols());
            const auto &values = svd.singularValues();
            const auto &vectors = svd.matrixV();
            for (Index i = 0; i < a.cols(); ++i)
            {
                long double inverse = 0, mass = 0;
                for (Index j = 0; j < values.size(); ++j)
                {
                    const long double v = vectors(i, j), s = values[j];
                    mass += v * v;
                    inverse += v * v / (static_cast<long double>(beta) + s * s);
                }
                if (a.cols() > values.size())
                    inverse += std::max(0.L, 1.L - mass) /
                               static_cast<long double>(beta);
                if (!(inverse > 0) || !std::isfinite(inverse))
                    throw std::runtime_error(
                        "ridge SVD inverse diagonal failed");
                eta[i] = static_cast<Scalar>(1.L / inverse);
            }
            if (!eta.allFinite() || (eta.array() <= 0).any())
                throw std::overflow_error(
                    "unrepresentable ridge SVD curvature");
            return eta;
        }
        // TODO find more efficient matrix products
        Matrix<Scalar> hessian = a.transpose() * a;
        hessian.diagonal().array() += beta;
        if (!hessian.allFinite())
            throw std::overflow_error("nonfinite ridge curvature Hessian");
        const Eigen::LDLT<Matrix<Scalar>> factor(hessian);
        return computeRidgeCurvature(factor);
    }
} // namespace l0l2::linearmodel::leastsquares
