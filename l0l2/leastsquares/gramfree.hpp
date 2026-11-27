/** @file
 * @brief Sample-space inertia tests without a feature Gram matrix.
 */
#pragma once
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <concepts>
#include <l0l2/leastsquares/utils.hpp>
#include <limits>
#include <utility>
#include <vector>

namespace l0l2::linearmodel::leastsquares::detail
{
    /** @brief Worker-owned Gram columns for one immutable design.
     * @details Reset this cache before changing the design. Only the latest
     * active set is retained, with overlapping columns reused.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct GramColumns
    {
        std::vector<Index> active; ///< Cached original column indices.
        Matrix<Scalar> products;   ///< Design transpose times active columns.

        /** @brief Update the active set without recomputing retained columns.
         * @param data Fixed design for this cache's lifetime.
         * @param indices Valid distinct active column indices.
         * @return Cached Gram columns in the requested order.
         */
        const Matrix<Scalar> &update(const Matrix<Scalar> &data,
                                     const std::vector<Index> &indices)
        {
            const Index n = data.cols();
            if (active != indices || products.rows() != n)
            {
                Matrix<Scalar> next(n, Index(indices.size()));
                for (Index j = 0; j < Index(indices.size()); ++j)
                {
                    const Index i = indices[std::size_t(j)];
                    const auto found =
                        std::find(active.begin(), active.end(), i);
                    if (products.rows() == n && found != active.end())
                        next.col(j) =
                            products.col(Index(found - active.begin()));
                    else
                        next.col(j).noalias() = data.transpose() * data.col(i);
                }
                active = indices;
                products = std::move(next);
            }
            return products;
        }
    };

    /** @brief Compute the exact Gram Frobenius norm in bounded blocks.
     * @details Uses ||A^T A||_F = ||A A^T||_F on the smaller side.
     * Arithmetic remains quadratic in that dimension; workspace is linear
     * in it, with at most 32 product columns. No complete Gram is retained.
     * @param data Finite design, including empty or rank-deficient designs.
     * @return Frobenius norm of the feature Gram, up to roundoff.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    Scalar gramFrobeniusNorm(const Matrix<Scalar> &data)
    {
        const bool samples = data.rows() < data.cols();
        const Index size = std::min(data.rows(), data.cols());
        if (!size)
            return Scalar(0);
        // Rank at most one: the Gram Frobenius norm is ||A||_F squared.
        if (size == 1)
            return data.squaredNorm();
        // Even small problems are split, so no complete Gram is materialized.
        const Index width = std::min(Index(32), size / 2);
        Scalar norm = 0;
        Matrix<Scalar> block;
        for (Index first = 0; first < size; first += width)
        {
            const Index count = std::min(width, size - first);
            if (samples)
                block.noalias() =
                    data * data.middleRows(first, count).transpose();
            else
                block.noalias() =
                    data.transpose() * data.middleCols(first, count);
            norm = std::hypot(norm, block.stableNorm());
        }
        return norm;
    }

    /** @brief Numerical sample-space PSD evidence, never an exact certificate.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct GramInertia
    {
        bool resolved = false; ///< False for failed or nonfinite arithmetic.
        bool feasible =
            false; ///< Sample inertia accepts positive semidefiniteness.
        Scalar tolerance = 0; ///< Absolute tolerance in the sample-space test.
    };
    /** @brief Test A^T*A+diag(diagonal)>=0 through sample-space inertia.
     * @details Zero diagonal coordinates are eliminated by rank-aware QR.
     * For the remaining nonzero diagonal D and projected design B, Haynsworth
     * inertia reduces PSD to lambda_p(I+B*D^{-1}*B^T)<=0, where p counts
     * negative entries of D. Storage is O(samples^2+samples*zero_count),
     * plus linear feature-index storage, excluding the input; QR storage is
     * included and no feature Gram is assembled.
     * @param data Validated finite nonempty design.
     * @param diagonal Finite diagonal shift, one per column.
     * @param relativeTolerance Relative sample-space eigenvalue allowance.
     * @param absoluteTolerance Additive sample-space allowance.
     * @return Resolved feasibility and the actual sample-space tolerance.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    GramInertia<Scalar> diagonalGramInertia(const Matrix<Scalar> &data,
                                            const Vector<Scalar> &diagonal,
                                            Scalar relativeTolerance,
                                            Scalar absoluteTolerance)
    {
        GramInertia<Scalar> out;
        const Index negative = (diagonal.array() < Scalar(0)).count();
        if (!negative)
        {
            out.resolved = out.feasible = true;
            return out;
        }
        if (negative > data.rows())
        {
            out.resolved = true;
            return out;
        }
        std::vector<Index> zeros;
        for (Index j = 0; j < diagonal.size(); ++j)
            if (diagonal[j] == Scalar(0))
                zeros.push_back(j);
        Eigen::ColPivHouseholderQR<Matrix<Scalar>> qr;
        Index rank = 0;
        if (!zeros.empty())
        {
            // QR owns its factors; the indexed expression avoids a separate
            // gathered design followed by another copy into the decomposition.
            qr.compute(data(Eigen::placeholders::all, zeros));
            // Scale with the QR diagonal dimension, as in Eigen's rank
            // convention. A feature-count multiplier can exceed one for very
            // wide float designs and incorrectly discard every pivot.
            qr.setThreshold(Scalar(10) *
                            std::numeric_limits<Scalar>::epsilon() *
                            Scalar(std::min(data.rows(), Index(zeros.size()))));
            rank = qr.rank();
        }
        const Index rows = data.rows() - rank;
        if (negative > rows)
        {
            out.resolved = true;
            return out;
        }
        Matrix<Scalar> kernel = Matrix<Scalar>::Identity(rows, rows);
        Vector<Scalar> column(data.rows());
        for (Index j = 0; j < diagonal.size(); ++j)
        {
            if (diagonal[j] == Scalar(0))
                continue;
            if (rank)
                column =
                    qr.householderQ().setLength(rank).adjoint() * data.col(j);
            else
                column = data.col(j);
            const Scalar weight = Scalar(1) / diagonal[j];
            if (!std::isfinite(weight))
                return out;
            kernel.template selfadjointView<Eigen::Lower>().rankUpdate(
                column.tail(rows), weight);
        }
        if (!kernel.allFinite())
            return out;
        // A positive diagonal congruence preserves inertia. Equilibrating
        // prevents an almost-zero entry of D from making the eigenvalue
        // tolerance swamp an unrelated negative-curvature witness.
        Vector<Scalar> scales = Vector<Scalar>::Ones(rows);
        for (Index j = 0; j < rows; ++j)
            for (Index i = j; i < rows; ++i)
            {
                const Scalar magnitude = std::abs(kernel(i, j));
                scales[i] = std::max(scales[i], magnitude);
                scales[j] = std::max(scales[j], magnitude);
            }
        scales = scales.array().sqrt().matrix();
        for (Index j = 0; j < rows; ++j)
            for (Index i = j; i < rows; ++i)
                kernel(i, j) = (kernel(i, j) / scales[i]) / scales[j];
        out.tolerance = absoluteTolerance + relativeTolerance * Scalar(rows) *
                                                Scalar(2) * kernel.stableNorm();
        Eigen::SelfAdjointEigenSolver<Matrix<Scalar>> eigen(
            kernel, Eigen::EigenvaluesOnly);
        if (eigen.info() != Eigen::Success ||
            !eigen.eigenvalues().allFinite() || !std::isfinite(out.tolerance))
            return out;
        out.resolved = true;
        out.feasible = eigen.eigenvalues()[negative - 1] <= out.tolerance;
        return out;
    }
} // namespace l0l2::linearmodel::leastsquares::detail
