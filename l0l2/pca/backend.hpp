/** @file
 * @brief Tagged SPCA inputs, validated loss geometry and orthogonal block
 * strategies.
 */
#pragma once
#include <chrono>
#include <l0l2/leastsquares/curvature.hpp>

namespace l0l2::linearmodel
{
    /** @brief Raw observations, explicitly scaled after optional centering.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCARawData
    {
        const Matrix<Scalar> &matrix; ///< Samples by features.
        Scalar lossScale = 1; ///< Multiplier of squared reconstruction loss.
        bool center = true; ///< Center once, retaining original feature means.
    };
    /** @brief Supplied Gram/covariance, never treated as an ordinary design.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCAGramData
    {
        const Matrix<Scalar> &matrix; ///< Symmetric PSD feature geometry.
        Scalar lossScale =
            1; ///< Explicit multiplier, including any covariance convention.
    };
    /** @brief Supplied factor C with Q=C' C, without centering.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCAFactorData
    {
        const Matrix<Scalar> &matrix; ///< Factor of feature geometry.
        Scalar lossScale = 1;         ///< Explicit squared-loss multiplier.
    };
    /** @brief Provenance of effective SPCA loss geometry. */
    enum class SPCAInputKind
    {
        Raw,   ///< Raw centered or uncentered samples.
        Gram,  ///< Supplied covariance/Gram matrix.
        Factor ///< Supplied factor, without centering.
    };
    /** @brief Numerical PSD acceptance and optional tolerance-level repair.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCAPSDPolicy
    {
        Scalar tolerance =
            Scalar(1e-10); ///< Relative symmetry/eigenvalue allowance.
        bool repair =
            true; ///< Symmetrize and clip only within the declared tolerance.
    };
    /** @brief Immutable effective geometry, shared across component workspaces.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCABackend
    {
        Matrix<Scalar> design; ///< Effective scaled design or PSD factor; never
                               ///< Q used as design.
        Matrix<Scalar> gram;   ///< Effective Q, matching design' design.
        Vector<Scalar>
            means; ///< Original raw feature means, zero for factor/Gram inputs.
        Scalar trace = 0;      ///< Trace of effective Q.
        Scalar lossScale = 1;  ///< Explicit input loss scale.
        Scalar repairNorm = 0; ///< Difference from supplied scaled Gram after
                               ///< tolerance-level repair.
        SPCAInputKind inputKind = SPCAInputKind::Raw; ///< Input interpretation.
        std::uint64_t identity =
            0; ///< Fixed effective geometry and scaling identity.
        double setupSeconds = 0; ///< Backend preparation wall time.
        /** @brief Compute effective Q times a matrix.
         * @param value Feature-space columns.
         * @return Geometry product.
         */
        Matrix<Scalar> multiply(const Matrix<Scalar> &value) const
        {
            return gram * value;
        }
        /** @brief Finalize immutable geometry and its identity.
         * @return This backend for fluent construction.
         */
        SPCABackend &finalize()
        {
            // TODO find more efficient matrix products
            gram = design.transpose() * design;
            trace = gram.trace();
            if (!design.allFinite() || !gram.allFinite() ||
                !std::isfinite(trace))
                throw std::runtime_error("nonfinite SPCA geometry");
            identity = leastsquares::curvatureIdentity<Scalar>(
                1469598103934665603ULL, lossScale);
            for (Scalar v : gram.reshaped())
                identity = leastsquares::curvatureIdentity(identity, v);
            return *this;
        }
    };
    /** @brief Validate a finite nonempty scaled matrix.
     * @param matrix Input matrix.
     * @param scale Strictly positive loss scale.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    void validateSPCAInput(const Matrix<Scalar> &matrix, Scalar scale)
    {
        if (!matrix.rows() || !matrix.cols() || !matrix.allFinite() ||
            !std::isfinite(scale) || scale <= 0)
            throw std::invalid_argument("invalid SPCA input");
    }
    /** @brief Prepare raw-data geometry, centering exactly once.
     * @param input Tagged raw observations.
     * @param policy Unused PSD policy; the raw factor already defines PSD
     * geometry.
     * @return Owned effective backend with original feature means.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    SPCABackend<Scalar>
    makeSPCABackend(SPCARawData<Scalar> input,
                    [[maybe_unused]] SPCAPSDPolicy<Scalar> policy = {})
    {
        const auto start = std::chrono::steady_clock::now();
        validateSPCAInput(input.matrix, input.lossScale);
        SPCABackend<Scalar> out;
        out.design = input.matrix;
        out.lossScale = input.lossScale;
        out.means = Vector<Scalar>::Zero(input.matrix.cols());
        if (input.center)
        {
            out.means = input.matrix.colwise().mean();
            out.design.rowwise() -= out.means.transpose();
        }
        out.design *= std::sqrt(input.lossScale);
        out.finalize();
        out.setupSeconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - start)
                               .count();
        return out;
    }
    /** @brief Prepare an uncentered supplied factor.
     * @param input Tagged factor of Q.
     * @param policy Unused PSD policy; the supplied factor defines PSD
     * geometry.
     * @return Owned effective backend.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    SPCABackend<Scalar>
    makeSPCABackend(SPCAFactorData<Scalar> input,
                    [[maybe_unused]] SPCAPSDPolicy<Scalar> policy = {})
    {
        auto out = makeSPCABackend(
            SPCARawData<Scalar>{input.matrix, input.lossScale, false});
        out.inputKind = SPCAInputKind::Factor;
        return out;
    }
    /** @brief Validate and factor a supplied Gram/covariance instead of
     * regressing on Q.
     * @param input Tagged PSD feature geometry.
     * @param policy Numerical symmetry/PSD checks and tolerance-level repairs.
     * @return Backend with C' C equal to effective repaired Q.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    SPCABackend<Scalar> makeSPCABackend(SPCAGramData<Scalar> input,
                                        SPCAPSDPolicy<Scalar> policy = {})
    {
        const auto start = std::chrono::steady_clock::now();
        validateSPCAInput(input.matrix, input.lossScale);
        if (input.matrix.rows() != input.matrix.cols() ||
            !std::isfinite(policy.tolerance) || policy.tolerance < 0)
            throw std::invalid_argument("invalid SPCA Gram policy/dimensions");
        const Matrix<Scalar> supplied = input.lossScale * input.matrix;
        const Scalar tolerance =
            policy.tolerance * std::max(Scalar(1), supplied.stableNorm());
        const Scalar asymmetry = (supplied - supplied.transpose()).stableNorm();
        if (!supplied.allFinite() || asymmetry > tolerance ||
            (!policy.repair && asymmetry != 0))
            throw std::invalid_argument("SPCA Gram is not symmetric");
        const Matrix<Scalar> symmetric =
            (supplied * Scalar(.5) + supplied.transpose() * Scalar(.5)).eval();
        Eigen::SelfAdjointEigenSolver<Matrix<Scalar>> eigen(symmetric);
        if (eigen.info() != Eigen::Success ||
            eigen.eigenvalues().minCoeff() < -tolerance ||
            (!policy.repair && eigen.eigenvalues().minCoeff() < 0))
            throw std::invalid_argument("SPCA Gram is not PSD");
        SPCABackend<Scalar> out;
        out.inputKind = SPCAInputKind::Gram;
        out.lossScale = input.lossScale;
        out.means = Vector<Scalar>::Zero(supplied.cols());
        out.design = eigen.eigenvalues()
                         .cwiseMax(Scalar(0))
                         .array()
                         .sqrt()
                         .matrix()
                         .asDiagonal() *
                     eigen.eigenvectors().transpose();
        out.finalize();
        out.repairNorm = (out.gram - supplied).stableNorm();
        out.setupSeconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - start)
                               .count();
        return out;
    }
    /** @brief Numerical orthogonal block solve output.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCAOrthogonalResult
    {
        Matrix<Scalar> directions; ///< Orthonormal reconstruction directions U.
        Index rank = 0; ///< Numerical rank of QB under the stated threshold.
        Scalar orthogonality = 0; ///< Norm of U' U-I.
        Scalar traceMaximum = 0;  ///< Sum of singular values of QB.
    };
    /** @brief Thin-SVD Procrustes with deterministic zero-product preservation.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCASVDUpdate
    {
        /** @brief Maximize trace(U' product), retaining a valid previous U when
         * the product is zero.
         * @param product QB, formed once for all components.
         * @param previous Previous orthonormal U.
         * @param tolerance Relative numerical rank threshold.
         * @return Orthonormal block optimum with rank diagnostics.
         */
        SPCAOrthogonalResult<Scalar> solve(const Matrix<Scalar> &product,
                                           const Matrix<Scalar> &previous,
                                           Scalar tolerance) const
        {
            SPCAOrthogonalResult<Scalar> out;
            if (product.isZero(Scalar(0)))
                out.directions = previous;
            else
            {
                Eigen::JacobiSVD<Matrix<Scalar>> svd(
                    product, Eigen::ComputeThinU | Eigen::ComputeThinV);
                // TODO find more efficient matrix products
                out.directions = svd.matrixU() * svd.matrixV().transpose();
                out.traceMaximum = svd.singularValues().sum();
                out.rank = (svd.singularValues().array() >
                            tolerance * svd.singularValues()[0])
                               .count();
            }
            // TODO find more efficient matrix products
            out.orthogonality =
                (out.directions.transpose() * out.directions -
                 Matrix<Scalar>::Identity(product.cols(), product.cols()))
                    .stableNorm();
            return out;
        }
    };
    /** @brief Alternative Gram-eigen polar update with explicit null-space
     * completion.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCAPolarUpdate
    {
        /** @brief Compute a polar optimum and complete missing left directions
         * with canonical vectors.
         * @param product QB for all components.
         * @param previous Previous orthonormal U, preserved for an all-zero
         * product.
         * @param tolerance Relative numerical rank threshold.
         * @return Orthogonal polar factor and numerical rank.
         */
        SPCAOrthogonalResult<Scalar> solve(const Matrix<Scalar> &product,
                                           const Matrix<Scalar> &previous,
                                           Scalar tolerance) const
        {
            if (product.isZero(Scalar(0)))
                return SPCASVDUpdate<Scalar>{}.solve(product, previous,
                                                     tolerance);
            const Matrix<Scalar> gram = product.transpose() * product;
            Eigen::SelfAdjointEigenSolver<Matrix<Scalar>> eigen(gram);
            if (eigen.info() != Eigen::Success)
                throw std::runtime_error("SPCA polar eigensolve failed");
            const Index k = product.cols();
            Matrix<Scalar> left(product.rows(), k), right(k, k);
            SPCAOrthogonalResult<Scalar> out;
            const Scalar threshold =
                std::max(tolerance * tolerance,
                         Scalar(128) * std::numeric_limits<Scalar>::epsilon()) *
                eigen.eigenvalues().maxCoeff();
            for (Index j = 0; j < k; ++j)
            {
                right.col(j) = eigen.eigenvectors().col(k - 1 - j);
                Vector<Scalar> v;
                const Scalar value = eigen.eigenvalues()[k - 1 - j];
                if (value > threshold)
                {
                    v = product * right.col(j);
                    ++out.rank;
                    out.traceMaximum += std::sqrt(value);
                }
                else
                {
                    for (Index i = 0; i < product.rows(); ++i)
                    {
                        v = Vector<Scalar>::Unit(product.rows(), i);
                        for (int pass = 0; pass < 2; ++pass)
                            if (j)
                                v.noalias() -=
                                    left.leftCols(j) *
                                    (left.leftCols(j).transpose() * v);
                        if (v.norm() > Scalar(.1))
                            break;
                    }
                }
                for (int pass = 0; pass < 2; ++pass)
                    if (j)
                        v.noalias() -= left.leftCols(j) *
                                       (left.leftCols(j).transpose() * v);
                if (v.norm() <=
                    Scalar(64) * std::numeric_limits<Scalar>::epsilon())
                    throw std::runtime_error("SPCA polar completion failed");
                left.col(j) = v.normalized();
            }
            // TODO find more efficient matrix products
            out.directions = left * right.transpose();
            out.orthogonality = (out.directions.transpose() * out.directions -
                                 Matrix<Scalar>::Identity(k, k))
                                    .stableNorm();
            return out;
        }
    };
    /** @brief Orthogonal-block strategy capability.
     * @tparam Policy SVD, polar or external update.
     * @tparam Scalar Floating-point type.
     */
    template <class Policy, class Scalar>
    concept OrthogonalUpdate = requires(
        const Policy &policy, const Matrix<Scalar> &value, Scalar tolerance) {
        {
            policy.solve(value, value, tolerance)
        } -> std::same_as<SPCAOrthogonalResult<Scalar>>;
    };
    /** @brief Leading Gram eigenspace initialization, supporting k up to n even
     * for wide raw data.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct SPCALeadingInitialization
    {
        /** @brief Initialize U with deterministic eigenvector signs.
         * @param backend Effective PSD geometry.
         * @param components Component count in [1,n].
         * @return Orthonormal leading eigenspace directions.
         */
        Matrix<Scalar> initialize(const SPCABackend<Scalar> &backend,
                                  Index components) const
        {
            Eigen::SelfAdjointEigenSolver<Matrix<Scalar>> eigen(backend.gram);
            if (eigen.info() != Eigen::Success)
                throw std::runtime_error("SPCA initialization failed");
            Matrix<Scalar> U(backend.gram.rows(), components);
            for (Index j = 0; j < components; ++j)
            {
                U.col(j) = eigen.eigenvectors().col(U.rows() - 1 - j);
                Index index;
                U.col(j).cwiseAbs().maxCoeff(&index);
                if (U(index, j) < 0)
                    U.col(j) *= -1;
            }
            return U;
        }
    };
} // namespace l0l2::linearmodel
