/** @file
 * @brief Coefficient adapters and static policies for BCRKSI/WBCRKSI paths.
 */
#pragma once
#include <l0l2/leastsquares/cycliccoordinatedescent/weightedbcr.hpp>
#include <stop_token>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Fixed construction coefficients, independent of extra ridge.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <std::floating_point Scalar> struct PathCoefficients
    {
        Vector<Scalar> q;     ///< Inner negative curvature.
        Vector<Scalar> kappa; ///< beta plus inner curvature.
        Vector<Scalar> a;     ///< Linear threshold coefficient.
        Vector<Scalar> h;     ///< Coordinate threshold scale.
    };

    /** @brief Original separable BCR coefficient adapter.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <std::floating_point Scalar> struct BCRKSIModel
    {
        /** @brief Construct the original BCR coefficients.
         * @param data Centered or original design used by the engine.
         * @param targets Corresponding targets.
         * @param beta Positive construction ridge coefficient.
         * @return Common fixed coefficient vectors.
         */
        PathCoefficients<Scalar>
        coefficients(const Matrix<Scalar> &data,
                     [[maybe_unused]] const Vector<Scalar> &targets,
                     Scalar beta) const
        {
            const Index n = data.cols();
            return {Vector<Scalar>::Zero(n), Vector<Scalar>::Constant(n, beta),
                    Vector<Scalar>::Constant(n, beta), Vector<Scalar>::Ones(n)};
        }
    };

    /** @brief Fixed-simplex-weight coefficient adapter, reusing WBCR
     * projections.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <std::floating_point Scalar> struct WBCRKSIModel
    {
        Vector<Scalar>
            omega; ///< Owned simplex weights; never optimized during a run.
        /** @brief Compute rank-aware weighted coefficients using the existing
         * routine.
         * @param data Centered or original design used by the engine.
         * @param targets Corresponding targets.
         * @param beta Positive construction ridge coefficient.
         * @return Validated weighted coefficients.
         */
        PathCoefficients<Scalar> coefficients(const Matrix<Scalar> &data,
                                              const Vector<Scalar> &targets,
                                              Scalar beta) const
        {
            using Impl = WeightedBCRImplementation<Scalar>;
            Impl impl(typename Impl::Param(omega, Scalar(1), beta));
            impl.prepare(data, targets);
            return {impl.q, impl.kappa, impl.threshold, impl.tau};
        }
    };

    /** @brief Syntactic coefficient-adapter contract.
     * @tparam Model Static model implementation.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <class Model, class Scalar>
    concept PathModel = std::floating_point<Scalar> &&
                        requires(const Model &model, const Matrix<Scalar> &data,
                                 const Vector<Scalar> &targets, Scalar beta) {
                            {
                                model.coefficients(data, targets, beta)
                            } -> std::same_as<PathCoefficients<Scalar>>;
                        };

    /** @brief Optional accepted representative-change policy. */
    enum class PathRelocation
    {
        Disabled,  ///< Return a partial path when fixed-anchor continuation
                   ///< fails.
        Exhaustive ///< Enumerate canonical sign/regime cells with an outgoing
                   ///< certificate.
    };
    /** @brief Search progress policy, separate from regime stopping. */
    enum class PathProgress
    {
        Fast,   ///< Local tracked continuation only.
        Hybrid, ///< Local continuation followed by configured canonical
                ///< relocation.
        CertifiedFullCell ///< Optimize each selected canonical cell to its
                          ///< directional extreme.
    };

    /** @brief Rank-revealing Eigen factorization strategy.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <std::floating_point Scalar> struct EigenPathFactorization
    {
        /** @brief Factor a signed dictionary from scratch.
         * @param matrix Signed dictionary matrix.
         * @param tolerance Relative numerical rank threshold.
         * @return Owned rank-revealing decomposition.
         */
        Eigen::FullPivLU<Matrix<Scalar>> factor(const Matrix<Scalar> &matrix,
                                                Scalar tolerance) const
        {
            Eigen::FullPivLU<Matrix<Scalar>> lu(matrix);
            lu.setThreshold(tolerance);
            return lu;
        }
    };
    /** @brief Syntactic factorization policy contract.
     * @tparam Policy Static numerical implementation.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <class Policy, class Scalar>
    concept PathFactorization = requires(
        const Policy &policy, const Matrix<Scalar> &matrix, Scalar tolerance) {
        {
            policy.factor(matrix, tolerance)
        } -> std::same_as<Eigen::FullPivLU<Matrix<Scalar>>>;
    };
} // namespace l0l2::linearmodel::leastsquares
