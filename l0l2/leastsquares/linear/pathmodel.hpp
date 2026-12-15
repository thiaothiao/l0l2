/** @file
 * @brief Coefficient adapters and static policies for BCRKSI/WBCRKSI paths.
 */
#pragma once
#include <cstdint>
#include <l0l2/leastsquares/curvature.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/weightedbcr.hpp>
#include <stop_token>
#include <vector>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief One-byte continuation row-form code; valid values depend on
     * the consuming solver (native BCRNEW uses 0 through 8).
     */
    using RegimeCode = std::uint8_t;
    /** @brief Contiguous, directly indexed continuation labels without bit
     * packing. */
    using RegimeLabels = std::vector<RegimeCode>;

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
        PathCoefficients<Scalar> coefficients(const Matrix<Scalar> &data,
                                              const Vector<Scalar> &targets,
                                              Scalar beta) const
        {
            const Index n = data.cols();
            return makeCurvatureCoefficients(
                data, targets, Vector<Scalar>(Vector<Scalar>::Zero(n)), beta);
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
            using Impl = WeightedBCRGeometry<Scalar>;
            Impl impl(typename Impl::Param(omega, Scalar(1), beta));
            impl.prepare(data, targets);
            return impl.coefficients;
        }
    };

    /** @brief Direct matrix-admissible q adapter; no simplex restriction.
     * @tparam Scalar Floating-point coefficient type.
     * @tparam Validator Static matrix-domain validation strategy.
     */
    template <std::floating_point Scalar,
              class Validator = DenseCurvatureValidator<Scalar>>
        requires CurvatureValidator<Validator, Scalar>
    struct WBCRKSIQModel
    {
        Vector<Scalar> q;    ///< Actual fixed curvature, never normalized.
        Validator validator; ///< Numerical or externally certified
                             ///< matrix-domain validator.
        /** @brief Validate direct q and produce common coefficients.
         * @param data Design used for model geometry.
         * @param targets Corresponding targets.
         * @param beta Construction ridge, separate from extra ridge.
         * @return Fixed coefficients, model identity and domain diagnostics.
         */
        PathCoefficients<Scalar> coefficients(const Matrix<Scalar> &data,
                                              const Vector<Scalar> &targets,
                                              Scalar beta) const
        {
            return makeCurvatureCoefficients(data, targets, q, beta, validator);
        }
    };
    /** @brief Canonical OTR adapter; derived q may be negative.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRKappaModel
    {
        Vector<Scalar> kappa; ///< Actual nonnegative curvature.
        /** @brief Build canonical coefficients without a WBCR sign restriction.
         * @param data Design used for geometry.
         * @param targets Corresponding targets.
         * @param beta Construction ridge.
         * @return Validated OTR coefficients, including zero-boundary markers.
         */
        PathCoefficients<Scalar> coefficients(const Matrix<Scalar> &data,
                                              const Vector<Scalar> &targets,
                                              Scalar beta) const
        {
            return makeKappaCoefficients(data, targets, kappa, beta);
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
