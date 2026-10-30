/**
 * @file
 * @brief Elastic Net coordinate updates and endpoint-safe certificates.
 */
#pragma once

#include <cmath>
#include <concepts>

#include <l0l2/leastsquares/cycliccoordinatedescent/generic.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/lasso.hpp>
#include <l0l2/leastsquares/utils.hpp>

namespace l0l2
{
    namespace linearmodel
    {
        namespace leastsquares
        {
            /** @brief Elastic Net coordinate updates with L1 and squared L2
             * penalties.
             * @tparam ScalarType Floating-point coefficient and data type.
             */
            template <std::floating_point ScalarType>
            class ELASTICNETImplementation final
                : public ImplementationBase<ScalarType>
            {
              public:
                /** @brief Underlying base implementation type. */
                using Base = ImplementationBase<ScalarType>;
                /** @brief Floating-point scalar type. */
                using typename Base::Scalar;

                /** @brief Immutable solver parameters; see the constructor for
                 * supported ranges. */
                struct Param final
                {
                    /*! \brief lasso method parameter object constructor.
                      \param gammaInput lasso regularization parameter.
                      \param betaInput l2 regularization parameter.
                      \param hasInterceptInput has intercept or not.
                      \param strategyInput enum indicating a strategy:
                      sequential from zero, or l2 or parallel.
                      \param toleranceInput covergence tolerance on the
                      coordinates changes.
                      \param maximumNumberOfIterationsInput maximum number of
                      iterations allowed.
                      \param innerEpsilonInput tolerance for ridge
                      initialization. \param innerMaximumNumberOfIterationsInput
                      ridge initialization iteration limit. \throws
                      std::invalid_argument For negative or nonfinite penalties,
                      nonpositive controls, or invalid strategy. Zero penalties
                      are supported.
                    */
                    constexpr Param(
                        Scalar gammaInput = static_cast<Scalar>(0),
                        Scalar betaInput = static_cast<Scalar>(1),
                        bool hasInterceptInput = false,
                        Strategy strategyInput =
                            Strategy::SequentialFromZeroSolution,
                        Scalar toleranceInput = static_cast<Scalar>(1e-4),
                        unsigned int maximumNumberOfIterationsInput = 10000U,
                        Scalar innerEpsilonInput = static_cast<Scalar>(1e-6),
                        unsigned int innerMaximumNumberOfIterationsInput =
                            100000U)
                        : gamma{gammaInput}, beta{betaInput},
                          hasIntercept{hasInterceptInput},
                          strategy{strategyInput}, tolerance{toleranceInput},
                          maximumNumberOfIterations{
                              maximumNumberOfIterationsInput},
                          innerEpsilon{innerEpsilonInput},
                          innerMaximumNumberOfIterations{
                              innerMaximumNumberOfIterationsInput},
                          gammaOver2{gammaInput / static_cast<Scalar>(2)}
                    {
                        detail::validateControls(
                            tolerance, maximumNumberOfIterations, innerEpsilon,
                            innerMaximumNumberOfIterations, strategy);
                        if (!detail::isFinite(gamma) || gamma < Scalar(0) ||
                            !detail::isFinite(beta) || beta < Scalar(0))
                            throw std::invalid_argument(
                                "invalid Elastic Net penalties");
                    }

                    /** @brief Copy construction preserves owned configuration
                     * or result values. */
                    Param(const Param &) = default;
                    /** @brief Declare default copy/move assignment; immutable
                     * parameter members can make it unavailable.
                     * @return Reference to this object when assignment is
                     * available.
                     */
                    Param &operator=(const Param &) = default;

                    /** @brief Move construction transfers movable state; const
                     * parameter members retain their values. */
                    Param(Param &&) = default;
                    /** @brief Declare default copy/move assignment; immutable
                     * parameter members can make it unavailable.
                     * @return Reference to this object when assignment is
                     * available.
                     */
                    Param &operator=(Param &&) = default;

                    /** @brief L1 regularization coefficient. */
                    const Scalar gamma;
                    /** @brief Squared L2 regularization coefficient. */
                    const Scalar beta;
                    /** @brief Whether an unpenalized intercept is fitted. */
                    const bool hasIntercept;
                    /** @brief Selected initialization or path traversal
                     * strategy. */
                    const Strategy strategy;
                    /** @brief Coordinate-change stopping tolerance. */
                    const Scalar tolerance;
                    /** @brief Maximum permitted outer solver iterations. */
                    const unsigned int maximumNumberOfIterations;
                    /** @brief Tolerance for iterative ridge initialization. */
                    const Scalar innerEpsilon;
                    /** @brief Iteration limit for ridge initialization. */
                    const unsigned int innerMaximumNumberOfIterations;
                    /** @brief Cached half L1 penalty used in soft thresholding.
                     */
                    const Scalar gammaOver2;
                };

                /** @brief Store validated Elastic Net parameters for coordinate
                 * updates.
                 * @param paramInput Validated parameters copied into this
                 * implementation.
                 */
                ELASTICNETImplementation(const Param &paramInput = {})
                    : param{paramInput}
                {
                }

                using Base::stepIntercept;

                /** @brief Provide the no-op preparation hook required by
                 * generic coordinate descent.
                 * @param matData Finite design matrix with one row per sample
                 * and one column per feature. Unused: this implementation has
                 * no preparation step.
                 * @param vectData Finite target vector with one entry per
                 * sample. Unused: this implementation has no preparation step.
                 */
                void prepare([[maybe_unused]] const Matrix<Scalar> &matData,
                             [[maybe_unused]] const Vector<Scalar> &vectData)
                {
                }

                /** @brief Minimize the penalized scalar coordinate subproblem.
                 * @param zJ Squared norm of feature column j; must be positive
                 * for scalar updates.
                 * @param uJ Partial-residual correlation a_j.transpose()*R +
                 * zJ*x_j.
                 * @param j Zero-based feature index; unused by implementations
                 * with uniform penalties.
                 * @return Updated coefficient for feature j.
                 */
                Scalar stepJ(Scalar zJ, Scalar uJ,
                             [[maybe_unused]] Index j) const
                {
                    return (std::abs(uJ) > param.gammaOver2)
                               ? ((uJ -
                                   Utils<Scalar>::sign(uJ) * param.gammaOver2) /
                                  (param.beta + zJ))
                               : static_cast<Scalar>(0);
                }

                /** @brief Compute the alternate update for a coordinate on the
                 * nonzero branch.
                 * @param zJ Squared norm of feature column j; must be positive
                 * for scalar updates.
                 * @param uJ Partial-residual correlation a_j.transpose()*R +
                 * zJ*x_j.
                 * @param j Zero-based feature index; unused by implementations
                 * with uniform penalties.
                 * @return Ridge coordinate update for BCR; zero for the
                 * unsupported Lasso/Elastic Net constrained branch.
                 */
                Scalar otherJ([[maybe_unused]] Scalar zJ,
                              [[maybe_unused]] Scalar uJ,
                              [[maybe_unused]] Index j) const
                {
                    return static_cast<Scalar>(0);
                }

                /** @brief Compute the model-specific normalized optimality
                 * certificate.
                 * @param matData Finite design matrix with one row per sample
                 * and one column per feature.
                 * @param vectData Finite target vector with one entry per
                 * sample.
                 * @param coordinateStates Must be empty; this implementation
                 * does not support coordinate constraints.
                 * @param solution Coefficient vector, intercept, and available
                 * diagnostics to inspect.
                 * @return Nonnegative normalized certificate; see the
                 * implementation for its normalization.
                 * @throws std::runtime_error If an objective, result, or
                 * certificate is nonfinite.
                 */
                Scalar
                computeDualityGap(const Matrix<Scalar> &matData,
                                  const Vector<Scalar> &vectData,
                                  const CoordinateStates &coordinateStates,
                                  const Solution<Scalar> &solution) const;

                /** @brief Owned immutable implementation parameters. */
                const Param param;
            };

            template <std::floating_point ScalarType>
            ELASTICNETImplementation<ScalarType>::Scalar
            ELASTICNETImplementation<ScalarType>::computeDualityGap(
                const Matrix<Scalar> &matData, const Vector<Scalar> &vectData,
                [[maybe_unused]] const CoordinateStates &coordinateStates,
                const Solution<Scalar> &solution) const
            {
                if (coordinateStates.size())
                    throw std::invalid_argument(
                        "Elastic Net does not support coordinate constraints");
                if (param.beta == Scalar(0))
                {
                    const typename LASSOImplementation<Scalar>::Param
                        lassoParam(param.gamma, param.hasIntercept,
                                   param.strategy, param.tolerance,
                                   param.maximumNumberOfIterations,
                                   param.innerEpsilon,
                                   param.innerMaximumNumberOfIterations);
                    return LASSOImplementation<Scalar>(lassoParam)
                        .computeDualityGap(matData, vectData, coordinateStates,
                                           solution);
                }
                Vector<Scalar> residual = matData * solution.x - vectData;
                if (param.hasIntercept)
                    residual.array() += solution.intercept;
                Scalar primal = residual.squaredNorm(), gap = Scalar(0);
                if (param.hasIntercept)
                {
                    const Scalar mean = residual.mean();
                    gap = Scalar(matData.rows()) * mean * mean;
                    residual.array() -= mean;
                }
                const Vector<Scalar> gradient = matData.transpose() * residual;
                if (!gradient.allFinite())
                    throw std::runtime_error(
                        "nonfinite Elastic Net certificate gradient");
                for (Index j = 0; j < solution.x.size(); ++j)
                {
                    const Scalar x = solution.x[j];
                    const Scalar penalty =
                        param.beta * x * x + param.gamma * std::abs(x);
                    const Scalar excess = std::max(
                        Scalar(0), std::abs(gradient[j]) - param.gammaOver2);
                    const Scalar conjugate = excess * (excess / param.beta);
                    primal += penalty;
                    gap += std::max(Scalar(0), penalty + conjugate +
                                                   Scalar(2) * gradient[j] * x);
                }
                return detail::relativeGap(primal, gap);
            }

            /** @brief Cyclic coordinate descent for combined L1 and squared L2
             * penalties.
             * @tparam ScalarType Floating-point coefficient and data type.
             */
            template <std::floating_point ScalarType>
            using ELASTICNETRegressor = GenericCyclicCoordinateDescent<
                ELASTICNETImplementation<ScalarType>>;
        } // namespace leastsquares
    } // namespace linearmodel
} // namespace l0l2
