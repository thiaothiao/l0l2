/**
 * @file
 * @brief Convex BCR coordinate updates, parameters, and Fenchel certificate.
 */
#pragma once

#include <cmath>
#include <concepts>

#include <l0l2/leastsquares/cycliccoordinatedescent/generic.hpp>
#include <l0l2/leastsquares/utils.hpp>

namespace l0l2
{
    namespace linearmodel
    {
        namespace leastsquares
        {
            /** @brief Coordinate updates for the convex L0/L2 biconjugate
             * relaxation.
             * @tparam ScalarType Floating-point coefficient and data type.
             */
            template <std::floating_point ScalarType>
            class BCRImplementation final
                : public ImplementationBase<ScalarType>
            {
              public:
                /** @brief Underlying base implementation type. */
                using Base = ImplementationBase<ScalarType>;
                /** @brief Floating-point scalar type. */
                using typename Base::Scalar;

                /** @brief State-aware paid-support objective and numerical
                 * Fenchel evidence. */
                struct Certificate
                {
                    Scalar primal = 0; ///< Convex node objective, including
                                       ///< every selected-coordinate cost.
                    Scalar absoluteGap =
                        0; ///< Unnormalized numerical Fenchel gap.
                    Scalar numericalDualEstimate =
                        0; ///< Primal minus gap; not a rigorous rounded
                           ///< certificate.
                };

                /** @brief Immutable solver parameters; see the constructor for
                 * supported ranges. */
                struct Param final
                {
                    /*! \brief BCR method parameter object constructor.
                      \param deltaInput sparsity regularization parameter.
                      \param betaInput l2 regularization parameter.
                      \param hasInterceptInput consider intercept or not.
                      \param strategyInput enum indicating a strategy:
                      sequential from zero, or l2 or parallel.
                      \param toleranceInput covergence tolerance on the
                      coordinates changes.
                      \param maximumNumberOfIterationsInput maximum number of
                      iterations allowed.
                      \param innerEpsilonInput tolerance for ridge
                      initialization. \param innerMaximumNumberOfIterationsInput
                      ridge initialization iteration limit. \throws
                      std::invalid_argument If beta is not positive, delta is
                      negative, parameters are nonfinite, controls are
                      nonpositive, or strategy is invalid. \throws
                      std::overflow_error If the derived BCR threshold
                      overflows.
                    */
                    constexpr Param(
                        Scalar deltaInput = static_cast<Scalar>(0),
                        Scalar betaInput = static_cast<Scalar>(1),
                        bool hasInterceptInput = false,
                        Strategy strategyInput =
                            Strategy::SequentialFromZeroSolution,
                        Scalar toleranceInput = static_cast<Scalar>(1e-4),
                        unsigned int maximumNumberOfIterationsInput = 10000U,
                        Scalar innerEpsilonInput = static_cast<Scalar>(1e-6),
                        unsigned int innerMaximumNumberOfIterationsInput =
                            100000U)
                        : delta{deltaInput}, beta{betaInput},
                          hasIntercept{hasInterceptInput},
                          strategy{strategyInput}, tolerance{toleranceInput},
                          maximumNumberOfIterations{
                              maximumNumberOfIterationsInput},
                          innerEpsilon{innerEpsilonInput},
                          innerMaximumNumberOfIterations{
                              innerMaximumNumberOfIterationsInput},
                          deltaBeta{deltaInput * betaInput}
                    {
                        detail::validateControls(
                            tolerance, maximumNumberOfIterations, innerEpsilon,
                            innerMaximumNumberOfIterations, strategy);
                        if (!detail::isFinite(delta) || delta < Scalar(0) ||
                            !detail::isFinite(beta) || beta <= Scalar(0))
                            throw std::invalid_argument(
                                "invalid BCR parameters");
                        if (!detail::isFinite(deltaBeta))
                            throw std::overflow_error(
                                "nonfinite BCR threshold");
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

                    /** @brief Configured BCR threshold, or solver-specific path
                     * threshold. */
                    const Scalar delta;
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
                    /** @brief Cached product beta*delta used in scalar BCR
                     * updates. */
                    const Scalar deltaBeta;
                };

                /** @brief Store validated BCR parameters for scalar coordinate
                 * updates.
                 * @param paramInput Validated parameters copied into this
                 * implementation.
                 */
                BCRImplementation(const Param &paramInput = {})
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
                    const Scalar magnitude = std::abs(uJ);
                    return (magnitude >= param.deltaBeta + zJ * param.delta)
                               ? (uJ / (param.beta + zJ))
                               : ((magnitude > param.deltaBeta)
                                      ? ((uJ - param.deltaBeta *
                                                   Utils<Scalar>::sign(uJ)) /
                                         zJ)
                                      : static_cast<Scalar>(0));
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
                Scalar otherJ(Scalar zJ, Scalar uJ,
                              [[maybe_unused]] Index j) const
                {
                    return uJ / (zJ + param.beta);
                }

                Scalar
                /** @brief Relative Fenchel gap, including the delta=0 ridge
                 * endpoint.
                 * @details Returns zero for a zero objective. Positive
                 * objectives retain relative normalization for compatibility
                 * with constrained relaxation users.
                 * @param matData Finite design matrix with one row per sample
                 * and one column per feature.
                 * @param vectData Finite target vector with one entry per
                 * sample.
                 * @param coordinateStates Empty array for unrestricted
                 * coordinates, or one state per feature.
                 * @param solution Coefficient vector, intercept, and available
                 * diagnostics to inspect.
                 * @return Nonnegative normalized certificate; see the
                 * implementation for its normalization.
                 * @throws std::runtime_error If an objective, result, or
                 * certificate is nonfinite.
                 */
                computeDualityGap(const Matrix<Scalar> &matData,
                                  const Vector<Scalar> &vectData,
                                  const CoordinateStates &coordinateStates,
                                  const Solution<Scalar> &solution) const;

                /** @brief Evaluate the same node objective used by the Fenchel
                 * certificate.
                 * @param matData Design matrix.
                 * @param vectData Targets.
                 * @param coordinateStates Paid-support restrictions, or empty
                 * for an unrestricted model.
                 * @param solution Primal point respecting excluded coordinates.
                 * @return Explicit primal, absolute gap and numerical dual
                 * estimate.
                 */
                Certificate
                computeCertificate(const Matrix<Scalar> &matData,
                                   const Vector<Scalar> &vectData,
                                   const CoordinateStates &coordinateStates,
                                   const Solution<Scalar> &solution) const;

                /** @brief Owned immutable implementation parameters. */
                const Param param;
            };

            template <std::floating_point ScalarType>
            BCRImplementation<ScalarType>::Scalar
            BCRImplementation<ScalarType>::computeDualityGap(
                const Matrix<Scalar> &matData, const Vector<Scalar> &vectData,
                const CoordinateStates &coordinateStates,
                const Solution<Scalar> &solution) const
            {
                const auto result = computeCertificate(
                    matData, vectData, coordinateStates, solution);
                return detail::relativeGap(result.primal, result.absoluteGap);
            }

            template <std::floating_point ScalarType>
            typename BCRImplementation<ScalarType>::Certificate
            BCRImplementation<ScalarType>::computeCertificate(
                const Matrix<Scalar> &matData, const Vector<Scalar> &vectData,
                const CoordinateStates &coordinateStates,
                const Solution<Scalar> &solution) const
            {
                detail::validateStates(coordinateStates, matData.cols());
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
                        "nonfinite BCR certificate gradient");
                const Scalar rho = param.beta * param.delta * param.delta;
                // Fenchel gaps avoid sorting breakpoints and division by delta.
                // They also cover the ridge endpoint and tied coordinates.
                for (Index j = 0; j < solution.x.size(); ++j)
                {
                    const auto state = coordinateStates.size()
                                           ? coordinateStates[j]
                                           : CoordinateState::Unknown;
                    const Scalar x = solution.x[j], magnitude = std::abs(x);
                    if (state == CoordinateState::Zero)
                    {
                        if (x != Scalar(0))
                            throw std::invalid_argument(
                                "BCR solution violates a zero-coordinate "
                                "constraint");
                        continue;
                    }
                    const Scalar conjugateQuadratic =
                        gradient[j] * (gradient[j] / param.beta);
                    const Scalar penalty =
                        state == CoordinateState::Nonzero ||
                                magnitude >= param.delta
                            ? param.beta * x * x + rho
                            : Scalar(2) * param.deltaBeta * magnitude;
                    const Scalar conjugate =
                        state == CoordinateState::Nonzero
                            ? conjugateQuadratic - rho
                            : std::max(Scalar(0), conjugateQuadratic - rho);
                    primal += penalty;
                    gap += std::max(Scalar(0), penalty + conjugate +
                                                   Scalar(2) * gradient[j] * x);
                }
                if (!std::isfinite(primal) || !std::isfinite(gap))
                    throw std::runtime_error("nonfinite BCR certificate");
                return {primal, gap, primal - gap};
            }

            /** @brief Cyclic coordinate descent for the convex BCR penalty.
             * @tparam ScalarType Floating-point coefficient and data type.
             */
            template <std::floating_point ScalarType>
            using BCRRegressor =
                GenericCyclicCoordinateDescent<BCRImplementation<ScalarType>>;
        } // namespace leastsquares
    } // namespace linearmodel
} // namespace l0l2
