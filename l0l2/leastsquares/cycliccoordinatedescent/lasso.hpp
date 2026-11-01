/**
 * @file
 * @brief Lasso coordinate updates, parameters, and dual certificate.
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
            /** @brief Soft-threshold coordinate updates for Lasso regression.
             * @tparam ScalarType Floating-point coefficient and data type.
             */
            template <std::floating_point ScalarType>
            class LASSOImplementation final
                : public ImplementationBase<ScalarType>
            {
              public:
                /** @brief Underlying base implementation type. */
                using Base = ImplementationBase<ScalarType>;
                /** @brief Floating-point scalar type. */
                using typename Base::Certificate;
                using typename Base::Prepared;
                using typename Base::Result;
                using typename Base::Scalar;

                /** @brief Immutable Lasso penalty and iteration controls. */
                struct Param final
                {
                    /** @brief Construct validated Lasso parameters.
                     * @details gamma must be finite and nonnegative. Both
                     * tolerances must be finite and positive, iteration limits
                     * nonzero, and the strategy valid. Zero gamma is accepted
                     * for least squares.
                     * @throws std::invalid_argument On invalid parameters.
                     * @param gammaInput Finite, nonnegative L1 regularization
                     * coefficient.
                     * @param hasInterceptInput Whether the model includes an
                     * unpenalized intercept.
                     * @param strategyInput Initialization or path traversal
                     * strategy.
                     * @param toleranceInput Finite, positive stopping tolerance
                     * for coordinate changes.
                     * @param maximumNumberOfIterationsInput Nonzero limit on
                     * solver iterations.
                     * @param innerEpsilonInput Finite, positive tolerance for
                     * ridge initialization.
                     * @param innerMaximumNumberOfIterationsInput Nonzero
                     * iteration limit for ridge initialization.
                     * @param recordHistoryInput Retain initial and
                     * completed-sweep objectives.
                     * @param allowChangedModelWarmStartInput Reuse a
                     * matching-data primal seed after a penalty change.
                     */
                    constexpr Param(
                        Scalar gammaInput = static_cast<Scalar>(0),
                        bool hasInterceptInput = false,
                        Strategy strategyInput =
                            Strategy::SequentialFromZeroSolution,
                        Scalar toleranceInput = static_cast<Scalar>(1e-4),
                        unsigned int maximumNumberOfIterationsInput = 10000U,
                        Scalar innerEpsilonInput = static_cast<Scalar>(1e-6),
                        unsigned int innerMaximumNumberOfIterationsInput =
                            100000U,
                        bool recordHistoryInput = false,
                        bool allowChangedModelWarmStartInput = false)
                        : gamma{gammaInput}, hasIntercept{hasInterceptInput},
                          strategy{strategyInput}, tolerance{toleranceInput},
                          maximumNumberOfIterations{
                              maximumNumberOfIterationsInput},
                          innerEpsilon{innerEpsilonInput},
                          innerMaximumNumberOfIterations{
                              innerMaximumNumberOfIterationsInput},
                          gammaOver2{gammaInput / static_cast<Scalar>(2)},
                          recordHistory{recordHistoryInput},
                          allowChangedModelWarmStart{
                              allowChangedModelWarmStartInput}
                    {
                        detail::validateControls(
                            tolerance, maximumNumberOfIterations, innerEpsilon,
                            innerMaximumNumberOfIterations, strategy);
                        if (!detail::isFinite(gamma) || gamma < Scalar(0))
                            throw std::invalid_argument(
                                "invalid Lasso penalty");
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
                    /** @brief Whether an unpenalized intercept is fitted. */
                    const bool hasIntercept;
                    /** @brief Selected initialization or path traversal
                     * strategy. */
                    const Strategy strategy;
                    /** @brief Normalized global first-order stopping tolerance.
                     */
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
                    const bool
                        recordHistory; ///< Record completed-iterate objectives.
                    const bool
                        allowChangedModelWarmStart; ///< Permit a same-data
                                                    ///< primal seed after
                                                    ///< penalty changes.
                };

                /** @brief Store validated Lasso parameters for soft-threshold
                 * updates.
                 * @param paramInput Validated parameters copied into this
                 * implementation.
                 */
                LASSOImplementation(const Param &paramInput = {})
                    : param{paramInput}
                {
                }

                using Base::stepIntercept;

                /** @brief Prepare shared norms and warm-start identities.
                 * @param matData Finite design matrix with one row per sample
                 * and one column per feature.
                 * @param vectData Finite target vector with one entry per
                 * sample.
                 * @param states Must be empty; Lasso does not support
                 * paid-support restrictions.
                 * @return Immutable geometry shared by independent workers.
                 */
                Prepared prepare(const Matrix<Scalar> &matData,
                                 const Vector<Scalar> &vectData,
                                 const CoordinateStates &states = {}) const
                {
                    if (states.size())
                        throw std::invalid_argument(
                            "Lasso does not support coordinate constraints");
                    return detail::prepareCoordinateDescent(
                        matData, vectData, param, Scalar(2), states);
                }

                /** @brief Report the independent-start strategy.
                 * @return Configured zero, ridge or parallel strategy.
                 */
                Strategy initializationStrategy() const
                {
                    return param.strategy;
                }

                /** @brief Run the shared detailed residual worker.
                 * @param prepared Fixed geometry.
                 * @param data Borrowed original design.
                 * @param targets Borrowed original targets.
                 * @param ridge Select ridge initialization.
                 * @param warm Optional identity-checked previous result.
                 * @param initial Optional explicit primal seed.
                 * @return Last evaluated point and actual termination status.
                 */
                Result run(const Prepared &prepared, const Matrix<Scalar> &data,
                           const Vector<Scalar> &targets, bool ridge,
                           const Result *warm,
                           const Vector<Scalar> *initial) const
                {
                    return detail::runCoordinateDescent(
                        *this, prepared, data, targets, ridge, warm, initial);
                }

                /** @brief Distance from the scalar Lasso subgradient condition.
                 * @param gradient Half squared-loss gradient.
                 * @param x Current coefficient.
                 * @param state Unrestricted branch, unused.
                 * @return Nonnegative first-order residual.
                 */
                Scalar
                optimalityResidual(Scalar gradient, Scalar x,
                                   [[maybe_unused]] CoordinateState state) const
                {
                    return x == Scalar(0)
                               ? std::max(Scalar(0),
                                          std::abs(gradient) - param.gammaOver2)
                               : std::abs(gradient + Utils<Scalar>::sign(x) *
                                                         param.gammaOver2);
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
                                  zJ)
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
                                  const Solution<Scalar> &solution) const
                {
                    const auto evidence = computeCertificate(
                        matData, vectData, coordinateStates, solution);
                    return detail::relativeGap(evidence.primal,
                                               evidence.absoluteGap);
                }

                /** @brief Evaluate the actual Lasso objective and numerical
                 * dual gap.
                 * @param matData Original finite design.
                 * @param vectData Original finite targets.
                 * @param coordinateStates Must be empty.
                 * @param solution Actual primal coefficients/intercept.
                 * @return Primal, absolute gap and numerical dual estimate.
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
            typename LASSOImplementation<ScalarType>::Certificate
            LASSOImplementation<ScalarType>::computeCertificate(
                const Matrix<Scalar> &matData, const Vector<Scalar> &vectData,
                const CoordinateStates &coordinateStates,
                const Solution<Scalar> &solution) const
            {
                using Vector = Vector<Scalar>;
                using Utils = Utils<Scalar>;

                if (coordinateStates.size())
                    throw std::invalid_argument(
                        "Lasso does not support coordinate constraints");

                const auto &x = solution.x;
                const auto intercept = solution.intercept;

                const auto hasIntercept = param.hasIntercept;

                Vector nu0 = matData * x - vectData;

                if (hasIntercept)
                {
                    nu0.array() += intercept;
                }
                auto leastSquaresPartValue = nu0.squaredNorm();

                const auto primal =
                    leastSquaresPartValue + param.gamma * x.cwiseAbs().sum();

                if (hasIntercept)
                {
                    nu0.array() -= nu0.mean();

                    leastSquaresPartValue = nu0.squaredNorm();
                }

                const Vector correlations = matData.transpose() * nu0;
                if (!correlations.allFinite())
                    throw std::runtime_error(
                        "nonfinite Lasso certificate gradient");
                const auto aTnu0NormInf = correlations.cwiseAbs().maxCoeff();

                const auto absSBound =
                    aTnu0NormInf > Scalar(0)
                        ? param.gamma / aTnu0NormInf
                        : std::numeric_limits<Scalar>::infinity();

                const auto bTnu0 = vectData.dot(nu0);

                auto s = leastSquaresPartValue > Scalar(0)
                             ? -static_cast<Scalar>(2) * bTnu0 /
                                   leastSquaresPartValue
                             : Scalar(0);

                if (std::abs(s) > absSBound)
                {
                    s = Utils::sign(s) * absSBound;
                }

                const auto dual =
                    -static_cast<Scalar>(0.25) * leastSquaresPartValue * s * s -
                    s * bTnu0;

                detail::relativeGap(primal, primal - dual);
                const Scalar gap = std::max(Scalar(0), primal - dual);
                return {primal, gap, primal - gap};
            }

            /** @brief Cyclic coordinate descent for the L1 penalty.
             * @tparam ScalarType Floating-point coefficient and data type.
             */
            template <std::floating_point ScalarType>
            using LASSORegressor =
                GenericCyclicCoordinateDescent<LASSOImplementation<ScalarType>>;
        } // namespace leastsquares
    } // namespace linearmodel
} // namespace l0l2
