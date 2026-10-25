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
            /** @brief Soft-threshold coordinate updates for Lasso regression. */
            template <std::floating_point ScalarType>
            class LASSOImplementation final
                : public ImplementationBase<ScalarType>
            {
              public:
                using Base = ImplementationBase<ScalarType>;
                using typename Base::Scalar;

                /*! \brief lasso method parameter object constructor.
                  \param gammaInput lasso regularization parameter.
                  \param hasInterceptInput has intercept or not.
                  \param strategyInput enum indicating a strategy:
                  sequential from zero, or l2 or parallel.
                  \param toleranceInput covergence tolerance on the
                  coordinates changes.
                  \param maximumNumberOfIterationsInput maximum number of
                  iterations allowed.
                */
                struct Param final
                {
                    /** @brief Construct validated Lasso parameters.
                     * @details gamma must be finite and nonnegative. Both tolerances
                     * must be finite and positive, iteration limits nonzero, and the
                     * strategy valid. Zero gamma is accepted for least squares.
                     * @throws std::invalid_argument On invalid parameters.
                     */
                    constexpr Param(Scalar gammaInput = static_cast<Scalar>(0),
                          bool hasInterceptInput = false,
                          Strategy strategyInput = Strategy::SequentialFromZeroSolution,
                          Scalar toleranceInput = static_cast<Scalar>(1e-4),
                          unsigned int maximumNumberOfIterationsInput = 10000U,
                          Scalar innerEpsilonInput = static_cast<Scalar>(1e-6),
                          unsigned int innerMaximumNumberOfIterationsInput =
                              100000U)
                        : gamma{gammaInput}, hasIntercept{hasInterceptInput},
                          strategy{strategyInput}, tolerance{toleranceInput},
                          maximumNumberOfIterations{
                              maximumNumberOfIterationsInput},
                          innerEpsilon{innerEpsilonInput},
                          innerMaximumNumberOfIterations{
                              innerMaximumNumberOfIterationsInput},
                          gammaOver2{gammaInput / static_cast<Scalar>(2)}
                    {
                        detail::validateControls(tolerance, maximumNumberOfIterations,
                            innerEpsilon, innerMaximumNumberOfIterations, strategy);
                        if (!detail::isFinite(gamma) || gamma < Scalar(0))
                            throw std::invalid_argument("invalid Lasso penalty");
                    }

                    Param(const Param &) = default;
                    Param &operator=(const Param &) = default;

                    Param(Param &&) = default;
                    Param &operator=(Param &&) = default;

                    const Scalar gamma;
                    const bool hasIntercept;
                    const Strategy strategy;
                    const Scalar tolerance;
                    const unsigned int maximumNumberOfIterations;
                    const Scalar innerEpsilon;
                    const unsigned int innerMaximumNumberOfIterations;
                    const Scalar gammaOver2;
                };

                LASSOImplementation(const Param &paramInput = {})
                    : param{paramInput}
                {
                }

                using Base::stepIntercept;

                void prepare([[maybe_unused]] const Matrix<Scalar> &matData,
                             [[maybe_unused]] const Vector<Scalar> &vectData)
                {
                }

                Scalar stepJ(Scalar zJ, Scalar uJ, [[maybe_unused]] Index j) const
                {
                    return (std::abs(uJ) > param.gammaOver2)
                               ? ((uJ -
                                   Utils<Scalar>::sign(uJ) * param.gammaOver2) /
                                  zJ)
                               : static_cast<Scalar>(0);
                }

                Scalar otherJ([[maybe_unused]] Scalar zJ,
                              [[maybe_unused]] Scalar uJ, [[maybe_unused]] Index j) const
                {
                    return static_cast<Scalar>(0);
                }

                Scalar
                computeDualityGap(const Matrix<Scalar> &matData,
                                  const Vector<Scalar> &vectData,
                                  const CoordinateStates &coordinateStates,
                                  const Solution<Scalar> &solution) const;

                const Param param;
            };

            template <std::floating_point ScalarType>
            LASSOImplementation<ScalarType>::Scalar
            LASSOImplementation<ScalarType>::computeDualityGap(
                const Matrix<Scalar> &matData, const Vector<Scalar> &vectData,
                const CoordinateStates &coordinateStates,
                const Solution<Scalar> &solution) const
            {
                using Vector = Vector<Scalar>;
                using Utils = Utils<Scalar>;

                if (coordinateStates.size())
                    throw std::invalid_argument("Lasso does not support coordinate constraints");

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
                    throw std::runtime_error("nonfinite Lasso certificate gradient");
                const auto aTnu0NormInf = correlations.cwiseAbs().maxCoeff();

                const auto absSBound = aTnu0NormInf > Scalar(0)
                    ? param.gamma / aTnu0NormInf : std::numeric_limits<Scalar>::infinity();

                const auto bTnu0 = vectData.dot(nu0);

                auto s =
                    leastSquaresPartValue > Scalar(0)
                        ? -static_cast<Scalar>(2) * bTnu0 / leastSquaresPartValue : Scalar(0);

                if (std::abs(s) > absSBound)
                {
                    s = Utils::sign(s) * absSBound;
                }

                const auto dual =
                    -static_cast<Scalar>(0.25) * leastSquaresPartValue * s * s -
                    s * bTnu0;

                return detail::relativeGap(primal, primal - dual);
            }

            template <std::floating_point ScalarType>
            using LASSORegressor =
                GenericCyclicCoordinateDescent<LASSOImplementation<ScalarType>>;
        } // namespace leastsquares
    } // namespace linearmodel
} // namespace l0l2
