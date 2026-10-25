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
            /** @brief Elastic Net coordinate updates with L1 and squared L2 penalties. */
            template <std::floating_point ScalarType>
            class ELASTICNETImplementation final
                : public ImplementationBase<ScalarType>
            {
              public:
                using Base = ImplementationBase<ScalarType>;
                using typename Base::Scalar;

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
                      \param innerEpsilonInput tolerance for ridge initialization.
                      \param innerMaximumNumberOfIterationsInput ridge initialization iteration limit.
                      \throws std::invalid_argument For negative or nonfinite penalties,
                      nonpositive controls, or invalid strategy. Zero penalties are supported.
                    */
                    constexpr Param(Scalar gammaInput = static_cast<Scalar>(0),
                          Scalar betaInput = static_cast<Scalar>(1),
                          bool hasInterceptInput = false,
                          Strategy strategyInput = Strategy::SequentialFromZeroSolution,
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
                        detail::validateControls(tolerance, maximumNumberOfIterations,
                            innerEpsilon, innerMaximumNumberOfIterations, strategy);
                        if (!detail::isFinite(gamma) || gamma < Scalar(0) ||
                            !detail::isFinite(beta) || beta < Scalar(0))
                            throw std::invalid_argument("invalid Elastic Net penalties");
                    }

                    Param(const Param &) = default;
                    Param &operator=(const Param &) = default;

                    Param(Param &&) = default;
                    Param &operator=(Param &&) = default;

                    const Scalar gamma;
                    const Scalar beta;
                    const bool hasIntercept;
                    const Strategy strategy;
                    const Scalar tolerance;
                    const unsigned int maximumNumberOfIterations;
                    const Scalar innerEpsilon;
                    const unsigned int innerMaximumNumberOfIterations;
                    const Scalar gammaOver2;
                };

                ELASTICNETImplementation(const Param &paramInput = {})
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
                                  (param.beta + zJ))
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
            ELASTICNETImplementation<ScalarType>::Scalar
            ELASTICNETImplementation<ScalarType>::computeDualityGap(
                const Matrix<Scalar> &matData, const Vector<Scalar> &vectData,
                [[maybe_unused]] const CoordinateStates &coordinateStates,
                const Solution<Scalar> &solution) const
            {
                if (coordinateStates.size())
                    throw std::invalid_argument("Elastic Net does not support coordinate constraints");
                if (param.beta == Scalar(0))
                {
                    const typename LASSOImplementation<Scalar>::Param lassoParam(
                        param.gamma, param.hasIntercept, param.strategy, param.tolerance,
                        param.maximumNumberOfIterations, param.innerEpsilon,
                        param.innerMaximumNumberOfIterations);
                    return LASSOImplementation<Scalar>(lassoParam).computeDualityGap(
                        matData, vectData, coordinateStates, solution);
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
                    throw std::runtime_error("nonfinite Elastic Net certificate gradient");
                for (Index j = 0; j < solution.x.size(); ++j)
                {
                    const Scalar x = solution.x[j];
                    const Scalar penalty = param.beta * x * x + param.gamma * std::abs(x);
                    const Scalar excess = std::max(Scalar(0), std::abs(gradient[j]) - param.gammaOver2);
                    const Scalar conjugate = excess * (excess / param.beta);
                    primal += penalty;
                    gap += std::max(Scalar(0), penalty + conjugate + Scalar(2) * gradient[j] * x);
                }
                return detail::relativeGap(primal, gap);
            }

            template <std::floating_point ScalarType>
            using ELASTICNETRegressor = GenericCyclicCoordinateDescent<
                ELASTICNETImplementation<ScalarType>>;
        } // namespace leastsquares
    } // namespace linearmodel
} // namespace l0l2
