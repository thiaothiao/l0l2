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
            /** @brief Coordinate updates for the convex L0/L2 biconjugate relaxation. */
            template <std::floating_point ScalarType>
            class BCRImplementation final
                : public ImplementationBase<ScalarType>
            {
              public:
                using Base = ImplementationBase<ScalarType>;
                using typename Base::Scalar;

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
                      \param innerEpsilonInput tolerance for ridge initialization.
                      \param innerMaximumNumberOfIterationsInput ridge initialization iteration limit.
                      \throws std::invalid_argument If beta is not positive, delta is negative,
                      parameters are nonfinite, controls are nonpositive, or strategy is invalid.
                      \throws std::overflow_error If the derived BCR threshold overflows.
                    */
                    constexpr Param(Scalar deltaInput = static_cast<Scalar>(0),
                          Scalar betaInput = static_cast<Scalar>(1),
                          bool hasInterceptInput = false,
                          Strategy strategyInput = Strategy::SequentialFromZeroSolution,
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
                        detail::validateControls(tolerance, maximumNumberOfIterations,
                            innerEpsilon, innerMaximumNumberOfIterations, strategy);
                        if (!detail::isFinite(delta) || delta < Scalar(0) ||
                            !detail::isFinite(beta) || beta <= Scalar(0))
                            throw std::invalid_argument("invalid BCR parameters");
                        if (!detail::isFinite(deltaBeta))
                            throw std::overflow_error("nonfinite BCR threshold");
                    }

                    Param(const Param &) = default;
                    Param &operator=(const Param &) = default;

                    Param(Param &&) = default;
                    Param &operator=(Param &&) = default;

                    const Scalar delta;
                    const Scalar beta;
                    const bool hasIntercept;
                    const Strategy strategy;
                    const Scalar tolerance;
                    const unsigned int maximumNumberOfIterations;
                    const Scalar innerEpsilon;
                    const unsigned int innerMaximumNumberOfIterations;
                    const Scalar deltaBeta;
                };

                BCRImplementation(const Param &paramInput = {})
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
                    const Scalar magnitude = std::abs(uJ);
                    return (magnitude >= param.deltaBeta + zJ * param.delta)
                               ? (uJ / (param.beta + zJ))
                               : ((magnitude > param.deltaBeta)
                                      ? ((uJ - param.deltaBeta *
                                                   Utils<Scalar>::sign(uJ)) /
                                         zJ)
                                      : static_cast<Scalar>(0));
                }

                Scalar otherJ(Scalar zJ, Scalar uJ, [[maybe_unused]] Index j) const
                {
                    return uJ / (zJ + param.beta);
                }

                Scalar
                /** @brief Relative Fenchel gap, including the delta=0 ridge endpoint.
                 * @details Returns zero for a zero objective. Positive objectives retain
                 * relative normalization for compatibility with constrained relaxation users.
                 */
                computeDualityGap(const Matrix<Scalar> &matData,
                                  const Vector<Scalar> &vectData,
                                  const CoordinateStates &coordinateStates,
                                  const Solution<Scalar> &solution) const;

                const Param param;
            };

            template <std::floating_point ScalarType>
            BCRImplementation<ScalarType>::Scalar
            BCRImplementation<ScalarType>::computeDualityGap(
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
                    throw std::runtime_error("nonfinite BCR certificate gradient");
                const Scalar rho = param.beta * param.delta * param.delta;
                // Fenchel gaps avoid sorting breakpoints and division by delta.
                // They also cover the ridge endpoint and tied coordinates.
                for (Index j = 0; j < solution.x.size(); ++j)
                {
                    const auto state = coordinateStates.size()
                        ? coordinateStates[j] : CoordinateState::Unknown;
                    const Scalar x = solution.x[j], magnitude = std::abs(x);
                    if (state == CoordinateState::Zero)
                    {
                        if (x != Scalar(0))
                            throw std::invalid_argument("BCR solution violates a zero-coordinate constraint");
                        continue;
                    }
                    const Scalar conjugateQuadratic = gradient[j] * (gradient[j] / param.beta);
                    const Scalar penalty = state == CoordinateState::Nonzero || magnitude >= param.delta
                        ? param.beta * x * x + rho : Scalar(2) * param.deltaBeta * magnitude;
                    const Scalar conjugate = state == CoordinateState::Nonzero
                        ? conjugateQuadratic - rho : std::max(Scalar(0), conjugateQuadratic - rho);
                    primal += penalty;
                    gap += std::max(Scalar(0), penalty + conjugate + Scalar(2) * gradient[j] * x);
                }
                return detail::relativeGap(primal, gap);
            }

            template <std::floating_point ScalarType>
            using BCRRegressor =
                GenericCyclicCoordinateDescent<BCRImplementation<ScalarType>>;
        } // namespace leastsquares
    } // namespace linearmodel
} // namespace l0l2
