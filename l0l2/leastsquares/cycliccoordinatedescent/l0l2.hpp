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
            class L0L2Implementation final
                : public ImplementationBase<ScalarType>
            {
              public:
                using Base = ImplementationBase<ScalarType>;
                using typename Base::Scalar;

                struct Param final
                {
                    /*! \brief l0l2 method parameter object constructor.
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

                L0L2Implementation(const Param &paramInput = {})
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
                computeDualityGap(const Matrix<Scalar> &matData,
                                  const Vector<Scalar> &vectData,
                                  const CoordinateStates &coordinateStates,
                                  const Solution<Scalar> &solution) const;

                const Param param;
            };

            template <std::floating_point ScalarType>
            L0L2Implementation<ScalarType>::Scalar
            L0L2Implementation<ScalarType>::computeDualityGap(
                const Matrix<Scalar> &matData, const Vector<Scalar> &vectData,
                const CoordinateStates &coordinateStates,
                const Solution<Scalar> &solution) const
            {
                using Vector = Vector<Scalar>;
                using Utils = Utils<Scalar>;

                const auto n = static_cast<Index>(matData.cols());

                const auto subIndicesCase =
                    static_cast<Index>(coordinateStates.size()) == n;

                const auto &x = solution.x;
                const auto intercept = solution.intercept;

                const auto hasIntercept = param.hasIntercept;

                Vector nu0 = matData * x - vectData;
                if (hasIntercept)
                {
                    nu0.array() += intercept;
                }

                const auto betaDeltaSquared =
                    param.beta * param.delta * param.delta;
                const auto twoDeltaBeta =
                    static_cast<Scalar>(2) * param.deltaBeta;
                const auto leastSquaresPartValue = nu0.squaredNorm();
                auto primal = leastSquaresPartValue;
                for (auto xi : x)
                {
                    const auto absxi = std::abs(xi);
                    primal +=
                        (absxi > param.delta
                             ? (param.beta * absxi * absxi + betaDeltaSquared)
                             : twoDeltaBeta * absxi);
                }

                if (hasIntercept)
                {
                    nu0.array() -= nu0.mean();
                }

                Vector theta =
                    (matData.transpose() * nu0).cwiseAbs() / twoDeltaBeta;

                auto aCoeff =
                    -static_cast<Scalar>(0.25) * leastSquaresPartValue;
                if (subIndicesCase)
                { // TODO try eigenlib select() method
                    auto tmp = static_cast<Scalar>(0);
                    Index numberOfNonzeroStates = 0;
                    for (Index j = 0; j < n; ++j)
                    {
                        if (coordinateStates[j] == CoordinateState::Zero)
                        {
                            theta[j] = static_cast<Scalar>(0);
                        }
                        else if (coordinateStates[j] == CoordinateState::Nonzero)
                        {
                            ++numberOfNonzeroStates;
                            tmp += theta[j] * theta[j];
                            theta[j] = static_cast<Scalar>(0);
                        }
                    }

                    aCoeff += betaDeltaSquared * numberOfNonzeroStates -
                              static_cast<Scalar>(0.25) * tmp *
                                  betaDeltaSquared * betaDeltaSquared /
                                  param.beta;
                }

                std::sort(theta.begin(), theta.end(),
                          [](Scalar u, Scalar v) { return u > v; });

                const auto bTnu0 = vectData.dot(nu0);
                const auto bCoeff = std::abs(bTnu0);

                auto cCoeff = static_cast<Scalar>(0);

                // solve on [s0,s1]
                auto dual = Utils::solveMaxConcaveQP1D(
                    aCoeff, bCoeff, cCoeff, static_cast<Scalar>(0),
                    theta[0] == static_cast<Scalar>(0)
                        ? std::numeric_limits<Scalar>::max()
                        : static_cast<Scalar>(1) / theta[0]);

                Scalar thetaI = theta[0];
                if (thetaI == static_cast<Scalar>(0))
                {
                    return (primal - dual) / primal;
                }

                bool dualValueFound = false;

                bool accumulationTreated = false;

                for (Index i = 1;
                     i < theta.size() && theta[i] != static_cast<Scalar>(0);
                     ++i)
                {
                    accumulationTreated = false;

                    auto thetaIPlus1 = theta[i];

                    aCoeff -= betaDeltaSquared * thetaI * thetaI;
                    cCoeff += betaDeltaSquared;

                    while (thetaIPlus1 >= thetaI)
                    {
                        aCoeff -= betaDeltaSquared * thetaI * thetaI;
                        cCoeff += betaDeltaSquared;

                        ++i;

                        if (i < theta.size() ||
                            theta[i] != static_cast<Scalar>(0))
                        {
                            thetaIPlus1 = theta[i];
                        }
                        else
                        {
                            break;
                        }
                    }

                    if (thetaIPlus1 < thetaI)
                    {
                        accumulationTreated = true;

                        // solve on [s0,s1]
                        const auto duali = Utils::solveMaxConcaveQP1D(
                            aCoeff, bCoeff, cCoeff,
                            static_cast<Scalar>(1) / thetaI,
                            static_cast<Scalar>(1) / thetaIPlus1);

                        if (duali > dual)
                        {
                            dual = duali;
                        }
                        else
                        {
                            dualValueFound = true;
                            break;
                        }

                        // s0 = s1;
                        thetaI = thetaIPlus1;
                    }
                }

                if (!dualValueFound)
                {
                    if (accumulationTreated)
                    {
                        aCoeff -= betaDeltaSquared * thetaI * thetaI;
                        cCoeff += betaDeltaSquared;
                    }

                    // solve on [s0,s1]
                    auto duali = Utils::solveMaxConcaveQP1D(
                        aCoeff, bCoeff, cCoeff, static_cast<Scalar>(1) / thetaI,
                        std::numeric_limits<Scalar>::max());

                    if (duali > dual)
                    {
                        dual = duali;
                    }
                }

                return (primal - dual) / primal;
            }

            template <std::floating_point ScalarType>
            using L0L2Regressor =
                GenericCyclicCoordinateDescent<L0L2Implementation<ScalarType>>;
        } // namespace leastsquares
    } // namespace linearmodel
} // namespace l0l2
