/**
 * @file
 * @brief Shared residual-based coordinate descent engine and implementation
 * concept.
 */
#pragma once

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <concepts>
#include <functional>
#include <future>
#include <optional>
#include <utility>

#include <l0l2/leastsquares/l2regressor/solver.hpp>
#include <l0l2/leastsquares/utils.hpp>

namespace l0l2
{
    namespace linearmodel
    {
        namespace leastsquares
        {
            /**
             * @brief Concept for a type that can be used as coordinate descent
             * concrete implementation in the generic solver.
             * @details The implementation exposes a Scalar type and supports
             * prepare, a member function to precompute per-coordinate
             * quantities once per worker.
             * stepJ, a const member function that produces a scalar as a
             * new value for coordinate j.
             * stepIntercept, a const member function that produces a
             * scalar as a new value for the intercept.
             * otherJ, a const member function that produces a scalar as a
             * new value for coordinate j if not concerned by the coordinate
             * descent scheme.
             * computeDualityGap, a const member function that produces a
             * scalar representing a duality gap.
             * @tparam ImplementationType The type to check.
             */
            template <class ImplementationType>
            concept LegacyCyclicCoordinateDescentImplementationLike = requires(
                ImplementationType impl) {
                {
                    impl.prepare(Matrix<typename ImplementationType::Scalar>{},
                                 Vector<typename ImplementationType::Scalar>{})
                };

                {
                    std::as_const(impl).stepJ(
                        typename ImplementationType::Scalar{},
                        typename ImplementationType::Scalar{}, Index{})
                } -> std::convertible_to<typename ImplementationType::Scalar>;

                {
                    std::as_const(impl).stepIntercept(
                        typename ImplementationType::Scalar{},
                        typename ImplementationType::Scalar{})
                } -> std::convertible_to<typename ImplementationType::Scalar>;

                {
                    std::as_const(impl).otherJ(
                        typename ImplementationType::Scalar{},
                        typename ImplementationType::Scalar{}, Index{})
                } -> std::convertible_to<typename ImplementationType::Scalar>;

                {
                    std::as_const(impl).computeDualityGap(
                        Matrix<typename ImplementationType::Scalar>{},
                        Vector<typename ImplementationType::Scalar>{},
                        CoordinateStates{},
                        Solution<typename ImplementationType::Scalar>{})
                } -> std::convertible_to<typename ImplementationType::Scalar>;
            };

            /** @brief Prepared-worker contract for CCD implementations with
             * detailed results and explicit warm starts.
             * @tparam ImplementationType Concrete model and numerical policies.
             */
            template <class ImplementationType>
            concept DetailedCyclicCoordinateDescentImplementationLike =
                requires(
                    const ImplementationType &impl,
                    const Matrix<typename ImplementationType::Scalar> &data,
                    const Vector<typename ImplementationType::Scalar> &targets,
                    const typename ImplementationType::Prepared &prepared,
                    const typename ImplementationType::Result *warm,
                    const Vector<typename ImplementationType::Scalar>
                        *initial) {
                    typename ImplementationType::Param;
                    typename ImplementationType::Status;
                    {
                        impl.prepare(data, targets)
                    } -> std::same_as<typename ImplementationType::Prepared>;
                    { impl.initializationStrategy() } -> std::same_as<Strategy>;
                    { impl.requiresRidge(prepared) } -> std::same_as<bool>;
                    {
                        impl.run(prepared, data, targets, false, warm, initial)
                    } -> std::same_as<typename ImplementationType::Result>;
                    { impl.prefer(*warm, *warm) } -> std::same_as<bool>;
                };

            /** @brief Supported scalar-update or prepared-worker CCD contract.
             * @tparam ImplementationType Concrete numerical implementation.
             */
            template <class ImplementationType>
            concept CyclicCoordinateDescentImplementationLike =
                LegacyCyclicCoordinateDescentImplementationLike<
                    ImplementationType> ||
                DetailedCyclicCoordinateDescentImplementationLike<
                    ImplementationType>;

            namespace detail
            {
                /** @brief Outcome of one sequential coordinate traversal.
                 * @tparam Scalar Floating-point coordinate type.
                 */
                template <std::floating_point Scalar>
                struct CoordinateSweepResult
                {
                    Scalar maximumChange =
                        0; ///< Largest accepted coordinate movement.
                    bool valid = true; ///< False when the scalar policy rejects
                                       ///< an update.
                };

                /** @brief Apply a cyclic sweep through statically supplied
                 * model/cache operations.
                 * @param x Owned current coordinates, updated in place.
                 * @param step Return an optional validated new value for
                 * index/current value.
                 * @param apply Update the worker residual for index and
                 * new-minus-old change.
                 * @return Maximum movement and whether every scalar update was
                 * accepted.
                 * @tparam Scalar Floating-point coordinate type.
                 * @tparam Step Concrete scalar-update callable.
                 * @tparam Apply Concrete residual-update callable.
                 */
                template <std::floating_point Scalar, class Step, class Apply>
                CoordinateSweepResult<Scalar>
                cyclicCoordinateSweep(Vector<Scalar> &x, Step &&step,
                                      Apply &&apply)
                {
                    CoordinateSweepResult<Scalar> result;
                    for (Index j = 0; j < x.size(); ++j)
                    {
                        const auto next = step(j, x[j]);
                        if (!next)
                        {
                            result.valid = false;
                            return result;
                        }
                        const Scalar difference = *next - x[j];
                        x[j] = *next;
                        apply(j, difference);
                        if (difference != Scalar(0))
                        {
                            result.maximumChange = std::max(
                                result.maximumChange, std::abs(difference));
                        }
                    }
                    return result;
                }
            } // namespace detail

            /** @brief Shared residual-based cyclic coordinate descent engine.
             * @details Parallel strategy runs two independent initializations;
             * coordinate updates within each worker are sequential because they
             * share a residual. Inputs are borrowed until fit returns and must
             * not be modified concurrently. Use a separate solver instance for
             * each concurrent fit. The atomic flag only coordinates early exit;
             * relaxed ordering is sufficient because it publishes no data.
             */
            template <
                CyclicCoordinateDescentImplementationLike ImplementationType>
            class CyclicCoordinateDescentDetails
            {
              public:
                /** @brief Run the existing state-aware engine through a
                 * composition-friendly entry point.
                 * @param param Original implementation controls.
                 * @param data Finite design matrix.
                 * @param targets Finite response vector.
                 * @param states Coordinate restrictions supported by the
                 * concrete implementation.
                 * @return Actual primal point with implementation-specific
                 * numerical diagnostics.
                 */
                static Solution<typename ImplementationType::Scalar> fitStates(
                    const typename ImplementationType::Param &param,
                    const Matrix<typename ImplementationType::Scalar> &data,
                    const Vector<typename ImplementationType::Scalar> &targets,
                    const CoordinateStates &states)
                {
                    return CyclicCoordinateDescentDetails(param).fit(
                        data, targets, states);
                }

              protected:
                /** @brief Concrete numerical implementation type. */
                using Implementation = ImplementationType;
                /** @brief Configuration type accepted by this solver. */
                using Param = typename Implementation::Param;
                /** @brief Floating-point scalar type. */
                using Scalar = typename Implementation::Scalar;
                /** @brief Compatibility result of the scalar-update engine. */
                using Result = Solution<Scalar>;

                /** @brief Own solver parameters and initialize the parallel
                 * early-exit flag.
                 * @param param Solver parameters copied into the constructed
                 * object.
                 */
                CyclicCoordinateDescentDetails(const Param &param)
                    : m_Param{param}, m_ParallelConverged{}
                {
                }

                /** @brief Fit the configured regression model.
                 * @param matData Finite design matrix with one row per sample
                 * and one column per feature.
                 * @param vectData Finite target vector with one entry per
                 * sample.
                 * @param coordinateStates Empty array for unrestricted
                 * coordinates, or one state per feature.
                 * @return Owned coefficients, intercept, and diagnostics
                 * supported by this solver.
                 */
                Solution<Scalar> fit(const Matrix<Scalar> &matData,
                                     const Vector<Scalar> &vectData,
                                     const CoordinateStates &coordinateStates);

                /** @brief Run one CCD worker from an owned warm start; outer
                 * fit completes result metadata.
                 * @param matData Finite design matrix with one row per sample
                 * and one column per feature.
                 * @param vectData Finite target vector with one entry per
                 * sample.
                 * @param initialSolution Owned warm start with one finite
                 * coefficient per feature.
                 * @param coordinateStates Empty array for unrestricted
                 * coordinates, or one state per feature.
                 * @return Owned coefficients, intercept, and diagnostics
                 * supported by this solver.
                 */
                Solution<Scalar> fit(const Matrix<Scalar> &matData,
                                     const Vector<Scalar> &vectData,
                                     Solution<Scalar> initialSolution,
                                     const CoordinateStates &coordinateStates);

                /** @brief Complete metadata once, after selecting the winning
                 * initialization.
                 * @details grad is A.transpose()*(A*x + intercept - b), i.e.
                 * the gradient of half the squared loss, without
                 * regularization. delta is the configured threshold when
                 * present, otherwise zero.
                 * @param a Finite sample-by-feature design matrix.
                 * @param b Finite target vector with one entry per sample.
                 * @param solution Coefficient vector, intercept, and available
                 * diagnostics to inspect.
                 * @return The owned result with delta and a freshly computed
                 * unregularized loss gradient.
                 * @throws std::runtime_error If an objective, result, or
                 * certificate is nonfinite.
                 */
                Solution<Scalar>
                finalizeSolution(const Matrix<Scalar> &a,
                                 const Vector<Scalar> &b,
                                 Solution<Scalar> solution) const
                {
                    assert(
                        a.rows() == b.size() && a.cols() == solution.x.size() &&
                        "CCD finalization requires a complete worker solution");
                    if constexpr (requires { m_Param.delta; })
                        solution.delta = m_Param.delta;
                    else
                        solution.delta = Scalar(0);
                    Vector<Scalar> residual = a * solution.x - b;
                    if (m_Param.hasIntercept)
                        residual.array() += solution.intercept;
                    solution.grad = a.transpose() * residual;
                    if (!residual.allFinite() || !solution.grad.allFinite())
                        throw std::runtime_error(
                            "nonfinite coordinate descent loss gradient");
                    return solution;
                }

                /** @brief Owned solver configuration. */
                const Param m_Param;

                /** @brief Relaxed atomic early-exit flag; it publishes no
                 * result data. */
                std::atomic_flag m_ParallelConverged;
            };

            /** @brief Shared preparation and start orchestration for detailed
             * CCD workers.
             * @tparam ImplementationType Model-specific prepared worker.
             */
            template <DetailedCyclicCoordinateDescentImplementationLike
                          ImplementationType>
            class CyclicCoordinateDescentDetails<ImplementationType>
            {
              public:
                /** @brief Model-specific termination status. */
                using Status = typename ImplementationType::Status;

              protected:
                /** @brief Concrete model implementation. */
                using Implementation = ImplementationType;
                /** @brief Owned configuration type. */
                using Param = typename Implementation::Param;
                /** @brief Floating-point coordinate type. */
                using Scalar = typename Implementation::Scalar;
                /** @brief Model-specific result with diagnostics. */
                using Result = typename Implementation::Result;

                /** @brief Own the model configuration and its static numerical
                 * policies.
                 * @param param Validated implementation configuration.
                 * @param policies Concrete implementation policy objects.
                 * @tparam Policies Static policy argument types.
                 */
                template <class... Policies>
                explicit CyclicCoordinateDescentDetails(Param param,
                                                        Policies &&...policies)
                    : m_Implementation(std::move(param),
                                       std::forward<Policies>(policies)...)
                {
                }

                /** @brief Prepare immutable geometry once, then run independent
                 * starts.
                 * @param data Original finite design.
                 * @param targets Original finite targets.
                 * @param warm Optional previous detailed result.
                 * @param initial Optional explicit primal-only seed.
                 * @return Selected detailed worker result with its original
                 * status.
                 */
                Result solve(const Matrix<Scalar> &data,
                             const Vector<Scalar> &targets, const Result *warm,
                             const Vector<Scalar> *initial) const
                {
                    detail::validateData(data, targets);
                    if (initial && (initial->size() != data.cols() ||
                                    !initial->allFinite()))
                        throw std::invalid_argument(
                            "invalid coordinate descent initial point");
                    const auto prepared =
                        m_Implementation.prepare(data, targets);
                    auto run = [&](bool ridge) {
                        return m_Implementation.run(prepared, data, targets,
                                                    ridge, warm, initial);
                    };
                    if (m_Implementation.requiresRidge(prepared))
                        return run(true);
                    const auto strategy =
                        m_Implementation.initializationStrategy();
                    if (strategy != Strategy::Parallel)
                        return run(strategy ==
                                   Strategy::SequentialFromL2Solution);
                    auto other = std::async(std::launch::async, run, false);
                    auto ridge = run(true);
                    auto zero = other.get();
                    return m_Implementation.prefer(zero, ridge)
                               ? std::move(zero)
                               : std::move(ridge);
                }

                /** @brief Return the compatibility solution while preserving
                 * numerical failures.
                 * @param data Original finite design.
                 * @param targets Original finite targets.
                 * @param states Must be empty for this unrestricted worker
                 * contract.
                 * @return Actual finite solution, including at a documented
                 * work cap.
                 */
                Solution<Scalar> fit(const Matrix<Scalar> &data,
                                     const Vector<Scalar> &targets,
                                     const CoordinateStates &states) const
                {
                    if (states.size())
                        throw std::invalid_argument(
                            "detailed CCD does not support coordinate "
                            "restrictions");
                    auto result = solve(data, targets, nullptr, nullptr);
                    if (result.status == Status::NumericalFailure)
                        throw std::runtime_error(
                            "numerical coordinate descent failure");
                    return std::move(result.solution);
                }

              private:
                Implementation
                    m_Implementation; ///< Configuration and immutable policy
                                      ///< prototypes.
            };

            template <
                CyclicCoordinateDescentImplementationLike ImplementationType>
            Solution<typename CyclicCoordinateDescentDetails<
                ImplementationType>::Scalar>
            CyclicCoordinateDescentDetails<ImplementationType>::fit(
                const Matrix<Scalar> &matData, const Vector<Scalar> &vectData,
                Solution<Scalar> initialSolution,
                const CoordinateStates &coordinateStates)
            {
                using Vector = Vector<Scalar>;
                using Solution = Solution<Scalar>;

                const auto n = static_cast<Index>(matData.cols());

                assert(matData.rows() == vectData.size() &&
                       "CCD worker must receive validated sample dimensions");
                assert((coordinateStates.size() == 0 ||
                        static_cast<Index>(coordinateStates.size()) == n) &&
                       "CCD worker restrictions must be empty or cover every "
                       "coordinate");

                Solution solution = std::move(initialSolution);
                if (solution.x.size() != n || !solution.x.allFinite() ||
                    !std::isfinite(solution.intercept))
                    throw std::invalid_argument(
                        "invalid coordinate descent initial solution");
                auto &x = solution.x;
                auto &intercept = solution.intercept;
                auto &dualityGap = solution.dualityGap;

                const auto subIndicesCase =
                    static_cast<Index>(coordinateStates.size()) == n;

                if (subIndicesCase)
                {
                    for (Index j = 0; j < n; ++j)
                    {
                        if (coordinateStates[j] == CoordinateState::Zero)
                        {
                            x[j] = static_cast<Scalar>(0);
                        }
                    }
                }

                const auto hasIntercept = m_Param.hasIntercept;
                if (!hasIntercept)
                {
                    intercept = static_cast<Scalar>(0);
                }

                Vector R = vectData - matData * x;
                if (hasIntercept)
                {
                    R.array() -= intercept;
                }

                const Vector zJs = matData.colwise().squaredNorm().transpose();
                if (!zJs.allFinite())
                    throw std::overflow_error(
                        "nonfinite coordinate descent column norms");

                Implementation implementation{m_Param};
                implementation.prepare(matData, vectData);

                unsigned int numberOfIterations = 0U;
                while (true)
                {
                    auto globalChange = static_cast<Scalar>(0);

                    // treat intercept first if any
                    if (hasIntercept)
                    {
                        const auto zJ = static_cast<Scalar>(matData.rows());

                        const auto oldIntercept = intercept;

                        const auto uIntercept = R.sum() + zJ * oldIntercept;

                        intercept =
                            implementation.stepIntercept(zJ, uIntercept);
                        if (!std::isfinite(intercept))
                            throw std::runtime_error(
                                "nonfinite coordinate descent intercept");

                        const auto interceptDiff = oldIntercept - intercept;

                        if (interceptDiff != static_cast<Scalar>(0))
                        {
                            R.array() += interceptDiff;

                            const auto interceptChange =
                                std::abs(interceptDiff);

                            if (interceptChange > globalChange)
                            {
                                globalChange = interceptChange;
                            }
                        }
                    }

                    const auto sweep = detail::cyclicCoordinateSweep(
                        x,
                        [&](Index j, Scalar current) -> std::optional<Scalar> {
                            if ((subIndicesCase && coordinateStates[j] ==
                                                       CoordinateState::Zero) ||
                                zJs[j] == Scalar(0))
                                return current;
                            const Scalar u =
                                matData.col(j).dot(R) + zJs[j] * current;
                            const Scalar value =
                                subIndicesCase && coordinateStates[j] ==
                                                      CoordinateState::Nonzero
                                    ? implementation.otherJ(zJs[j], u, j)
                                    : implementation.stepJ(zJs[j], u, j);
                            if (!std::isfinite(value))
                                return std::nullopt;
                            return value;
                        },
                        [&](Index j, Scalar difference) {
                            if (difference != Scalar(0))
                                R += (-difference) * matData.col(j);
                        });
                    if (!sweep.valid)
                        throw std::runtime_error(
                            "nonfinite coordinate descent update");
                    globalChange = std::max(globalChange, sweep.maximumChange);

                    if (m_Param.strategy == Strategy::Parallel)
                    {
                        if (globalChange <= m_Param.tolerance ||
                            numberOfIterations >=
                                m_Param.maximumNumberOfIterations)
                        {
                            m_ParallelConverged.test_and_set(
                                std::memory_order_relaxed);
                        }
                        else if (m_ParallelConverged.test(
                                     std::memory_order_relaxed))
                        {
                            break;
                        }
                    }

                    if (globalChange <= m_Param.tolerance)
                    {
                        break;
                    }

                    if (numberOfIterations >= m_Param.maximumNumberOfIterations)
                    {
                        break;
                    }

                    ++numberOfIterations;
                }

                dualityGap = implementation.computeDualityGap(
                    matData, vectData, coordinateStates, solution);
                if (!x.allFinite() || !R.allFinite() ||
                    !std::isfinite(dualityGap))
                    throw std::runtime_error(
                        "nonfinite coordinate descent solution or certificate");

                return solution;
            }

            template <
                CyclicCoordinateDescentImplementationLike ImplementationType>
            Solution<typename CyclicCoordinateDescentDetails<
                ImplementationType>::Scalar>
            CyclicCoordinateDescentDetails<ImplementationType>::fit(
                const Matrix<Scalar> &matData, const Vector<Scalar> &vectData,
                const CoordinateStates &coordinateStates)
            {
                using Matrix = Matrix<Scalar>;
                using Vector = Vector<Scalar>;
                using L2Regressor = PCGL2Regressor<Scalar>;
                using Solution = Solution<Scalar>;

                const auto n = static_cast<Index>(matData.cols());

                const auto hasIntercept = m_Param.hasIntercept;

                detail::validateData(matData, vectData);
                detail::validateStates(coordinateStates, n);

                // Implementations such as LASSO have no beta parameter;
                // a positive ridge seed is still a valid initialization.
                const auto initializationBeta = [&] {
                    if constexpr (requires { m_Param.beta; })
                        return m_Param.beta > Scalar(0) ? m_Param.beta
                                                        : Scalar(1);
                    else
                        return Scalar(1);
                }();
                if (m_Param.strategy != Strategy::Parallel)
                {
                    return finalizeSolution(
                        matData, vectData,
                        fit(matData, vectData,
                            m_Param.strategy ==
                                    Strategy::SequentialFromZeroSolution
                                ? Solution(Vector::Zero(n))
                                : L2Regressor(initializationBeta, hasIntercept)
                                      .fit(matData, vectData,
                                           m_Param.innerEpsilon,
                                           m_Param
                                               .innerMaximumNumberOfIterations,
                                           {}, coordinateStates),
                            coordinateStates));
                }
                else
                {
                    m_ParallelConverged.clear(std::memory_order_relaxed);

                    auto fromZeroFuture = std::async(
                        std::launch::async,
                        static_cast<Solution (
                            CyclicCoordinateDescentDetails::*)(
                            const Matrix &, const Vector &, Solution,
                            const CoordinateStates &)>(
                            &CyclicCoordinateDescentDetails::fit),
                        this, std::cref(matData), std::cref(vectData),
                        Solution(Vector::Zero(n)), std::cref(coordinateStates));

                    auto fromL2Solution =
                        fit(matData, vectData,
                            L2Regressor(initializationBeta, hasIntercept)
                                .fit(matData, vectData, m_Param.innerEpsilon,
                                     m_Param.innerMaximumNumberOfIterations, {},
                                     coordinateStates),
                            coordinateStates);

                    auto fromZeroSolution = fromZeroFuture.get();

                    if (fromZeroSolution.dualityGap <=
                        fromL2Solution.dualityGap)
                    {
                        return finalizeSolution(matData, vectData,
                                                std::move(fromZeroSolution));
                    }
                    else
                    {
                        return finalizeSolution(matData, vectData,
                                                std::move(fromL2Solution));
                    }
                }
            }

            /** @brief Shared unpenalized intercept update for coordinate
             * descent implementations.
             * @tparam ScalarType Floating-point coefficient and data type.
             */
            template <std::floating_point ScalarType> class ImplementationBase
            {
              public:
                /** @brief Floating-point scalar type. */
                using Scalar = ScalarType;

                /** @brief Minimize the unpenalized intercept subproblem.
                 * @param zJ Positive number of samples, the squared norm of the
                 * constant column.
                 * @param uIntercept Residual sum plus the sample count times
                 * the old intercept.
                 * @return Updated intercept uIntercept/zJ.
                 */
                Scalar stepIntercept(Scalar zJ, Scalar uIntercept) const
                {
                    return uIntercept / zJ;
                }
            };
        } // namespace leastsquares
    } // namespace linearmodel
} // namespace l0l2
