#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <iomanip>
#include <ios>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <Eigen/Dense>

namespace l0l2
{
    using Index = Eigen::Index;

    template <std::floating_point ScalarType>
    using Vector = Eigen::Matrix<ScalarType, Eigen::Dynamic, 1>;

    template <std::floating_point ScalarType>
    using Matrix = Eigen::Matrix<ScalarType, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::ColMajor>;

    template <std::floating_point ScalarType>
    using RMMatrix = Eigen::Matrix<ScalarType, Eigen::Dynamic, Eigen::Dynamic,
                                   Eigen::RowMajor>;

    template <std::floating_point ScalarType> class Utils final
    {
      public:
        using Scalar = ScalarType;

        static constexpr Scalar epsilon = std::is_same_v<Scalar, float>
                                              ? static_cast<Scalar>(1e-6)
                                              : static_cast<Scalar>(1e-8);

        static Scalar sign(Scalar value);

        static Scalar solveMaxConcaveQP1D(Scalar a, Scalar b, Scalar c,
                                          Scalar s0, Scalar s1);

        static std::string print(std::streamsize size,
                                 const Vector<Scalar> &other);
    };

    template <std::floating_point ScalarType>
    inline Utils<ScalarType>::Scalar Utils<ScalarType>::sign(Scalar value)
    {
        return std::signbit(value) ? static_cast<Scalar>(-1)
                                   : static_cast<Scalar>(1);
    }

    template <std::floating_point ScalarType>
    Utils<ScalarType>::Scalar
    Utils<ScalarType>::solveMaxConcaveQP1D(Scalar a, Scalar b, Scalar c,
                                           Scalar s0, Scalar s1)
    {
        if (a == static_cast<Scalar>(0))
        {
            return std::max(b * s0, b * s1) + c;
        }

        auto sol = -static_cast<Scalar>(0.5) * b / a;
        if (sol < s0)
        {
            sol = s0;
        }
        else if (sol > s1)
        {
            sol = s1;
        }

        return a * sol * sol + b * sol + c;
    }

    template <std::floating_point ScalarType>
    std::string Utils<ScalarType>::print(std::streamsize size,
                                         const Vector<Scalar> &other)
    {
        std::stringstream out;

        out << std::fixed << std::setprecision(size);

        const auto n = static_cast<Index>(other.size());
        for (Index i = 0; i < n - 1; ++i)
        { // Not auto vectorized
            out << other[i] << "\t";
        }

        if (n > 0)
        {
            out << other[n - 1];
        }

        return out.str();
    }

    namespace linearmodel
    {
        namespace leastsquares
        {
            enum class CoordinateState : std::uint8_t
            {
                Unknown = 0U,
                Nonzero,
                Zero
            };

            using CoordinateStates =
                Eigen::Array<CoordinateState, Eigen::Dynamic, 1>;

            enum class Strategy : std::uint8_t
            {
                SequentialFromZeroSolution = 0U,
                SequentialFromL2Solution,
                Parallel
            };

            namespace detail
            {
                template <std::floating_point Scalar>
                constexpr bool isFinite(Scalar value) noexcept
                {
                    return value >= std::numeric_limits<Scalar>::lowest() &&
                           value <= std::numeric_limits<Scalar>::max();
                }

                template <std::floating_point Scalar>
                constexpr void validateRidgeBeta(Scalar beta)
                {
                    if (!isFinite(beta) || beta <= Scalar(0))
                        throw std::invalid_argument("ridge beta must be finite and positive");
                }

                /** @brief Validate scalar controls without sacrificing constexpr parameters. */
                template <std::floating_point Scalar>
                constexpr void validateControls(Scalar tolerance, unsigned int iterations,
                                                Scalar innerTolerance, unsigned int innerIterations,
                                                Strategy strategy)
                {
                    if (!isFinite(tolerance) || tolerance <= Scalar(0) || !iterations ||
                        !isFinite(innerTolerance) || innerTolerance <= Scalar(0) || !innerIterations ||
                        (strategy != Strategy::SequentialFromZeroSolution &&
                         strategy != Strategy::SequentialFromL2Solution && strategy != Strategy::Parallel))
                        throw std::invalid_argument("invalid coordinate descent controls");
                }

                /** @brief Check dimensions before Eigen expressions and scan data once per public fit. */
                template <std::floating_point Scalar>
                void validateData(const Matrix<Scalar> &a, const Vector<Scalar> &b)
                {
                    if (!a.rows() || !a.cols() || a.rows() != b.size() ||
                        !a.allFinite() || !b.allFinite())
                        throw std::invalid_argument("invalid regression data: dimensions or nonfinite entries");
                }

                /** @brief Reject invalid coordinate-state arrays before indexing them. */
                inline void validateStates(const CoordinateStates &states, Index columns)
                {
                    if (states.size() && states.size() != columns)
                        throw std::invalid_argument("invalid coordinate-state dimensions");
                    for (const auto state : states)
                        if (state != CoordinateState::Unknown && state != CoordinateState::Zero &&
                            state != CoordinateState::Nonzero)
                            throw std::invalid_argument("invalid coordinate state");
                }

                /** @brief Reject nonfinite certificates; retain relative-gap normalization for existing solvers. */
                template <std::floating_point Scalar>
                Scalar relativeGap(Scalar primal, Scalar gap)
                {
                    if (!std::isfinite(primal) || !std::isfinite(gap))
                        throw std::runtime_error("nonfinite regression objective or certificate");
                    const Scalar result = std::max(Scalar(0), gap) /
                                          (primal > Scalar(0) ? primal : Scalar(1));
                    if (!std::isfinite(result))
                        throw std::runtime_error("nonfinite relative regression certificate");
                    return result;
                }
            } // namespace detail

            /** @brief Owned regression result, including optional diagnostics.
             * @details Vector inputs are copied from lvalues and moved from
             * rvalues. delta, grad, and dualityGap are populated according to
             * the selected solver; not all solvers provide every diagnostic.
             */
            template <std::floating_point ScalarType> struct Solution
            {
                using Scalar = ScalarType;

                Solution(Scalar deltaInput = std::numeric_limits<Scalar>::max(),
                         Vector<Scalar> xInput = {},
                         Vector<Scalar> gradInput = {})
                    : delta{deltaInput}, x{std::move(xInput)},
                      intercept{static_cast<Scalar>(0)},
                      dualityGap{static_cast<Scalar>(0)}, grad{std::move(gradInput)}
                {
                }

                Solution(Vector<Scalar> &&xInput,
                         Scalar interceptInput = static_cast<Scalar>(0))
                    : delta{static_cast<Scalar>(0)},
                      x{std::move(xInput)},
                      intercept{interceptInput},
                      dualityGap{static_cast<Scalar>(0)}
                {
                }

                Solution(Index n)
                    : delta{std::numeric_limits<Scalar>::max()},
                      x{Vector<Scalar>::Zero(n)},
                      intercept{static_cast<Scalar>(0)},
                      dualityGap{static_cast<Scalar>(0)},
                      grad{Vector<Scalar>::Zero(n)}
                {
                }

                Solution(const Solution &) = default;
                Solution &operator=(const Solution &) = default;

                Solution(Solution &&) = default;
                Solution &operator=(Solution &&) = default;

                Scalar delta;
                Vector<Scalar> x;
                Scalar intercept;
                Scalar dualityGap;
                Vector<Scalar> grad;
            };
        } // namespace leastsquares
    } // namespace linearmodel
} // namespace l0l2
