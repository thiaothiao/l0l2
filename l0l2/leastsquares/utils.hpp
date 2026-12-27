/**
 * @file
 * @brief Eigen data types, result storage, validation, and numerical helpers.
 */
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

/** @brief Public numerical types and solver families. */
namespace l0l2
{
    /** @brief Signed Eigen dimension and coordinate index type. */
    using Index = Eigen::Index;

    /** @brief Dynamic column vector type.
     * @tparam ScalarType Floating-point coefficient and data type.
     */
    template <std::floating_point ScalarType>
    using Vector = Eigen::Matrix<ScalarType, Eigen::Dynamic, 1>;

    /** @brief Dynamic column-major matrix type.
     * @tparam ScalarType Floating-point coefficient and data type.
     */
    template <std::floating_point ScalarType>
    using Matrix = Eigen::Matrix<ScalarType, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::ColMajor>;

    /** @brief Dynamic row-major matrix type used in path elimination.
     * @tparam ScalarType Floating-point coefficient and data type.
     */
    template <std::floating_point ScalarType>
    using RMMatrix = Eigen::Matrix<ScalarType, Eigen::Dynamic, Eigen::Dynamic,
                                   Eigen::RowMajor>;

    /** @brief Numerical sign, scalar optimization, and formatting helpers.
     * @tparam ScalarType Floating-point coefficient and data type.
     */
    template <std::floating_point ScalarType> class Utils final
    {
      public:
        /** @brief Floating-point scalar type. */
        using Scalar = ScalarType;

        /** @brief Numerical zero threshold: 1e-6 for float and 1e-8 otherwise.
         */
        static constexpr Scalar epsilon = std::is_same_v<Scalar, float>
                                              ? static_cast<Scalar>(1e-6)
                                              : static_cast<Scalar>(1e-8);

        /** @brief Return the sign bit as -1 or +1, including signed zero.
         * @param value Floating-point value to inspect.
         * @return Scalar -1 for a negative sign bit, otherwise +1.
         */
        static Scalar sign(Scalar value);

        /** @brief Evaluate the maximum of a concave scalar quadratic on a
         * closed interval.
         * @param a Quadratic coefficient, required to be nonpositive.
         * @param b Linear coefficient of the scalar quadratic.
         * @param c Constant term of the scalar quadratic.
         * @param s0 Lower endpoint of the closed scalar search interval.
         * @param s1 Upper endpoint of the closed scalar search interval.
         * @return Maximum objective value, not the maximizing coordinate.
         */
        static Scalar solveMaxConcaveQP1D(Scalar a, Scalar b, Scalar c,
                                          Scalar s0, Scalar s1);

        /** @brief Format vector entries as tab-separated fixed-point numbers.
         * @param size Number of digits after the decimal point in fixed-point
         * output.
         * @param other Vector to format without modifying it.
         * @return Formatted entries, or an empty string for an empty vector.
         */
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

    /** @brief Linear regression algorithms. */

    namespace linearmodel
    {
        /** @brief Least-squares regressors, parameter types, and diagnostics.
         */
        namespace leastsquares
        {
            /** @brief Coordinate restriction in a convex node relaxation. */
            enum class CoordinateState : std::uint8_t
            {
                /** @brief Apply the unconstrained convex penalty. */
                Unknown = 0U,
                /** @brief Use the nonzero/quadratic branch of the node
                   relaxation. */
                Nonzero,
                /** @brief Fix the corresponding coefficient to zero. */
                Zero
            };

            /** @brief Dynamic array of per-feature coordinate constraints. */
            using CoordinateStates =
                Eigen::Array<CoordinateState, Eigen::Dynamic, 1>;

            /** @brief Initialization or regularization-path traversal strategy.
             */
            enum class Strategy : std::uint8_t
            {
                /** @brief Initialize at zero coefficients or traverse from the
                   zero endpoint. */
                SequentialFromZeroSolution = 0U,
                /** @brief Initialize at ridge or traverse from the ridge
                   endpoint. */
                SequentialFromL2Solution,
                /** @brief Run the two initializations or path directions
                   concurrently. */
                Parallel
            };

            /** @brief Internal input-validation and certificate utilities. */

            namespace detail
            {
                /** @brief Test finiteness using constexpr-compatible
                 * comparisons.
                 * @param value Floating-point value to inspect.
                 * @return True exactly when the value is finite.
                 * @tparam Scalar Floating-point coefficient and data type.
                 */
                template <std::floating_point Scalar>
                constexpr bool isFinite(Scalar value) noexcept
                {
                    return value >= std::numeric_limits<Scalar>::lowest() &&
                           value <= std::numeric_limits<Scalar>::max();
                }

                /** @brief Require a finite, positive ridge coefficient.
                 * @param beta Positive squared L2 regularization coefficient.
                 * @throws std::invalid_argument If the stated parameter
                 * contract is violated.
                 * @tparam Scalar Floating-point coefficient and data type.
                 */
                template <std::floating_point Scalar>
                constexpr void validateRidgeBeta(Scalar beta)
                {
                    if (!isFinite(beta) || beta <= Scalar(0))
                        throw std::invalid_argument(
                            "ridge beta must be finite and positive");
                }

                /** @brief Validate scalar controls without sacrificing
                 * constexpr parameters.
                 * @param tolerance Finite, positive stopping tolerance for
                 * coordinate changes.
                 * @param iterations Nonzero coordinate descent sweep limit.
                 * @param innerTolerance Finite, positive tolerance for ridge
                 * initialization.
                 * @param innerIterations Nonzero iteration limit for ridge
                 * initialization.
                 * @param strategy Initialization strategy: zero, ridge, or both
                 * concurrently.
                 * @throws std::invalid_argument If the stated parameter
                 * contract is violated.
                 * @tparam Scalar Floating-point coefficient and data type.
                 */
                template <std::floating_point Scalar>
                constexpr void validateControls(Scalar tolerance,
                                                unsigned int iterations,
                                                Scalar innerTolerance,
                                                unsigned int innerIterations,
                                                Strategy strategy)
                {
                    if (!isFinite(tolerance) || tolerance <= Scalar(0) ||
                        !iterations || !isFinite(innerTolerance) ||
                        innerTolerance <= Scalar(0) || !innerIterations ||
                        (strategy != Strategy::SequentialFromZeroSolution &&
                         strategy != Strategy::SequentialFromL2Solution &&
                         strategy != Strategy::Parallel))
                        throw std::invalid_argument(
                            "invalid coordinate descent controls");
                }

                /** @brief Check dimensions before Eigen expressions and scan
                 * data once per public fit.
                 * @param a Finite sample-by-feature design matrix.
                 * @param b Finite target vector with one entry per sample.
                 * @throws std::invalid_argument If the stated parameter
                 * contract is violated.
                 * @tparam Scalar Floating-point coefficient and data type.
                 */
                template <std::floating_point Scalar>
                void validateData(const Matrix<Scalar> &a,
                                  const Vector<Scalar> &b)
                {
                    if (!a.rows() || !a.cols() || a.rows() != b.size() ||
                        !a.allFinite() || !b.allFinite())
                        throw std::invalid_argument(
                            "invalid regression data: dimensions or nonfinite "
                            "entries");
                }

                /** @brief Reject invalid coordinate-state arrays before
                 * indexing them.
                 * @param states Empty array or one coordinate constraint per
                 * feature.
                 * @param columns Number of features expected in the
                 * coordinate-state array.
                 * @throws std::invalid_argument If the stated parameter
                 * contract is violated.
                 */
                inline void validateStates(const CoordinateStates &states,
                                           Index columns)
                {
                    if (states.size() && states.size() != columns)
                        throw std::invalid_argument(
                            "invalid coordinate-state dimensions");
                    for (const auto state : states)
                        if (state != CoordinateState::Unknown &&
                            state != CoordinateState::Zero &&
                            state != CoordinateState::Nonzero)
                            throw std::invalid_argument(
                                "invalid coordinate state");
                }

                /** @brief Reject nonfinite certificates; retain relative-gap
                 * normalization for existing solvers.
                 * @param primal Finite, nonnegative primal objective value.
                 * @param gap Finite unnormalized primal-dual or Fenchel gap.
                 * @return Nonnegative gap/primal for positive primal, or the
                 * unnormalized gap otherwise.
                 * @throws std::runtime_error If an objective, result, or
                 * certificate is nonfinite.
                 * @tparam Scalar Floating-point coefficient and data type.
                 */
                template <std::floating_point Scalar>
                Scalar relativeGap(Scalar primal, Scalar gap)
                {
                    if (!std::isfinite(primal) || !std::isfinite(gap))
                        throw std::runtime_error(
                            "nonfinite regression objective or certificate");
                    const Scalar result =
                        std::max(Scalar(0), gap) /
                        (primal > Scalar(0) ? primal : Scalar(1));
                    if (!std::isfinite(result))
                        throw std::runtime_error(
                            "nonfinite relative regression certificate");
                    return result;
                }
            } // namespace detail

            /** @brief Owned regression result, including optional diagnostics.
             * @details Vector inputs are copied from lvalues and moved from
             * rvalues. delta, grad, and dualityGap are populated according to
             * the selected solver; not all solvers provide every diagnostic.
             * @tparam ScalarType Floating-point coefficient and data type.
             */
            template <std::floating_point ScalarType> struct Solution
            {
                /** @brief Floating-point scalar type. */
                using Scalar = ScalarType;

                /** @brief Construct owned coefficients and solver diagnostic
                 * state.
                 * @param deltaInput Initial threshold metadata; defaults to the
                 * maximum scalar sentinel.
                 * @param xInput Coefficient vector to own; lvalues are copied
                 * and rvalues moved.
                 * @param gradInput Loss-gradient vector to own; may be empty
                 * when unavailable.
                 */
                Solution(Scalar deltaInput = std::numeric_limits<Scalar>::max(),
                         Vector<Scalar> xInput = {},
                         Vector<Scalar> gradInput = {},
                         Scalar interceptInput = static_cast<Scalar>(0))
                    : delta{deltaInput}, x{std::move(xInput)},
                      intercept{interceptInput},
                      dualityGap{static_cast<Scalar>(0)},
                      grad{std::move(gradInput)}
                {
                }

                /** @brief Construct owned coefficients and solver diagnostic
                 * state.
                 * @param xInput Coefficient vector to own; lvalues are copied
                 * and rvalues moved.
                 * @param interceptInput Initial intercept, zero for an
                 * uncentered model.
                 */
                Solution(Vector<Scalar> &&xInput,
                         Scalar interceptInput = static_cast<Scalar>(0))
                    : delta{static_cast<Scalar>(0)}, x{std::move(xInput)},
                      intercept{interceptInput},
                      dualityGap{static_cast<Scalar>(0)}
                {
                }

                /** @brief Construct owned coefficients and solver diagnostic
                 * state.
                 * @param n Number of coefficients and gradient entries to
                 * initialize to zero.
                 */
                Solution(Index n)
                    : delta{std::numeric_limits<Scalar>::max()},
                      x{Vector<Scalar>::Zero(n)},
                      intercept{static_cast<Scalar>(0)},
                      dualityGap{static_cast<Scalar>(0)},
                      grad{Vector<Scalar>::Zero(n)}
                {
                }

                /** @brief Copy construction preserves owned configuration or
                 * result values. */
                Solution(const Solution &) = default;
                /** @brief Assign all owned coefficients and diagnostic fields
                 * by copy or move.
                 * @return Reference to this object when assignment is
                 * available.
                 */
                Solution &operator=(const Solution &) = default;

                /** @brief Move construction transfers movable state; const
                 * parameter members retain their values. */
                Solution(Solution &&) = default;
                /** @brief Assign all owned coefficients and diagnostic fields
                 * by copy or move.
                 * @return Reference to this object when assignment is
                 * available.
                 */
                Solution &operator=(Solution &&) = default;

                /** @brief Configured BCR threshold, or solver-specific path
                 * threshold. */
                Scalar delta;
                /** @brief Owned regression coefficients. */
                Vector<Scalar> x;
                /** @brief Unpenalized fitted intercept, or zero when disabled.
                 */
                Scalar intercept;
                /** @brief Solver-specific optimality certificate; ridge leaves
                 * the default value. */
                Scalar dualityGap;
                /** @brief CCD loss gradient A.transpose()*(A*x+intercept-b),
                 * empty when unavailable. */
                Vector<Scalar> grad;
            };
        } // namespace leastsquares
    } // namespace linearmodel
} // namespace l0l2
