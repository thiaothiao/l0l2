/**
 * @file
 * @brief Compile-time conversions between BCR and Lasso penalty parameters.
 */
#pragma once

#include <concepts>

namespace l0l2
{
    namespace linearmodel
    {
        namespace leastsquares
        {
            /** @brief Algebraic BCR/Lasso parameter conversions. */
            namespace param
            {
                /** @brief Convert BCR parameters to the corresponding Lasso
                 * coefficient.
                 * @param beta Positive squared L2 regularization coefficient.
                 * @param delta Nonnegative BCR threshold separating linear and
                 * quadratic penalty regions.
                 * @return The coefficient 2*beta*delta.
                 * @tparam ScalarType Floating-point coefficient and data type.
                 */
                template <std::floating_point ScalarType>
                [[nodiscard]] constexpr ScalarType
                getGamma(ScalarType beta, ScalarType delta) noexcept
                {
                    return static_cast<ScalarType>(2) * delta * beta;
                }

                /** @brief Recover the BCR threshold from beta and gamma.
                 * @pre beta > 0.
                 * @param beta Positive squared L2 regularization coefficient.
                 * @param gamma Nonnegative L1 penalty coefficient; soft
                 * thresholding uses gamma/2.
                 * @return The ratio gamma/(2*beta); beta must be positive.
                 * @tparam ScalarType Floating-point coefficient and data type.
                 */
                template <std::floating_point ScalarType>
                [[nodiscard]] constexpr ScalarType
                getDelta(ScalarType beta, ScalarType gamma) noexcept
                {
                    return gamma / (static_cast<ScalarType>(2) * beta);
                }

                /** @brief Recover beta from the BCR threshold and Lasso
                 * coefficient.
                 * @pre delta > 0.
                 * @param delta Nonnegative BCR threshold separating linear and
                 * quadratic penalty regions.
                 * @param gamma Nonnegative L1 penalty coefficient; soft
                 * thresholding uses gamma/2.
                 * @return The ratio gamma/(2*delta); delta must be positive.
                 * @tparam ScalarType Floating-point coefficient and data type.
                 */
                template <std::floating_point ScalarType>
                [[nodiscard]] constexpr ScalarType
                getBeta(ScalarType delta, ScalarType gamma) noexcept
                {
                    return gamma / (static_cast<ScalarType>(2) * delta);
                }
            } // namespace param
        } // namespace leastsquares
    } // namespace linearmodel
} // namespace l0l2
