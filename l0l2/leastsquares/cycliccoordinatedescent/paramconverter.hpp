#pragma once

#include <concepts>

namespace l0l2
{
    namespace linearmodel
    {
        namespace leastsquares
        {
            namespace param
            {
                /** @brief Convert BCR parameters to the Lasso penalty, 2*beta*delta. */
                template<std::floating_point ScalarType>
                [[nodiscard]] constexpr ScalarType getGamma(ScalarType beta, ScalarType delta) noexcept
                {
                    return static_cast<ScalarType>(2) * delta * beta;
                }

                /** @brief Recover delta from beta and gamma. @pre beta > 0. */
                template<std::floating_point ScalarType>
                [[nodiscard]] constexpr ScalarType getDelta(ScalarType beta, ScalarType gamma) noexcept
                {
                    return gamma / (static_cast<ScalarType>(2) * beta);
                }

                /** @brief Recover beta from delta and gamma. @pre delta > 0. */
                template<std::floating_point ScalarType>
                [[nodiscard]] constexpr ScalarType getBeta(ScalarType delta, ScalarType gamma) noexcept
                {
                    return gamma / (static_cast<ScalarType>(2) * delta);
                }
            }
        }
    }
} // namespace l0l2
