/**
 * @file
 * @brief Library identity and version constants.
 */
#pragma once

#include <string_view>

namespace l0l2
{
    /** @brief Compile-time library identity exposed to Python. */
    namespace metadata
    {
        /** @brief Semantic version exposed by the C++ and Python APIs. */
        inline constexpr std::string_view libVersion = "0.1.0";
        /** @brief Library and Python extension name. */
        inline constexpr std::string_view libName = "l0l2";
        /** @brief Library vendor name. */
        inline constexpr std::string_view libVendor = "Inulo";
        /** @brief Human-readable library description. */
        inline constexpr std::string_view libTitle =
            "A C++ header-only library for solving Sparse Modeling Problems "
            "via Biconjugate Convex Relaxations";
        /** @brief Vendor-domain placeholder; not a validated service URL. */
        inline constexpr std::string_view libDomain = "?.com";
    } // namespace metadata
} // namespace l0l2
