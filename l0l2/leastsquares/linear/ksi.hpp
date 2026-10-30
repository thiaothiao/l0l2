/** @file
 * @brief Public BCRKSI and WBCRKSI aliases over one coefficient-driven engine.
 */
#pragma once
#include <l0l2/leastsquares/linear/bcrnew.hpp>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Original BCR continuation with canonical xi queries.
     * @tparam Scalar Floating-point coefficient type.
     * @tparam Strategies Constrained static solver backend composition.
     */
    template <std::floating_point Scalar,
              class Strategies = PathStrategies<Scalar>>
    using BCRKSI = BCRNEW<Scalar, BCRKSIModel<Scalar>, Strategies>;

    /** @brief Fixed-weight BCR continuation, with optional explicit relocation.
     * @tparam Scalar Floating-point coefficient type.
     * @tparam Strategies Constrained static solver backend composition.
     */
    template <std::floating_point Scalar,
              class Strategies = PathStrategies<Scalar>>
    using WBCRKSI = BCRNEW<Scalar, WBCRKSIModel<Scalar>, Strategies>;

    /** @brief Canonical direct-q WBCRKSI path; legacy weights remain an
     * adapter.
     * @tparam Scalar Floating-point coefficient type.
     * @tparam Strategies Static continuation backend composition.
     * @tparam Validator Static matrix-domain validation policy.
     */
    template <std::floating_point Scalar,
              class Strategies = PathStrategies<Scalar>,
              class Validator = DenseCurvatureValidator<Scalar>>
    using WBCRKSIQ =
        BCRNEW<Scalar, WBCRKSIQModel<Scalar, Validator>, Strategies>;
    /** @brief Positive-kappa OTR continuation using the same path engine.
     * @tparam Scalar Floating-point data type.
     * @tparam Strategies Static path backend composition.
     */
    template <std::floating_point Scalar,
              class Strategies = PathStrategies<Scalar>>
    using OTRKSI = BCRNEW<Scalar, OTRKappaModel<Scalar>, Strategies>;
} // namespace l0l2::linearmodel::leastsquares
