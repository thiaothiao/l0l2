/** @file
 * @brief Precision-separated SPCA Python registration entry points.
 */
#pragma once
#include <pybind11/pybind11.h>

/** @brief Native Python binding helpers, separate from numerical solver
 * policies. */
namespace l0l2::python
{
    /** @brief Register precision-independent SPCA enums.
     * @param module Existing linearmodel Python submodule.
     */
    void bindSPCACommon(pybind11::module_ &module);
    /** @brief Register single-precision SPCA parameters, results and solver.
     * @param module Existing linearmodel Python submodule.
     */
    void bindSPCAFloat(pybind11::module_ &module);
    /** @brief Register double-precision SPCA parameters, results and solver.
     * @param module Existing linearmodel Python submodule.
     */
    void bindSPCADouble(pybind11::module_ &module);

    /** @brief Loading objective selected by the Python facade. */
    enum class SPCAEngine
    {
        BCR,  ///< Fixed beta curvature.
        WBCR, ///< Fixed canonical curvature at least beta.
        OTR,  ///< Fixed nonnegative matrix-admissible canonical curvature.
        WBCREnvelope, ///< Independent fixed-polytope WBCR envelopes.
        OTREnvelope   ///< Independent fixed-polytope OTR envelopes.
    };
    /** @brief Existing numerical point solver selected for SPCA loading
     * subproblems. */
    enum class SPCAInnerSolver
    {
        CCD,         ///< Coordinate descent.
        Continuation ///< Rank-aware continuation stopped at the requested
                     ///< delta.
    };
    /** @brief Concrete orthogonal block update selected by Python. */
    enum class SPCAOrthogonalMethod
    {
        SVD,  ///< Thin-SVD Procrustes.
        Polar ///< Validated eigen-polar update with null-space completion.
    };
} // namespace l0l2::python
