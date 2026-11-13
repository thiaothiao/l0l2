/** @file
 * @brief Complete least-squares solver binding entry points and facade enums.
 */
#pragma once
#include <pybind11/pybind11.h>

namespace l0l2::python
{
    /** @brief Register shared exact cardinality state and arithmetic once.
     * @param module Existing linearmodel submodule.
     */
    void bindCardinalityCommon(pybind11::module_ &module);
    /** @brief Register single-precision exact cardinality paths.
     * @param module Existing linearmodel submodule.
     */
    void bindCardinalityFloat(pybind11::module_ &module);
    /** @brief Register double-precision exact cardinality paths.
     * @param module Existing linearmodel submodule.
     */
    void bindCardinalityDouble(pybind11::module_ &module);
    /** @brief Fixed coefficient adapter used by the shared continuation facade.
     */
    enum class PathModelKind
    {
        BCR,            ///< Original BCR.
        LegacyWeighted, ///< Simplex-weight WBCR adapter.
        DirectQ,        ///< Matrix-admissible WBCR q.
        CanonicalKappa  ///< OTR canonical curvature.
    };
    /** @brief Existing scalar tie rules available to Python point solves. */
    enum class CurvatureTiePolicy
    {
        Closest,   ///< Closest feasible current coordinate.
        Zero,      ///< Zero endpoint.
        Threshold, ///< Nonzero threshold endpoint.
        Midpoint   ///< Midpoint of a flat interval.
    };
    /** @brief Concrete lower-bound family composed into the shared support-tree
     * engine. */
    enum class BBBoundFamily
    {
        BCR,      ///< Reduced BCR.
        StateBCR, ///< Unreduced state-aware BCR compatibility bound.
        WBCR,     ///< Fixed original-coordinate direct-q WBCR.
        OTR,      ///< Fixed-polytope optimized OTR bound.
        StateWBCR ///< Explicit paid-state direct-q CCD bound.
    };
    /** @brief Available concrete projected-curvature backends. */
    enum class CurvatureProjectionBackend
    {
        Unavailable, ///< No SDP backend supplied.
        Orthogonal   ///< Exact stored-diagonal box projection only.
    };
    /** @brief Register precision-independent solver status and policy enums.
     * @param module Existing linearmodel submodule.
     */
    void bindSolverEnums(pybind11::module_ &module);
    /** @brief Register single-precision detailed coordinate descent and
     * immutable parameters.
     * @param module Existing linearmodel submodule.
     */
    void bindSolverCCDFloat(pybind11::module_ &module);
    /** @brief Register double-precision detailed coordinate descent and
     * immutable parameters.
     * @param module Existing linearmodel submodule.
     */
    void bindSolverCCDDouble(pybind11::module_ &module);
    /** @brief Register single-precision node partition/reduction functions.
     * @param module Existing linearmodel submodule.
     */
    void bindSolverPartitionFloat(pybind11::module_ &module);
    /** @brief Register double-precision node partition/reduction functions.
     * @param module Existing linearmodel submodule.
     */
    void bindSolverPartitionDouble(pybind11::module_ &module);
    /** @brief Register common single-precision coefficients, validation and
     * bound diagnostics.
     * @param module Existing linearmodel submodule.
     */
    void bindSolverDiagnosticsFloat(pybind11::module_ &module);
    /** @brief Register common double-precision coefficients, validation and
     * bound diagnostics.
     * @param module Existing linearmodel submodule.
     */
    void bindSolverDiagnosticsDouble(pybind11::module_ &module);
    /** @brief Register single-precision direct/canonical point solvers.
     * @param module Existing linearmodel submodule.
     */
    void bindSolverPointFloat(pybind11::module_ &module);
    /** @brief Register double-precision direct/canonical point solvers.
     * @param module Existing linearmodel submodule.
     */
    void bindSolverPointDouble(pybind11::module_ &module);
    /** @brief Register single-precision continuation and path queries.
     * @param module Existing linearmodel submodule.
     */
    void bindSolverPathFloat(pybind11::module_ &module);
    /** @brief Register double-precision continuation and path queries.
     * @param module Existing linearmodel submodule.
     */
    void bindSolverPathDouble(pybind11::module_ &module);
    /** @brief Register single-precision OTR construction and outer
     * optimization.
     * @param module Existing linearmodel submodule.
     */
    void bindSolverOTRFloat(pybind11::module_ &module);
    /** @brief Register double-precision OTR construction and outer
     * optimization.
     * @param module Existing linearmodel submodule.
     */
    void bindSolverOTRDouble(pybind11::module_ &module);
    /** @brief Register single-precision composed branch and bound.
     * @param module Existing linearmodel submodule.
     */
    void bindSolverBBFloat(pybind11::module_ &module);
    /** @brief Register double-precision composed branch and bound.
     * @param module Existing linearmodel submodule.
     */
    void bindSolverBBDouble(pybind11::module_ &module);
} // namespace l0l2::python
