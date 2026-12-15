/** @file
 * @brief Owned cardinality-slice and least-squares-extremum result bindings.
 */
#pragma once
#include "solver_models.hpp"
#include <l0l2/leastsquares/linear/pathcardinality.hpp>

namespace l0l2::python
{
    /** @brief Register scalar-specific cardinality analysis value types once.
     * @param module Existing least-squares submodule.
     * @param suffix Precision suffix.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <std::floating_point Scalar>
    void bindPathCardinality(pybind11::module_ &module,
                             const std::string &suffix)
    {
        namespace py = pybind11;
        namespace ls = linearmodel::leastsquares;
        using Piece = ls::PathCardinalitySegment<Scalar>;
        using Extremum = ls::PathLossExtremum<Scalar>;
        using Group = ls::PathCardinalityGroup<Scalar>;
        if (py::hasattr(module, ("PathCardinalityGroup" + suffix).c_str()))
            return;
        auto piece = py::class_<Piece>(
            module, ("PathCardinalitySegment" + suffix).c_str());
        ownedField(piece, "begin", &Piece::begin);
        ownedField(piece, "end", &Piece::end);
        piece.def_readonly("beginClosed", &Piece::beginClosed)
            .def_readonly("endClosed", &Piece::endClosed)
            .def_readonly("deltaLower", &Piece::deltaLower)
            .def_readonly("deltaUpper", &Piece::deltaUpper)
            .def_readonly("analytic", &Piece::analytic)
            .def_readonly("relocation", &Piece::relocation)
            .def_readonly("sourceSegment", &Piece::sourceSegment)
            .def_readonly("sourceInCurve", &Piece::sourceInCurve)
            .def_readonly("fractionBegin", &Piece::fractionBegin)
            .def_readonly("fractionEnd", &Piece::fractionEnd);
        auto extremum =
            py::class_<Extremum>(module, ("PathLossExtremum" + suffix).c_str());
        ownedField(extremum, "solution", &Extremum::solution);
        ownedField(extremum, "limit", &Extremum::limit);
        extremum.def_readonly("loss", &Extremum::loss)
            .def_property_readonly("attained", &Extremum::attained);
        auto group = py::class_<Group>(
            module, ("PathCardinalityGroup" + suffix).c_str());
        group.def_readonly("cardinality", &Group::cardinality);
        group.def_readonly("beta", &Group::beta);
        ownedField(group, "segments", &Group::segments);
        ownedField(group, "minimum", &Group::minimum);
        ownedField(group, "maximum", &Group::maximum);
        ownedField(group, "minimumRegularized", &Group::minimumRegularized);
        ownedField(group, "maximumRegularized", &Group::maximumRegularized);
    }
} // namespace l0l2::python
