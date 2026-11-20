/** @file
 * @brief Precision-specific explicit/reduced partition and child-domain OTR
 * APIs.
 */
#pragma once
#include "partition_binding_utils.hpp"
#include "partition_path_bindings.hpp"
#include "solver_models.hpp"
#include <l0l2/leastsquares/partitioned.hpp>

namespace l0l2::python
{
    /** @brief Register stateless partition solve functions with call-local
     * worker workspaces.
     * @param module Existing linearmodel submodule, after point and OTR result
     * registrations.
     * @param suffix Precision suffix.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    void bindSolverPartition(pybind11::module_ &module,
                             const std::string &suffix)
    {
        namespace py = pybind11;
        namespace ls = linearmodel::leastsquares;
        using Native =
            ls::DirectQWeightedBCRRegressor<Scalar, PythonCurvatureTie>;
        using Solver = ls::PartitionedCurvatureSolver<Scalar, Native>;
        using Result = typename Solver::Result;
        using Refinement = ls::CCDNodeCurvatureRefinement<Scalar>;
        using Selection = ls::CCDNodeCurvatureSelection<Scalar>;
        using Family = ls::CCDNodeCurvatureFamily;
        if (!py::hasattr(module, "CCDNodeCurvatureFamily"))
            py::enum_<Family>(module, "CCDNodeCurvatureFamily")
                .value("Disabled", Family::Disabled)
                .value("ProjectedMaximum", Family::ProjectedMaximum)
                .value("ProjectedUniformActive", Family::ProjectedUniformActive)
                .value("RidgeMaximum", Family::RidgeMaximum);
        py::class_<Selection>(module,
                              ("CCDNodeCurvatureSelection" + suffix).c_str())
            .def_property_readonly(
                "d", [](const Selection &value) { return value.d; })
            .def_property_readonly(
                "eta", [](const Selection &value) { return value.eta; })
            .def_property_readonly(
                "kappa", [](const Selection &value) { return value.kappa; })
            .def_readonly("multiplier", &Selection::multiplier)
            .def_readonly("activeCount", &Selection::activeCount);
        py::class_<Refinement>(module,
                               ("CCDNodeCurvatureRefinement" + suffix).c_str())
            .def(py::init<>())
            .def_readwrite("family", &Refinement::family)
            .def_readwrite("shrinkFraction", &Refinement::shrinkFraction)
            .def("select", &Refinement::select, py::arg("reducedData"),
                 py::arg("beta"), py::arg("avoidGram") = false);
        using PublicStatus = typename ls::DirectQWeightedBCRRegressor<
            double, PythonCurvatureTie>::Status;
        py::class_<Result>(module, ("PartitionSolveResult" + suffix).c_str())
            .def_property_readonly(
                "point", [](const Result &value) { return value.point; })
            .def_property_readonly(
                "termination",
                [](const Result &value) -> py::object {
                    return value.termination
                               ? py::cast(static_cast<PublicStatus>(
                                     *value.termination))
                               : py::none();
                })
            .def_readonly("reduction", &Result::reduction)
            .def_readonly("reductionIdentity", &Result::reductionIdentity)
            .def_property_readonly(
                "refinement",
                [](const Result &value) { return value.refinement; })
            .def_readonly("localToOriginal", &Result::localToOriginal)
            .def_readonly("originalToLocal", &Result::originalToLocal);
        module.def(
            ("solvePartitionedCurvature" + suffix).c_str(),
            [](Matrix<Scalar> data, Vector<Scalar> targets,
               typename Native::Param options, const py::object &states,
               ls::PartitionExecution execution,
               std::optional<typename Native::Result> warm,
               std::optional<Vector<Scalar>> initial, Refinement refinement) {
                const auto partition = ccdRestrictions(states);
                typename Solver::Workspace workspace;
                py::gil_scoped_release release;
                Solver solver;
                solver.refinement = std::move(refinement);
                auto result =
                    solver.solve(data, targets, std::move(options), partition,
                                 workspace, execution, warm ? &*warm : nullptr,
                                 initial ? &*initial : nullptr);
                if (result.point)
                    result.point->tiePolicy = PythonCurvatureTie{}.label();
                return result;
            },
            py::arg("data"), py::arg("targets"), py::arg("param"),
            py::arg("states") = py::none(),
            py::arg("execution") = ls::PartitionExecution::ExplicitStates,
            py::arg("warm") = py::none(), py::arg("initial") = py::none(),
            py::arg("refinement") = Refinement{});
        using Outer = ls::PartitionedOTRSolver<Scalar>;
        using OuterResult = ls::PartitionOTRResult<Scalar>;
        py::class_<OuterResult>(module, ("PartitionOTRResult" + suffix).c_str())
            .def_readonly("reduction", &OuterResult::reduction)
            .def_property_readonly(
                "outer", [](const OuterResult &value) { return value.outer; })
            .def_property_readonly(
                "solution",
                [](const OuterResult &value) { return value.solution; })
            .def_property_readonly(
                "evaluation",
                [](const OuterResult &value) { return value.evaluation; })
            .def_readonly("numericalLower", &OuterResult::numericalLower)
            .def_readonly("certifiedLowerBound",
                          &OuterResult::certifiedLowerBound)
            .def_readonly("saddleUpper", &OuterResult::saddleUpper)
            .def_readonly("reductionIdentity", &OuterResult::reductionIdentity)
            .def_readonly("localToOriginal", &OuterResult::localToOriginal)
            .def_readonly("originalToLocal", &OuterResult::originalToLocal);
        module.def(("solvePartitionedOTR" + suffix).c_str(),
                   [](Matrix<Scalar> data, Vector<Scalar> targets, Scalar beta,
                      Scalar delta, const py::object &states,
                      ls::OTROptions<Scalar> options, bool intercept) {
                       const auto partition = ccdRestrictions(states);
                       typename Outer::Workspace workspace;
                       py::gil_scoped_release release;
                       return Outer{}.solve(data, targets, beta, delta,
                                            partition, options, workspace,
                                            intercept);
                   },
                   py::arg("data"), py::arg("targets"), py::arg("beta"),
                   py::arg("delta"), py::arg("states") = py::none(),
                   py::arg("options") = ls::OTROptions<Scalar>{},
                   py::arg("withIntercept") = false);
        bindPartitionPath<Scalar>(module, suffix);
    }
} // namespace l0l2::python
