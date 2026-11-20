/** @file
 * @brief Partition-continuation branch-and-bound Python composition.
 */
#pragma once
#include "partition_path_bindings.hpp"
#include <l0l2/leastsquares/branchandbound/partitionpathbound.hpp>

namespace l0l2::python
{
    /** @brief Register bounded support search with node-scoped path queries.
     * @param module Existing linearmodel module, after BB result registration.
     * @param suffix Precision suffix.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    void bindPartitionPathBB(pybind11::module_ &module,
                             const std::string &suffix)
    {
        namespace py = pybind11;
        namespace ls = linearmodel::leastsquares;
        using Bound = ls::BBPartitionPathBound<Scalar, PythonPathModel<Scalar>>;
        using PathOptions = typename Bound::Path::Options;
        module.def(("partitionPathBranchAndBound" + suffix).c_str(),
                   [](Matrix<Scalar> data, Vector<Scalar> targets,
                      ls::BBOptions<Scalar> options, PathOptions pathOptions,
                      std::optional<Vector<Scalar>> kappa,
                      std::optional<Vector<Scalar>> weights,
                      std::optional<Vector<Scalar>> q) {
                       ls::BranchAndBound<Scalar, Bound> solver;
                       solver.bound.options = std::move(pathOptions);
                       solver.bound.model = partitionPathModel<Scalar>(
                           std::move(kappa), std::move(weights), std::move(q));
                       py::gil_scoped_release release;
                       return solver.solve(data, targets, options);
                   },
                   py::arg("data"), py::arg("targets"),
                   py::arg("options") = ls::BBOptions<Scalar>{},
                   py::arg("pathOptions") = PathOptions{},
                   py::arg("kappa") = py::none(),
                   py::arg("weights") = py::none(), py::arg("q") = py::none());
    }
} // namespace l0l2::python
