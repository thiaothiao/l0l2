/** @file
 * @brief Scalar-specific fixed-model partition continuation Python API.
 */
#pragma once
#include "partition_binding_utils.hpp"
#include "solver_models.hpp"
#include <l0l2/leastsquares/linear/partitioncontinuation.hpp>
#include <optional>
#include <string>
#include <utility>

namespace l0l2::python
{
    /** @brief Own exactly one fixed coefficient convention.
     * @param kappa Optional original-index canonical curvature.
     * @param weights Optional original-index fixed simplex weights.
     * @param q Optional original-index nonnegative excess curvature.
     * @return Fixed adapter; no inputs selects baseline BCR.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    PythonPathModel<Scalar>
    partitionPathModel(std::optional<Vector<Scalar>> kappa,
                       std::optional<Vector<Scalar>> weights,
                       std::optional<Vector<Scalar>> q)
    {
        if (unsigned(bool(kappa)) + unsigned(bool(weights)) +
                unsigned(bool(q)) >
            1)
            throw std::invalid_argument(
                "choose only one of kappa, weights or q");
        PythonPathModel<Scalar> model;
        if (kappa)
        {
            model.kind = PathModelKind::CanonicalKappa;
            model.kappa = std::move(*kappa);
        }
        if (weights)
        {
            model.kind = PathModelKind::LegacyWeighted;
            model.omega = std::move(*weights);
        }
        if (q)
        {
            model.kind = PathModelKind::DirectQ;
            model.q = std::move(*q);
        }
        return model;
    }

    /** @brief Register owned path options/results and fixed-model continuation.
     * @param module Existing linearmodel module, after path/partition enums.
     * @param suffix Precision suffix.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    void bindPartitionPath(pybind11::module_ &module, const std::string &suffix)
    {
        namespace py = pybind11;
        namespace ls = linearmodel::leastsquares;
        using Solver =
            ls::PartitionContinuation<Scalar, PythonPathModel<Scalar>>;
        using Options = typename Solver::Options;
        using Result = typename Solver::Result;
        using Interval = typename Solver::Interval;
        using Polynomial = typename Solver::ValuePolynomial;
        using Status = ls::PartitionPathStatus;
        if (!py::hasattr(module, "PartitionPathStatus"))
            py::enum_<Status>(module, "PartitionPathStatus")
                .value("Complete", Status::Complete)
                .value("PartialCoverage", Status::PartialCoverage)
                .value("SegmentLimit", Status::SegmentLimit)
                .value("WorkLimit", Status::WorkLimit)
                .value("Cancelled", Status::Cancelled)
                .value("ExhaustedSearch", Status::ExhaustedSearch)
                .value("DegenerateStall", Status::DegenerateStall)
                .value("InvalidCurvature", Status::InvalidCurvature)
                .value("CorrectionFailed", Status::CorrectionFailed)
                .value("NumericalFailure", Status::NumericalFailure);
        py::class_<Options>(module, ("PartitionPathOptions" + suffix).c_str())
            .def(py::init<>())
            .def_readwrite("path", &Options::path)
            .def_readwrite("execution", &Options::execution)
            .def_readwrite("avoidGram", &Options::avoidGram)
            .def_readwrite("refinement", &Options::refinement)
            .def_readwrite("maximumCorrectionSweeps",
                           &Options::maximumCorrectionSweeps);
        py::class_<Interval>(module, ("PartitionPathInterval" + suffix).c_str())
            .def_readonly("lower", &Interval::lower)
            .def_readonly("upper", &Interval::upper);
        py::class_<Polynomial>(module, ("PartitionPathValue" + suffix).c_str())
            .def_readonly("origin", &Polynomial::origin)
            .def_readonly("value", &Polynomial::value)
            .def_readonly("linear", &Polynomial::linear)
            .def_readonly("quadratic", &Polynomial::quadratic)
            .def_readonly("valid", &Polynomial::valid);
        auto result = py::class_<Result>(
            module, ("PartitionPathResult" + suffix).c_str());
        result.def_readonly("status", &Result::status)
            .def("relocationDeltas", &Result::relocationDeltas)
            .def("relocationsByDelta", &Result::relocationsByDelta)
            .def("relocationsAt", &Result::relocationsAt, py::arg("delta"))
            .def("solutionsByCardinality", &Result::solutionsByCardinality,
                 py::arg("data"), py::arg("targets"),
                 py::arg("zeroTolerance") = Scalar(0),
                 "Group actual coefficient supports; paid zero coordinates do "
                 "not count.")
            .def_readonly("message", &Result::message)
            .def_readonly("identity", &Result::identity)
            .def_readonly("targetIdentity", &Result::targetIdentity)
            .def_readonly("requestedDelta", &Result::requestedDelta)
            .def_readonly("withIntercept", &Result::withIntercept)
            .def_readonly("curvatureFeasible", &Result::curvatureFeasible)
            .def_readonly("rigorouslyCertified", &Result::rigorouslyCertified)
            .def_readonly("corrected", &Result::corrected)
            .def_readonly("factorReuses", &Result::factorReuses)
            .def_readonly("reductionFactorizations",
                          &Result::reductionFactorizations)
            .def_readonly("execution", &Result::execution)
            .def_readonly("direction", &Result::direction)
            .def_property_readonly(
                "states",
                [](const Result &r) { return ccdStateValues(r.states); })
            .def("solutionAt", &Result::solutionAt, py::arg("delta"))
            .def(
                "evaluateXi",
                [](const Result &r, Scalar xi) {
                    return r.path.evaluateXi(xi);
                },
                py::arg("xi"))
            .def(
                "evaluateDelta",
                [](const Result &r, Scalar delta,
                   typename PythonPath<double>::Result::Representative
                       representative) {
                    return r.path.evaluateDelta(
                        delta,
                        static_cast<
                            typename Solver::Native::Result::Representative>(
                            representative));
                },
                py::arg("delta"),
                py::arg("representative") =
                    PythonPath<double>::Result::Representative::Left);
        ownedField(result, "path", &Result::path);
        ownedField(result, "sourceKappa", &Result::sourceKappa);
        ownedField(result, "refinementPolicy", &Result::refinementPolicy);
        ownedField(result, "refinement", &Result::refinement);
        ownedField(result, "localToOriginal", &Result::localToOriginal);
        ownedField(result, "lastBlockers", &Result::lastBlockers);
        ownedField(result, "regimes", &Result::regimes);
        ownedField(result, "values", &Result::values);
        ownedField(result, "unresolved", &Result::unresolved);
        py::class_<Solver>(module, ("PartitionContinuation" + suffix).c_str())
            .def(py::init([](Options options,
                             std::optional<Vector<Scalar>> kappa,
                             std::optional<Vector<Scalar>> weights,
                             std::optional<Vector<Scalar>> q) {
                     return Solver(std::move(options),
                                   partitionPathModel<Scalar>(
                                       std::move(kappa), std::move(weights),
                                       std::move(q)));
                 }),
                 py::arg("options") = Options{}, py::arg("kappa") = py::none(),
                 py::arg("weights") = py::none(), py::arg("q") = py::none())
            .def(
                "fit",
                [](Solver solver, Matrix<Scalar> data, Vector<Scalar> targets,
                   const py::object &states,
                   std::optional<ls::Solution<Scalar>> initial) {
                    const auto partition = ccdRestrictions(states);
                    py::gil_scoped_release release;
                    return solver.fit(data, targets, partition,
                                      initial ? &*initial : nullptr);
                },
                py::arg("data"), py::arg("targets"),
                py::arg("states") = py::none(), py::arg("initial") = py::none())
            .def(
                "fitAt",
                [](Solver solver, Matrix<Scalar> data, Vector<Scalar> targets,
                   Scalar delta, const py::object &states,
                   std::optional<ls::Solution<Scalar>> initial) {
                    const auto partition = ccdRestrictions(states);
                    py::gil_scoped_release release;
                    return solver.fitAt(data, targets, delta, partition,
                                        initial ? &*initial : nullptr);
                },
                py::arg("data"), py::arg("targets"), py::arg("delta"),
                py::arg("states") = py::none(), py::arg("initial") = py::none())
            .def(
                "fitChild",
                [](Solver solver, Matrix<Scalar> data, Vector<Scalar> targets,
                   Result parent, const py::object &states, Scalar delta) {
                    const auto partition = ccdRestrictions(states);
                    py::gil_scoped_release release;
                    return solver.fitChild(data, targets, parent, partition,
                                           delta);
                },
                py::arg("data"), py::arg("targets"), py::arg("parent"),
                py::arg("states"), py::arg("delta"))
            .def(
                "resume",
                [](Solver solver, Matrix<Scalar> data, Vector<Scalar> targets,
                   Result previous) {
                    py::gil_scoped_release release;
                    return solver.resume(data, targets, previous);
                },
                py::arg("data"), py::arg("targets"), py::arg("previous"))
            .def(
                "evaluateAt",
                [](Solver solver, Matrix<Scalar> data, Vector<Scalar> targets,
                   Result stored, Scalar delta) {
                    py::gil_scoped_release release;
                    return solver.evaluateAt(data, targets, stored, delta);
                },
                py::arg("data"), py::arg("targets"), py::arg("result"),
                py::arg("delta"));
    }
} // namespace l0l2::python
