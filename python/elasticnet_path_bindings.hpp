/** @file
 * @brief Float/double fixed-ridge Elastic Net continuation registrations.
 */
#pragma once
#include "path_cardinality_bindings.hpp"
#include "solver_models.hpp"
#include <l0l2/leastsquares/linear/elasticnetpath.hpp>

namespace l0l2::python
{
    /** @brief Register one precision of the dedicated gamma-path API.
     * @param module Existing least-squares submodule.
     * @param suffix Precision suffix, f or d.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <std::floating_point Scalar>
    void bindElasticNetPath(pybind11::module_ &module,
                            const std::string &suffix)
    {
        namespace py = pybind11;
        namespace ls = linearmodel::leastsquares;
        using Solver = ls::ElasticNetPath<Scalar>;
        using Common = ls::ElasticNetPath<double>;
        using Choices = PythonPath<double>;
        using Param = typename Solver::Param;
        using Point = typename Solver::Point;
        using Evaluation = typename Solver::Evaluation;
        using Segment = typename Solver::Segment;
        using Result = typename Solver::Result;
        bindPathCardinality<Scalar>(module, suffix);
        if (!py::hasattr(module, "ElasticNetPathStatus"))
        {
            using Status = typename Common::Status;
            py::enum_<Status>(module, "ElasticNetPathStatus")
                .value("Complete", Status::Complete)
                .value("ExhaustedSearch", Status::ExhaustedSearch)
                .value("SearchInconclusive", Status::SearchInconclusive)
                .value("NumericalFailure", Status::NumericalFailure)
                .value("SegmentLimit", Status::SegmentLimit)
                .value("WorkLimit", Status::WorkLimit)
                .value("Cancelled", Status::Cancelled);
        }
        auto options = py::class_<Param>(
            module, ("ElasticNetPathOptions" + suffix).c_str());
        options.def(py::init([](Scalar beta, Scalar gamma) {
                        Param p;
                        p.betaPrime = beta;
                        p.gamma = gamma;
                        return p;
                    }),
                    py::arg("betaPrime") = Scalar(1),
                    py::arg("gamma") = Scalar(-1));
        options.def_readwrite("betaPrime", &Param::betaPrime)
            .def_readwrite("gamma", &Param::gamma)
            .def_readwrite("tolerance", &Param::tolerance)
            .def_readwrite("strategy", &Param::strategy)
            .def_readwrite("withIntercept", &Param::withIntercept)
            .def_readwrite("avoidGram", &Param::avoidGram)
            .def_readwrite("reuseFactors", &Param::reuseFactors)
            .def_readwrite("blockingAcceleration", &Param::blockingAcceleration)
            .def_readwrite("workers", &Param::workers)
            .def_readwrite("maximumSegments", &Param::maximumSegments)
            .def_readwrite("maximumAssignments", &Param::maximumAssignments)
            .def_readwrite("maximumFactorUpdates", &Param::maximumFactorUpdates)
            .def_readwrite("cancellation", &Param::cancellation)
            .def_property(
                "stopping",
                [](const Param &p) {
                    return static_cast<Choices::StoppingMode>(p.stopping);
                },
                [](Param &p, Choices::StoppingMode value) {
                    p.stopping =
                        static_cast<typename Solver::StoppingMode>(value);
                })
            .def_property(
                "selection",
                [](const Param &p) {
                    return static_cast<Choices::Selection>(p.selection);
                },
                [](Param &p, Choices::Selection value) {
                    p.selection =
                        static_cast<typename Solver::Selection>(value);
                });
        py::class_<Evaluation>(module,
                               ("ElasticNetPathEvaluation" + suffix).c_str())
            .def_readonly("loss", &Evaluation::loss)
            .def_readonly("primal", &Evaluation::primal)
            .def_readonly("dual", &Evaluation::dual)
            .def_readonly("gap", &Evaluation::gap)
            .def_readonly("kktResidual", &Evaluation::kktResidual)
            .def_readonly("normalizedKkt", &Evaluation::normalizedKkt);
        auto point =
            py::class_<Point>(module, ("ElasticNetPathPoint" + suffix).c_str());
        point.def_readonly("gamma", &Point::gamma)
            .def_readonly("intercept", &Point::intercept);
        ownedField(point, "x", &Point::x);
        ownedField(point, "gradient", &Point::gradient);
        ownedField(point, "evaluation", &Point::evaluation);
        auto segment = py::class_<Segment>(
            module, ("ElasticNetPathSegment" + suffix).c_str());
        ownedField(segment, "begin", &Segment::begin);
        ownedField(segment, "end", &Segment::end);
        ownedField(segment, "regime", &Segment::regime);
        ownedField(segment, "blockers", &Segment::blockers);
        segment.def_readonly("blockersAtBegin", &Segment::blockersAtBegin)
            .def_readonly("lossLinear", &Segment::lossLinear)
            .def_readonly("lossQuadratic", &Segment::lossQuadratic)
            .def_readonly("optimalityResidual", &Segment::optimalityResidual);
        auto result = py::class_<Result>(
            module, ("ElasticNetPathResult" + suffix).c_str());
        ownedField(result, "solution", &Result::solution);
        ownedField(result, "ridge", &Result::ridge);
        ownedField(result, "zero", &Result::zero);
        ownedField(result, "segments", &Result::segments);
        ownedField(result, "curve", &Result::curve);
        result
            .def_property_readonly("status",
                                   [](const Result &r) {
                                       return static_cast<Common::Status>(
                                           r.status);
                                   })
            .def_readonly("gammaZero", &Result::gammaZero)
            .def_readonly("message", &Result::message)
            .def_readonly("cInfinity", &Result::cInfinity)
            .def_readonly("betaPrime", &Result::betaPrime)
            .def_readonly("fullPath", &Result::fullPath)
            .def_readonly("assignments", &Result::assignments)
            .def_readonly("factorizations", &Result::factorizations)
            .def_readonly("updates", &Result::updates)
            .def_readonly("factorReuses", &Result::factorReuses)
            .def_readonly("rankFallbacks", &Result::rankFallbacks)
            .def_readonly("boundarySearches", &Result::boundarySearches)
            .def("solutionsByCardinality", &Result::solutionsByCardinality,
                 py::arg("data"), py::arg("targets"),
                 py::arg("zeroTolerance") = Scalar(0),
                 "Group stored gamma coverage by support and raw/regularized "
                 "loss; beta is betaPrime and delta fields contain gamma.")
            .def("solutionAtGamma", &Result::solutionAtGamma, py::arg("gamma"),
                 "Query already computed gamma coverage; None denotes an "
                 "interior gap.");
        py::class_<Solver>(module, ("ElasticNetPath" + suffix).c_str())
            .def(py::init<Param>(), py::arg("param") = Param{})
            .def(
                "fit",
                [](const Solver &solver, Matrix<Scalar> data,
                   Vector<Scalar> targets) {
                    py::gil_scoped_release release;
                    return solver.fit(data, targets);
                },
                py::arg("data"), py::arg("targets"))
            .def(
                "fitAt",
                [](const Solver &solver, Matrix<Scalar> data,
                   Vector<Scalar> targets, Scalar gamma) {
                    py::gil_scoped_release release;
                    return solver.fitAt(data, targets, gamma);
                },
                py::arg("data"), py::arg("targets"), py::arg("gamma"));
    }
} // namespace l0l2::python
