/** @file
 * @brief Detailed BCR, weighted BCR, Lasso and Elastic Net Python APIs.
 */
#pragma once
#include "partition_binding_utils.hpp"
#include "solvers.hpp"
#include <l0l2/leastsquares/cycliccoordinatedescent/bcr.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/elasticnet.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/weightedbcr.hpp>
#include <optional>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

namespace l0l2::python
{
    /** @brief Register immutable common CCD controls.
     * @param binding Existing parameter-class registration.
     * @tparam Param Concrete immutable parameter type.
     */
    template <class Param> void bindCCDControls(pybind11::class_<Param> &binding)
    {
        binding.def_readonly("hasIntercept", &Param::hasIntercept)
            .def_readonly("strategy", &Param::strategy)
            .def_readonly("tolerance", &Param::tolerance)
            .def_readonly("maximumNumberOfIterations", &Param::maximumNumberOfIterations)
            .def_readonly("innerEpsilon", &Param::innerEpsilon)
            .def_readonly("innerMaximumNumberOfIterations", &Param::innerMaximumNumberOfIterations)
            .def_readonly("recordHistory", &Param::recordHistory)
            .def_readonly("allowChangedModelWarmStart", &Param::allowChangedModelWarmStart);
    }

    /** @brief Register a const detailed solver with call-owned data/warm
     * starts.
     * @param module Existing linearmodel submodule.
     * @param name Python solver name including its precision suffix.
     * @tparam Regressor Native CCD regressor.
     */
    template <class Regressor>
    void bindCCDRegressor(pybind11::module_ &module, const std::string &name)
    {
        namespace py = pybind11;
        using Scalar = typename Regressor::Scalar;
        using Param = typename Regressor::Param;
        using Result = typename Regressor::Result;
        py::class_<Regressor>(module, name.c_str())
            .def_property_readonly_static(
                "partitionCapability",
                [](py::object) { return Regressor::partitionCapability; })
            .def(py::init<const Param &>(), py::arg("param"))
            .def(
                "fit",
                [](const Regressor &solver, Matrix<Scalar> data,
                   Vector<Scalar> targets) {
                    py::gil_scoped_release release;
                    return solver.fit(data, targets);
                },
                py::arg("matData"), py::arg("vectData"))
            .def(
                "solve",
                [](const Regressor &solver, Matrix<Scalar> data,
                   Vector<Scalar> targets, std::optional<Result> warm,
                   std::optional<Vector<Scalar>> initial,
                   const py::object &states) {
                    const auto restrictions = ccdRestrictions(states);
                    py::gil_scoped_release release;
                    return solver.solve(data, targets, warm ? &*warm : nullptr,
                                        initial ? &*initial : nullptr,
                                        restrictions);
                },
                py::arg("matData"), py::arg("vectData"),
                py::arg("warm") = py::none(), py::arg("initial") = py::none(),
                py::arg("states") = py::none());
    }

    /** @brief Register detailed CCD result types and all conventional CCD
     * models.
     * @param module Existing linearmodel submodule, after common diagnostics
     * are registered.
     * @param suffix Precision suffix.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    void bindSolverCCD(pybind11::module_ &module, const std::string &suffix)
    {
        namespace py = pybind11;
        namespace ls = linearmodel::leastsquares;
        using Original = ls::PartitionObjectiveValues<Scalar>;
        py::class_<Original>(module,
                             ("PartitionObjectiveValues" + suffix).c_str())
            .def_readonly("originalCandidate", &Original::originalCandidate)
            .def_readonly("paidNodeOriginal", &Original::paidNodeOriginal)
            .def_readonly("selectedOffset", &Original::selectedOffset);
        using Evaluation = ls::CoordinateDescentEvaluation<Scalar>;
        py::class_<Evaluation>(module,
                               ("CoordinateDescentEvaluation" + suffix).c_str())
            .def_readonly("primal", &Evaluation::primal)
            .def_readonly("absoluteGap", &Evaluation::absoluteGap)
            .def_readonly("numericalDualEstimate",
                          &Evaluation::numericalDualEstimate)
            .def_readonly("kktInfinity", &Evaluation::kktInfinity)
            .def_readonly("normalizedKkt", &Evaluation::normalizedKkt);
        using Result = ls::CoordinateDescentResult<Scalar>;
        py::class_<Result>(module, ("CoordinateDescentResult" + suffix).c_str())
            .def_readonly("status", &Result::status)
            .def_property_readonly("solution",
                                   [](const Result &value) {
                                       return ls::Solution<Scalar>(
                                           value.solution);
                                   })
            .def_readonly("evaluation", &Result::evaluation)
            .def_readonly("modelVersion", &Result::modelVersion)
            .def_readonly("dataIdentity", &Result::dataIdentity)
            .def_readonly("stateIdentity", &Result::stateIdentity)
            .def_readonly("nodeIdentity", &Result::nodeIdentity)
            .def_property_readonly("states",
                                   [](const Result &value) {
                                       return ccdStateValues(value.states);
                                   })
            .def_readonly("partitionObjectives", &Result::partitionObjectives)
            .def_readonly("certifiedLowerBound", &Result::certifiedLowerBound)
            .def_readonly("gapNormalization", &Result::gapNormalization)
            .def_readonly("gapDivisor", &Result::gapDivisor)
            .def_readonly("sweeps", &Result::sweeps)
            .def_readonly("refreshes", &Result::refreshes)
            .def_readonly("warmStartAccepted", &Result::warmStartAccepted)
            .def_readonly("objectiveHistory", &Result::objectiveHistory);

        using BCR = ls::BCRRegressor<Scalar>;
        using BCRParam = typename BCR::Param;
        auto bcr = py::class_<BCRParam>(module, ("BCRRegressorParam" + suffix).c_str());
        bcr.def(py::init<Scalar, Scalar, bool, ls::Strategy, Scalar, unsigned, Scalar, unsigned, bool, bool>(),
                py::arg("delta") = Scalar(0), py::arg("beta") = Scalar(1), py::arg("hasIntercept") = false,
                py::arg("strategy") = ls::Strategy::SequentialFromZeroSolution, py::arg("tolerance") = Scalar(1e-4),
                py::arg("maximumNumberOfIterations") = 10000U, py::arg("innerEpsilon") = Scalar(1e-6),
                py::arg("innerMaximumNumberOfIterations") = 100000U, py::arg("recordHistory") = false,
                py::arg("allowChangedModelWarmStart") = false)
            .def_readonly("delta", &BCRParam::delta).def_readonly("beta", &BCRParam::beta);
        bindCCDControls(bcr);
        bindCCDRegressor<BCR>(module, "BCRRegressor" + suffix);

        using Lasso = ls::LASSORegressor<Scalar>;
        using LassoParam = typename Lasso::Param;
        auto lasso = py::class_<LassoParam>(module, ("LASSORegressorParam" + suffix).c_str());
        lasso.def(py::init<Scalar, bool, ls::Strategy, Scalar, unsigned, Scalar, unsigned, bool, bool>(),
                  py::arg("gamma") = Scalar(0), py::arg("hasIntercept") = false,
                  py::arg("strategy") = ls::Strategy::SequentialFromZeroSolution, py::arg("tolerance") = Scalar(1e-4),
                  py::arg("maximumNumberOfIterations") = 10000U, py::arg("innerEpsilon") = Scalar(1e-6),
                  py::arg("innerMaximumNumberOfIterations") = 100000U, py::arg("recordHistory") = false,
                  py::arg("allowChangedModelWarmStart") = false)
            .def_readonly("gamma", &LassoParam::gamma);
        bindCCDControls(lasso);
        bindCCDRegressor<Lasso>(module, "LASSORegressor" + suffix);

        using Elastic = ls::ELASTICNETRegressor<Scalar>;
        using ElasticParam = typename Elastic::Param;
        auto elastic = py::class_<ElasticParam>(module, ("ELASTICNETRegressorParam" + suffix).c_str());
        elastic.def(py::init<Scalar, Scalar, bool, ls::Strategy, Scalar, unsigned, Scalar, unsigned, bool, bool>(),
                    py::arg("gamma") = Scalar(0), py::arg("beta") = Scalar(1), py::arg("hasIntercept") = false,
                    py::arg("strategy") = ls::Strategy::SequentialFromZeroSolution, py::arg("tolerance") = Scalar(1e-4),
                    py::arg("maximumNumberOfIterations") = 10000U, py::arg("innerEpsilon") = Scalar(1e-6),
                    py::arg("innerMaximumNumberOfIterations") = 100000U, py::arg("recordHistory") = false,
                    py::arg("allowChangedModelWarmStart") = false)
            .def_readonly("gamma", &ElasticParam::gamma).def_readonly("beta", &ElasticParam::beta);
        bindCCDControls(elastic);
        bindCCDRegressor<Elastic>(module, "ELASTICNETRegressor" + suffix);

        using Weighted = ls::WeightedBCRRegressor<Scalar>;
        using WeightedParam = typename Weighted::Param;
        auto weighted = py::class_<WeightedParam>(module, ("WeightedBCRRegressorParam" + suffix).c_str());
        weighted.def(py::init<Vector<Scalar>, Scalar, Scalar, bool, ls::Strategy, Scalar, unsigned, Scalar, unsigned, bool, bool>(),
                     py::arg("weights"), py::arg("delta") = Scalar(0), py::arg("beta") = Scalar(1),
                     py::arg("hasIntercept") = false, py::arg("strategy") = ls::Strategy::SequentialFromZeroSolution,
                     py::arg("tolerance") = Scalar(1e-4), py::arg("maximumNumberOfIterations") = 10000U,
                     py::arg("innerEpsilon") = Scalar(1e-6), py::arg("innerMaximumNumberOfIterations") = 100000U,
                     py::arg("recordHistory") = false, py::arg("allowChangedModelWarmStart") = false)
            .def_property_readonly("weights", [](const WeightedParam &param) { return Vector<Scalar>(param.weights); })
            .def_readonly("delta", &WeightedParam::delta).def_readonly("beta", &WeightedParam::beta);
        bindCCDControls(weighted);
        using WeightedResult = typename Weighted::Result;
        py::class_<WeightedResult>(module,
                                   ("WeightedBCRSolveResult" + suffix).c_str())
            .def_property_readonly(
                "status",
                [](const WeightedResult &value) {
                    return static_cast<ls::CoordinateDescentStatus>(
                        value.status);
                })
            .def_property_readonly("solution",
                                   [](const WeightedResult &value) {
                                       return ls::Solution<Scalar>(
                                           value.solution);
                                   })
            .def_property_readonly("coefficients",
                                   [](const WeightedResult &value) {
                                       return ls::PathCoefficients<Scalar>(
                                           value.coefficients);
                                   })
            .def_readonly("evaluation", &WeightedResult::evaluation)
            .def_readonly("modelVersion", &WeightedResult::modelVersion)
            .def_readonly("partitionIdentity",
                          &WeightedResult::partitionIdentity)
            .def_readonly("nodeIdentity", &WeightedResult::nodeIdentity)
            .def_property_readonly("states",
                                   [](const WeightedResult &value) {
                                       return ccdStateValues(value.states);
                                   })
            .def_readonly("sweeps", &WeightedResult::sweeps)
            .def_readonly("refreshes", &WeightedResult::refreshes)
            .def_readonly("safeguards", &WeightedResult::safeguards)
            .def_readonly("warmStartAccepted",
                          &WeightedResult::warmStartAccepted)
            .def_readonly("tiePolicy", &WeightedResult::tiePolicy)
            .def_readonly("objectiveHistory",
                          &WeightedResult::objectiveHistory);
        bindCCDRegressor<Weighted>(module, "WeightedBCRRegressor" + suffix);
    }
} // namespace l0l2::python
