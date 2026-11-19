/** @file
 * @brief Python direct-q/canonical-curvature CCD with explicit warm-start and
 * tie controls.
 */
#pragma once
#include "partition_binding_utils.hpp"
#include "solver_models.hpp"

namespace l0l2::python
{
    /** @brief Owned point-solver configuration; each call snapshots all mutable
     * Python state.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct PythonPointSolver
    {
        using Native = linearmodel::leastsquares::DirectQWeightedBCRRegressor<
            Scalar, PythonCurvatureTie>; ///< Existing direct solver with native
                                         ///< tie delegation.
        typename Native::Param
            param; ///< Actual fixed-model and numerical controls.
        CurvatureTiePolicy tie =
            CurvatureTiePolicy::Closest; ///< Flat scalar interval policy.
        linearmodel::leastsquares::DenseCurvatureValidator<Scalar>
            qValidator; ///< Direct-q domain validation policy.
        linearmodel::leastsquares::DenseKappaValidator<Scalar>
            kappaValidator; ///< Separate canonical domain validation policy.
        /** @brief Solve through the existing kernel, refreshing numerical state
         * when identities differ.
         * @param A Call-owned original design.
         * @param b Call-owned original targets.
         * @param warm Optional owned previous result with native identity
         * checks.
         * @param initial Optional explicit primal-only seed.
         * @param states Original-index paid-support partition.
         * @return Native detailed point result with the actual selected tie
         * name.
         */
        typename Native::Result
        solve(const Matrix<Scalar> &A, const Vector<Scalar> &b,
              const typename Native::Result *warm,
              const Vector<Scalar> *initial,
              const linearmodel::leastsquares::CoordinateStates &states = {})
            const
        {
            namespace ls = linearmodel::leastsquares;
            const PythonCurvatureTie policy{tie};
            policy.label();
            Native native(
                param, policy, ls::ExactCurvatureScalarSolver<Scalar>{},
                ls::CurvatureResidualCache<Scalar>{},
                ls::CurvatureKKTStopping{}, qValidator, kappaValidator);
            auto result = native.solve(A, b, warm, initial, states);
            result.tiePolicy = policy.label();
            return result;
        }
    };
    /** @brief Register detailed direct-q and canonical point-solving APIs for
     * one precision.
     * @param module Existing linearmodel submodule.
     * @param suffix Precision suffix.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    void bindSolverPoint(pybind11::module_ &module, const std::string &suffix)
    {
        namespace py = pybind11;
        namespace ls = linearmodel::leastsquares;
        using Solver = PythonPointSolver<Scalar>;
        using Native = typename Solver::Native;
        using Param = typename Native::Param;
        using Result = typename Native::Result;
        using Status = typename ls::DirectQWeightedBCRRegressor<
            double, PythonCurvatureTie>::Status;
        auto param = py::class_<Param>(
            module, ("DirectQWeightedBCRParam" + suffix).c_str());
        param.def(py::init([](Scalar beta, Scalar delta, py::object q,
                              py::object kappa, bool intercept) {
                      Param value;
                      value.beta = beta;
                      value.delta = delta;
                      value.withIntercept = intercept;
                      if (!q.is_none())
                          value.q = q.cast<Vector<Scalar>>();
                      if (!kappa.is_none())
                          value.kappa = kappa.cast<Vector<Scalar>>();
                      return value;
                  }),
                  py::arg("beta") = Scalar(1), py::arg("delta") = Scalar(0),
                  py::arg("q") = py::none(), py::arg("kappa") = py::none(),
                  py::arg("withIntercept") = false);
        param.def_readwrite("q", &Param::q);
        param.def_readwrite("kappa", &Param::kappa);
        param.def_readwrite("beta", &Param::beta);
        param.def_readwrite("delta", &Param::delta);
        param.def_readwrite("extraRidge", &Param::extraRidge);
        param.def_readwrite("withIntercept", &Param::withIntercept);
        param.def_readwrite("strategy", &Param::strategy);
        param.def_readwrite("absoluteTolerance", &Param::absoluteTolerance);
        param.def_readwrite("relativeTolerance", &Param::relativeTolerance);
        param.def_readwrite("maximumSweeps", &Param::maximumSweeps);
        param.def_readwrite("recordHistory", &Param::recordHistory);
        param.def_readwrite("allowChangedModelWarmStart",
                            &Param::allowChangedModelWarmStart);
        param.def_readwrite("avoidGram", &Param::avoidGram);
        auto result = py::class_<Result>(
            module, ("CurvatureSolveResult" + suffix).c_str());
        result.def_property_readonly("status", [](const Result &value) {
            return static_cast<Status>(value.status);
        });
        ownedField(result, "solution", &Result::solution);
        ownedField(result, "coefficients", &Result::coefficients);
        result.def_readonly("evaluation", &Result::evaluation);
        result.def_readonly("modelVersion", &Result::modelVersion);
        result.def_readonly("partitionIdentity", &Result::partitionIdentity);
        result.def_readonly("nodeIdentity", &Result::nodeIdentity);
        result.def_property_readonly("states", [](const Result &value) {
            return ccdStateValues(value.states);
        });
        result.def_readonly("sweeps", &Result::sweeps);
        result.def_readonly("refreshes", &Result::refreshes);
        result.def_readonly("safeguards", &Result::safeguards);
        result.def_readonly("warmStartAccepted", &Result::warmStartAccepted);
        result.def_readonly("tiePolicy", &Result::tiePolicy);
        result.def_readonly("objectiveHistory", &Result::objectiveHistory);
        auto solver = py::class_<Solver>(
            module, ("DirectQWeightedBCRRegressor" + suffix).c_str());
        solver.def_property_readonly_static(
            "partitionCapability",
            [](py::object) { return Native::partitionCapability; });
        solver
            .def(py::init([](Param controls, CurvatureTiePolicy tie,
                             ls::DenseCurvatureValidator<Scalar> qv,
                             ls::DenseKappaValidator<Scalar> kv) {
                     Solver value;
                     value.param = std::move(controls);
                     value.tie = tie;
                     value.qValidator = qv;
                     value.kappaValidator = kv;
                     return value;
                 }),
                 py::arg("param") = Param{},
                 py::arg("tie") = CurvatureTiePolicy::Closest,
                 py::arg("qValidator") = ls::DenseCurvatureValidator<Scalar>{},
                 py::arg("kappaValidator") = ls::DenseKappaValidator<Scalar>{})
            .def_readwrite("param", &Solver::param)
            .def_readwrite("tie", &Solver::tie)
            .def_readwrite("qValidator", &Solver::qValidator)
            .def_readwrite("kappaValidator", &Solver::kappaValidator)
            .def(
                "solve",
                [](Solver owned, Matrix<Scalar> A, Vector<Scalar> b,
                   std::optional<Result> warm,
                   std::optional<Vector<Scalar>> initial,
                   const py::object &states) {
                    const auto partition = ccdRestrictions(states);
                    py::gil_scoped_release release;
                    return owned.solve(A, b, warm ? &*warm : nullptr,
                                       initial ? &*initial : nullptr,
                                       partition);
                },
                py::arg("data"), py::arg("targets"),
                py::arg("warm") = py::none(), py::arg("initial") = py::none(),
                py::arg("states") = py::none())
            .def(
                "fit",
                [](Solver owned, Matrix<Scalar> A, Vector<Scalar> b) {
                    py::gil_scoped_release release;
                    auto result = owned.solve(A, b, nullptr, nullptr);
                    if (result.status == Native::Status::NumericalFailure)
                        throw std::runtime_error(
                            "numerical direct-q CCD failure");
                    return std::move(result.solution);
                },
                py::arg("data"), py::arg("targets"));
        module.attr(("DirectQWeightedBCRRegressorParam" + suffix).c_str()) =
            module.attr(("DirectQWeightedBCRParam" + suffix).c_str());
        module.attr(("CanonicalBCRRegressor" + suffix).c_str()) =
            module.attr(("DirectQWeightedBCRRegressor" + suffix).c_str());
    }
} // namespace l0l2::python
