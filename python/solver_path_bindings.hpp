/** @file
 * @brief Shared Eigen continuation, stored-path queries and direct-target
 * Python interfaces.
 */
#pragma once
#include "elasticnet_path_bindings.hpp"
#include "path_cardinality_bindings.hpp"
#include "solver_models.hpp"

namespace l0l2::python
{
    /** @brief Owned continuation configuration with one native engine for every
     * fixed adapter.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct PythonContinuation
    {
        typename PythonPath<Scalar>::Param
            param;                     ///< Native search and stopping controls.
        PythonPathModel<Scalar> model; ///< Actual fixed coefficient adapter.
        /** @brief Run native continuation, optionally stopping at a supplied
         * delta.
         * @param A Call-owned design.
         * @param b Call-owned response.
         * @param delta Explicit nonnegative target, or empty to use
         * param.delta.
         * @return Native result with path coverage and exhaustion metadata.
         */
        typename PythonPath<Scalar>::Result
        fit(const Matrix<Scalar> &A, const Vector<Scalar> &b,
            std::optional<Scalar> delta = {}) const
        {
            auto controls = param;
            if (delta)
            {
                if (!std::isfinite(*delta) || *delta < 0)
                    throw std::invalid_argument(
                        "invalid continuation target delta");
                controls.delta = *delta;
            }
            return PythonPath<Scalar>(controls, model).fit(A, b);
        }
    };
    /** @brief Named Python constructor over a shared concrete continuation
     * facade.
     * @tparam Scalar Floating-point type.
     * @tparam Kind Native fixed coefficient adapter.
     */
    template <std::floating_point Scalar, PathModelKind Kind>
    struct PythonNamedPath : PythonContinuation<Scalar>
    {
        /** @brief Own native controls and the appropriate coefficient vector.
         * @param controls Native path controls.
         * @param parameter Legacy weights, direct q or canonical kappa; empty
         * for BCR.
         */
        PythonNamedPath(typename PythonPath<Scalar>::Param controls,
                        Vector<Scalar> parameter = {})
        {
            this->param = std::move(controls);
            this->model.kind = Kind;
            if constexpr (Kind == PathModelKind::LegacyWeighted)
                this->model.omega = std::move(parameter);
            if constexpr (Kind == PathModelKind::DirectQ)
                this->model.q = std::move(parameter);
            if constexpr (Kind == PathModelKind::CanonicalKappa)
                this->model.kappa = std::move(parameter);
        }
    };
    /** @brief Register path controls, named solvers, immutable segments and all
     * lookup methods.
     * @param module Existing linearmodel submodule.
     * @param suffix Precision suffix.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    void bindSolverPath(pybind11::module_ &module, const std::string &suffix)
    {
        namespace py = pybind11;
        using Native = PythonPath<Scalar>;
        using Common = PythonPath<double>;
        using Param = typename Native::Param;
        using Result = typename Native::Result;
        using Segment = typename Native::Segment;
        using Delta = typename Result::DeltaEvaluation;
        using Base = PythonContinuation<Scalar>;
        bindPathCardinality<Scalar>(module, suffix);
        auto param =
            py::class_<Param>(module, ("PathOptions" + suffix).c_str());
        param.def(py::init([](Scalar beta, Scalar delta) {
                      Param value;
                      value.beta = beta;
                      value.delta = delta;
                      return value;
                  }),
                  py::arg("beta") = Scalar(1), py::arg("delta") = Scalar(-1));
        param.def_readwrite("beta", &Param::beta);
        param.def_readwrite("delta", &Param::delta);
        param.def_readwrite("tolerance", &Param::tolerance);
        param.def_readwrite("strategy", &Param::strategy);
        param.def_readwrite("workers", &Param::workers);
        param.def_readwrite("maximumSegments", &Param::maximumSegments);
        param.def_readwrite("withIntercept", &Param::withIntercept);
        param.def_readwrite("blockingAcceleration",
                            &Param::blockingAcceleration);
        param.def_readwrite("extraRidge", &Param::extraRidge);
        param.def_readwrite("relocation", &Param::relocation);
        param.def_readwrite("progress", &Param::progress);
        param.def_readwrite("maximumAssignments", &Param::maximumAssignments);
        param.def_readwrite("maximumCells", &Param::maximumCells);
        param.def_readwrite("maximumPivots", &Param::maximumPivots);
        param.def_readwrite("relocationDuration", &Param::relocationDuration);
        param.def_readwrite("cancellation", &Param::cancellation);
        param.def_readwrite("rankTolerance", &Param::rankTolerance);
        param.def_readwrite("feasibilityTolerance",
                            &Param::feasibilityTolerance);
        param.def_readwrite("stationarityTolerance",
                            &Param::stationarityTolerance);
        param.def_readwrite("eventTolerance", &Param::eventTolerance);
        param.def_readwrite("progressTolerance", &Param::progressTolerance);
        param.def_readwrite("reuseDictionary", &Param::reuseDictionary);
        param.def_readwrite("avoidGram", &Param::avoidGram);
        param.def_readwrite("extendFirstPositive", &Param::extendFirstPositive);
        param.def_readwrite("directionFirst", &Param::directionFirst);
        param.def_readwrite("virtualAlternatives", &Param::virtualAlternatives);
        param.def_readwrite("maximumDirectionUpdates",
                            &Param::maximumDirectionUpdates);
        param
            .def_property(
                "stopping",
                [](const Param &p) {
                    return static_cast<typename Common::StoppingMode>(
                        p.stopping);
                },
                [](Param &p, typename Common::StoppingMode value) {
                    p.stopping =
                        static_cast<typename Native::StoppingMode>(value);
                })
            .def_property(
                "selection",
                [](const Param &p) {
                    return static_cast<typename Common::Selection>(p.selection);
                },
                [](Param &p, typename Common::Selection value) {
                    p.selection =
                        static_cast<typename Native::Selection>(value);
                });
        auto segment =
            py::class_<Segment>(module, ("PathSegment" + suffix).c_str());
        ownedField(segment, "begin", &Segment::begin);
        ownedField(segment, "end", &Segment::end);
        segment.def_readonly("optimalityResidual", &Segment::optimalityResidual)
            .def_readonly("relocation", &Segment::relocation)
            .def_readonly("xiBegin", &Segment::xiBegin)
            .def_readonly("xiEnd", &Segment::xiEnd)
            .def_readonly("beginEvaluation", &Segment::beginEvaluation)
            .def_readonly("endEvaluation", &Segment::endEvaluation);
        using Relocation = typename Native::RelocationInfo;
        auto relocation = py::class_<Relocation>(
            module, ("PathRelocationInfo" + suffix).c_str());
        ownedField(relocation, "segment", &Relocation::segment);
        relocation.def_readonly("sourceSegment", &Relocation::sourceSegment)
            .def_readonly("sourceInCurve", &Relocation::sourceInCurve)
            .def_readonly("xiKnown", &Relocation::xiKnown);
        auto delta =
            py::class_<Delta>(module, ("PathDeltaEvaluation" + suffix).c_str());
        ownedField(delta, "value", &Delta::value);
        delta.def_readonly("xiBegin", &Delta::xiBegin)
            .def_readonly("xiEnd", &Delta::xiEnd)
            .def_readonly("ambiguous", &Delta::ambiguous)
            .def_readonly("xiKnown", &Delta::xiKnown);
        auto result =
            py::class_<Result>(module, ("PathResult" + suffix).c_str());
        result.def_property_readonly("status", [](const Result &r) {
            return static_cast<typename Common::Status>(r.status);
        });
        ownedField(result, "solution", &Result::solution);
        ownedField(result, "segments", &Result::segments);
        ownedField(result, "curve", &Result::curve);
        ownedField(result, "ridgePlateau", &Result::ridgePlateau);
        ownedField(result, "zeroPlateau", &Result::zeroPlateau);
        ownedField(result, "coefficients", &Result::coefficients);
        ownedField(result, "omega", &Result::omega);
        result.def_readonly("assignments", &Result::assignments);
        result.def_readonly("singularAssignments",
                            &Result::singularAssignments);
        result.def_readonly("xiZero", &Result::xiZero);
        result.def_readonly("fullPath", &Result::fullPath);
        result.def_readonly("xiOriginKnown", &Result::xiOriginKnown);
        result.def_readonly("cells", &Result::cells);
        result.def_readonly("pivots", &Result::pivots);
        result.def_readonly("relocations", &Result::relocations);
        result.def_readonly("factorizations", &Result::factorizations);
        result.def_readonly("updates", &Result::updates)
            .def_readonly("directionReuses", &Result::directionReuses)
            .def_readonly("virtualRefreshes", &Result::virtualRefreshes)
            .def_readonly("directionRetries", &Result::directionRetries);
        result.def_readonly("beta", &Result::beta);
        result.def_readonly("extraRidge", &Result::extraRidge);
        result.def_readonly("modelVersion", &Result::modelVersion);
        result.def_readonly("dataIdentity", &Result::dataIdentity);
        result.def_readonly("evaluation", &Result::evaluation);
        result
            .def("relocationDeltas", &Result::relocationDeltas,
                 "Sorted unique accepted relocation thresholds.")
            .def("relocationsByDelta", &Result::relocationsByDelta,
                 "Owned relocation records grouped by exact stored delta.")
            .def("relocationsAt", &Result::relocationsAt, py::arg("delta"),
                 "Owned relocation records at an exact threshold; empty if "
                 "absent.")
            .def("solutionsByCardinality", &Result::solutionsByCardinality,
                 py::arg("data"), py::arg("targets"),
                 py::arg("zeroTolerance") = Scalar(0),
                 "Analyze stored inner-path coverage by coefficient "
                 "cardinality and raw/ridge-regularized loss.")
            .def("solutionAt", &Result::solutionAt, py::arg("delta"),
                 "Read already-computed coverage only; None denotes a gap or "
                 "ambiguous relocation.")
            .def("evaluateXi", &Result::evaluateXi, py::arg("xi"))
            .def(
                "evaluateDelta",
                [](const Result &r, Scalar value,
                   typename Common::Result::Representative choice) {
                    return r.evaluateDelta(
                        value,
                        static_cast<typename Result::Representative>(choice));
                },
                py::arg("delta"),
                py::arg("representative") =
                    Common::Result::Representative::Left);
        auto base =
            py::class_<Base>(module, ("ContinuationSolver" + suffix).c_str());
        base.def_property_readonly(
                "model", [](const Base &value) { return value.model.kind; })
            .def_readwrite("param", &Base::param)
            .def_property(
                "weights",
                [](const Base &value) {
                    return Vector<Scalar>(value.model.omega);
                },
                [](Base &value, Vector<Scalar> weights) {
                    value.model.omega = std::move(weights);
                })
            .def_property(
                "q",
                [](const Base &value) { return Vector<Scalar>(value.model.q); },
                [](Base &value, Vector<Scalar> q) {
                    value.model.q = std::move(q);
                })
            .def_property(
                "kappa",
                [](const Base &value) {
                    return Vector<Scalar>(value.model.kappa);
                },
                [](Base &value, Vector<Scalar> kappa) {
                    value.model.kappa = std::move(kappa);
                })
            .def(
                "fit",
                [](Base owned, Matrix<Scalar> A, Vector<Scalar> b) {
                    py::gil_scoped_release release;
                    return owned.fit(A, b);
                },
                py::arg("data"), py::arg("targets"))
            .def(
                "solveAt",
                [](Base owned, Matrix<Scalar> A, Vector<Scalar> b,
                   Scalar target) {
                    py::gil_scoped_release release;
                    return owned.fit(A, b, target);
                },
                py::arg("data"), py::arg("targets"), py::arg("delta"),
                "Compute continuation only as far as this delta; distinct from "
                "PathResult.solutionAt.");
        using BCR = PythonNamedPath<Scalar, PathModelKind::BCR>;
        using Weighted = PythonNamedPath<Scalar, PathModelKind::LegacyWeighted>;
        using Q = PythonNamedPath<Scalar, PathModelKind::DirectQ>;
        using K = PythonNamedPath<Scalar, PathModelKind::CanonicalKappa>;
        py::class_<BCR, Base>(module, ("BCRNEW" + suffix).c_str())
            .def(py::init<Param>(), py::arg("param") = Param{});
        py::class_<Weighted, Base>(module, ("WBCRKSI" + suffix).c_str())
            .def(py::init([](Vector<Scalar> weights, Param p) {
                     return Weighted(std::move(p), std::move(weights));
                 }),
                 py::arg("weights"), py::arg("param") = Param{});
        py::class_<Q, Base>(module, ("WBCRKSIQ" + suffix).c_str())
            .def(py::init([](Vector<Scalar> q, Param p) {
                     return Q(std::move(p), std::move(q));
                 }),
                 py::arg("q"), py::arg("param") = Param{});
        py::class_<K, Base>(module, ("OTRKSI" + suffix).c_str())
            .def(py::init([](Vector<Scalar> kappa, Param p) {
                     return K(std::move(p), std::move(kappa));
                 }),
                 py::arg("kappa"), py::arg("param") = Param{});
        module.attr(("BCRKSI" + suffix).c_str()) =
            module.attr(("BCRNEW" + suffix).c_str());
        for (const auto &name : {"BCRNEWParam", "BCRKSIParam", "WBCRKSIParam",
                                 "WBCRKSIQParam", "OTRKSIParam"})
            module.attr((std::string(name) + suffix).c_str()) =
                module.attr(("PathOptions" + suffix).c_str());
        bindElasticNetPath<Scalar>(module, suffix);
    }
} // namespace l0l2::python
