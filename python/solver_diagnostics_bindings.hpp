/** @file
 * @brief Shared Python coefficient, validation, certificate and
 * curvature-selection APIs.
 */
#pragma once
#include "partition_binding_utils.hpp"
#include "solver_models.hpp"
#include <l0l2/leastsquares/curvaturebounds.hpp>
#include <l0l2/leastsquares/curvatureradial.hpp>
#include <l0l2/leastsquares/curvatureselection.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/bcr.hpp>
#include <l0l2/leastsquares/spectral.hpp>

namespace l0l2::python
{
    /** @brief Owned scalar controls for native curvature selection contexts.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct PythonSelectionOptions
    {
        Scalar beta = 1;       ///< Construction ridge.
        Scalar delta = 0;      ///< Fixed threshold.
        Scalar extraRidge = 0; ///< Explicit target perturbation.
        Scalar innerTolerance = Scalar(1e-11); ///< Inner KKT request.
        std::size_t maximumSweeps = 100000;    ///< Inner sweep limit.
        std::size_t maximumIterations = 100;   ///< Outer iteration limit.
        Scalar initialStep = 1;                ///< Projected step scale.
        /** @brief Borrow call-owned data for the duration of one native
         * selection.
         * @param A Owned-call design.
         * @param b Owned-call targets.
         * @return Native context with original control semantics.
         */
        linearmodel::leastsquares::CurvatureSelectionContext<Scalar>
        context(const Matrix<Scalar> &A, const Vector<Scalar> &b) const
        {
            return {A,
                    b,
                    beta,
                    delta,
                    extraRidge,
                    innerTolerance,
                    maximumSweeps,
                    maximumIterations,
                    initialStep};
        }
    };
    /** @brief Register all shared numerical diagnostics and concrete curvature
     * selectors.
     * @param module Existing linearmodel submodule.
     * @param suffix Precision suffix.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    void bindSolverDiagnostics(pybind11::module_ &module,
                               const std::string &suffix)
    {
        namespace py = pybind11;
        namespace ls = linearmodel::leastsquares;
        module.def(("largestGramEigenvalue" + suffix).c_str(),
                   [](const Matrix<Scalar> &data, bool avoidGram) {
                       py::gil_scoped_release release;
                       return ls::largestGramEigenvalue(data, avoidGram);
                   },
                   py::arg("data"), py::arg("avoidGram") = false);
        {
            using Type = ls::CurvatureValidation<Scalar>;
            auto binding = py::class_<Type>(
                module, ("CurvatureValidation" + suffix).c_str());
            binding.def_readonly("status", &Type::status);
            binding.def_readonly("minimumEigenvalue", &Type::minimumEigenvalue);
            binding.def_readonly("tolerance", &Type::tolerance);
            binding.def_readonly("usesSampleInertia", &Type::usesSampleInertia);
            binding.def_readonly("mathematicallyCertified",
                                 &Type::mathematicallyCertified);
        }
        {
            using Type = ls::PathCoefficients<Scalar>;
            auto binding =
                py::class_<Type>(module, ("PathCoefficients" + suffix).c_str());
            ownedField(binding, "q", &Type::q);
            ownedField(binding, "kappa", &Type::kappa);
            ownedField(binding, "a", &Type::a);
            ownedField(binding, "h", &Type::h);
            binding.def_readonly("validation", &Type::validation);
            binding.def_readonly("modelVersion", &Type::modelVersion);
            binding.def_readonly("dataIdentity", &Type::dataIdentity);
            binding.def_readonly("convention", &Type::convention);
            binding.def_readonly("finitePositiveThresholds",
                                 &Type::finitePositiveThresholds);
        }
        {
            using Type = ls::CurvatureEvaluation<Scalar>;
            auto binding = py::class_<Type>(
                module, ("CurvatureEvaluation" + suffix).c_str());
            binding.def_readonly("beta", &Type::beta);
            binding.def_readonly("extraRidge", &Type::extraRidge);
            binding.def_readonly("delta", &Type::delta);
            binding.def_readonly("rho", &Type::rho);
            binding.def_readonly("paidOriginalObjective",
                                 &Type::paidOriginalObjective);
            binding.def_readonly("selectedOffset", &Type::selectedOffset);
            binding.def_readonly("partitionIdentity", &Type::partitionIdentity);
            binding.def_readonly("nodeIdentity", &Type::nodeIdentity);
            binding.def_readonly("withIntercept", &Type::withIntercept);
            binding.def_readonly("gapNormalization", &Type::gapNormalization);
            binding.def_readonly("gapDivisor", &Type::gapDivisor);
            binding.def_readonly("modelVersion", &Type::modelVersion);
            binding.def_readonly("relaxationPrimal", &Type::relaxationPrimal);
            binding.def_readonly("originalObjective", &Type::originalObjective);
            binding.def_readonly("perturbedOriginalObjective",
                                 &Type::perturbedOriginalObjective);
            binding.def_readonly("contactGap", &Type::contactGap);
            binding.def_readonly("kktResidual", &Type::kktResidual);
            binding.def_readonly("exactKktResidual", &Type::exactKktResidual);
            binding.def_readonly("branchTolerance", &Type::branchTolerance);
            binding.def_readonly("approximatelyZeroCoordinates",
                                 &Type::approximatelyZeroCoordinates);
            binding.def_readonly("normalizedKkt", &Type::normalizedKkt);
            binding.def_readonly("fenchelGap", &Type::fenchelGap);
            binding.def_readonly("nearZeroFenchelGap",
                                 &Type::nearZeroFenchelGap);
            binding.def_readonly("numericalDualEstimate",
                                 &Type::numericalDualEstimate);
            binding.def_readonly("certifiedLowerBound",
                                 &Type::certifiedLowerBound);
        }
        using QValidator = ls::DenseCurvatureValidator<Scalar>;
        using KValidator = ls::DenseKappaValidator<Scalar>;
        using PQ = ls::ProductCurvatureValidator<Scalar>;
        using PK = ls::ProductKappaValidator<Scalar>;
        py::class_<PQ>(module, ("ProductCurvatureValidator" + suffix).c_str())
            .def(py::init<>())
            .def_readwrite("relativeTolerance", &PQ::relativeTolerance)
            .def_readwrite("absoluteTolerance", &PQ::absoluteTolerance)
            .def("validate", &PQ::validate, py::arg("data"), py::arg("q"));
        py::class_<PK>(module, ("ProductKappaValidator" + suffix).c_str())
            .def(py::init<>())
            .def_readwrite("relativeTolerance", &PK::relativeTolerance)
            .def_readwrite("absoluteTolerance", &PK::absoluteTolerance)
            .def("validate", &PK::validate, py::arg("data"), py::arg("kappa"),
                 py::arg("beta"));
        py::class_<QValidator>(module,
                               ("DenseCurvatureValidator" + suffix).c_str())
            .def(py::init<>())
            .def_readwrite("relativeTolerance", &QValidator::relativeTolerance)
            .def_readwrite("absoluteTolerance", &QValidator::absoluteTolerance)
            .def("validate", &QValidator::validate, py::arg("data"),
                 py::arg("q"));
        py::class_<KValidator>(module, ("DenseKappaValidator" + suffix).c_str())
            .def(py::init<>())
            .def_readwrite("relativeTolerance", &KValidator::relativeTolerance)
            .def_readwrite("absoluteTolerance", &KValidator::absoluteTolerance)
            .def("validate", &KValidator::validate, py::arg("data"),
                 py::arg("kappa"), py::arg("beta"));
        module.def(
            ("makeCurvatureCoefficients" + suffix).c_str(),
            [](Matrix<Scalar> A, Vector<Scalar> b, Vector<Scalar> q,
               Scalar beta, QValidator validator) {
                py::gil_scoped_release release;
                return ls::makeCurvatureCoefficients(A, b, q, beta, validator);
            },
            py::arg("data"), py::arg("targets"), py::arg("q"),
            py::arg("beta") = Scalar(1), py::arg("validator") = QValidator{});
        module.def(
            ("makeKappaCoefficients" + suffix).c_str(),
            [](Matrix<Scalar> A, Vector<Scalar> b, Vector<Scalar> kappa,
               Scalar beta, KValidator validator) {
                py::gil_scoped_release release;
                return ls::makeKappaCoefficients(A, b, kappa, beta, validator);
            },
            py::arg("data"), py::arg("targets"), py::arg("kappa"),
            py::arg("beta") = Scalar(1), py::arg("validator") = KValidator{});
        module.def(("computeProjectedCurvature" + suffix).c_str(),
                   [](Matrix<Scalar> data, bool withIntercept) {
                       py::gil_scoped_release release;
                       return ls::computeProjectedCurvature(data,
                                                            withIntercept);
                   },
                   py::arg("data"), py::arg("withIntercept") = false);
        module.def(("computeRidgeCurvature" + suffix).c_str(),
                   [](Matrix<Scalar> data, Scalar beta, bool withIntercept,
                      bool avoidGram) {
                       py::gil_scoped_release release;
                       return ls::computeRidgeCurvature(
                           data, beta, withIntercept, avoidGram);
                   },
                   py::arg("data"), py::arg("beta"),
                   py::arg("withIntercept") = false,
                   py::arg("avoidGram") = false);
        module.def(
            ("computeProjectedCMax" + suffix).c_str(),
            [](Matrix<Scalar> data, Vector<Scalar> d, bool withIntercept) {
                py::gil_scoped_release release;
                return ls::computeProjectedCMax(data, d, withIntercept);
            },
            py::arg("data"), py::arg("d"), py::arg("withIntercept") = false);
        module.def(("computeRidgeCMax" + suffix).c_str(),
                   [](Matrix<Scalar> data, Vector<Scalar> eta, Scalar beta,
                      bool withIntercept, bool avoidGram) {
                       py::gil_scoped_release release;
                       return ls::computeRidgeCMax(data, eta, beta,
                                                   withIntercept, avoidGram);
                   },
                   py::arg("data"), py::arg("eta"), py::arg("beta"),
                   py::arg("withIntercept") = false,
                   py::arg("avoidGram") = false);
        module.def(("shrinkTotalCurvature" + suffix).c_str(),
                   [](Vector<Scalar> kappa, Scalar fraction) {
                       return ls::shrinkTotalCurvature(kappa, fraction);
                   },
                   py::arg("kappa"), py::arg("fraction") = Scalar(.01));
        module.def(("evaluateCurvature" + suffix).c_str(),
                   [](Matrix<Scalar> A, Vector<Scalar> b,
                      ls::PathCoefficients<Scalar> c,
                      ls::Solution<Scalar> point, Scalar beta, Scalar extra,
                      bool intercept, const py::object &states) {
                       const auto partition = ccdRestrictions(states);
                       py::gil_scoped_release release;
                       return ls::evaluateCurvature(
                           A, b, c, point, beta, extra, intercept,
                           Scalar(64) * std::numeric_limits<Scalar>::epsilon(),
                           partition);
                   },
                   py::arg("data"), py::arg("targets"), py::arg("coefficients"),
                   py::arg("solution"), py::arg("beta"),
                   py::arg("extraRidge") = Scalar(0),
                   py::arg("withIntercept") = false,
                   py::arg("states") = py::none());
        module.def(("curvatureSupergradient" + suffix).c_str(),
                   [](ls::PathCoefficients<Scalar> coefficients,
                      Vector<Scalar> x, Scalar beta, Scalar delta,
                      const py::object &states) {
                       const auto partition = ccdRestrictions(states);
                       py::gil_scoped_release release;
                       return ls::curvatureSupergradient(coefficients, x, beta,
                                                         delta, partition);
                   },
                   py::arg("coefficients"), py::arg("x"), py::arg("beta"),
                   py::arg("delta"), py::arg("states") = py::none());
        {
            using Type = ls::CurvatureSupportRefit<Scalar>;
            auto binding = py::class_<Type>(
                module, ("CurvatureSupportRefit" + suffix).c_str());
            binding.def_readonly("beta", &Type::beta);
            binding.def_readonly("rho", &Type::rho);
            ownedField(binding, "solution", &Type::solution);
            binding.def_readonly("constant", &Type::constant);
            binding.def_readonly("cardinality", &Type::cardinality);
            binding.def_readonly("originalUpperEstimate",
                                 &Type::originalUpperEstimate);
            binding.def_readonly("rigorouslyRounded", &Type::rigorouslyRounded);
        }
        module.def(
            ("refitCurvatureSupport" + suffix).c_str(),
            [](Matrix<Scalar> A, Vector<Scalar> b, Vector<Scalar> x,
               Scalar beta, Scalar rho, bool intercept, Scalar tolerance) {
                py::gil_scoped_release release;
                return ls::refitCurvatureSupport(A, b, x, beta, rho, intercept,
                                                 tolerance);
            },
            py::arg("data"), py::arg("targets"), py::arg("discovered"),
            py::arg("beta"), py::arg("rho"), py::arg("withIntercept") = false,
            py::arg("supportTolerance") = Scalar(0));
        using Sample = ls::CurvatureLowerSample<Scalar>;
        py::class_<Sample>(
            module, ("CurvatureLowerSample" + suffix).c_str(),
            "Externally certified samples are assertions supplied by the "
            "caller, not generated by a numerical solver.")
            .def(py::init<>())
            .def_readwrite("rho", &Sample::rho)
            .def_readwrite("lower", &Sample::lower)
            .def_readwrite("beta", &Sample::beta)
            .def_readwrite("extraRidge", &Sample::extraRidge)
            .def_readwrite("status", &Sample::status)
            .def_readwrite("source", &Sample::source);
        {
            using Type = ls::CurvatureBoundSummary<Scalar>;
            auto binding = py::class_<Type>(
                module, ("CurvatureBoundSummary" + suffix).c_str());
            binding.def_readonly("relaxationPrimal", &Type::relaxationPrimal);
            binding.def_readonly("numericalDualEstimate",
                                 &Type::numericalDualEstimate);
            binding.def_readonly("originalUpperEstimate",
                                 &Type::originalUpperEstimate);
            binding.def_readonly("certifiedLowerBound",
                                 &Type::certifiedLowerBound);
            binding.def_readonly("gapEstimate", &Type::gapEstimate);
            binding.def_readonly("perturbedRelaxationTarget",
                                 &Type::perturbedRelaxationTarget);
            binding.def_readonly("gapRigorouslyCertified",
                                 &Type::gapRigorouslyCertified);
        }
        module.def(("summarizeCurvatureBounds" + suffix).c_str(),
                   &ls::summarizeCurvatureBounds<Scalar>, py::arg("evaluation"),
                   py::arg("refit") = py::none(),
                   py::arg("lower") = py::none());
        using Curve = ls::CurvatureLowerCurve<Scalar>;
        auto curve =
            py::class_<Curve>(module, ("CurvatureLowerCurve" + suffix).c_str());
        curve.def(py::init<std::vector<Sample>>(), py::arg("samples"))
            .def("evaluate", &Curve::evaluate, py::arg("rho"));
        ownedField(curve, "knots", &Curve::knots);
        {
            using Type = PythonSelectionOptions<Scalar>;
            auto binding = py::class_<Type>(
                module, ("CurvatureSelectionOptions" + suffix).c_str());
            binding.def(py::init<>());
            binding.def_readwrite("beta", &Type::beta);
            binding.def_readwrite("delta", &Type::delta);
            binding.def_readwrite("extraRidge", &Type::extraRidge);
            binding.def_readwrite("innerTolerance", &Type::innerTolerance);
            binding.def_readwrite("maximumSweeps", &Type::maximumSweeps);
            binding.def_readwrite("maximumIterations",
                                  &Type::maximumIterations);
            binding.def_readwrite("initialStep", &Type::initialStep);
        }
        {
            using Type = ls::CurvatureSelectionResult<Scalar>;
            auto binding = py::class_<Type>(
                module, ("CurvatureSelectionResult" + suffix).c_str());
            binding.def_readonly("status", &Type::status);
            ownedField(binding, "q", &Type::q);
            binding.def_readonly("coefficients", &Type::coefficients);
            binding.def_readonly("inner", &Type::inner);
            binding.def_readonly("certifiedLowerBound",
                                 &Type::certifiedLowerBound);
            binding.def_readonly("modelVersions", &Type::modelVersions);
            binding.def_readonly("iterations", &Type::iterations);
            binding.def_readonly("exactSupergradient",
                                 &Type::exactSupergradient);
            binding.def_readonly("outerOptimumCertified",
                                 &Type::outerOptimumCertified);
        }
        using Selection = PythonSelectionOptions<Scalar>;
        using Fixed = ls::FixedCurvatureSelector<Scalar>;
        using Legacy = ls::LegacyCurvatureSelector<Scalar>;
        using Orthogonal = ls::OrthogonalCurvatureSelector<Scalar>;
        py::class_<Fixed>(module, ("FixedCurvatureSelector" + suffix).c_str())
            .def(py::init([](Vector<Scalar> q) { return Fixed{std::move(q)}; }),
                 py::arg("q"))
            .def_readwrite("q", &Fixed::q)
            .def(
                "select",
                [](Fixed selector, Matrix<Scalar> A, Vector<Scalar> b,
                   Selection options) {
                    py::gil_scoped_release release;
                    return selector.select(options.context(A, b));
                },
                py::arg("data"), py::arg("targets"),
                py::arg("options") = Selection{});
        py::class_<Legacy>(module, ("LegacyCurvatureSelector" + suffix).c_str())
            .def(py::init([](Vector<Scalar> weights) {
                     return Legacy{std::move(weights)};
                 }),
                 py::arg("weights"))
            .def_readwrite("omega", &Legacy::omega)
            .def(
                "select",
                [](Legacy selector, Matrix<Scalar> A, Vector<Scalar> b,
                   Selection options) {
                    py::gil_scoped_release release;
                    return selector.select(options.context(A, b));
                },
                py::arg("data"), py::arg("targets"),
                py::arg("options") = Selection{});
        py::class_<Orthogonal>(module,
                               ("OrthogonalCurvatureSelector" + suffix).c_str())
            .def(py::init<>())
            .def(
                "select",
                [](Orthogonal selector, Matrix<Scalar> A, Vector<Scalar> b,
                   Selection options) {
                    py::gil_scoped_release release;
                    return selector.select(options.context(A, b));
                },
                py::arg("data"), py::arg("targets"),
                py::arg("options") = Selection{});
        module.def(
            ("projectedCurvatureSelect" + suffix).c_str(),
            [](Matrix<Scalar> A, Vector<Scalar> b, Selection options,
               CurvatureProjectionBackend backend, py::object initial) {
                Vector<Scalar> q;
                if (!initial.is_none())
                    q = initial.cast<Vector<Scalar>>();
                py::gil_scoped_release release;
                if (backend == CurvatureProjectionBackend::Orthogonal)
                    return ls::ProjectedCurvatureSelector<
                               Scalar,
                               ls::OrthogonalCurvatureProjector<Scalar>>{q, {}}
                        .select(options.context(A, b));
                if (backend == CurvatureProjectionBackend::Unavailable)
                    return ls::ProjectedCurvatureSelector<Scalar>{q, {}}.select(
                        options.context(A, b));
                throw std::invalid_argument(
                    "invalid curvature projection backend");
            },
            py::arg("data"), py::arg("targets"),
            py::arg("options") = Selection{},
            py::arg("backend") = CurvatureProjectionBackend::Unavailable,
            py::arg("initialQ") = py::none());
        using BCR = ls::BCRImplementation<Scalar>;
        using Certificate = typename BCR::Certificate;
        {
            using Type = Certificate;
            auto binding =
                py::class_<Type>(module, ("BCRCertificate" + suffix).c_str());
            binding.def_readonly("primal", &Type::primal);
            binding.def_readonly("absoluteGap", &Type::absoluteGap);
            binding.def_readonly("numericalDualEstimate",
                                 &Type::numericalDualEstimate);
        }
        module.def(("bcrCertificate" + suffix).c_str(),
                   [](Matrix<Scalar> A, Vector<Scalar> b,
                      typename BCR::Param param, ls::Solution<Scalar> point,
                      std::vector<ls::CoordinateState> states) {
                       ls::CoordinateStates restrictions(states.size());
                       for (std::size_t j = 0; j < states.size(); ++j)
                           restrictions[Index(j)] = states[j];
                       py::gil_scoped_release release;
                       return BCR(param).computeCertificate(A, b, restrictions,
                                                            point);
                   },
                   py::arg("data"), py::arg("targets"), py::arg("param"),
                   py::arg("solution"),
                   py::arg("states") = std::vector<ls::CoordinateState>{});
    }
} // namespace l0l2::python
