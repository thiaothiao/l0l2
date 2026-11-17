/** @file
 * @brief Complete standalone OTR domain, saddle bounds and optimizer Python
 * bindings.
 */
#pragma once
#include "solver_models.hpp"
#include "spca.hpp"
#include <l0l2/leastsquares/otrcontinuation.hpp>
#include <l0l2/leastsquares/otrsaddle.hpp>

namespace l0l2::python
{
    /** @brief Owned standalone OTR configuration with replaceable native inner
     * solver.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct PythonOTR
    {
        linearmodel::leastsquares::OTROptions<Scalar>
            options; ///< Actual native outer controls.
        SPCAInnerSolver inner =
            SPCAInnerSolver::CCD; ///< Existing CCD or continuation minimizer.
        /** @brief Optimize the native contracted vertex hull with explicit
         * scoped output.
         * @param A Call-owned design, already centered if desired.
         * @param b Call-owned matching targets.
         * @param beta Original construction ridge.
         * @param delta Original threshold.
         * @return Native saddle result, never a
         * restricted-upper-to-original-upper promotion.
         */
        linearmodel::leastsquares::OTRResult<Scalar>
        solve(const Matrix<Scalar> &A, const Vector<Scalar> &b, Scalar beta,
              Scalar delta) const
        {
            namespace ls = linearmodel::leastsquares;
            if (inner == SPCAInnerSolver::CCD)
                return ls::OTRVertexSolver<Scalar>{}.solve(A, b, beta, delta,
                                                           options);
            if (inner == SPCAInnerSolver::Continuation)
                return ls::OTRVertexSolver<Scalar,
                                           ls::OTRPathMinimizer<Scalar>>{}
                    .solve(A, b, beta, delta, options);
            throw std::invalid_argument("invalid OTR inner solver");
        }
    };
    /** @brief Register native OTR construction, point metadata, scoped bounds
     * and outer optimization.
     * @param module Existing linearmodel submodule.
     * @param suffix Precision suffix.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    void bindSolverOTR(pybind11::module_ &module, const std::string &suffix)
    {
        namespace py = pybind11;
        namespace ls = linearmodel::leastsquares;
        using Options = ls::OTROptions<Scalar>;
        auto options = py::reinterpret_borrow<py::class_<Options>>(
            module.attr(("SPCASaddleOptions" + suffix).c_str()));
        options.def_readwrite("extraRidge", &Options::extraRidge)
            .def_readwrite("spectralMethod", &Options::spectralMethod)
            .def_readwrite("gramIterations", &Options::gramIterations)
            .def_readwrite("innerTolerance", &Options::innerTolerance)
            .def_readwrite("maximumInnerWork", &Options::maximumInnerWork)
            .def_readwrite("workers", &Options::workers)
            .def_readwrite("retainWBCandidates", &Options::retainWBCandidates)
            .def_readwrite("absoluteContractionBudget",
                           &Options::absoluteContractionBudget)
            .def_readwrite("wbcrQVertices", &Options::wbcrQVertices);
        module.attr(("OTROptions" + suffix).c_str()) =
            module.attr(("SPCASaddleOptions" + suffix).c_str());
        {
            using Type = ls::OTRPolytope<Scalar>;
            auto binding =
                py::class_<Type>(module, ("OTRPolytope" + suffix).c_str());
            binding.def_readonly("beta", &Type::beta);
            ownedField(binding, "eta", &Type::eta);
            ownedField(binding, "etaUpper", &Type::etaUpper);
            ownedField(binding, "radial", &Type::radial);
            ownedField(binding, "importedQ", &Type::importedQ);
            binding.def_readonly("validations", &Type::validations);
            binding.def_readonly("lambdaEstimate", &Type::lambdaEstimate);
            binding.def_readonly("lambdaUpper", &Type::lambdaUpper);
            binding.def_readonly("conditionEstimate", &Type::conditionEstimate);
            binding.def_readonly("domainVersion", &Type::domainVersion);
            binding.def_readonly("mathematicallyCertified",
                                 &Type::mathematicallyCertified);
            binding
                .def_property_readonly("atomKinds",
                                       [](const Type &domain) {
                                           std::vector<ls::OTRAtomKind> kinds;
                                           for (const auto &atom : domain.atoms)
                                               kinds.push_back(atom.kind);
                                           return kinds;
                                       })
                .def_property_readonly("atomProvenance",
                                       [](const Type &domain) {
                                           std::vector<std::string> provenance;
                                           for (const auto &atom : domain.atoms)
                                               provenance.push_back(
                                                   atom.provenance);
                                           return provenance;
                                       })
                .def_property_readonly(
                    "size",
                    [](const Type &domain) { return domain.atoms.size(); })
                .def("vertex", &Type::vertex, py::arg("index"),
                     py::arg("zeta") = Scalar(0))
                .def("map", &Type::map, py::arg("weights"),
                     py::arg("zeta") = Scalar(0))
                .def("adjoint", &Type::adjoint, py::arg("gradient"),
                     py::arg("zeta") = Scalar(0))
                .def("supportUpper", &Type::supportUpper, py::arg("gradient"),
                     py::arg("scope"), py::arg("zeta"))
                .def("identity", &Type::identity, py::arg("scope"),
                     py::arg("zeta"));
        }
        {
            using Type = ls::OTRPolytopeBuildResult<Scalar>;
            auto binding = py::class_<Type>(
                module, ("OTRPolytopeBuildResult" + suffix).c_str());
            binding.def_readonly("status", &Type::status);
            binding.def_readonly("polytope", &Type::polytope);
            binding.def_readonly("factorizationSolves",
                                 &Type::factorizationSolves);
            binding.def_readonly("hSetupSeconds", &Type::hSetupSeconds);
            binding.def_readonly("vertexSeconds", &Type::vertexSeconds);
        }
        using Builder = ls::DenseOTRPolytopeBuilder<Scalar>;
        py::class_<Builder>(module,
                            ("DenseOTRPolytopeBuilder" + suffix).c_str())
            .def(py::init<>())
            .def(
                "build",
                [](Builder builder, Matrix<Scalar> A, Scalar beta,
                   py::object imported, ls::OTRSpectralMethod method,
                   unsigned iterations) {
                    Matrix<Scalar> q;
                    if (!imported.is_none())
                        q = imported.cast<Matrix<Scalar>>();
                    py::gil_scoped_release release;
                    return builder.build({A, beta, q, method, iterations});
                },
                py::arg("data"), py::arg("beta") = Scalar(1),
                py::arg("wbcrQVertices") = py::none(),
                py::arg("spectralMethod") = ls::OTRSpectralMethod::Eigen,
                py::arg("gramIterations") = 8);
        module.def(("gramSpectralNormUpperBound" + suffix).c_str(),
                   [](Matrix<Scalar> data, unsigned iterations) {
                       py::gil_scoped_release release;
                       return ls::gramSpectralNormUpperBound(data, iterations);
                   },
                   py::arg("data"), py::arg("iterations") = 8);
        {
            using Type = ls::OTRMinimizationResult<Scalar>;
            auto binding = py::class_<Type>(
                module, ("OTRMinimizationResult" + suffix).c_str());
            binding.def_readonly("status", &Type::status);
            ownedField(binding, "point", &Type::point);
            binding.def_readonly("coefficients", &Type::coefficients);
            binding.def_readonly("evaluation", &Type::evaluation);
            binding.def_readonly("certifiedLowerBound",
                                 &Type::certifiedLowerBound);
            binding.def_readonly("work", &Type::work);
            binding.def_readonly("completePath", &Type::completePath);
        }
        {
            using Type = ls::OTRScopedBound<Scalar>;
            auto binding =
                py::class_<Type>(module, ("OTRScopedBound" + suffix).c_str());
            binding.def_readonly("value", &Type::value);
            binding.def_readonly("scope", &Type::scope);
            binding.def_readonly("domainVersion", &Type::domainVersion);
            binding.def_readonly("targetVersion", &Type::targetVersion);
            binding.def_readonly("certified", &Type::certified);
            ownedField(binding, "curvature", &Type::curvature);
            ownedField(binding, "point", &Type::point);
        }
        {
            using Type = ls::OTRRetainedPoint<Scalar>;
            auto binding =
                py::class_<Type>(module, ("OTRRetainedPoint" + suffix).c_str());
            ownedField(binding, "lambda", &Type::lambda);
            ownedField(binding, "kappa", &Type::kappa);
            binding.def_readonly("inner", &Type::inner);
            binding.def_readonly("iteration", &Type::iteration);
        }
        {
            using Type = ls::OTRResult<Scalar>;
            auto binding =
                py::class_<Type>(module, ("OTRResult" + suffix).c_str());
            binding.def_readonly("status", &Type::status);
            binding.def_readonly("domain", &Type::domain);
            binding.def_readonly("zeta", &Type::zeta);
            binding.def_readonly("contractionLossBound",
                                 &Type::contractionLossBound);
            binding.def_readonly("bestPoint", &Type::bestPoint);
            binding.def_readonly("lower", &Type::lower);
            binding.def_readonly("upperContracted", &Type::upperContracted);
            binding.def_readonly("upperUncontracted", &Type::upperUncontracted);
            binding.def_readonly("upperFullOTR", &Type::upperFullOTR);
            binding.def_readonly("correctedUpperUncontracted",
                                 &Type::correctedUpperUncontracted);
            binding.def_readonly("retainedWBCR", &Type::retainedWBCR);
            binding.def_readonly("originalUpper", &Type::originalUpper);
            binding.def_readonly("iterations", &Type::iterations);
            binding.def_readonly("innerWork", &Type::innerWork);
            binding.def_readonly("setupSolves", &Type::setupSolves);
            binding.def_readonly("hSetupSeconds", &Type::hSetupSeconds);
            binding.def_readonly("vertexSeconds", &Type::vertexSeconds);
            binding.def_readonly("innerSeconds", &Type::innerSeconds);
            binding.def_readonly("outerUpdateSeconds",
                                 &Type::outerUpdateSeconds);
            binding.def_readonly("certificateSeconds",
                                 &Type::certificateSeconds);
            binding.def_readonly("outerOptimumCertified",
                                 &Type::outerOptimumCertified);
            binding.def_readonly("fullDomainOptimumCertified",
                                 &Type::fullDomainOptimumCertified);
            binding.def_readonly("contractedDomainVersion",
                                 &Type::contractedDomainVersion);
        }
        using Solver = PythonOTR<Scalar>;
        py::class_<Solver>(module, ("OTROptimizer" + suffix).c_str())
            .def(py::init([](Options options, SPCAInnerSolver inner) {
                     return Solver{std::move(options), inner};
                 }),
                 py::arg("options") = Options{},
                 py::arg("inner") = SPCAInnerSolver::CCD)
            .def_readwrite("options", &Solver::options)
            .def_readwrite("inner", &Solver::inner)
            .def(
                "solve",
                [](Solver solver, Matrix<Scalar> A, Vector<Scalar> b,
                   Scalar beta, Scalar delta) {
                    py::gil_scoped_release release;
                    return solver.solve(A, b, beta, delta);
                },
                py::arg("data"), py::arg("targets"),
                py::arg("beta") = Scalar(1), py::arg("delta") = Scalar(0));
        module.attr(("OTRVertexSolver" + suffix).c_str()) =
            module.attr(("OTROptimizer" + suffix).c_str());
        module.def(("otrScopedGap" + suffix).c_str(), &ls::otrScopedGap<Scalar>,
                   py::arg("lower"), py::arg("upper"));
        module.def(("otrTangentUpper" + suffix).c_str(),
                   &ls::otrTangentUpper<Scalar>, py::arg("polytope"),
                   py::arg("data"), py::arg("targets"), py::arg("coefficients"),
                   py::arg("point"), py::arg("beta"), py::arg("zeta"),
                   py::arg("scope"), py::arg("extraRidge") = Scalar(0));
        module.def(("otrCurvatureFromThresholds" + suffix).c_str(),
                   &ls::otrCurvatureFromThresholds<Scalar>, py::arg("s"),
                   py::arg("beta"), py::arg("delta"));
        module.def(("otrThresholdsFromCurvature" + suffix).c_str(),
                   &ls::otrThresholdsFromCurvature<Scalar>, py::arg("kappa"),
                   py::arg("beta"), py::arg("delta"));
        if (!py::hasattr(module, "OTRContinuationStatus"))
        {
            using Status = ls::OTRContinuationStatus;
            py::enum_<Status>(module, "OTRContinuationStatus")
                .value("Converged", Status::Converged)
                .value("WorkLimit", Status::WorkLimit)
                .value("InnerWorkLimit", Status::InnerWorkLimit)
                .value("StepLimit", Status::StepLimit)
                .value("LineSearchFailed", Status::LineSearchFailed)
                .value("NumericalFailure", Status::NumericalFailure);
        }
        using ContinuationOptions = ls::OTRContinuationOptions<Scalar>;
        py::class_<ContinuationOptions>(
            module, ("OTRContinuationOptions" + suffix).c_str())
            .def(py::init<>())
            .def_readwrite("beta", &ContinuationOptions::beta)
            .def_readwrite("epsilon", &ContinuationOptions::epsilon)
            .def_readwrite("tolerance", &ContinuationOptions::tolerance)
            .def_readwrite("innerTolerance",
                           &ContinuationOptions::innerTolerance)
            .def_readwrite("initialStep", &ContinuationOptions::initialStep)
            .def_readwrite("minimumStep", &ContinuationOptions::minimumStep)
            .def_readwrite("maximumCorrections",
                           &ContinuationOptions::maximumCorrections)
            .def_readwrite("maximumLineSearch",
                           &ContinuationOptions::maximumLineSearch)
            .def_readwrite("maximumInnerWork",
                           &ContinuationOptions::maximumInnerWork)
            .def_readwrite("maximumPoints", &ContinuationOptions::maximumPoints)
            .def_readwrite("strategy", &ContinuationOptions::strategy);
        using ContinuationPoint = ls::OTRContinuationPoint<Scalar>;
        auto point = py::class_<ContinuationPoint>(
            module, ("OTRContinuationPoint" + suffix).c_str());
        point.def_readonly("delta", &ContinuationPoint::delta)
            .def_readonly("status", &ContinuationPoint::status)
            .def_readonly("lower", &ContinuationPoint::lower)
            .def_readonly("upper", &ContinuationPoint::upper)
            .def_readonly("gap", &ContinuationPoint::gap)
            .def_readonly("barrier", &ContinuationPoint::barrier)
            .def_readonly("outerResidual", &ContinuationPoint::outerResidual)
            .def_readonly("corrections", &ContinuationPoint::corrections)
            .def_readonly("innerWork", &ContinuationPoint::innerWork);
        ownedField(point, "inner", &ContinuationPoint::inner);
        using ContinuationResult = ls::OTRContinuationResult<Scalar>;
        auto path = py::class_<ContinuationResult>(
            module, ("OTRContinuationResult" + suffix).c_str());
        path.def_readonly("status", &ContinuationResult::status)
            .def_readonly("rejectedSteps", &ContinuationResult::rejectedSteps)
            .def_readonly("mathematicallyCertified",
                          &ContinuationResult::mathematicallyCertified);
        ownedField(path, "points", &ContinuationResult::points);
        ownedField(path, "lastAttempt", &ContinuationResult::lastAttempt);
        using Continuation = ls::OTRContinuation<Scalar>;
        py::class_<Continuation>(module, ("OTRContinuation" + suffix).c_str())
            .def(py::init<ContinuationOptions>(),
                 py::arg("param") = ContinuationOptions{})
            .def(
                "fit",
                [](const Continuation &solver, Matrix<Scalar> A,
                   Vector<Scalar> b, Scalar delta,
                   std::optional<ContinuationPoint> start) {
                    py::gil_scoped_release release;
                    return solver.fit(A, b, delta, start ? &*start : nullptr);
                },
                py::arg("data"), py::arg("targets"), py::arg("delta"),
                py::arg("start") = py::none());
    }
} // namespace l0l2::python
