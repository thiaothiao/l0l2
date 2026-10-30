/** @file
 * @brief Shared precision-templated SPCA Python facade and result
 * registrations.
 */
#pragma once
#include "spca.hpp"
#include <l0l2/pca/relaxations.hpp>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

namespace l0l2::python
{
    /** @brief Owned Python configuration dispatched to existing concrete SPCA
     * strategies.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct PythonSPCA
    {
        linearmodel::SPCAOptions<Scalar>
            options; ///< Owned original objective and outer controls.
        SPCAEngine engine =
            SPCAEngine::BCR; ///< Fixed or envelope loading objective.
        SPCAInnerSolver inner =
            SPCAInnerSolver::CCD; ///< Concrete existing point solver.
        SPCAOrthogonalMethod orthogonal =
            SPCAOrthogonalMethod::SVD; ///< Concrete orthogonal update.
        Matrix<Scalar>
            kappa; ///< Optional n-by-1/n-by-k fixed canonical curvature.
        Matrix<Scalar>
            wbcrQVertices; ///< Optional fixed envelope WBCR q vertices.
        linearmodel::leastsquares::OTROptions<Scalar>
            envelopeOptions; ///< Fixed envelope controller settings.
        /** @brief Run a concrete loading objective with the selected orthogonal
         * strategy.
         * @param input Owned-call-lifetime tagged input.
         * @param loading Concrete loading strategy configuration.
         * @return Native complete SPCA result with explicit numerical statuses.
         * @tparam Input Raw, Gram or factor tag.
         * @tparam Loading Existing concrete loading strategy.
         */
        template <class Input, class Loading>
        linearmodel::SPCAResult<Scalar> execute(Input input,
                                                Loading loading) const
        {
            if (orthogonal == SPCAOrthogonalMethod::SVD)
            {
                linearmodel::SPCA<Scalar, Loading> solver;
                solver.loading = std::move(loading);
                return solver.fit(input, options);
            }
            if (orthogonal == SPCAOrthogonalMethod::Polar)
            {
                linearmodel::SPCA<Scalar, Loading,
                                  linearmodel::SPCAPolarUpdate<Scalar>>
                    solver;
                solver.loading = std::move(loading);
                return solver.fit(input, options);
            }
            throw std::invalid_argument(
                "invalid Python SPCA orthogonal strategy");
        }
        /** @brief Configure a fixed model or an independent fixed-domain
         * envelope.
         * @param input Explicit raw/Gram/factor tag.
         * @return Native numerical result; unverified envelope recovery remains
         * unsupported.
         * @tparam Input Tagged input type.
         * @tparam FixedInner Existing fixed-model minimizer.
         * @tparam EnvelopeInner Existing variable-curvature minimizer.
         */
        template <class Input, class FixedInner, class EnvelopeInner>
        linearmodel::SPCAResult<Scalar> dispatch(Input input) const
        {
            if (engine == SPCAEngine::BCR || engine == SPCAEngine::WBCR ||
                engine == SPCAEngine::OTR)
            {
                if (wbcrQVertices.size())
                    throw std::invalid_argument(
                        "WBCR q vertices apply only to SPCA envelope engines");
                if (engine == SPCAEngine::BCR && kappa.size())
                    throw std::invalid_argument(
                        "BCR fixes kappa=beta; select WBCR or OTR for supplied "
                        "curvature");
                linearmodel::SPCAFixedLoading<Scalar, FixedInner> loading;
                loading.kappa = kappa;
                loading.requireWBCR = engine == SPCAEngine::WBCR;
                return execute(input, std::move(loading));
            }
            if (engine == SPCAEngine::WBCREnvelope ||
                engine == SPCAEngine::OTREnvelope)
            {
                if (kappa.size())
                    throw std::invalid_argument(
                        "fixed kappa cannot define an optimized SPCA envelope");
                linearmodel::SPCAEnvelopeLoading<
                    Scalar, linearmodel::SPCAVerifiedSaddleRecovery<Scalar>,
                    EnvelopeInner>
                    loading;
                loading.wbcrOnly = engine == SPCAEngine::WBCREnvelope;
                loading.wbcrQVertices = wbcrQVertices;
                loading.options = envelopeOptions;
                return execute(input, std::move(loading));
            }
            throw std::invalid_argument("invalid Python SPCA loading engine");
        }
        /** @brief Dispatch to CCD or continuation without reimplementing a
         * numerical kernel.
         * @param input Explicit tagged input, whose matrix lives until this
         * call completes.
         * @return Owned SPCA result.
         * @tparam Input Raw, Gram or factor tag.
         */
        template <class Input>
        linearmodel::SPCAResult<Scalar> run(Input input) const
        {
            if (inner == SPCAInnerSolver::CCD)
                return dispatch<
                    Input, linearmodel::SPCAWarmCCDMinimizer<Scalar>,
                    linearmodel::leastsquares::OTRCCDMinimizer<Scalar>>(input);
            if (inner == SPCAInnerSolver::Continuation)
                return dispatch<
                    Input, linearmodel::leastsquares::OTRPathMinimizer<Scalar>,
                    linearmodel::leastsquares::OTRPathMinimizer<Scalar>>(input);
            throw std::invalid_argument("invalid Python SPCA inner solver");
        }
    };
    /** @brief Register typed SPCA controls, immutable diagnostics and an
     * owned-config facade.
     * @param module Existing linearmodel submodule.
     * @param suffix Precision suffix f or d.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    void bindSPCAPrecision(pybind11::module_ &module, const std::string &suffix)
    {
        namespace py = pybind11;
        namespace pca = linearmodel;
        using Options = pca::SPCAOptions<Scalar>;
        using PSD = pca::SPCAPSDPolicy<Scalar>;
        using Envelope = pca::leastsquares::OTROptions<Scalar>;
        using Solver = PythonSPCA<Scalar>;
        using Value = pca::SPCAValueBounds<Scalar>;
        using Column = pca::SPCALoadingResult<Scalar>;
        using Iteration = pca::SPCAIteration<Scalar>;
        using Result = pca::SPCAResult<Scalar>;
        py::class_<PSD>(module, ("SPCAPSDPolicy" + suffix).c_str())
            .def(py::init([](Scalar tolerance, bool repair) {
                     return PSD{tolerance, repair};
                 }),
                 py::arg("tolerance") = Scalar(1e-10), py::arg("repair") = true)
            .def_readwrite("tolerance", &PSD::tolerance)
            .def_readwrite("repair", &PSD::repair);
        py::class_<Options>(module, ("SPCAOptions" + suffix).c_str())
            .def(py::init([](Scalar beta, Scalar delta, Index components,
                             std::size_t maximumIterations, unsigned workers,
                             bool normalizedDisplay) {
                     Options options;
                     options.beta = beta;
                     options.delta = delta;
                     options.components = components;
                     options.maximumIterations = maximumIterations;
                     options.workers = workers;
                     options.normalizedDisplay = normalizedDisplay;
                     return options;
                 }),
                 py::arg("beta") = Scalar(1), py::arg("delta") = Scalar(0),
                 py::arg("components") = 2, py::arg("maximumIterations") = 200,
                 py::arg("workers") = 1, py::arg("normalizedDisplay") = false)
            .def_readwrite("beta", &Options::beta)
            .def_readwrite("delta", &Options::delta)
            .def_readwrite("components", &Options::components)
            .def_readwrite("maximumIterations", &Options::maximumIterations)
            .def_readwrite("maximumInnerWork", &Options::maximumInnerWork)
            .def_readwrite("workers", &Options::workers)
            .def_readwrite("innerTolerance", &Options::innerTolerance)
            .def_readwrite("absoluteTolerance", &Options::absoluteTolerance)
            .def_readwrite("relativeTolerance", &Options::relativeTolerance)
            .def_readwrite("blockTolerance", &Options::blockTolerance)
            .def_readwrite("acceptanceTolerance", &Options::acceptanceTolerance)
            .def_readwrite("rankTolerance", &Options::rankTolerance)
            .def_readwrite("orthogonalityTolerance",
                           &Options::orthogonalityTolerance)
            .def_readwrite("normalizedDisplay", &Options::normalizedDisplay)
            .def_readwrite("initialU", &Options::initialU)
            .def_readwrite("initialB", &Options::initialB)
            .def_readwrite("psdPolicy", &Options::psdPolicy);
        py::class_<Envelope>(module, ("SPCASaddleOptions" + suffix).c_str())
            .def(py::init<>())
            .def_readwrite("zeta", &Envelope::zeta)
            .def_readwrite("maximumIterations", &Envelope::maximumIterations)
            .def_readwrite("initialStep", &Envelope::initialStep)
            .def_readwrite("gapTolerance", &Envelope::gapTolerance)
            .def_readwrite("allowNumericalGapStop",
                           &Envelope::allowNumericalGapStop)
            .def_readwrite("initialLambda", &Envelope::initialLambda);
        py::class_<Value>(module, ("SPCAValueBounds" + suffix).c_str())
            .def_readonly("lower", &Value::lower)
            .def_readonly("upper", &Value::upper)
            .def_readonly("residual", &Value::residual)
            .def_readonly("modelIdentity", &Value::modelIdentity)
            .def_readonly("targetIdentity", &Value::targetIdentity)
            .def_readonly("scope", &Value::scope)
            .def_readonly("rigorous", &Value::rigorous);
        py::class_<Column>(module, ("SPCALoadingResult" + suffix).c_str())
            .def_property_readonly("point",
                                   [](const Column &column) {
                                       return Vector<Scalar>(column.point);
                                   })
            .def_readonly("status", &Column::status)
            .def_readonly("value", &Column::value)
            .def_readonly("innerLower", &Column::innerLower)
            .def_readonly("saddleGap", &Column::saddleGap)
            .def_readonly("work", &Column::work);
        py::class_<Iteration>(module, ("SPCAIteration" + suffix).c_str())
            .def_readonly("iteration", &Iteration::iteration)
            .def_readonly("before", &Iteration::before)
            .def_readonly("afterLoading", &Iteration::afterLoading)
            .def_readonly("afterOrthogonal", &Iteration::afterOrthogonal)
            .def_readonly("objectiveLower", &Iteration::objectiveLower)
            .def_readonly("loadingChange", &Iteration::loadingChange)
            .def_readonly("loadingResidual", &Iteration::loadingResidual)
            .def_readonly("orthogonality", &Iteration::orthogonality)
            .def_readonly("procrustesResidual", &Iteration::procrustesResidual)
            .def_readonly("updateRank", &Iteration::updateRank);
        py::class_<Result>(
            module, ("SPCAResult" + suffix).c_str(),
            "Raw optimization variables and numerical diagnostics; arrays are "
            "returned as independent copies.")
            .def_property_readonly(
                "U",
                [](const Result &result) { return Matrix<Scalar>(result.U); })
            .def_property_readonly(
                "B",
                [](const Result &result) { return Matrix<Scalar>(result.B); })
            .def_property_readonly("means",
                                   [](const Result &result) {
                                       return Vector<Scalar>(result.means);
                                   })
            .def_property_readonly(
                "displayLoadings",
                [](const Result &result) { return result.displayLoadings; })
            .def_property_readonly("scaledScores",
                                   [](const Result &result) {
                                       return Matrix<Scalar>(
                                           result.scaledScores);
                                   })
            .def_readonly("status", &Result::status)
            .def_readonly("iterations", &Result::iterations)
            .def_readonly("lossScale", &Result::lossScale)
            .def_readonly("inputKind", &Result::inputKind)
            .def_readonly("gramRepairNorm", &Result::gramRepairNorm)
            .def_readonly("innerWork", &Result::innerWork)
            .def_readonly("rejectedLoadings", &Result::rejectedLoadings)
            .def_readonly("componentCalls", &Result::componentCalls)
            .def_readonly("columns", &Result::columns)
            .def_readonly("modelIdentities", &Result::modelIdentities)
            .def_readonly("objectiveHistory", &Result::objectiveHistory)
            .def_readonly("history", &Result::history)
            .def_readonly("objectiveLower", &Result::objectiveLower)
            .def_readonly("objectiveUpper", &Result::objectiveUpper)
            .def_readonly("reconstructionLoss", &Result::reconstructionLoss)
            .def_readonly("originalSparseObjective",
                          &Result::originalSparseObjective)
            .def_readonly("orthogonality", &Result::orthogonality)
            .def_readonly("loadingResidual", &Result::loadingResidual)
            .def_readonly("procrustesResidual", &Result::procrustesResidual)
            .def_readonly("spanVariance", &Result::spanVariance)
            .def_readonly("spanVarianceFraction", &Result::spanVarianceFraction)
            .def_readonly("spanRank", &Result::spanRank)
            .def_readonly("supports", &Result::supports)
            .def_readonly("zeroComponents", &Result::zeroComponents)
            .def_readonly("setupSeconds", &Result::setupSeconds)
            .def_readonly("loadingSeconds", &Result::loadingSeconds)
            .def_readonly("orthogonalSeconds", &Result::orthogonalSeconds)
            .def_readonly("evaluationSeconds", &Result::evaluationSeconds)
            .def_readonly("globallyOptimal", &Result::globallyOptimal)
            .def_readonly("rigorous", &Result::rigorous);
        py::class_<Solver>(module, ("SPCA" + suffix).c_str(),
                           "BCR/WBCR/OTR SPCA; each fit copies inputs and "
                           "configuration before releasing the GIL.")
            .def(py::init([](Options options, SPCAEngine engine,
                             SPCAInnerSolver inner,
                             SPCAOrthogonalMethod orthogonal, py::object kappa,
                             py::object vertices, Envelope envelope) {
                     Solver solver;
                     solver.options = std::move(options);
                     solver.engine = engine;
                     solver.inner = inner;
                     solver.orthogonal = orthogonal;
                     if (!kappa.is_none())
                         solver.kappa = kappa.cast<Matrix<Scalar>>();
                     if (!vertices.is_none())
                         solver.wbcrQVertices = vertices.cast<Matrix<Scalar>>();
                     solver.envelopeOptions = std::move(envelope);
                     return solver;
                 }),
                 py::arg("options") = Options{},
                 py::arg("engine") = SPCAEngine::BCR,
                 py::arg("inner") = SPCAInnerSolver::CCD,
                 py::arg("orthogonal") = SPCAOrthogonalMethod::SVD,
                 py::arg("kappa") = py::none(),
                 py::arg("wbcrQVertices") = py::none(),
                 py::arg("envelopeOptions") = Envelope{})
            .def_readwrite("options", &Solver::options)
            .def_readwrite("engine", &Solver::engine)
            .def_readwrite("inner", &Solver::inner)
            .def_readwrite("orthogonal", &Solver::orthogonal)
            .def_readwrite("kappa", &Solver::kappa)
            .def_readwrite("wbcrQVertices", &Solver::wbcrQVertices)
            .def_readwrite("envelopeOptions", &Solver::envelopeOptions)
            .def(
                "fit_raw",
                [](const Solver &solver, Matrix<Scalar> data, Scalar scale,
                   bool center) {
                    const Solver owned = solver;
                    py::gil_scoped_release release;
                    return owned.run(
                        pca::SPCARawData<Scalar>{data, scale, center});
                },
                py::arg("data"), py::arg("loss_scale") = Scalar(1),
                py::arg("center") = true,
                "Fit raw observations; center once if requested. Returns raw "
                "U/B and separate optional display loadings.")
            .def(
                "fit_gram",
                [](const Solver &solver, Matrix<Scalar> gram, Scalar scale) {
                    const Solver owned = solver;
                    py::gil_scoped_release release;
                    return owned.run(pca::SPCAGramData<Scalar>{gram, scale});
                },
                py::arg("gram"), py::arg("loss_scale") = Scalar(1),
                "Validate/factor a supplied Gram or covariance; never regress "
                "on Q itself.")
            .def(
                "fit_factor",
                [](const Solver &solver, Matrix<Scalar> factor, Scalar scale) {
                    const Solver owned = solver;
                    py::gil_scoped_release release;
                    return owned.run(
                        pca::SPCAFactorData<Scalar>{factor, scale});
                },
                py::arg("factor"), py::arg("loss_scale") = Scalar(1),
                "Fit supplied C with Q=C.T@C, without centering.");
    }
} // namespace l0l2::python
