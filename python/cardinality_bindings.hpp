/** @file
 * @brief Scalar-specific exact original-path Python facade and owned result
 * bindings.
 */
#pragma once
#include "solver_path_bindings.hpp"
#include "solvers.hpp"
#include <l0l2/leastsquares/cardinality/checkpoint.hpp>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

namespace l0l2::python
{
    /** @brief Python worker selection retains native sequential execution for
     * one worker. */
    struct PythonCardinalityExecution
    {
        std::optional<linearmodel::leastsquares::CardinalityThreadPoolExecution>
            pool; ///< One optional global worker team.
        /** @brief Select native sequential or bounded pool scheduling.
         * @param workers Positive global concurrency budget.
         */
        explicit PythonCardinalityExecution(std::size_t workers = 1)
        {
            if (!workers)
                throw std::invalid_argument("workers must be positive");
            if (workers > 1)
                pool.emplace(workers);
        }
        /** @brief Query global scheduling capacity.
         * @return Worker budget.
         */
        std::size_t capacity() const { return pool ? pool->capacity() : 1; }
        /** @brief Forward one owned quantum to the selected native executor.
         * @param work Owned callable.
         * @return Native future.
         * @tparam Work Concrete callable type.
         */
        template <class Work> auto submit(Work work)
        {
            if (pool)
                return pool->submit(std::move(work));
            return linearmodel::leastsquares::CardinalitySequentialExecution{}
                .submit(std::move(work));
        }
    };
    /** @brief Once-per-run dispatch of optional completion and observation.
     * @tparam Scalar Input precision.
     */
    template <linearmodel::leastsquares::CardinalityScalar Scalar>
    class PythonCardinalityPath
    {
        using No = linearmodel::leastsquares::
            NoCardinalityCompletion; ///< Default completion policy.
        using All = linearmodel::leastsquares::
            CompleteUnknownCardinalities; ///< Optional singleton
                                          ///< classification.
        using Null = linearmodel::leastsquares::
            NullCardinalitySink; ///< Observation-free
                                 ///< specialization.
        using Record = linearmodel::leastsquares::CardinalityRecordingSink<
            Scalar>; ///< Durable optional trace.
        template <class Completion, class Sink>
        using Engine = linearmodel::leastsquares::CardinalityPath<
            Scalar, PythonCardinalityExecution,
            linearmodel::leastsquares::CardinalityNumericalProposal<Scalar>,
            Completion, Sink>; ///< Concrete native composition.
        std::variant<std::unique_ptr<Engine<No, Null>>,
                     std::unique_ptr<Engine<All, Null>>,
                     std::unique_ptr<Engine<No, Record>>,
                     std::unique_ptr<Engine<All, Record>>>
            engine_;            ///< One selected native engine.
        std::stop_source stop_; ///< Cross-thread cooperative cancellation only.
        std::mutex cancellationMutex_; ///< Protect handle replacement while
                                       ///< cancellation remains responsive.
        std::mutex mutex_;    ///< Reject concurrent state mutation; never
                              ///< serializes numerical workers.
        std::size_t workers_; ///< Global concurrency cap, including
                              ///< continuation seeding.
      public:
        /** @brief Construct one fixed original target.
         * @param A Original finite design.
         * @param b Original finite response.
         * @param options Exact target and numerical proposal controls.
         * @param workers Global worker budget; one uses the native sequential
         * executor.
         * @param completeUnknown Enable separately budgeted singleton searches.
         * @param logPath Optional new exact-text recording destination.
         */
        PythonCardinalityPath(
            const Matrix<Scalar> &A, const Vector<Scalar> &b,
            linearmodel::leastsquares::CardinalityPathOptions<Scalar> options,
            std::size_t workers, bool completeUnknown,
            const std::string &logPath)
            : workers_(workers)
        {
            if (logPath.empty())
            {
                if (completeUnknown)
                    engine_ = std::make_unique<Engine<All, Null>>(
                        A, b, options, PythonCardinalityExecution(workers));
                else
                    engine_ = std::make_unique<Engine<No, Null>>(
                        A, b, options, PythonCardinalityExecution(workers));
            }
            else
            {
                if (completeUnknown)
                    engine_ = std::make_unique<Engine<All, Record>>(
                        A, b, options, PythonCardinalityExecution(workers),
                        linearmodel::leastsquares::CardinalityNumericalProposal<
                            Scalar>{},
                        All{}, Record(logPath));
                else
                    engine_ = std::make_unique<Engine<No, Record>>(
                        A, b, options, PythonCardinalityExecution(workers),
                        linearmodel::leastsquares::CardinalityNumericalProposal<
                            Scalar>{},
                        No{}, Record(logPath));
            }
        }
        /** @brief Perform additional exact original-search work and retain
         * pending state.
         * @param valueBudget Additional value-search nodes.
         * @param completionBudget Additional optional classification nodes.
         * @return Owned exact path snapshot with separate completion flags.
         */
        linearmodel::leastsquares::CardinalityPathResult<Scalar>
        advance(std::size_t valueBudget, std::size_t completionBudget)
        {
            std::unique_lock lock(mutex_, std::try_to_lock);
            if (!lock)
                throw std::runtime_error(
                    "cardinality engine is already in use");
            std::stop_token token;
            {
                std::lock_guard guard(cancellationMutex_);
                token = stop_.get_token();
            }
            return std::visit(
                [&](auto &engine) {
                    return engine->advance(valueBudget, completionBudget,
                                           token);
                },
                engine_);
        }
        /** @brief Refit and publish an original-coordinate support proposal.
         * @param coefficients Finite coefficients whose literal zeros determine
         * support.
         * @return Canonical actual-support ID.
         */
        std::size_t addCandidate(const Vector<Scalar> &coefficients)
        {
            std::unique_lock lock(mutex_, std::try_to_lock);
            if (!lock)
                throw std::runtime_error(
                    "cardinality engine is already in use");
            return std::visit(
                [&](auto &engine) {
                    return engine->addCandidate(coefficients);
                },
                engine_);
        }
        /** @brief Stream an existing fixed-model BCR/WBCR/OTR continuation into
         * exact refits.
         * @param continuation Owned copy of the existing Python continuation
         * configuration.
         * @return Native continuation result, including partial and relocation
         * statuses.
         */
        typename PythonPath<Scalar>::Result
        seedContinuation(PythonContinuation<Scalar> continuation)
        {
            std::unique_lock lock(mutex_, std::try_to_lock);
            if (!lock)
                throw std::runtime_error(
                    "cardinality engine is already in use");
            if (continuation.param.workers > workers_)
                throw std::invalid_argument(
                    "continuation workers exceed the cardinality engine's "
                    "global worker budget");
            {
                std::lock_guard guard(cancellationMutex_);
                continuation.param.cancellation = stop_.get_token();
            }
            PythonPath<Scalar> solver(continuation.param, continuation.model);
            const auto &model = std::visit(
                [](const auto &engine)
                    -> const linearmodel::leastsquares::CardinalityModel<Scalar>
                        & { return engine->originalModel(); },
                engine_);
            return solver.fitObserved(
                model.rawData, model.rawTargets, [&](const auto &segment) {
                    std::visit(
                        [&](auto &engine) {
                            engine->addRelaxationSegment(
                                segment, "Python fixed-model continuation");
                        },
                        engine_);
                });
        }
        /** @brief Request a cooperative stop from another Python thread. */
        void cancel()
        {
            std::lock_guard guard(cancellationMutex_);
            stop_.request_stop();
        }
        /** @brief Reset cancellation between advance calls to permit resume. */
        void resume()
        {
            std::unique_lock lock(mutex_, std::try_to_lock);
            if (!lock)
                throw std::runtime_error(
                    "cardinality engine is already in use");
            std::lock_guard guard(cancellationMutex_);
            stop_ = std::stop_source{};
        }
        /** @brief Save quiescent observation-free frontier state.
         * @param filename Checkpoint destination.
         */
        void save(const std::string &filename)
        {
            std::unique_lock lock(mutex_, std::try_to_lock);
            if (!lock)
                throw std::runtime_error(
                    "cardinality engine is already in use");
            std::visit(
                [&](auto &engine) {
                    if constexpr (decltype(engine->sink)::enabled)
                        throw std::invalid_argument(
                            "checkpoint requires logPath empty; use recording "
                            "replay separately");
                    else
                        linearmodel::leastsquares::CardinalityCheckpoint::save(
                            *engine, filename);
                },
                engine_);
        }
        /** @brief Restore a matching target and completion capability.
         * @param filename Existing compatible checkpoint.
         */
        void restore(const std::string &filename)
        {
            std::unique_lock lock(mutex_, std::try_to_lock);
            if (!lock)
                throw std::runtime_error(
                    "cardinality engine is already in use");
            std::visit(
                [&](auto &engine) {
                    if constexpr (decltype(engine->sink)::enabled)
                        throw std::invalid_argument(
                            "checkpoint restore requires logPath empty");
                    else
                        linearmodel::leastsquares::CardinalityCheckpoint::
                            restore(*engine, filename);
                },
                engine_);
        }
    };
    /** @brief Convert a Python exact rational, string, integer or finite binary
     * float.
     * @param value Python query parameter.
     * @return Exact original rho without decimal rounding of binary floats.
     */
    inline linearmodel::leastsquares::CardinalityRational
    pythonCardinalityRho(pybind11::handle value)
    {
        if (pybind11::isinstance<pybind11::float_>(value))
            return linearmodel::leastsquares::cardinalityExact(
                pybind11::cast<double>(value));
        return linearmodel::leastsquares::CardinalityRational(
            std::string(pybind11::str(value)));
    }
    /** @brief Register owned scalar-specific options, witnesses, results and
     * engines.
     * @param module Existing least-squares submodule.
     * @param suffix Precision suffix.
     * @tparam Scalar Input precision.
     */
    template <linearmodel::leastsquares::CardinalityScalar Scalar>
    void bindCardinality(pybind11::module_ &module, const std::string &suffix)
    {
        namespace py = pybind11;
        namespace ls = linearmodel::leastsquares;
        using Options = ls::CardinalityPathOptions<Scalar>;
        using Support = ls::CardinalitySupport<Scalar>;
        using Result = ls::CardinalityPathResult<Scalar>;
        using Engine = PythonCardinalityPath<Scalar>;
        py::class_<Options>(module, ("CardinalityPathOptions" + suffix).c_str())
            .def(py::init<>())
            .def_readwrite("beta", &Options::beta)
            .def_readwrite("withIntercept", &Options::withIntercept)
            .def_readwrite("nodeQuantum", &Options::nodeQuantum)
            .def_readwrite("innerWork", &Options::innerWork)
            .def_readwrite("strictRecording", &Options::strictRecording);
        py::class_<Support>(module, ("CardinalitySupport" + suffix).c_str())
            .def_readonly("id", &Support::id)
            .def_readonly("indices", &Support::indices)
            .def_readonly("coefficients", &Support::coefficients)
            .def_readonly("cost", &Support::cost)
            .def_readonly("intercept", &Support::intercept)
            .def_property_readonly(
                "x", &Support::approximation,
                "Approximate coefficients, or None if finite nonzero values "
                "cannot be represented.");
        py::class_<Result>(module, ("CardinalityPathResult" + suffix).c_str())
            .def_readonly("target", &Result::target)
            .def_readonly("status", &Result::status)
            .def_readonly("pathComplete", &Result::pathComplete)
            .def_readonly("cardinalityClassificationComplete",
                          &Result::cardinalityClassificationComplete)
            .def_readonly("traceComplete", &Result::traceComplete)
            .def_readonly("processedValueNodes", &Result::processedValueNodes)
            .def_readonly("processedCompletionNodes",
                          &Result::processedCompletionNodes)
            .def_readonly("unresolvedIntervals", &Result::unresolvedIntervals)
            .def_readonly("pending", &Result::pending)
            .def_readonly("supports", &Result::supports)
            .def_readonly("cardinalities", &Result::cardinalities)
            .def_readonly("segments", &Result::segments)
            .def_readonly("handshakes", &Result::handshakes)
            .def_readonly("proofs", &Result::proofs)
            .def("mergedSegments", &Result::mergedSegments,
                 "Merge connected coverage for the same exact support, "
                 "retaining all source proof IDs.")
            .def(
                "solutionAt",
                [](const Result &result, py::object rho) {
                    return result.solutionAt(pythonCardinalityRho(rho));
                },
                py::arg("rho"));
        py::class_<Engine>(module, ("CardinalityPath" + suffix).c_str())
            .def(py::init<const Matrix<Scalar> &, const Vector<Scalar> &,
                          Options, std::size_t, bool, const std::string &>(),
                 py::arg("A"), py::arg("b"), py::arg("options") = Options{},
                 py::arg("workers") = 1, py::arg("completeUnknown") = false,
                 py::arg("logPath") = "")
            .def("advance", &Engine::advance, py::arg("valueBudget") = 100000,
                 py::arg("completionBudget") = 0,
                 py::call_guard<py::gil_scoped_release>())
            .def("cancel", &Engine::cancel)
            .def("addCandidate", &Engine::addCandidate, py::arg("coefficients"),
                 py::call_guard<py::gil_scoped_release>())
            .def("seedContinuation", &Engine::seedContinuation,
                 py::arg("continuation"),
                 py::call_guard<py::gil_scoped_release>())
            .def("resume", &Engine::resume)
            .def("saveCheckpoint", &Engine::save, py::arg("filename"))
            .def("restoreCheckpoint", &Engine::restore, py::arg("filename"));
        module.def(("replayCardinality" + suffix).c_str(),
                   [](const std::string &filename) {
                       ls::CardinalityReplay<Scalar> replay;
                       replay.read(filename);
                       return replay.state();
                   },
                   py::arg("filename"));
    }
} // namespace l0l2::python
