/** @file
 * @brief Composed BCR/WBCR/OTR branch-and-bound and detailed legacy results in
 * Python.
 */
#pragma once
#include "partition_path_bb_bindings.hpp"
#include "solver_models.hpp"
#include "spca.hpp"
#include <l0l2/leastsquares/branchandbound/solver.hpp>

namespace l0l2::python
{
    /** @brief Owned support-tree configuration selecting existing concrete
     * node-bound strategies.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct PythonBranchAndBound
    {
        linearmodel::leastsquares::BBOptions<Scalar>
            options; ///< Actual target, reliability and search budget.
        BBBoundFamily bound =
            BBBoundFamily::BCR; ///< Concrete native node-bound family.
        SPCAInnerSolver inner =
            SPCAInnerSolver::CCD; ///< Existing reduced point minimizer.
        Vector<Scalar>
            q; ///< Original-coordinate WBCR curvature, revalidated per node.
        linearmodel::leastsquares::CCDNodeCurvatureRefinement<Scalar>
            refinement;
        ///< Optional radial replacement, restricted to CCD node bounds.
        linearmodel::leastsquares::OTROptions<Scalar>
            envelopeOptions; ///< Optional OTR node-envelope controls.
        bool useBCRCandidates =
            false; ///< Dispatch once to enabled auxiliary composition.
        linearmodel::leastsquares::BCRCandidateHeuristic<Scalar>
            candidateHeuristic; ///< Explicit auxiliary budgets.
        /** @brief Dispatch once to a concrete enabled or disabled search.

         * * @param solver Configured primary policies.
         * @param A Original design.
         * @param b Original response.
         * @return Native search result;
         * auxiliary candidates never supply bounds.
         * @tparam Solver
         * Primary search type.
         */
        template <class Solver>
        auto execute(const Solver &solver, const Matrix<Scalar> &A,
                     const Vector<Scalar> &b) const
        {
            if (useBCRCandidates)
                return solver.withAuxiliary(candidateHeuristic)
                    .solve(A, b, options);
            return solver.solve(A, b, options);
        }
        /** @brief Compose the requested native reduced or optimized node
         * strategy.
         * @param A Call-owned original design.
         * @param b Call-owned original targets.
         * @return Native detailed search result and every unresolved frontier
         * node.
         * @tparam Inner Existing concrete convex point minimizer.
         */
        template <class Inner>
        linearmodel::leastsquares::BBResult<Scalar>
        dispatch(const Matrix<Scalar> &A, const Vector<Scalar> &b) const
        {
            namespace ls = linearmodel::leastsquares;
            switch (bound)
            {
            case BBBoundFamily::BCR:
                return execute(
                    ls::BranchAndBound<
                        Scalar,
                        ls::BBReducedBound<Scalar, ls::BBBCRCurvature<Scalar>,
                                           Inner>>{},
                    A, b);
            case BBBoundFamily::StateBCR:
                return execute(
                    ls::BranchAndBound<Scalar, ls::BBStateBCRBound<Scalar>>{},
                    A, b);
            case BBBoundFamily::StateWBCR: {
                ls::BranchAndBound<Scalar, ls::BBStateCurvatureBound<Scalar>>
                    solver;
                solver.bound.q = q;
                return execute(solver, A, b);
            }
            case BBBoundFamily::WBCR: {
                ls::BranchAndBound<
                    Scalar, ls::BBReducedBound<
                                Scalar, ls::BBFixedQCurvature<Scalar>, Inner>>
                    solver;
                solver.bound.curvature.q = q;
                return execute(solver, A, b);
            }
            case BBBoundFamily::OTR: {
                ls::BranchAndBound<
                    Scalar,
                    ls::BBOTRBound<Scalar, ls::OTRVertexSolver<Scalar, Inner>>>
                    solver;
                solver.bound.options = envelopeOptions;
                return execute(solver, A, b);
            }
            }
            throw std::invalid_argument("invalid branch-and-bound family");
        }
        /** @brief Run the native engine without promoting numerical estimates
         * in strict mode.
         * @param A Original finite design.
         * @param b Matching finite targets.
         * @return Native bounded-work search result.
         */
        linearmodel::leastsquares::BBResult<Scalar>
        solve(const Matrix<Scalar> &A, const Vector<Scalar> &b) const
        {
            namespace ls = linearmodel::leastsquares;
            refinement.validate();
            if (options.avoidGram &&
                (inner != SPCAInnerSolver::CCD || bound == BBBoundFamily::OTR))
                throw std::invalid_argument(
                    "avoidGram supports CCD bounds only");
            if (options.avoidHessian &&
                (inner != SPCAInnerSolver::CCD || bound == BBBoundFamily::OTR))
                throw std::invalid_argument(
                    "avoidHessian supports CCD bounds only");
            if (refinement.enabled())
            {
                if (inner != SPCAInnerSolver::CCD ||
                    bound == BBBoundFamily::OTR)
                    throw std::invalid_argument(
                        "node curvature refinement supports CCD bounds only, "
                        "not outer OTR or continuation");
                if (q.size())
                    throw std::invalid_argument(
                        "node curvature refinement conflicts with fixed q");
                if (bound == BBBoundFamily::StateBCR ||
                    bound == BBBoundFamily::StateWBCR)
                {
                    ls::BranchAndBound<Scalar,
                                       ls::BBStateCurvatureBound<Scalar>>
                        solver;
                    solver.bound.refinement = refinement;
                    return execute(solver, A, b);
                }
                if (bound != BBBoundFamily::BCR && bound != BBBoundFamily::WBCR)
                    throw std::invalid_argument(
                        "invalid refined CCD bound family");
                ls::BranchAndBound<Scalar, ls::BBCCDRefinedBound<Scalar>>
                    solver;
                solver.bound.curvature.refinement = refinement;
                return execute(solver, A, b);
            }
            if (bound != BBBoundFamily::WBCR &&
                bound != BBBoundFamily::StateWBCR && q.size())
                throw std::invalid_argument(
                    "fixed q is only used by WBCR node bounds");
            if ((bound == BBBoundFamily::StateBCR ||
                 bound == BBBoundFamily::StateWBCR) &&
                inner != SPCAInnerSolver::CCD)
                throw std::invalid_argument(
                    "explicit-state node bounds require the CCD inner solver");
            if (inner == SPCAInnerSolver::CCD)
                return dispatch<ls::OTRCCDMinimizer<Scalar>>(A, b);
            if (inner == SPCAInnerSolver::Continuation)
                return dispatch<ls::OTRPathMinimizer<Scalar>>(A, b);
            throw std::invalid_argument(
                "invalid branch-and-bound inner solver");
        }
    };
    /** @brief Register search controls, frontier provenance, concrete bound
     * choices and the legacy detailed method.
     * @param module Existing linearmodel submodule.
     * @param suffix Precision suffix.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    void bindSolverBB(pybind11::module_ &module, const std::string &suffix)
    {
        namespace py = pybind11;
        namespace ls = linearmodel::leastsquares;
        using Options = ls::BBOptions<Scalar>;
        auto options =
            py::class_<Options>(module, ("BBOptions" + suffix).c_str());
        options.def(py::init([](Scalar beta, Scalar delta, bool intercept) {
                        Options value;
                        value.beta = beta;
                        value.delta = delta;
                        value.withIntercept = intercept;
                        return value;
                    }),
                    py::arg("beta") = Scalar(1), py::arg("delta") = Scalar(0),
                    py::arg("withIntercept") = false);
        options.def_readwrite("beta", &Options::beta);
        options.def_readwrite("delta", &Options::delta);
        options.def_readwrite("withIntercept", &Options::withIntercept);
        options.def_readwrite("absoluteTolerance", &Options::absoluteTolerance);
        options.def_readwrite("relativeTolerance", &Options::relativeTolerance);
        options.def_readwrite("innerTolerance", &Options::innerTolerance);
        options.def_readwrite("numericalAllowance",
                              &Options::numericalAllowance);
        options.def_readwrite("candidateThreshold",
                              &Options::candidateThreshold);
        options.def_readwrite("maximumNodes", &Options::maximumNodes);
        options.def_readwrite("maximumInnerWork", &Options::maximumInnerWork);
        options.def_readwrite("workers", &Options::workers);
        options.def_readwrite("reliability", &Options::reliability);
        options.def_readwrite("stopOnFailure", &Options::stopOnFailure);
        options.def_readwrite("recordHistory", &Options::recordHistory);
        options.def_readwrite("avoidGram", &Options::avoidGram);
        options.def_readwrite("avoidHessian", &Options::avoidHessian);
        {
            using Type = ls::BBNode<Scalar>;
            auto binding =
                py::class_<Type>(module, ("BBNode" + suffix).c_str());
            binding.def_readonly("id", &Type::id);
            binding.def_readonly("lower", &Type::lower);
            binding.def_readonly("safeLower", &Type::safeLower);
            binding.def_property_readonly("states", [](const Type &node) {
                std::vector<ls::CoordinateState> states;
                for (auto value : node.states)
                    states.push_back(value);
                return states;
            });
        }
        {
            using Type = ls::BBProgress<Scalar>;
            auto binding =
                py::class_<Type>(module, ("BBProgress" + suffix).c_str());
            binding.def_readonly("lower", &Type::lower);
            binding.def_readonly("upper", &Type::upper);
            binding.def_readonly("processed", &Type::processed);
            binding.def_readonly("unresolved", &Type::unresolved);
        }
        {
            using Type = ls::BBResult<Scalar>;
            auto binding =
                py::class_<Type>(module, ("BBResult" + suffix).c_str());
            ownedField(binding, "solution", &Type::solution);
            binding.def_readonly("upper", &Type::upper);
            binding.def_readonly("lower", &Type::lower);
            binding.def_readonly("status", &Type::status);
            binding.def_readonly("reliability", &Type::reliability);
            binding.def_readonly("rigorouslyCertified",
                                 &Type::rigorouslyCertified);
            binding.def_readonly("targetIdentity", &Type::targetIdentity);
            binding.def_readonly("processed", &Type::processed);
            binding.def_readonly("generated", &Type::generated);
            binding.def_readonly("branched", &Type::branched);
            binding.def_readonly("pruned", &Type::pruned);
            binding.def_readonly("leaves", &Type::leaves);
            binding.def_readonly("failures", &Type::failures);
            binding.def_readonly("selectedFactorizations",
                                 &Type::selectedFactorizations);
            binding.def_readonly("selectedReuses", &Type::selectedReuses);
            binding.def_readonly("frontier", &Type::frontier);
            binding.def_readonly("history", &Type::history);
            binding.def_readonly("auxiliaryHistory", &Type::auxiliaryHistory);
        }
        using Heuristic = ls::BCRCandidateHeuristic<Scalar>;
        py::class_<Heuristic>(module,
                              ("BCRCandidateHeuristic" + suffix).c_str())
            .def(py::init<>())
            .def_readwrite("maximumSweeps", &Heuristic::maximumSweeps)
            .def_readwrite("maximumRefits", &Heuristic::maximumRefits)
            .def_readwrite("nodePeriod", &Heuristic::nodePeriod)
            .def_readwrite("checkpointSweeps", &Heuristic::checkpointSweeps)
            .def_readwrite("maximumSeconds", &Heuristic::maximumSeconds)
            .def_readwrite("recordStatistics", &Heuristic::recordStatistics)
            .def_readwrite("start", &Heuristic::start);
        using Solver = PythonBranchAndBound<Scalar>;
        using Outer = ls::OTROptions<Scalar>;
        py::class_<Solver>(module, ("BranchAndBound" + suffix).c_str())
            .def(py::init([](Options options, BBBoundFamily bound,
                             SPCAInnerSolver inner, py::object q, Outer outer) {
                     Solver value;
                     value.options = std::move(options);
                     value.bound = bound;
                     value.inner = inner;
                     value.envelopeOptions = std::move(outer);
                     if (!q.is_none())
                         value.q = q.cast<Vector<Scalar>>();
                     return value;
                 }),
                 py::arg("options") = Options{},
                 py::arg("bound") = BBBoundFamily::BCR,
                 py::arg("inner") = SPCAInnerSolver::CCD,
                 py::arg("q") = py::none(),
                 py::arg("envelopeOptions") = Outer{})
            .def_readwrite("useBCRCandidates", &Solver::useBCRCandidates)
            .def_readwrite("candidateHeuristic", &Solver::candidateHeuristic)
            .def_readwrite("options", &Solver::options)
            .def_readwrite("bound", &Solver::bound)
            .def_readwrite("inner", &Solver::inner)
            .def_readwrite("q", &Solver::q)
            .def_readwrite("refinement", &Solver::refinement)
            .def_readwrite("envelopeOptions", &Solver::envelopeOptions)
            .def(
                "solve",
                [](Solver solver, Matrix<Scalar> A, Vector<Scalar> b) {
                    py::gil_scoped_release release;
                    return solver.solve(A, b);
                },
                py::arg("data"), py::arg("targets"))
            .def(
                "fit",
                [](Solver solver, Matrix<Scalar> A, Vector<Scalar> b) {
                    py::gil_scoped_release release;
                    return solver.solve(A, b).solution;
                },
                py::arg("data"), py::arg("targets"));
        using Legacy = ls::SimpleBranchAndBound<Scalar>;
        auto legacy = py::reinterpret_borrow<py::class_<Legacy>>(
            module.attr(("SimpleBranchAndBound" + suffix).c_str()));
        legacy.def(
            "fitDetailed",
            [](const Legacy &solver, Matrix<Scalar> A, Vector<Scalar> b) {
                const auto owned = solver;
                py::gil_scoped_release release;
                return owned.fitDetailed(A, b);
            },
            py::arg("matData"), py::arg("vectData"));
        bindPartitionPathBB<Scalar>(module, suffix);
    }
} // namespace l0l2::python
