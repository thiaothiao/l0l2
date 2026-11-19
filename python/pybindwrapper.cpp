/**
 * @file
 * @brief Float and double Python registrations for solvers, parameters, and
 * results.
 */
#include <pybind11/attr.h>
#include <pybind11/cast.h>
#include <pybind11/detail/common.h>
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "solvers.hpp"
#include "spca.hpp"
#include <l0l2/core.hpp>
#include <l0l2/version.hpp>

namespace
{
    namespace py = pybind11;
    namespace ls = l0l2::linearmodel::leastsquares;

    /** @brief Register ridge solvers for one
     * precision.
     * @param module Python submodule receiving the registrations.
     * @param suffix Precision suffix: f for float or d for double.
     * @tparam Scalar Floating-point coefficient and data type.
     */
    template <std::floating_point Scalar>
    void bindRidgeSolvers(py::module_ &module, const std::string &suffix)
    {
        using Matrix = l0l2::Matrix<Scalar>;
        using Vector = l0l2::Vector<Scalar>;
        using LDLT = ls::LDLTL2Regressor<Scalar>;
        using QR = ls::QRL2Regressor<Scalar>;
        using PCG = ls::PCGL2Regressor<Scalar>;
        py::class_<LDLT>(module, ("LDLTL2Regressor" + suffix).c_str())
            .def(py::init<Scalar, bool, bool>(), py::arg("beta") = Scalar(1),
                 py::arg("hasIntercept") = false, py::arg("avoidGram") = false)
            .def(
                "fit",
                [](const LDLT &solver, const Matrix &a, const Vector &b) {
                    return solver.fit(a, b);
                },
                py::arg("matData"), py::arg("vectData"),
                "Fit ridge regression using LDLT.");
        py::class_<QR>(module, ("QRL2Regressor" + suffix).c_str())
            .def(py::init<Scalar, bool, bool>(), py::arg("beta") = Scalar(1),
                 py::arg("hasIntercept") = false, py::arg("avoidGram") = false)
            .def(
                "fit",
                [](const QR &solver, const Matrix &a, const Vector &b) {
                    return solver.fit(a, b);
                },
                py::arg("matData"), py::arg("vectData"),
                "Fit ridge regression using QR.");
        py::class_<PCG>(module, ("PCGL2Regressor" + suffix).c_str())
            .def(py::init<Scalar, bool>(), py::arg("beta") = Scalar(1),
                 py::arg("hasIntercept") = false)
            .def(
                "fit",
                [](const PCG &solver, const Matrix &a, const Vector &b,
                   Scalar epsilon, unsigned int iterations) {
                    return solver.fit(a, b, epsilon, iterations);
                },
                py::arg("matData"), py::arg("vectData"),
                py::arg("epsilon") = Scalar(1e-6),
                py::arg("maxNumberOfIterations") = 100000U,
                "Fit ridge regression using PCG; an iteration limit may return "
                "a finite approximation.");
    }
} // namespace

/** @brief Initialize the l0l2 Python extension and linearmodel submodule. */
PYBIND11_MODULE(l0l2, mainmodule)
{
    mainmodule.doc() = "l0l2 sparse modeling module.";

    auto m = mainmodule.def_submodule("linearmodel", "Linear model module.");

    using Strategy = l0l2::linearmodel::leastsquares::Strategy;
    pybind11::enum_<Strategy>(m, "Strategy", pybind11::arithmetic(),
                              "Choosen strategy")
        .value("SequentialFromZeroSolution",
               Strategy::SequentialFromZeroSolution, "From zero solution")
        .value("SequentialFromL2Solution", Strategy::SequentialFromL2Solution,
               "From l2 solution")
        .value("Parallel", Strategy::Parallel, "From both sides")
        .export_values();

    using LinearSolverf = l0l2::linearmodel::leastsquares::LinearSolver<float>;
    using LinearSolverParamf = LinearSolverf::Param;
    pybind11::class_<LinearSolverParamf>(m, "LinearSolverParamf")
        .def(pybind11::init<float, float, bool, Strategy>(),
             pybind11::arg("delta") = 0.f, pybind11::arg("beta") = 1.f,
             pybind11::arg("withIntercept") = false,
             pybind11::arg("strategy") = Strategy::SequentialFromZeroSolution)
        .def_readonly("delta", &LinearSolverParamf::delta)
        .def_readonly("beta", &LinearSolverParamf::beta)
        .def_readonly("withIntercept", &LinearSolverParamf::withIntercept)
        .def_readonly("strategy", &LinearSolverParamf::strategy);

    pybind11::class_<LinearSolverf>(m, "LinearSolverf")
        .def(pybind11::init<LinearSolverParamf>(), pybind11::arg("param"))
        .def("fit", &LinearSolverf::fit, pybind11::arg("matData"),
             pybind11::arg("vectData"));

    using Index = l0l2::Index;
    using Vectorf = l0l2::Vector<float>;
    using Matrixf = l0l2::Matrix<float>;

    using Solutionf = l0l2::linearmodel::leastsquares::Solution<float>;
    pybind11::class_<Solutionf>(m, "Solutionf")
        .def(pybind11::init<Index>())
        .def(pybind11::init<float, Vectorf, Vectorf>())
        .def_readwrite("delta", &Solutionf::delta)
        .def_readwrite("x", &Solutionf::x)
        .def_readwrite("grad", &Solutionf::grad)
        .def_readwrite("intercept", &Solutionf::intercept)
        .def_readwrite("dualityGap", &Solutionf::dualityGap);

    using BCRRegressorParamf =
        l0l2::linearmodel::leastsquares::BCRRegressor<float>::Param;

    using SimpleBranchAndBoundf =
        l0l2::linearmodel::leastsquares::SimpleBranchAndBound<float>;
    using SimpleBranchAndBoundParamf = SimpleBranchAndBoundf::BBParam;
    pybind11::class_<SimpleBranchAndBoundParamf>(m,
                                                 "SimpleBranchAndBoundParamf")
        .def(pybind11::init<BCRRegressorParamf, float, float, unsigned int>(),
             pybind11::arg("regressorParam"),
             pybind11::arg("globalEpsilon") = 1e-8f,
             pybind11::arg("localEpsilon") = 1e-8f,
             pybind11::arg("maximumNumberOfIterations") = 1000000U)
        .def_readonly("regressorParam",
                      &SimpleBranchAndBoundParamf::regressorParam)
        .def_readonly("globalEpsilon",
                      &SimpleBranchAndBoundParamf::globalEpsilon)
        .def_readonly("localEpsilon", &SimpleBranchAndBoundParamf::localEpsilon)
        .def_readonly("maximumNumberOfIterations",
                      &SimpleBranchAndBoundParamf::maximumNumberOfIterations);

    pybind11::class_<SimpleBranchAndBoundf>(m, "SimpleBranchAndBoundf")
        .def(pybind11::init<SimpleBranchAndBoundParamf>(),
             pybind11::arg("param"))
        .def("fit", &SimpleBranchAndBoundf::fit, pybind11::arg("matData"),
             pybind11::arg("vectData"))
        .def("objectiveValue", &SimpleBranchAndBoundf::objectiveValue,
             pybind11::arg("matData"), pybind11::arg("vectData"),
             pybind11::arg("solution"));

    using LinearSolverd = l0l2::linearmodel::leastsquares::LinearSolver<double>;
    using LinearSolverParamd = LinearSolverd::Param;
    pybind11::class_<LinearSolverParamd>(m, "LinearSolverParamd")
        .def(pybind11::init<double, double, bool, Strategy>(),
             pybind11::arg("delta") = 0.0, pybind11::arg("beta") = 1.0,
             pybind11::arg("withIntercept") = false,
             pybind11::arg("strategy") = Strategy::SequentialFromZeroSolution)
        .def_readonly("delta", &LinearSolverParamd::delta)
        .def_readonly("beta", &LinearSolverParamd::beta)
        .def_readonly("withIntercept", &LinearSolverParamd::withIntercept)
        .def_readonly("strategy", &LinearSolverParamd::strategy);

    pybind11::class_<LinearSolverd>(m, "LinearSolverd")
        .def(pybind11::init<LinearSolverParamd>(), pybind11::arg("param"))
        .def("fit", &LinearSolverd::fit, pybind11::arg("matData"),
             pybind11::arg("vectData"));

    using Vectord = l0l2::Vector<double>;
    using Matrixd = l0l2::Matrix<double>;

    using Solutiond = l0l2::linearmodel::leastsquares::Solution<double>;
    pybind11::class_<Solutiond>(m, "Solutiond")
        .def(pybind11::init<Index>())
        .def(pybind11::init<double, Vectord, Vectord>())
        .def_readwrite("delta", &Solutiond::delta)
        .def_readwrite("x", &Solutiond::x)
        .def_readwrite("grad", &Solutiond::grad)
        .def_readwrite("intercept", &Solutiond::intercept)
        .def_readwrite("dualityGap", &Solutiond::dualityGap);

    using BCRRegressorParamd =
        l0l2::linearmodel::leastsquares::BCRRegressor<double>::Param;

    using SimpleBranchAndBoundd =
        l0l2::linearmodel::leastsquares::SimpleBranchAndBound<double>;
    using SimpleBranchAndBoundParamd = SimpleBranchAndBoundd::BBParam;
    pybind11::class_<SimpleBranchAndBoundParamd>(m,
                                                 "SimpleBranchAndBoundParamd")
        .def(pybind11::init<BCRRegressorParamd, double, double, unsigned int>(),
             pybind11::arg("regressorParam"),
             pybind11::arg("globalEpsilon") = 1e-8,
             pybind11::arg("localEpsilon") = 1e-8,
             pybind11::arg("maximumNumberOfIterations") = 1000000U)
        .def_readonly("regressorParam",
                      &SimpleBranchAndBoundParamd::regressorParam)
        .def_readonly("globalEpsilon",
                      &SimpleBranchAndBoundParamd::globalEpsilon)
        .def_readonly("localEpsilon", &SimpleBranchAndBoundParamd::localEpsilon)
        .def_readonly("maximumNumberOfIterations",
                      &SimpleBranchAndBoundParamd::maximumNumberOfIterations);

    pybind11::class_<SimpleBranchAndBoundd>(m, "SimpleBranchAndBoundd")
        .def(pybind11::init<SimpleBranchAndBoundParamd>(),
             pybind11::arg("param"))
        .def("fit", &SimpleBranchAndBoundd::fit, pybind11::arg("matData"),
             pybind11::arg("vectData"))
        .def("objectiveValue", &SimpleBranchAndBoundd::objectiveValue,
             pybind11::arg("matData"), pybind11::arg("vectData"),
             pybind11::arg("solution"));

    bindRidgeSolvers<float>(m, "f");
    bindRidgeSolvers<double>(m, "d");
    l0l2::python::bindSPCACommon(m);
    l0l2::python::bindSPCAFloat(m);
    l0l2::python::bindSPCADouble(m);
    l0l2::python::bindSolverEnums(m);
    l0l2::python::bindSolverDiagnosticsFloat(m);
    l0l2::python::bindSolverDiagnosticsDouble(m);
    l0l2::python::bindSolverCCDFloat(m);
    l0l2::python::bindSolverCCDDouble(m);
    l0l2::python::bindSolverPointFloat(m);
    l0l2::python::bindSolverPointDouble(m);
    l0l2::python::bindSolverPathFloat(m);
    l0l2::python::bindSolverPathDouble(m);
    l0l2::python::bindSolverOTRFloat(m);
    l0l2::python::bindSolverOTRDouble(m);
    l0l2::python::bindSolverPartitionFloat(m);
    l0l2::python::bindSolverPartitionDouble(m);
    l0l2::python::bindSolverBBFloat(m);
    l0l2::python::bindSolverBBDouble(m);
#ifdef L0L2_HAS_CARDINALITY
    l0l2::python::bindCardinalityCommon(m);
    l0l2::python::bindCardinalityFloat(m);
    l0l2::python::bindCardinalityDouble(m);
#endif
    mainmodule.attr("__version__") = l0l2::metadata::libVersion;
}
