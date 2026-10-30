/** @file
 * @brief Double-precision diagnostics Python solver registrations.
 */
#include "solver_diagnostics_bindings.hpp"
namespace l0l2::python
{
    void bindSolverDiagnosticsDouble(pybind11::module_ &module)
    {
        bindSolverDiagnostics<double>(module, "d");
    }
} // namespace l0l2::python
