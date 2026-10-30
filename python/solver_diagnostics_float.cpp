/** @file
 * @brief Float-precision diagnostics Python solver registrations.
 */
#include "solver_diagnostics_bindings.hpp"
namespace l0l2::python
{
    void bindSolverDiagnosticsFloat(pybind11::module_ &module)
    {
        bindSolverDiagnostics<float>(module, "f");
    }
} // namespace l0l2::python
