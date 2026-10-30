/** @file
 * @brief Double-precision path Python solver registrations.
 */
#include "solver_path_bindings.hpp"
namespace l0l2::python
{
    void bindSolverPathDouble(pybind11::module_ &module)
    {
        bindSolverPath<double>(module, "d");
    }
} // namespace l0l2::python
