/** @file
 * @brief Float-precision path Python solver registrations.
 */
#include "solver_path_bindings.hpp"
namespace l0l2::python
{
    void bindSolverPathFloat(pybind11::module_ &module)
    {
        bindSolverPath<float>(module, "f");
    }
} // namespace l0l2::python
