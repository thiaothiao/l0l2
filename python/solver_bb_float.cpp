/** @file
 * @brief Float-precision bb Python solver registrations.
 */
#include "solver_bb_bindings.hpp"
namespace l0l2::python
{
    void bindSolverBBFloat(pybind11::module_ &module)
    {
        bindSolverBB<float>(module, "f");
    }
} // namespace l0l2::python
