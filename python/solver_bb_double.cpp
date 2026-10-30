/** @file
 * @brief Double-precision bb Python solver registrations.
 */
#include "solver_bb_bindings.hpp"
namespace l0l2::python
{
    void bindSolverBBDouble(pybind11::module_ &module)
    {
        bindSolverBB<double>(module, "d");
    }
} // namespace l0l2::python
