/** @file
 * @brief Float-precision point Python solver registrations.
 */
#include "solver_point_bindings.hpp"
namespace l0l2::python
{
    void bindSolverPointFloat(pybind11::module_ &module)
    {
        bindSolverPoint<float>(module, "f");
    }
} // namespace l0l2::python
