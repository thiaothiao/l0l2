/** @file
 * @brief Double-precision point Python solver registrations.
 */
#include "solver_point_bindings.hpp"
namespace l0l2::python
{
    void bindSolverPointDouble(pybind11::module_ &module)
    {
        bindSolverPoint<double>(module, "d");
    }
} // namespace l0l2::python
