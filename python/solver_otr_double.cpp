/** @file
 * @brief Double-precision otr Python solver registrations.
 */
#include "solver_otr_bindings.hpp"
namespace l0l2::python
{
    void bindSolverOTRDouble(pybind11::module_ &module)
    {
        bindSolverOTR<double>(module, "d");
    }
} // namespace l0l2::python
