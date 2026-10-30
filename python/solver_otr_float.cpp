/** @file
 * @brief Float-precision otr Python solver registrations.
 */
#include "solver_otr_bindings.hpp"
namespace l0l2::python
{
    void bindSolverOTRFloat(pybind11::module_ &module)
    {
        bindSolverOTR<float>(module, "f");
    }
} // namespace l0l2::python
