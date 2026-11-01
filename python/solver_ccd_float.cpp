/** @file
 * @brief Single-precision detailed coordinate-descent registrations.
 */
#include "solver_ccd_bindings.hpp"
namespace l0l2::python
{
    void bindSolverCCDFloat(pybind11::module_ &module) { bindSolverCCD<float>(module, "f"); }
}
