/** @file
 * @brief Double-precision detailed coordinate-descent registrations.
 */
#include "solver_ccd_bindings.hpp"
namespace l0l2::python
{
    void bindSolverCCDDouble(pybind11::module_ &module) { bindSolverCCD<double>(module, "d"); }
}
