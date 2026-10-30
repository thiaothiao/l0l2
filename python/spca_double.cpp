/** @file
 * @brief Double-precision SPCA Python registration.
 */
#include "spca_bindings.hpp"
namespace l0l2::python
{
    void bindSPCADouble(pybind11::module_ &module)
    {
        bindSPCAPrecision<double>(module, "d");
    }
} // namespace l0l2::python
