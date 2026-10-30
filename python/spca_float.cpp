/** @file
 * @brief Single-precision SPCA Python registration.
 */
#include "spca_bindings.hpp"
namespace l0l2::python
{
    void bindSPCAFloat(pybind11::module_ &module)
    {
        bindSPCAPrecision<float>(module, "f");
    }
} // namespace l0l2::python
