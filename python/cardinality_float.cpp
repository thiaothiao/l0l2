/** @file
 * @brief Single-precision exact cardinality path bindings.
 */
#include "cardinality_bindings.hpp"
namespace l0l2::python
{
    void bindCardinalityFloat(pybind11::module_ &module)
    {
        bindCardinality<float>(module, "f");
    }
} // namespace l0l2::python
