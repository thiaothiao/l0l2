/** @file
 * @brief Double-precision exact cardinality path bindings.
 */
#include "cardinality_bindings.hpp"
namespace l0l2::python
{
    void bindCardinalityDouble(pybind11::module_ &module)
    {
        bindCardinality<double>(module, "d");
    }
} // namespace l0l2::python
