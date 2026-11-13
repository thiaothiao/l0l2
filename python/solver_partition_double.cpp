/** @file
 * @brief Double-precision coordinate partition registrations.
 */
#include "solver_partition_bindings.hpp"
namespace l0l2::python
{
    void bindSolverPartitionDouble(pybind11::module_ &module)
    {
        bindSolverPartition<double>(module, "d");
    }
} // namespace l0l2::python
