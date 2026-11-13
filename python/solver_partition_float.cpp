/** @file
 * @brief Single-precision coordinate partition registrations.
 */
#include "solver_partition_bindings.hpp"
namespace l0l2::python
{
    void bindSolverPartitionFloat(pybind11::module_ &module)
    {
        bindSolverPartition<float>(module, "f");
    }
} // namespace l0l2::python
