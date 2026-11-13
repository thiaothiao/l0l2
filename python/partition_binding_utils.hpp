/** @file
 * @brief Owned Python/native coordinate partition conversion.
 */
#pragma once
#include <l0l2/leastsquares/partitions.hpp>
#include <pybind11/stl.h>
namespace l0l2::python
{
    /** @brief Copy optional states before releasing the GIL.
     * @param value None or a sequence of CoordinateState enum values.
     * @return Owned original-index native states; empty means the root.
     */
    inline linearmodel::leastsquares::CoordinateStates
    ccdRestrictions(const pybind11::object &value)
    {
        using namespace linearmodel::leastsquares;
        CoordinateStates states;
        if (!value.is_none())
        {
            const auto input = value.cast<std::vector<CoordinateState>>();
            states.resize(Index(input.size()));
            for (std::size_t j = 0; j < input.size(); ++j)
                states[Index(j)] = input[j];
        }
        return states;
    }
    /** @brief Copy native enum states without exposing Eigen enum-array
     * storage.
     * @param states Native original-index states.
     * @return Owned Python-convertible enum sequence.
     */
    inline std::vector<linearmodel::leastsquares::CoordinateState>
    ccdStateValues(const linearmodel::leastsquares::CoordinateStates &states)
    {
        std::vector<linearmodel::leastsquares::CoordinateState> out;
        out.reserve(std::size_t(states.size()));
        for (auto state : states)
            out.push_back(state);
        return out;
    }
} // namespace l0l2::python
