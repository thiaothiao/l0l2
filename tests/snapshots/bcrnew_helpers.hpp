#pragma once
#include <cmath>
#include <istream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace bcrnew_snapshot
{
    struct Record
    {
        std::string name;
        std::vector<double> values;
        double tolerance = 0;
    };
    using Records = std::vector<Record>;

    template <class S> double tolerance()
    {
        return std::is_same_v<S, float> ? 5e-4 : 1e-8;
    }

    template <class S, class Solution>
    void point(Records &out, const std::string &name, const Solution &solution)
    {
        Record record{name,
                      {double(solution.delta), double(solution.intercept)},
                      tolerance<S>()};
        for (auto x : solution.x)
            record.values.push_back(double(x));
        for (auto g : solution.grad)
            record.values.push_back(double(g));
        out.push_back(std::move(record));
    }

    template <class S, class Result>
    void capture(Records &out, const std::string &name, const Result &result)
    {
        out.push_back(
            {name + "/metadata",
             {double(result.status), double(result.fullPath),
              double(result.segments.size()), double(result.relocations)},
             0});
        point<S>(out, name + "/terminal", result.solution);
        for (std::size_t i = 0; i < result.segments.size(); ++i)
        {
            const auto &segment = result.segments[i];
            const auto key = name + "/segment" + std::to_string(i);
            out.push_back(
                {key + "/relocation", {double(segment.relocation)}, 0});
            point<S>(out, key + "/begin", segment.begin);
            point<S>(out, key + "/end", segment.end);
        }
        for (double delta : {0., .125, .5, 1., 2., 8., 64., 20000., 1e8})
        {
            const auto key = name + "/query" + std::to_string(delta);
            const auto solution = result.solutionAt(S(delta));
            out.push_back({key + "/present", {double(bool(solution))}, 0});
            if (solution)
                point<S>(out, key, *solution);
        }
    }

    inline void compare(const Records &actual, std::istream &expected)
    {
        std::string version;
        std::getline(expected, version);
        if (version != "bcrnew-snapshots-v1")
            throw std::runtime_error("invalid snapshot version");
        for (const auto &record : actual)
        {
            std::string name;
            std::size_t size = 0;
            if (!(expected >> name >> size) || name != record.name ||
                size != record.values.size())
                throw std::runtime_error("snapshot shape mismatch: " +
                                         record.name);
            for (std::size_t i = 0; i < size; ++i)
            {
                double value = 0;
                if (!(expected >> value) || !std::isfinite(record.values[i]) ||
                    !std::isfinite(value) ||
                    std::abs(record.values[i] - value) >
                        record.tolerance * (1 + std::abs(value)))
                    throw std::runtime_error(
                        "snapshot mismatch: " + record.name + " field " +
                        std::to_string(i));
            }
        }
        std::string extra;
        if (expected >> extra)
            throw std::runtime_error("unexpected trailing snapshot record");
    }
} // namespace bcrnew_snapshot
