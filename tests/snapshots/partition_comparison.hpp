#pragma once
#include "bcrnew_helpers.hpp"
#include <algorithm>
#include <map>

namespace bcrnew_snapshot
{
    // Compiler rounding can split an affine segment or change exact-zero
    // contact values. Compare both complete curves and retain fixed queries,
    // statuses and bound records. The fixture also checks fresh evidence.
    inline void comparePartitionCurves(const Records &actual,
                                       std::istream &reference)
    {
        using Values = std::vector<double>;
        std::string version;
        std::getline(reference, version);
        if (version != "bcrnew-snapshots-v1")
            throw std::runtime_error("invalid partition snapshot version");
        std::map<std::string, Values> expected;
        std::string name;
        std::size_t size = 0;
        while (reference >> name)
        {
            if (!(reference >> size))
                throw std::runtime_error("invalid partition record: " + name);
            Values values(size);
            for (auto &value : values)
                if (!(reference >> value) || !std::isfinite(value))
                    throw std::runtime_error("invalid partition value: " +
                                             name);
            if (!expected.emplace(name, std::move(values)).second)
                throw std::runtime_error("duplicate partition record: " + name);
        }
        std::map<std::string, const Record *> observed;
        for (const auto &record : actual)
        {
            for (auto value : record.values)
                if (!std::isfinite(value))
                    throw std::runtime_error("nonfinite partition value: " +
                                             record.name);
            if (!observed.emplace(record.name, &record).second)
                throw std::runtime_error("duplicate actual record: " +
                                         record.name);
        }
        const auto adaptive = [](const std::string &key) {
            return key.find("/segment") != std::string::npos ||
                   key.find("/begin-evidence") != std::string::npos ||
                   key.find("/end-evidence") != std::string::npos;
        };
        const auto close = [](double a, double b, double tolerance) {
            return std::abs(a - b) <= tolerance * (1 + std::abs(b));
        };
        for (const auto &[key, record] : observed)
        {
            if (adaptive(key))
                continue;
            const auto found = expected.find(key);
            if (found == expected.end() ||
                found->second.size() != record->values.size())
                throw std::runtime_error("partition shape mismatch: " + key);
            for (std::size_t i = 0; i < record->values.size(); ++i)
            {
                if ((key.ends_with("/metadata") && i == 2) ||
                    (key.ends_with("/evidence") && i == 4))
                    continue;
                if (!close(record->values[i], found->second[i],
                           record->tolerance))
                    throw std::runtime_error("partition mismatch: " + key +
                                             " field " + std::to_string(i));
            }
        }
        for (const auto &[key, values] : expected)
            if (!adaptive(key) && !observed.contains(key))
                throw std::runtime_error("missing partition record: " + key);
        struct Segment
        {
            Values begin, end;
        };
        const auto samePoint = [&](const Values &a, const Values &b,
                                   double tolerance) {
            if (a.size() != b.size())
                return false;
            for (std::size_t i = 0; i < a.size(); ++i)
                if (!close(a[i], b[i], tolerance))
                    return false;
            return true;
        };
        const auto matches = [&](const Values &point,
                                 const std::vector<Segment> &curve,
                                 Values terminal, bool full, double tolerance) {
            if (curve.empty())
            {
                if (full)
                    terminal.at(0) = point.at(0);
                return samePoint(point, terminal, tolerance);
            }
            for (const auto &segment : curve)
            {
                const auto &begin = segment.begin;
                const auto &end = segment.end;
                const double epsilon = tolerance * (1 + std::abs(point.at(0)));
                if (point[0] < std::min(begin.at(0), end.at(0)) - epsilon ||
                    point[0] > std::max(begin[0], end[0]) + epsilon)
                    continue;
                std::size_t axis = 0;
                if (begin[0] == end[0])
                    for (std::size_t i = 1; i < begin.size(); ++i)
                        if (std::abs(end[i] - begin[i]) >
                            std::abs(end[axis] - begin[axis]))
                            axis = i;
                const double width = end[axis] - begin[axis];
                const double t =
                    width == 0 ? 0
                               : std::clamp((point[axis] - begin[axis]) / width,
                                            0., 1.);
                Values interpolated(begin.size());
                for (std::size_t i = 0; i < begin.size(); ++i)
                    interpolated[i] = (1 - t) * begin[i] + t * end[i];
                if (samePoint(point, interpolated, tolerance))
                    return true;
            }
            return false;
        };
        for (const auto &[key, record] : observed)
        {
            if (!key.ends_with("/metadata"))
                continue;
            const auto prefix = key.substr(0, key.size() - 9);
            const auto &terminal = observed.at(prefix + "/terminal")->values;
            const double tolerance =
                observed.at(prefix + "/terminal")->tolerance;
            std::vector<Segment> a, b;
            const auto segmentPoint = [&](Values begin, Values end) {
                if (begin.size() != terminal.size() ||
                    end.size() != terminal.size() || begin.size() < 2)
                    throw std::runtime_error(
                        "partition point shape mismatch: " + prefix);
                return Segment{std::move(begin), std::move(end)};
            };
            std::size_t observedRelocations = 0, expectedRelocations = 0;
            for (std::size_t i = 0; i < std::size_t(record->values.at(2)); ++i)
            {
                const auto segment = prefix + "/segment" + std::to_string(i);
                a.push_back(
                    segmentPoint(observed.at(segment + "/begin")->values,
                                 observed.at(segment + "/end")->values));
                observedRelocations +=
                    observed.at(segment + "/relocation")->values.at(0) != 0;
            }
            for (std::size_t i = 0; i < std::size_t(expected.at(key).at(2));
                 ++i)
            {
                const auto segment = prefix + "/segment" + std::to_string(i);
                b.push_back(segmentPoint(expected.at(segment + "/begin"),
                                         expected.at(segment + "/end")));
                expectedRelocations +=
                    expected.at(segment + "/relocation").at(0) != 0;
            }
            if (double(observedRelocations) != record->values.at(3) ||
                double(expectedRelocations) != expected.at(key).at(3))
                throw std::runtime_error("partition relocation mismatch: " +
                                         prefix);
            const auto check = [&](const auto &source, const auto &target,
                                   const Values &targetTerminal, bool full) {
                for (const auto &segment : source)
                    for (double t : {0., .5, 1.})
                    {
                        Values point(segment.begin.size());
                        for (std::size_t i = 0; i < point.size(); ++i)
                            point[i] =
                                (1 - t) * segment.begin[i] + t * segment.end[i];
                        if (!matches(point, target, targetTerminal, full,
                                     tolerance))
                            throw std::runtime_error(
                                "partition curve mismatch: " + prefix);
                    }
            };
            check(a, b, expected.at(prefix + "/terminal"),
                  bool(expected.at(key).at(1)));
            check(b, a, terminal, bool(record->values.at(1)));
        }
    }
} // namespace bcrnew_snapshot
