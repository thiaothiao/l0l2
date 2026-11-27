#include "../examples/simu.hpp"
#include "snapshots/bcrnew_helpers.hpp"
#include "snapshots/partition_comparison.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <l0l2/leastsquares/linear/partitioncontinuation.hpp>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{
    namespace ls = l0l2::linearmodel::leastsquares;
    using bcrnew_snapshot::capture;
    using bcrnew_snapshot::compare;
    using bcrnew_snapshot::Records;

    template <class S> void fixtures(Records &out, bool avoidGram = false)
    {
        using Path = ls::BCRNEW<S>;
        using Matrix = l0l2::Matrix<S>;
        using Vector = l0l2::Vector<S>;
        const std::string precision =
            std::is_same_v<S, float> ? "float/" : "double/";
        Matrix a(6, 4);
        a << 2, 1, 0, 1, 0, 2, 1, 0, 1, 0, 2, 1, 1, 1, 0, 2, 0, 1, 1, 1, 1, 0,
            1, 0;
        Vector b(6);
        b << 4, -1, 3, 2, 0, 1;
        typename Path::Param p;
        p.avoidGram = avoidGram;
        p.tolerance = std::is_same_v<S, float> ? S(2e-5) : S(1e-10);
        p.relocation = ls::PathRelocation::Exhaustive;
        for (bool ridge : {false, true})
        {
            p.strategy = ridge ? ls::Strategy::SequentialFromL2Solution
                               : ls::Strategy::SequentialFromZeroSolution;
            const auto prefix = precision + (ridge ? "ridge/" : "zero/");
            capture<S>(out, prefix + "correlated", Path(p).fit(a, b));
            p.reuseDictionary = false;
            capture<S>(out, prefix + "cold", Path(p).fit(a, b));
            p.reuseDictionary = true;
            p.withIntercept = true;
            capture<S>(out, prefix + "intercept", Path(p).fit(a, b));
            p.withIntercept = false;
            Matrix singular = a;
            singular.col(1) = singular.col(0);
            singular.col(3).setZero();
            capture<S>(out, prefix + "singular", Path(p).fit(singular, b));
            capture<S>(out, prefix + "zero-response",
                       Path(p).fit(a, Vector::Zero(6)));
            using Weighted = ls::BCRNEW<S, ls::WBCRKSIQModel<S>>;
            typename Weighted::Param w;
            w.avoidGram = avoidGram;
            w.beta = p.beta;
            w.strategy = p.strategy;
            w.tolerance = p.tolerance;
            w.relocation = p.relocation;
            capture<S>(
                out, prefix + "weighted",
                Weighted(w, ls::WBCRKSIQModel<S>{Vector::Constant(4, S(.25))})
                    .fit(a, b));
            using Canonical = ls::BCRNEW<S, ls::OTRKappaModel<S>>;
            typename Canonical::Param k;
            k.avoidGram = avoidGram;
            k.strategy = p.strategy;
            k.tolerance = p.tolerance;
            k.relocation = p.relocation;
            Vector kappa(4);
            kappa << S(.5), S(1), S(1.25), S(1.5);
            capture<S>(out, prefix + "canonical",
                       Canonical(k, ls::OTRKappaModel<S>{kappa}).fit(a, b));
        }
        p.strategy = ls::Strategy::SequentialFromZeroSolution;
        p.maximumSegments = 1;
        capture<S>(out, precision + "segment-limit", Path(p).fit(a, b));
        p.maximumSegments = 10000;
        p.maximumAssignments = 1;
        capture<S>(out, precision + "work-limit", Path(p).fit(a, b));
        p.maximumAssignments = 1000000;
        std::stop_source stop;
        stop.request_stop();
        p.cancellation = stop.get_token();
        capture<S>(out, precision + "cancelled", Path(p).fit(a, b));
        using Canonical = ls::BCRNEW<S, ls::OTRKappaModel<S>>;
        typename Canonical::Param k;
        k.avoidGram = avoidGram;
        k.tolerance = p.tolerance;
        capture<S>(
            out, precision + "unsupported",
            Canonical(k, ls::OTRKappaModel<S>{Vector::Zero(4)}).fit(a, b));
        ls::PartitionBCRKSI<S> partition;
        const auto partitioned = partition.fit(a, b, {});
        capture<S>(out, precision + "partition", partitioned.path);
        if constexpr (std::is_same_v<S, double>)
        {
            const auto [diabetesA, diabetesB] =
                l0l2::linearmodel::diabetes<S>();
            p.cancellation = {};
            p.beta = .001;
            p.delta = 20000;
            capture<S>(out, precision + "small-beta",
                       Path(p).fit(diabetesA, diabetesB));
        }
    }

} // namespace

int main(int argc, char *argv[])
try
{
    Records records;
    fixtures<float>(records);
    fixtures<double>(records);
    if (argc == 3 && std::string(argv[1]) == "--write")
    {
        std::ofstream output(argv[2]);
        output << "bcrnew-snapshots-v1\n" << std::setprecision(17);
        for (const auto &record : records)
        {
            output << record.name << ' ' << record.values.size();
            for (auto value : record.values)
                output << ' ' << value;
            output << '\n';
        }
        if (!output)
            throw std::runtime_error("failed to write snapshots");
        return 0;
    }
    if (argc != 1)
        throw std::invalid_argument(
            "usage: bcrnew_snapshot_tests [--write FILE]");
    std::ifstream expected(L0L2_SNAPSHOT_FILE);
    compare(records, expected);
    Records productRecords;
    fixtures<float>(productRecords, true);
    fixtures<double>(productRecords, true);
    std::ifstream productReference(L0L2_SNAPSHOT_FILE);
    bcrnew_snapshot::comparePartitionCurves(productRecords, productReference);
    // Check that the gate catches a changed coefficient, without rewriting
    // either the captured baseline or the actual solver result.
    auto corrupted = records;
    corrupted.at(1).values.at(2) +=
        .1 * (1 + std::abs(corrupted.at(1).values.at(2)));
    std::ifstream reference(L0L2_SNAPSHOT_FILE);
    bool rejected = false;
    try
    {
        compare(corrupted, reference);
    }
    catch (const std::runtime_error &)
    {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("snapshot gate ignored a changed coefficient");
    productRecords.at(1).values.at(2) += .1;
    std::ifstream corruptProductReference(L0L2_SNAPSHOT_FILE);
    rejected = false;
    try
    {
        bcrnew_snapshot::comparePartitionCurves(productRecords,
                                                corruptProductReference);
    }
    catch (const std::runtime_error &)
    {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error(
            "product curve gate ignored a changed coefficient");
    std::cout << "BCRNEW snapshot records passed: " << records.size() << '\n';
}
catch (const std::exception &error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
