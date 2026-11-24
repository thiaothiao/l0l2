#include "snapshots/partition_comparison.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <l0l2/leastsquares/branchandbound/partitionpathbound.hpp>

namespace
{
    namespace ls = l0l2::linearmodel::leastsquares;
    using bcrnew_snapshot::Records;

    template <class S>
    std::vector<double> evidenceValues(const ls::CurvatureEvaluation<S> &e)
    {
        return {double(e.relaxationPrimal),
                double(e.fenchelGap),
                double(e.numericalDualEstimate),
                double(e.selectedOffset),
                double(e.contactGap),
                double(e.normalizedKkt)};
    }

    template <class S>
    void evaluation(Records &records, const std::string &name,
                    const ls::CurvatureEvaluation<S> &e,
                    const ls::CurvatureEvaluation<S> &fresh)
    {
        const auto values = evidenceValues(e), expected = evidenceValues(fresh);
        for (std::size_t i = 0; i < values.size(); ++i)
            if (!std::isfinite(values[i]) || !std::isfinite(expected[i]) ||
                std::abs(values[i] - expected[i]) >
                    bcrnew_snapshot::tolerance<S>() *
                        (1 + std::abs(expected[i])))
                throw std::runtime_error("cached evidence mismatch: " + name);
        records.push_back(
            {name,
             {double(e.relaxationPrimal), double(e.fenchelGap),
              double(e.numericalDualEstimate), double(e.selectedOffset),
              double(e.contactGap), double(e.normalizedKkt)},
             bcrnew_snapshot::tolerance<S>()});
        if (e.certifiedLowerBound)
            throw std::runtime_error("numerical node evidence was certified");
    }

    template <class S> void fixtures(Records &records)
    {
        using Path = ls::PartitionContinuation<S, ls::OTRKappaModel<S>>;
        using Bound = ls::BBPartitionPathBound<S, ls::OTRKappaModel<S>>;
        using Family = ls::CCDNodeCurvatureFamily;
        using Matrix = l0l2::Matrix<S>;
        using Vector = l0l2::Vector<S>;
        Matrix a(5, 3);
        a << 1, .4, 0, 0, 1, .3, .2, 0, 1, 1, -.2, .5, .3, .7, -.2;
        Vector b(5);
        b << 2, -1, .4, .8, -.3;
        const S inner = std::is_same_v<S, float> ? S(2e-6) : S(1e-10);
        const std::string precision =
            std::is_same_v<S, float> ? "float/" : "double/";
        for (bool intercept : {false, true})
            for (int geometry = 0; geometry < 7; ++geometry)
            {
                const Family family =
                    geometry == 0             ? Family::Disabled
                    : (geometry - 1) % 3 == 0 ? Family::ProjectedMaximum
                    : (geometry - 1) % 3 == 1 ? Family::ProjectedUniformActive
                                              : Family::RidgeMaximum;
                typename Path::Options controls;
                controls.path.beta = S(.7);
                controls.path.withIntercept = intercept;
                controls.path.tolerance = inner;
                controls.path.relocation = ls::PathRelocation::Exhaustive;
                controls.refinement.shrinkFraction =
                    geometry >= 4 ? S(.05) : S(0);
                ls::OTRKappaModel<S> model;
                if (geometry == 0)
                    model.kappa = Vector::Constant(3, S(.7));
                else if (geometry < 4)
                {
                    auto rootControls = controls;
                    rootControls.refinement.family = family;
                    rootControls.refinement.shrinkFraction = S(.05);
                    const auto root = Path(rootControls).fit(a, b, {});
                    if (!root.curvatureFeasible)
                        throw std::runtime_error("root curvature unavailable");
                    model.kappa = root.sourceKappa;
                }
                else
                    controls.refinement.family = family;
                const std::string prefix =
                    precision + "intercept" + std::to_string(intercept) +
                    "/geometry" + std::to_string(geometry);
                for (auto execution :
                     {ls::PartitionExecution::ExplicitStates,
                      ls::PartitionExecution::EliminateSelected})
                    for (auto direction :
                         {ls::Strategy::SequentialFromZeroSolution,
                          ls::Strategy::SequentialFromL2Solution})
                    {
                        controls.execution = execution;
                        controls.path.strategy = direction;
                        controls.avoidGram =
                            execution ==
                            ls::PartitionExecution::EliminateSelected;
                        Bound bound;
                        bound.model = model;
                        bound.options = controls;
                        bound.options.path.maximumSegments = 1;
                        typename Bound::Workspace workspace;
                        for (unsigned code = 0; code < 27; ++code)
                        {
                            ls::CoordinateStates states(3);
                            unsigned digits = code;
                            for (l0l2::Index j = 0; j < 3; ++j)
                            {
                                states[j] = ls::CoordinateState(digits % 3);
                                digits /= 3;
                            }
                            const std::string name =
                                prefix + "/execution" +
                                std::to_string(int(execution)) + "/direction" +
                                std::to_string(int(direction)) + "/node" +
                                std::to_string(code);
                            const auto path =
                                Path(controls, model).fit(a, b, states);
                            records.push_back(
                                {name + "/partition-status",
                                 {double(path.status),
                                  double(path.curvatureFeasible),
                                  double(path.rigorouslyCertified),
                                  double(path.unresolved.size())},
                                 0});
                            bcrnew_snapshot::capture<S>(records, name,
                                                        path.path);
                            const auto freshEvidence = [&](const auto &point) {
                                return ls::evaluateCurvature(
                                    a, b, path.path.coefficients, point, S(.7),
                                    S(0), intercept,
                                    S(64) * std::numeric_limits<S>::epsilon(),
                                    states);
                            };
                            if (path.path.evaluation)
                                evaluation<S>(
                                    records, name + "/evidence",
                                    *path.path.evaluation,
                                    freshEvidence(path.path.solution));
                            for (std::size_t i = 0;
                                 i < path.path.segments.size(); ++i)
                            {
                                const auto &segment = path.path.segments[i];
                                evaluation<S>(records,
                                              name + "/begin-evidence" +
                                                  std::to_string(i),
                                              *segment.beginEvaluation,
                                              freshEvidence(segment.begin));
                                evaluation<S>(records,
                                              name + "/end-evidence" +
                                                  std::to_string(i),
                                              *segment.endEvaluation,
                                              freshEvidence(segment.end));
                            }
                            const ls::BBProblem<S> problem(
                                a, b, S(.7), S(.8), intercept, true, true);
                            ls::BBNode<S> node;
                            node.id = code;
                            node.states = states;
                            typename ls::BBDenseReducer<S>::Workspace
                                reducedWorkspace;
                            const auto reduced = ls::BBDenseReducer<S>{}.reduce(
                                problem, node, reducedWorkspace);
                            const ls::BBNodeContext<S> context{problem, node,
                                                               reduced};
                            ls::BBBoundRequest<S> request;
                            request.tolerance = inner;
                            request.maximumWork = 1000;
                            for (int repeat = 0; repeat < 2; ++repeat)
                            {
                                const auto result =
                                    bound.solve(context, request, workspace);
                                records.push_back(
                                    {name + "/bound-status" +
                                         std::to_string(repeat),
                                     {double(result.status),
                                      double(bool(result.numericalLower)),
                                      double(bool(result.certifiedLower)),
                                      double(result.targetIdentity ==
                                             problem.identity),
                                      double(result.nodeIdentity == node.id),
                                      double(result.reductionIdentity ==
                                             reduced.identity)},
                                     0});
                                records.push_back(
                                    {name + "/bound-value" +
                                         std::to_string(repeat),
                                     {double(result.primal),
                                      double(result.absoluteGap),
                                      result.numericalLower
                                          ? double(*result.numericalLower)
                                          : 0.},
                                     bcrnew_snapshot::tolerance<S>()});
                            }
                        }
                    }
                for (unsigned workers : {1U, 2U})
                {
                    ls::BranchAndBound<S, Bound> solver;
                    solver.bound.model = model;
                    solver.bound.options = controls;
                    ls::BBOptions<S> options;
                    options.beta = S(.7);
                    options.delta = S(.8);
                    options.withIntercept = intercept;
                    options.workers = workers;
                    options.avoidGram = options.avoidHessian = true;
                    options.innerTolerance = inner;
                    options.absoluteTolerance = options.relativeTolerance =
                        std::is_same_v<S, float> ? S(.004) : S(3e-7);
                    const auto result = solver.solve(a, b, options);
                    const auto name =
                        prefix + "/search-workers" + std::to_string(workers);
                    records.push_back(
                        {name + "/status",
                         {double(result.status), double(result.reliability),
                          double(result.rigorouslyCertified),
                          double(result.failures)},
                         0});
                    records.push_back(
                        {name + "/bounds",
                         {double(result.upper), double(result.lower)},
                         bcrnew_snapshot::tolerance<S>()});
                    bcrnew_snapshot::point<S>(records, name + "/incumbent",
                                              result.solution);
                }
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
            throw std::runtime_error("failed to write partition snapshots");
        return 0;
    }
    if (argc != 1)
        throw std::invalid_argument(
            "usage: bcrnew_partition_snapshot_tests [--write FILE]");
#if defined(_MSC_VER) && !defined(__clang__)
    std::ifstream expected(L0L2_PARTITION_SNAPSHOT_FILE);
    bcrnew_snapshot::compare(records, expected);
#endif
    std::ifstream equivalent(L0L2_PARTITION_SNAPSHOT_FILE);
    bcrnew_snapshot::comparePartitionCurves(records, equivalent);
    auto corrupted = records;
    const auto segment = std::find_if(
        corrupted.begin(), corrupted.end(), [](const auto &record) {
            return record.name.ends_with("/segment0/end");
        });
    if (segment == corrupted.end())
        throw std::runtime_error("missing curve negative-control fixture");
    segment->values.at(2) += 10 * (1 + std::abs(segment->values.at(2)));
    bool rejected = false;
    try
    {
        std::ifstream reference(L0L2_PARTITION_SNAPSHOT_FILE);
        bcrnew_snapshot::comparePartitionCurves(corrupted, reference);
    }
    catch (const std::runtime_error &)
    {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("partition gate ignored a changed segment");
    std::cout << "Partition snapshot records passed: " << records.size()
              << '\n';
}
catch (const std::exception &error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
