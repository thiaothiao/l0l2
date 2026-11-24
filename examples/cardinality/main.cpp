#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <l0l2/leastsquares/branchandbound/partitionpathbound.hpp>
#include <l0l2/leastsquares/cardinality/solver.hpp>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace
{
    namespace ls = l0l2::linearmodel::leastsquares;
    using Scalar = double;
    using Matrix = l0l2::Matrix<Scalar>;
    using Vector = l0l2::Vector<Scalar>;
    using Result = ls::CardinalityPathResult<Scalar>;
    using Rational = ls::CardinalityRational;
    using Family = ls::CCDNodeCurvatureFamily;
    using Refinement = ls::CCDNodeCurvatureRefinement<Scalar>;
    using CCDBound = ls::BBStateCurvatureBound<Scalar>;
    using ContinuationBound =
        ls::BBPartitionPathBound<Scalar, ls::OTRKappaModel<Scalar>>;

    struct CurvatureCase
    {
        const char *name;
        Family family;
    };

    struct ProposalWork
    {
        std::size_t calls = 0;
        std::size_t finite = 0;
    };

    // Only the counters are shared by session copies. Numerical workspaces
    // remain local. This example deliberately uses sequential execution.
    template <class Bound> struct CountedProposal
    {
        ls::CardinalityNumericalProposal<Scalar, Bound> numerical;
        std::shared_ptr<ProposalWork> work = std::make_shared<ProposalWork>();

        std::optional<Vector> propose(const ls::CardinalityModel<Scalar> &model,
                                      const ls::CoordinateStates &states,
                                      const Rational &rho, std::uint64_t node,
                                      std::size_t budget)
        {
            ++work->calls;
            auto candidate =
                numerical.propose(model, states, rho, node, budget);
            work->finite += candidate.has_value();
            return candidate;
        }
    };

    // Integer, correlated, full-rank inputs keep the exact reference small.
    std::pair<Matrix, Vector> data()
    {
        Matrix a(6, 4);
        a << 2, 1, 0, 1, 0, 2, 1, 0, 1, 0, 2, 1, 1, 1, 0, 2, 0, 1, 1, 1, 1, 0,
            1, 0;
        Vector b(6);
        b << 4, -1, 3, 2, 0, 1;
        return {a, b};
    }

    Scalar number(std::string_view argument)
    {
        Scalar value = 0;
        const auto parsed = std::from_chars(
            argument.data(), argument.data() + argument.size(), value);
        if (parsed.ec != std::errc{} ||
            parsed.ptr != argument.data() + argument.size() ||
            !std::isfinite(value))
            throw std::invalid_argument("expected a finite numeric argument");
        return value;
    }

    template <class Engine> Result fullPath(Engine &engine)
    {
        // Budgets are additional nodes per call. Resume the same engine until
        // both exact value coverage and optional singleton classification
        // finish.
        constexpr std::size_t budget = 32, maximumCalls = 1000;
        for (std::size_t call = 0; call < maximumCalls; ++call)
        {
            auto result = engine.advance(budget, budget);
            if (result.status != ls::CardinalityPathStatus::Partial &&
                result.status != ls::CardinalityPathStatus::Complete)
                throw std::runtime_error(
                    "cardinality search failed or stopped");
            if (result.pathComplete && result.cardinalityClassificationComplete)
                return result;
        }
        throw std::runtime_error(
            "cardinality example exhausted its call limit");
    }

    Rational valueAt(const Result &result, const Rational &rho)
    {
        const auto solution = result.solutionAt(rho);
        if (!solution)
            throw std::runtime_error("missing certified path coverage");
        return solution->cost + rho * solution->indices.size();
    }

    void compareEnvelopes(const Result &reference, const Result &candidate)
    {
        // The union of exact certificate endpoints partitions both affine
        // envelopes. Check every endpoint, each interval, and the infinite
        // tail. Different tied representatives or certificate subdivisions are
        // valid.
        std::set<Rational> endpoints{0};
        for (const auto *path : {&reference, &candidate})
            for (const auto &piece : path->segments)
            {
                endpoints.insert(piece.domain.lower);
                if (piece.domain.upper)
                    endpoints.insert(*piece.domain.upper);
            }
        auto check = [&](const Rational &rho) {
            if (valueAt(reference, rho) != valueAt(candidate, rho))
                throw std::runtime_error("exact global value paths disagree");
        };
        Rational previous = 0;
        for (const auto &rho : endpoints)
        {
            check(rho);
            if (rho > previous)
                check((rho + previous) / 2);
            previous = rho;
        }
        check(previous + 1);
        check(previous + 2);
    }

    void printPath(const Result &result)
    {
        for (const auto &piece : result.mergedSegments())
        {
            const auto &support = result.supports.at(piece.support);
            std::cout << "  " << (piece.domain.includeLower ? '[' : '(')
                      << piece.domain.lower << ", ";
            if (piece.domain.upper)
                std::cout << *piece.domain.upper
                          << (piece.domain.includeUpper ? ']' : ')');
            else
                std::cout << "+Inf)";
            std::cout << "  value=" << support.cost << " + "
                      << support.indices.size() << "*rho  support={";
            for (std::size_t i = 0; i < support.indices.size(); ++i)
                std::cout << (i ? "," : "") << support.indices[i];
            std::cout << "}\n";
        }
    }

    CCDBound ccdBound(const Vector &rootKappa, const Refinement &refinement,
                      bool refined)
    {
        CCDBound bound;
        if (refined && refinement.enabled())
            bound.refinement = refinement;
        else
            bound.kappa = rootKappa;
        return bound;
    }

    ContinuationBound continuationBound(const Vector &rootKappa,
                                        const Refinement &refinement,
                                        bool refined)
    {
        ContinuationBound bound;
        bound.options.path.strategy = ls::Strategy::SequentialFromL2Solution;
        bound.options.path.relocation = ls::PathRelocation::Exhaustive;
        if (refined && refinement.enabled())
            bound.options.refinement = refinement;
        else
            bound.model.kappa = rootKappa;
        return bound;
    }

    template <class Bound>
    void run(const Matrix &a, const Vector &b,
             const ls::CardinalityPathOptions<Scalar> &options,
             const Result &reference, const char *family, const char *backend,
             bool refined, Bound bound)
    {
        using Proposal = CountedProposal<Bound>;
        using Engine =
            ls::CardinalityPath<Scalar, ls::CardinalitySequentialExecution,
                                Proposal, ls::CompleteUnknownCardinalities>;
        Proposal proposal;
        proposal.numerical.worker.bound = std::move(bound);
        const auto work = proposal.work;
        const auto start = std::chrono::steady_clock::now();
        Engine engine(a, b, options, {}, std::move(proposal));
        const auto result = fullPath(engine);
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - start);
        compareEnvelopes(reference, result);
        std::cout << family << '\t' << backend << '\t'
                  << (refined ? "refined" : "unrefined") << '\t'
                  << result.pathComplete << '\t'
                  << result.cardinalityClassificationComplete << '\t'
                  << result.processedValueNodes << '\t'
                  << result.processedCompletionNodes << '\t' << work->calls
                  << '\t' << work->finite << '\t' << result.segments.size()
                  << '\t' << result.mergedSegments().size() << '\t'
                  << elapsed.count() << "\ttrue\n";
        printPath(result);
    }
} // namespace

int main(int argc, char *argv[])
try
{
    if (argc == 2 && std::string_view(argv[1]) == "--help")
    {
        std::cout << "Usage: cardinality_path [beta [shrinkFraction]]\n"
                     "Defaults: beta=0.5, shrinkFraction=0 (exact radial "
                     "endpoints).\n";
        return EXIT_SUCCESS;
    }
    if (argc > 3)
        throw std::invalid_argument("expected [beta [shrinkFraction]]");
    const Scalar beta = argc > 1 ? number(argv[1]) : Scalar(0.5);
    const Scalar shrink = argc > 2 ? number(argv[2]) : Scalar(0);
    if (beta <= 0 || shrink < 0 || shrink >= 1)
        throw std::invalid_argument("require beta>0 and 0<=shrinkFraction<1");
    const auto [a, b] = data();
    ls::CardinalityPathOptions<Scalar> options;
    options.beta = beta;
    options.innerWork = 256;
    using Exact =
        ls::CardinalityPath<Scalar, ls::CardinalitySequentialExecution,
                            ls::CardinalityNoProposal<Scalar>,
                            ls::CompleteUnknownCardinalities>;
    Exact exact(a, b, options);
    const auto reference = fullPath(exact);
    std::cout << std::boolalpha << "beta=" << beta
              << " shrinkFraction=" << shrink << " rows=" << a.rows()
              << " cols=" << a.cols()
              << "\nExact-only reference path (rho, original objective):\n";
    printPath(reference);
    std::cout << "family\tbackend\tgeometry\tpathComplete\tclassified\t"
                 "valueNodes\tcompletionNodes\tproposalCalls\tfiniteProposals\t"
                 "rawSegments\tmergedSegments\t"
                 "microseconds\texactAgreement\n";
    constexpr std::array cases{
        CurvatureCase{"beta", Family::Disabled},
        CurvatureCase{"beta+cmax*d", Family::ProjectedMaximum},
        CurvatureCase{"cmax*eta", Family::RidgeMaximum},
        CurvatureCase{"beta+d/k", Family::ProjectedUniformActive}};
    for (const auto &[name, family] : cases)
    {
        Refinement refinement;
        refinement.family = family;
        refinement.shrinkFraction = family == Family::Disabled ? 0 : shrink;
        const auto root = refinement.select(a, beta);
        std::cout << "\n"
                  << name << " root kappa: " << root.kappa.transpose() << "\n";
        for (bool refined : {false, true})
        {
            run(a, b, options, reference, name, "CCD", refined,
                ccdBound(root.kappa, refinement, refined));
            run(a, b, options, reference, name, "continuation", refined,
                continuationBound(root.kappa, refinement, refined));
        }
    }
    std::cout << "\nAll 16 configurations certify the same full global path.\n";
    return EXIT_SUCCESS;
}
catch (const std::exception &error)
{
    std::cerr << "Cardinality example failed: " << error.what() << '\n';
    return EXIT_FAILURE;
}
