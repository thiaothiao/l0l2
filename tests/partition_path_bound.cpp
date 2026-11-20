#include <iostream>
#include <l0l2/leastsquares/branchandbound/partitionpathbound.hpp>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;

void require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

template <class S>
S enumerate(const BBProblem<S> &problem, const CoordinateStates &states)
{
    const CoordinatePartition partition(states, problem.data.cols());
    S best = std::numeric_limits<S>::infinity();
    for (unsigned mask = 0; mask < (1U << partition.undecided.size()); ++mask)
    {
        auto indices = partition.selected;
        unsigned count = unsigned(indices.size());
        for (std::size_t j = 0; j < partition.undecided.size(); ++j)
            if (mask & (1U << j))
            {
                indices.push_back(partition.undecided[j]);
                ++count;
            }
        Matrix<S> design(problem.data.rows(), indices.size());
        for (Index j = 0; j < design.cols(); ++j)
            design.col(j) = problem.data.col(indices[std::size_t(j)]);
        Vector<S> x;
        if (design.cols())
        {
            // Independent augmented least-squares reference.
            Matrix<S> augmented =
                Matrix<S>::Zero(design.rows() + design.cols(), design.cols());
            augmented.topRows(design.rows()) = design;
            augmented.bottomRows(design.cols()).diagonal().array() =
                std::sqrt(problem.beta);
            Vector<S> response = Vector<S>::Zero(augmented.rows());
            response.head(design.rows()) = problem.targets;
            x = augmented.colPivHouseholderQr().solve(response);
        }
        const S value = (design * x - problem.targets).squaredNorm() +
                        problem.beta * x.squaredNorm() + problem.rho * S(count);
        best = std::min(best, value);
    }
    return best;
}

template <class S> void bounds()
{
    using Bound = BBPartitionPathBound<S, OTRKappaModel<S>>;
    Matrix<S> A(5, 3);
    A << 1, .4, 0, 0, 1, .3, .2, 0, 1, 1, -.2, .5, .3, .7, -.2;
    Vector<S> b(5);
    b << 2, -1, .4, .8, -.3;
    const S tolerance = std::same_as<S, float> ? S(.004) : S(1e-7);
    const S innerTolerance = std::same_as<S, float> ? S(2e-6) : S(1e-10);
    Bound bound;
    bound.model.kappa = (Vector<S>(3) << S(.4), S(.6), S(0)).finished();
    bound.options.path.tolerance = innerTolerance;
    bound.options.path.maximumSegments = 1; // Exercise exact-delta correction.
    typename Bound::Workspace workspace;
    for (bool intercept : {false, true})
        for (S delta : {S(.2), S(.8), S(2)})
        {
            BBProblem<S> problem(A, b, S(.7), delta, intercept, true, true);
            for (unsigned code = 0; code < 27; ++code)
            {
                BBNode<S> node;
                node.id = code;
                node.states.resize(3);
                unsigned digits = code;
                for (Index j = 0; j < 3; ++j)
                {
                    node.states[j] = CoordinateState(digits % 3);
                    digits /= 3;
                }
                typename BBDenseReducer<S>::Workspace reductionWorkspace;
                const auto reduced = BBDenseReducer<S>{}.reduce(
                    problem, node, reductionWorkspace);
                const BBNodeContext<S> context{problem, node, reduced};
                BBBoundRequest<S> request;
                request.tolerance = innerTolerance;
                request.maximumWork = 1000;
                const auto result = bound.solve(context, request, workspace);
                const S exact = enumerate(problem, node.states);
                require(result.status != BBBoundStatus::Failed &&
                            result.numericalLower && !result.certifiedLower,
                        "path bound missing scoped numerical dual");
                require(*result.numericalLower <=
                            exact + tolerance * (1 + exact),
                        "path bound exceeds exhaustive paid-node optimum");
                require(*result.numericalLower <=
                            result.primal +
                                tolerance * (1 + std::abs(result.primal)),
                        "dual exceeds relaxation primal");
                require(result.targetIdentity == problem.identity &&
                            result.nodeIdentity == node.id &&
                            result.reductionIdentity == reduced.identity,
                        "bound provenance mismatch");
            }
        }
    for (unsigned workers : {1U, 2U})
    {
        BranchAndBound<S, Bound> solver;
        solver.bound = bound;
        BBOptions<S> options;
        options.beta = S(.7);
        options.delta = S(.8);
        options.workers = workers;
        options.avoidGram = options.avoidHessian = true;
        options.innerTolerance = innerTolerance;
        options.absoluteTolerance = options.relativeTolerance = tolerance;
        const auto result = solver.solve(A, b, options);
        const BBProblem<S> reference(A, b, options.beta, options.delta);
        const S expected = enumerate(reference, CoordinateStates{});
        require(result.failures == 0 && !result.rigorouslyCertified &&
                    std::abs(result.upper - expected) <=
                        tolerance * (1 + expected),
                "support search/path bound disagreement");
    }
}

template <class S> void refinedBounds()
{
    using Bound = BBPartitionPathBound<S>;
    using Family = CCDNodeCurvatureFamily;
    Matrix<S> a(5, 3);
    a << 1, .4, 0, 0, 1, .3, .2, 0, 1, 1, -.2, .5, .3, .7, -.2;
    Vector<S> b(5);
    b << 2, -1, .4, .8, -.3;
    const S tolerance = std::same_as<S, float> ? S(.004) : S(3e-7);
    const S inner = std::same_as<S, float> ? S(2e-6) : S(1e-10);
    Bound bound;
    bound.options.path.strategy = Strategy::SequentialFromL2Solution;
    bound.options.path.relocation = PathRelocation::Exhaustive;
    bound.options.refinement.shrinkFraction = S(.05);
    typename Bound::Workspace workspace;
    const BBProblem<S> problem(a, b, S(.7), S(.8), false, true, true);
    for (auto family : {Family::ProjectedMaximum,
                        Family::ProjectedUniformActive, Family::RidgeMaximum})
    {
        bound.options.refinement.family = family;
        for (unsigned code = 0; code < 27; ++code)
        {
            BBNode<S> node;
            node.id = code;
            node.states.resize(3);
            unsigned digits = code;
            for (Index j = 0; j < 3; ++j)
            {
                node.states[j] = CoordinateState(digits % 3);
                digits /= 3;
            }
            typename BBDenseReducer<S>::Workspace reducedWorkspace;
            const auto reduced =
                BBDenseReducer<S>{}.reduce(problem, node, reducedWorkspace);
            const BBNodeContext<S> context{problem, node, reduced};
            BBBoundRequest<S> request;
            request.tolerance = inner;
            request.maximumWork = 1000;
            const auto result = bound.solve(context, request, workspace);
            require(result.numericalLower && !result.certifiedLower &&
                        *result.numericalLower <=
                            enumerate(problem, node.states) +
                                tolerance * (1 + std::abs(result.primal)),
                    "refined path dual exceeds exhaustive node optimum");
        }
        for (unsigned workers : {1U, 2U})
        {
            BranchAndBound<S, Bound> solver;
            solver.bound = bound;
            BBOptions<S> options;
            options.beta = S(.7);
            options.delta = S(.8);
            options.workers = workers;
            options.avoidGram = options.avoidHessian = true;
            options.innerTolerance = inner;
            options.absoluteTolerance = options.relativeTolerance = tolerance;
            const auto result = solver.solve(a, b, options);
            const S expected = enumerate(problem, CoordinateStates{});
            require(result.failures == 0 && std::abs(result.upper - expected) <=
                                                tolerance * (1 + expected),
                    "refined path support search disagrees with enumeration");
        }
    }
    // A changed family must invalidate a worker's cached model, even when
    // the next request has the same root partition and target.
    BBNode<S> root;
    root.states =
        CoordinateStates::Constant(a.cols(), CoordinateState::Unknown);
    typename BBDenseReducer<S>::Workspace reducedWorkspace;
    const auto reduced =
        BBDenseReducer<S>{}.reduce(problem, root, reducedWorkspace);
    const BBNodeContext<S> context{problem, root, reduced};
    BBBoundRequest<S> request;
    request.tolerance = inner;
    request.maximumWork = 1000;
    bound.options.refinement.family = Family::ProjectedMaximum;
    bound.solve(context, request, workspace);
    bound.options.refinement.family = Family::RidgeMaximum;
    const auto changed = bound.solve(context, request, workspace);
    require(changed.numericalLower && workspace.previous &&
                workspace.previous->refinementPolicy.family ==
                    Family::RidgeMaximum,
            "changed radial family retained a stale path workspace");
}

int main()
{
    try
    {
        bounds<float>();
        bounds<double>();
        refinedBounds<float>();
        refinedBounds<double>();
        std::cout << "Partition-path node bounds passed (float/double)\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
