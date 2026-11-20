#include <Eigen/Eigenvalues>
#include <iostream>
#include <l0l2/leastsquares/linear/partitioncontinuation.hpp>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;

void require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

template <class F> void rejects(F action)
{
    bool rejected = false;
    try
    {
        action();
    }
    catch (const std::invalid_argument &)
    {
        rejected = true;
    }
    require(rejected, "incompatible refinement provenance accepted");
}

template <class S> void close(S a, S b, S tolerance, const char *message)
{
    require(std::isfinite(a) &&
                std::abs(a - b) <= tolerance * (1 + std::abs(b)),
            message);
}

// Independent small dense Schur complement, never used by production paths.
template <class S>
Matrix<S> schur(const BBProblem<S> &problem,
                const CoordinatePartition &partition)
{
    Matrix<S> u(problem.data.rows(), partition.undecided.size());
    Matrix<S> f(problem.data.rows(), partition.selected.size());
    for (Index j = 0; j < u.cols(); ++j)
        u.col(j) = problem.data.col(partition.undecided[std::size_t(j)]);
    for (Index j = 0; j < f.cols(); ++j)
        f.col(j) = problem.data.col(partition.selected[std::size_t(j)]);
    Matrix<S> result = u.transpose() * u;
    if (f.cols())
    {
        Matrix<S> h = f.transpose() * f;
        h.diagonal().array() += problem.beta;
        const Matrix<S> cross = f.transpose() * u;
        result -= cross.transpose() * h.fullPivLu().solve(cross);
    }
    return result;
}

template <class S> void paths()
{
    using Path = PartitionBCRKSI<S>;
    using Family = CCDNodeCurvatureFamily;
    const S tol = std::same_as<S, float> ? S(.004) : S(3e-7);
    Matrix<S> a(5, 3);
    a << 1, .4, 0, 0, 1, .3, .2, 0, 1, 1, -.2, .5, .3, .7, -.2;
    Vector<S> b(5);
    b << 2, -1, .4, .8, -.3;
    for (bool intercept : {false, true})
        for (unsigned code = 0; code < 27; ++code)
        {
            CoordinateStates states(3);
            unsigned digits = code;
            for (Index j = 0; j < 3; ++j)
            {
                states[j] = CoordinateState(digits % 3);
                digits /= 3;
            }
            const CoordinatePartition partition(states, 3);
            const BBProblem<S> problem(a, b, S(.7), S(0), intercept);
            const Matrix<S> s = schur(problem, partition);
            for (Family family :
                 {Family::ProjectedMaximum, Family::ProjectedUniformActive,
                  Family::RidgeMaximum})
                for (bool products : {false, true})
                    for (auto execution :
                         {PartitionExecution::ExplicitStates,
                          PartitionExecution::EliminateSelected})
                        for (auto direction :
                             {Strategy::SequentialFromL2Solution,
                              Strategy::SequentialFromZeroSolution})
                        {
                            typename Path::Options options;
                            options.path.beta = problem.beta;
                            options.path.withIntercept = intercept;
                            options.path.strategy = direction;
                            options.path.relocation =
                                PathRelocation::Exhaustive;
                            options.path.tolerance =
                                std::same_as<S, float> ? S(2e-6) : S(1e-10);
                            options.execution = execution;
                            options.avoidGram = products;
                            options.refinement.family = family;
                            options.refinement.shrinkFraction = S(.05);
                            const Path solver(options);
                            const auto path = solver.fit(a, b, states);
                            require(path.status ==
                                            PartitionPathStatus::Complete &&
                                        path.path.fullPath && path.refinement,
                                    "refined path did not cover endpoints");
                            const auto &geometry = *path.refinement;
                            require(geometry.kappa.size() == s.rows(),
                                    "refinement used selected/excluded "
                                    "coordinates");
                            if (s.rows())
                            {
                                Matrix<S> base = s;
                                if (family == Family::RidgeMaximum)
                                    base.diagonal().array() += problem.beta;
                                const Matrix<S> inverse =
                                    base.fullPivLu().solve(Matrix<S>::Identity(
                                        base.rows(), base.cols()));
                                const Vector<S> radial =
                                    inverse.diagonal().cwiseInverse();
                                const Vector<S> scale =
                                    radial.array().sqrt().inverse();
                                const Matrix<S> normalized =
                                    scale.asDiagonal() * base *
                                    scale.asDiagonal();
                                const S maximum =
                                    Eigen::SelfAdjointEigenSolver<Matrix<S>>(
                                        normalized)
                                        .eigenvalues()
                                        .minCoeff();
                                const S multiplier =
                                    family == Family::ProjectedUniformActive
                                        ? S(1) / S(s.rows())
                                        : maximum;
                                close(
                                    geometry.multiplier, multiplier, tol,
                                    "independent spectral multiplier mismatch");
                                for (Index j = 0; j < s.rows(); ++j)
                                {
                                    close(family == Family::RidgeMaximum
                                              ? geometry.eta[j]
                                              : geometry.d[j],
                                          radial[j], tol,
                                          "independent node geometry mismatch");
                                    const S expected =
                                        (family == Family::RidgeMaximum
                                             ? S(0)
                                             : problem.beta) +
                                        S(.95) * multiplier * radial[j];
                                    close(geometry.kappa[j], expected, tol,
                                          "refined curvature scaling mismatch");
                                    close(
                                        path.sourceKappa[partition.undecided
                                                             [std::size_t(j)]],
                                        expected, tol,
                                        "original curvature mapping mismatch");
                                }
                                Matrix<S> h = s;
                                h.diagonal().array() +=
                                    problem.beta - geometry.kappa.array();
                                require(
                                    Eigen::SelfAdjointEigenSolver<Matrix<S>>(h)
                                            .eigenvalues()
                                            .minCoeff() >= -tol,
                                    "refined node is not convex");
                            }
                            for (Index j : partition.selected)
                                require(path.sourceKappa[j] == 0,
                                        "selected curvature subtracted");
                            for (Index j : partition.excluded)
                                require(path.sourceKappa[j] == 0,
                                        "excluded curvature retained");
                            for (const auto &segment : path.path.segments)
                                for (S t : {S(0), S(.37), S(1)})
                                {
                                    const S delta =
                                        (1 - t) * segment.begin.delta +
                                        t * segment.end.delta;
                                    const auto evaluation =
                                        solver.evaluateAt(a, b, path, delta);
                                    typename DirectQWeightedBCRRegressor<
                                        S>::Param p;
                                    p.beta = problem.beta;
                                    p.delta = delta;
                                    p.withIntercept = intercept;
                                    p.kappa = path.sourceKappa;
                                    p.absoluteTolerance = p.relativeTolerance =
                                        options.path.tolerance;
                                    const auto reference =
                                        DirectQWeightedBCRRegressor<S>(p).solve(
                                            a, b, nullptr, nullptr, states);
                                    require(bool(evaluation),
                                            "segment has no stored solution");
                                    close(evaluation->relaxationPrimal,
                                          reference.evaluation.relaxationPrimal,
                                          tol,
                                          "refined segment disagrees with CCD");
                                    require(
                                        evaluation->normalizedKkt < tol &&
                                            evaluation->fenchelGap <=
                                                tol *
                                                    (1 +
                                                     std::abs(
                                                         evaluation
                                                             ->relaxationPrimal)),
                                        "refined segment residual failure");
                                }
                        }
        }
}

template <class S> void provenance()
{
    using Path = PartitionBCRKSI<S>;
    using Family = CCDNodeCurvatureFamily;
    Matrix<S> a(5, 3);
    a << 1, .4, 0, 0, 1, .3, .2, 0, 1, 1, -.2, .5, .3, .7, -.2;
    Vector<S> b(5);
    b << 2, -1, .4, .8, -.3;
    typename Path::Options options;
    options.path.tolerance = std::same_as<S, float> ? S(2e-6) : S(1e-10);
    options.path.beta = S(.7);
    options.path.strategy = Strategy::SequentialFromL2Solution;
    options.path.relocation = PathRelocation::Exhaustive;
    options.refinement.family = Family::ProjectedUniformActive;
    options.refinement.shrinkFraction = S(.05);
    const Path solver(options);
    const auto parent = solver.fit(a, b);
    CoordinateStates states(3);
    states << CoordinateState::Nonzero, CoordinateState::Unknown,
        CoordinateState::Zero;
    typename Path::Workspace workspace;
    const auto child = solver.fitChild(a, b, parent, states, S(.6), &workspace);
    const auto fresh = solver.fit(a, b, states);
    require(child.curvatureFeasible && child.corrected && child.refinement &&
                child.identity != parent.identity &&
                (child.sourceKappa - fresh.sourceKappa).norm() == 0 &&
                child.sourceKappa[1] > parent.sourceKappa[1],
            "child did not reselect/correct its own radial model");
    const auto repeated = solver.fit(a, b, states, nullptr, &workspace);
    require(repeated.reductionFactorizations == 0,
            "explicit refinement failed to reuse selected factors");
    auto limited = options;
    limited.path.maximumSegments = 1;
    const auto partial = Path(limited).fit(a, b);
    require(partial.status == PartitionPathStatus::SegmentLimit,
            "partial refinement fixture did not stop");
    const auto resumed = solver.resume(a, b, partial);
    require(resumed.status == PartitionPathStatus::Complete &&
                resumed.path.fullPath &&
                (resumed.sourceKappa.array() == partial.sourceKappa.array())
                    .all() &&
                resumed.refinement->multiplier ==
                    partial.refinement->multiplier,
            "resume changed the fixed node curvature");
    auto changed = options;
    changed.refinement.family = Family::ProjectedMaximum;
    rejects([&] { Path(changed).resume(a, b, partial); });
    rejects([&] { Path(changed).evaluateAt(a, b, parent, S(.6)); });
    rejects([&] { Path(changed).fitChild(a, b, parent, states, S(.6)); });
    changed = options;
    changed.refinement.shrinkFraction = S(.1);
    rejects([&] { Path(changed).resume(a, b, partial); });
    typename PartitionOTRKSI<S>::Options canonical;
    canonical.refinement = options.refinement;
    rejects([&] {
        PartitionOTRKSI<S>(canonical, OTRKappaModel<S>{Vector<S>::Ones(3)});
    });
    typename PartitionWBCRKSI<S>::Options weighted;
    weighted.refinement = options.refinement;
    rejects([&] {
        PartitionWBCRKSI<S>(weighted,
                            WBCRKSIModel<S>{Vector<S>::Constant(3, S(1) / 3)});
    });
}

int main()
{
    try
    {
        paths<float>();
        paths<double>();
        provenance<float>();
        provenance<double>();
        std::cout << "Continuation radial refinement passed (float/double)\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
