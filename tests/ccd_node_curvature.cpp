#include <Eigen/Eigenvalues>
#include <iostream>
#include <l0l2/leastsquares/branchandbound/engine.hpp>
#include <l0l2/leastsquares/partitioned.hpp>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;

void require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}
template <class F> void rejects(F function)
{
    bool rejected = false;
    try
    {
        function();
    }
    catch (const std::invalid_argument &)
    {
        rejected = true;
    }
    require(rejected, "invalid refinement was accepted");
}
template <class S> void close(S a, S b, S tolerance, const char *message)
{
    require(std::abs(a - b) <= tolerance * (S(1) + std::abs(b)), message);
}

// Independent original-coordinate augmented least-squares geometry. Only
// selected variables receive ridge for d; every other variable does for eta.
template <class S>
S residualCurvature(const BBProblem<S> &problem,
                    const CoordinatePartition &partition, Index current,
                    bool ridge)
{
    const Index count = Index(partition.allowed.size()) - 1;
    Matrix<S> design = Matrix<S>::Zero(problem.data.rows() + count, count);
    Vector<S> target = Vector<S>::Zero(design.rows());
    target.head(problem.data.rows()) = problem.data.col(current);
    Index local = 0;
    for (Index j : partition.allowed)
        if (j != current)
        {
            design.col(local).head(problem.data.rows()) = problem.data.col(j);
            if (ridge || partition.states[j] == CoordinateState::Nonzero)
                design(problem.data.rows() + local, local) =
                    std::sqrt(problem.beta);
            ++local;
        }
    if (!count)
        return target.squaredNorm() + (ridge ? problem.beta : S(0));
    const Vector<S> coefficients =
        design.completeOrthogonalDecomposition().solve(target);
    return (design * coefficients - target).squaredNorm() +
           (ridge ? problem.beta : S(0));
}

// Enumerate paid supports, using augmented QR rather than production refits.
template <class S>
S optimum(const BBProblem<S> &p, const CoordinateStates &states)
{
    S best = std::numeric_limits<S>::infinity();
    for (unsigned mask = 0; mask < (1U << p.data.cols()); ++mask)
    {
        std::vector<Index> support;
        bool valid = true;
        for (Index j = 0; j < p.data.cols(); ++j)
        {
            const bool active = (mask & (1U << j)) != 0;
            valid &= !(states[j] == CoordinateState::Zero && active);
            valid &= !(states[j] == CoordinateState::Nonzero && !active);
            if (active)
                support.push_back(j);
        }
        if (!valid)
            continue;
        Matrix<S> design =
            Matrix<S>::Zero(p.data.rows() + support.size(), support.size());
        Vector<S> target = Vector<S>::Zero(design.rows());
        target.head(p.data.rows()) = p.targets;
        for (std::size_t j = 0; j < support.size(); ++j)
        {
            design.col(Index(j)).head(p.data.rows()) = p.data.col(support[j]);
            design(p.data.rows() + Index(j), Index(j)) = std::sqrt(p.beta);
        }
        S cost = target.squaredNorm();
        if (!support.empty())
        {
            const Vector<S> coefficients =
                design.colPivHouseholderQr().solve(target);
            cost = (design * coefficients - target).squaredNorm();
        }
        best = std::min(best, cost + S(support.size()) * p.rho);
    }
    return best;
}

template <class S> void nodes()
{
    using Family = CCDNodeCurvatureFamily;
    using Solver = PartitionedCurvatureSolver<S>;
    const S tolerance = std::is_same_v<S, float> ? S(.002) : S(2e-7);
    Matrix<S> data(5, 3);
    data << 1, .4, 0, 0, 1, .3, .2, 0, 1, 1, -.2, .5, .3, .7, -.2;
    Vector<S> target(5);
    target << 2, -1, .4, .8, -.3;
    for (bool singular : {false, true})
    {
        if (singular)
            data.col(2) = data.col(1);
        for (bool intercept : {false, true})
            for (S delta : {S(0), S(.6)})
            {
                BBProblem<S> problem(data, target, S(.7), delta, intercept);
                Solver solver;
                typename Solver::Workspace workspace;
                typename Solver::Param options;
                options.beta = problem.beta;
                options.delta = delta;
                options.withIntercept = intercept;
                options.absoluteTolerance = options.relativeTolerance =
                    tolerance / S(100);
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
                    const S exact = optimum(problem, states);
                    for (Family family :
                         {Family::ProjectedMaximum,
                          Family::ProjectedUniformActive, Family::RidgeMaximum})
                    {
                        solver.refinement.family = family;
                        const auto explicitResult = solver.solve(
                            data, target, options, states, workspace);
                        const auto reduced = solver.solve(
                            data, target, options, states, workspace,
                            PartitionExecution::EliminateSelected);
                        require(explicitResult.point && reduced.point &&
                                    reduced.refinement,
                                "refined point missing");
                        const auto &selection = *reduced.refinement;
                        const auto &point = *reduced.point;
                        require(point.status == DirectQWeightedBCRRegressor<
                                                    S>::Status::Converged,
                                "refined CCD did not converge");
                        close(point.evaluation.relaxationPrimal,
                              explicitResult.point->evaluation.relaxationPrimal,
                              tolerance, "explicit/reduced objective mismatch");
                        require(point.evaluation.numericalDualEstimate <=
                                    exact + tolerance * (1 + std::abs(exact)),
                                "refined bound exceeds paid optimum");
                        require(point.evaluation.fenchelGap <=
                                    tolerance *
                                        (1 + std::abs(point.evaluation
                                                          .relaxationPrimal)),
                                "refined CCD gap");
                        close(point.evaluation.selectedOffset,
                              S(partition.selected.size()) * problem.rho,
                              tolerance, "paid offset mismatch");
                        close(point.evaluation.contactGap,
                              point.evaluation.paidOriginalObjective -
                                  point.evaluation.relaxationPrimal,
                              tolerance, "contact gap mismatch");
                        Matrix<S> allowed(problem.data.rows(),
                                          partition.allowed.size());
                        for (std::size_t j = 0; j < partition.allowed.size();
                             ++j)
                            allowed.col(Index(j)) =
                                problem.data.col(partition.allowed[j]);
                        Matrix<S> hessian = allowed.transpose() * allowed;
                        hessian.diagonal().array() += problem.beta;
                        for (std::size_t j = 0; j < partition.undecided.size();
                             ++j)
                        {
                            const Index original = partition.undecided[j];
                            const S reference = residualCurvature(
                                problem, partition, original,
                                family == Family::RidgeMaximum);
                            close(family == Family::RidgeMaximum
                                      ? selection.eta[Index(j)]
                                      : selection.d[Index(j)],
                                  reference, tolerance,
                                  "independent augmented node geometry");
                            hessian(partition.originalToAllowed[original],
                                    partition.originalToAllowed[original]) -=
                                selection.kappa[Index(j)];
                        }
                        if (hessian.rows())
                        {
                            Eigen::SelfAdjointEigenSolver<Matrix<S>> eigen(
                                hessian);
                            require(eigen.info() == Eigen::Success &&
                                        eigen.eigenvalues().minCoeff() >=
                                            -tolerance,
                                    "full allowed node is not convex");
                        }
                        for (Index j : partition.excluded)
                            require(point.solution.x[j] == 0,
                                    "excluded coefficient nonzero");
                        for (Index j : partition.selected)
                            require(point.coefficients.kappa[j] == 0,
                                    "selected curvature subtracted");
                        if (family == Family::ProjectedUniformActive &&
                            selection.activeCount)
                            close(selection.multiplier,
                                  S(1) / S(selection.activeCount), tolerance,
                                  "uniform active count");
                    }
                }
            }
    }
}

template <class S> void edgeCases()
{
    using Family = CCDNodeCurvatureFamily;
    using Solver = PartitionedCurvatureSolver<S>;
    const S tol = std::is_same_v<S, float> ? S(.001) : S(1e-8);
    Matrix<S> data = Matrix<S>::Ones(1, 2);
    Vector<S> target = Vector<S>::Ones(1);
    CoordinateStates states(2);
    states << CoordinateState::Unknown, CoordinateState::Nonzero;
    typename Solver::Param options;
    options.beta = 1;
    options.delta = S(.6);
    Solver solver;
    typename Solver::Workspace workspace;
    solver.refinement.family = Family::ProjectedMaximum;
    auto result = solver.solve(data, target, options, states, workspace);
    close(result.refinement->d[0], S(.5), tol,
          "selected ridge Schur complement lost");
    close(result.refinement->kappa[0], S(1.5), tol, "incorrect node frontier");
    solver.refinement.family = Family::RidgeMaximum;
    result = solver.solve(data, target, options, states, workspace);
    close(result.refinement->eta[0], S(1.5), tol, "node eta");
    solver.refinement.shrinkFraction = S(.1);
    states.setConstant(CoordinateState::Unknown);
    const auto warm = solver.solve(data, target, options, states, workspace);
    require((warm.refinement->kappa.array() < options.beta).any(),
            "negative q not supported");
    states[1] = CoordinateState::Zero;
    const auto child =
        solver.solve(data, target, options, states, workspace,
                     PartitionExecution::ExplicitStates, &*warm.point);
    require(child.point->warmStartAccepted && child.point->solution.x[1] == 0,
            "changed curvature primal warm start");
    options.q = Vector<S>::Zero(2);
    rejects([&] { solver.solve(data, target, options, states, workspace); });
    options.q.resize(0);
    options.extraRidge = S(.1);
    rejects([&] { solver.solve(data, target, options, states, workspace); });
    options.extraRidge = 0;
    solver.refinement.shrinkFraction = -1;
    rejects([&] { solver.solve(data, target, options, states, workspace); });
    solver.refinement.shrinkFraction = 0;
    solver.refinement.family = Family::ProjectedUniformActive;
    const auto zero = solver.refinement.select(Matrix<S>::Zero(2, 3), S(1));
    require(zero.activeCount == 0 && zero.multiplier == 0 &&
                zero.kappa.isOnes(),
            "zero d did not retain BCR");
    solver.refinement.family = Family::Disabled;
    options.q = Vector<S>::Zero(2);
    const auto unchanged =
        solver.solve(data, target, options, states, workspace);
    require(!unchanged.refinement, "disabled refinement changed default");
    options.q.resize(0);
    solver.refinement.family = Family::RidgeMaximum;
    states.setConstant(CoordinateState::Nonzero);
    const auto paidZero =
        solver.solve(data, Vector<S>::Zero(1), options, states, workspace,
                     PartitionExecution::EliminateSelected);
    require(paidZero.point && paidZero.point->solution.x.isZero() &&
                paidZero.refinement->kappa.size() == 0,
            "all-selected zero ridge leaf");
    close(paidZero.point->evaluation.relaxationPrimal,
          S(2) * options.beta * options.delta * options.delta, tol,
          "selected zeros must retain support costs");
    states.setConstant(CoordinateState::Unknown);
    solver.refinement.shrinkFraction = S(1);
    const auto shrunk = solver.solve(data, target, options, states, workspace);
    close(shrunk.point->solution.x[0], S(1) / S(3), tol,
          "unit shrink ridge endpoint");
    require(shrunk.refinement->kappa.isZero(), "unit shrink curvature");
    solver.refinement.shrinkFraction = 0;
    options.beta = 0;
    const auto unsupported =
        solver.solve(data, target, options, states, workspace);
    require(!unsupported.point &&
                unsupported.reduction ==
                    PartitionReductionStatus::UnsupportedZeroRidge,
            "zero ridge must retain unsupported status");
    solver.refinement.family = static_cast<Family>(-1);
    rejects([&] { solver.refinement.validate(); });
    solver.refinement.family = Family::RidgeMaximum;
    solver.refinement.shrinkFraction = std::numeric_limits<S>::quiet_NaN();
    rejects([&] { solver.refinement.validate(); });
    solver.refinement.shrinkFraction = 0;
    rejects([&] { solver.refinement.select(data, S(0)); });
    const Matrix<S> partial = (Matrix<S>(2, 3) << 1, 0, 0, 0, 1, 1).finished();
    solver.refinement.family = Family::ProjectedUniformActive;
    const auto active = solver.refinement.select(partial, S(1));
    require(active.activeCount == 1 && active.multiplier == S(1) &&
                active.d[1] == 0 && active.d[2] == 0,
            "uniform weights must count only nonzero projected directions");
    BBStateCurvatureBound<S> state;
    BBCCDRefinedBound<S> reduced;
    state.refinement.family = reduced.curvature.refinement.family =
        Family::RidgeMaximum;
    require(!bbUsesBaselineBCR(state, S(1)) &&
                !bbUsesBaselineBCR(reduced, S(1)),
            "refinement suppresses auxiliary BCR");
    for (Family family : {Family::ProjectedMaximum,
                          Family::ProjectedUniformActive, Family::RidgeMaximum})
        for (std::size_t workers : {1U, 2U})
        {
            BBOptions<S> controls;
            controls.beta = 1;
            controls.delta = S(.6);
            controls.workers = workers;
            controls.innerTolerance = tol / S(50);
            controls.absoluteTolerance = controls.relativeTolerance = tol;
            BranchAndBound<S, BBStateCurvatureBound<S>> explicitSearch;
            BranchAndBound<S, BBCCDRefinedBound<S>> reducedSearch;
            explicitSearch.bound.refinement.family = family;
            reducedSearch.bound.curvature.refinement.family = family;
            const auto a = explicitSearch.solve(data, target, controls),
                       b = reducedSearch.solve(data, target, controls);
            BBProblem<S> problem(data, target, controls.beta, controls.delta);
            const S expected = optimum(
                problem,
                CoordinateStates::Constant(2, CoordinateState::Unknown));
            close(a.upper, expected, tol, "state BB optimum");
            close(b.upper, expected, tol, "reduced BB optimum");
            require(!a.failures && !b.failures && !a.rigorouslyCertified &&
                        !b.rigorouslyCertified,
                    "refined BB failure or false certificate");
        }
}
int main()
{
    try
    {
        nodes<float>();
        nodes<double>();
        edgeCases<float>();
        edgeCases<double>();
        std::cout << "CCD node curvature fixtures passed (float/double)\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
