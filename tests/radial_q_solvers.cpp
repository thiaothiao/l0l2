#include "radial_reference.hpp"
#include <l0l2/leastsquares/branchandbound/engine.hpp>
#include <l0l2/leastsquares/curvatureselection.hpp>
#include <l0l2/leastsquares/linear/ksi.hpp>
#include <l0l2/leastsquares/partitioned.hpp>
using namespace radial_test;
using namespace l0l2::linearmodel::leastsquares;

template <class S>
S objective(const Matrix<S> &A, const Vector<S> &b, const Vector<S> &x,
            const Vector<S> &kappa, S beta, S rho)
{
    S value = (A * x - b).squaredNorm() + beta * x.squaredNorm();
    for (Index i = 0; i < x.size(); ++i)
    {
        const S remainder = std::max(
            S(0), std::sqrt(rho) - std::sqrt(kappa[i]) * std::abs(x[i]));
        value += rho - remainder * remainder;
    }
    return value;
}
// Independent scalar polynomial minima on [0,sqrt(rho/kappa)] and its tail.
template <class S>
S scalarMinimum(S diagonal, S correlation, S kappa, S beta, S rho)
{
    const S K = diagonal + beta, a = std::abs(correlation);
    if (kappa == 0)
        return -a * a / K;
    const S endpoint = std::sqrt(rho / kappa), slope = std::sqrt(rho * kappa);
    std::vector<S> candidates{0, endpoint, std::max(endpoint, a / K)};
    if (K > kappa)
        candidates.push_back(
            std::clamp((a - slope) / (K - kappa), S(0), endpoint));
    S best = std::numeric_limits<S>::infinity();
    for (S x : candidates)
    {
        const S remainder =
            std::max(S(0), std::sqrt(rho) - std::sqrt(kappa) * x);
        best =
            std::min(best, K * x * x - 2 * a * x + rho - remainder * remainder);
    }
    return best;
}
template <class S> void pointAndPath()
{
    using CCD = DirectQWeightedBCRRegressor<S>;
    const S beta = S(.7), delta = S(.6), rho = beta * delta * delta;
    const S tol = std::is_same_v<S, float> ? S(2e-4) : S(2e-9);
    Matrix<S> A = Matrix<S>::Zero(2, 2);
    A.diagonal() << 2, 3;
    Vector<S> b(2);
    b << S(1.2), S(.13);
    const Vector<S> d = (Vector<S>(2) << 4, 9).finished();
    typename CCD::Param options;
    options.beta = beta;
    options.delta = delta;
    options.absoluteTolerance = options.relativeTolerance = tol / S(20);
    S previousLower = -std::numeric_limits<S>::infinity();
    for (S c : {S(0), S(.25), S(.5), S(.99), S(1)})
    {
        options.q = c * d;
        const Vector<S> kappa = (options.q.array() + beta).matrix();
        const auto point = CCD(options).solve(A, b);
        require(point.status == CCD::Status::Converged,
                "orthogonal CCD convergence");
        S expected = b.squaredNorm();
        for (Index i = 0; i < 2; ++i)
            expected +=
                scalarMinimum(d[i], S(A(i, i) * b[i]), kappa[i], beta, rho);
        close(point.evaluation.relaxationPrimal, expected, tol,
              "independent scalar optimum");
        close(objective(A, b, point.solution.x, kappa, beta, rho), expected,
              tol, "independent pointwise objective");
        require(point.evaluation.numericalDualEstimate <= expected + tol &&
                    expected <= point.evaluation.relaxationPrimal + tol &&
                    point.evaluation.fenchelGap <= tol,
                "scalar optimum outside numerical error bracket");
        require(previousLower <= point.evaluation.relaxationPrimal + tol,
                "radial optimal-value brackets contradict monotonicity");
        previousLower = point.evaluation.numericalDualEstimate;
        for (S scale : {S(.1), S(1), S(2)})
        {
            Vector<S> x(2);
            x << scale, -S(.3) * scale;
            if (c > 0)
            {
                const Vector<S> earlier = Vector<S>::Constant(2, beta);
                require(objective(A, b, x, earlier, beta, rho) <=
                            objective(A, b, x, kappa, beta, rho) + tol,
                        "pointwise penalty monotonicity");
            }
        }
        const auto adapter =
            WBCRKSIQModel<S>{options.q}.coefficients(A, b, beta);
        close(adapter.kappa, kappa, tol, "q versus total kappa convention");
        close(adapter.q, options.q, S(0), "boundary q silently changed");
        typename WBCRKSIQ<S>::Param pathOptions;
        pathOptions.beta = beta;
        pathOptions.tolerance = tol / S(10);
        pathOptions.delta = delta;
        pathOptions.relocation = PathRelocation::Exhaustive;
        const auto path =
            WBCRKSIQ<S>(pathOptions, WBCRKSIQModel<S>{options.q}).fit(A, b);
        const auto queried = path.solutionAt(delta);
        if (!queried)
            std::cerr << "radial path: precision=" << sizeof(S) << " c=" << c
                      << " status=" << int(path.status)
                      << " delta=" << path.solution.delta
                      << " segments=" << path.segments.size() << '\n';
        require(queried.has_value(), "radial continuation target missing");
        close(objective(A, b, queried->x, kappa, beta, rho), expected,
              S(8) * tol, "radial continuation/scalar reference");
        if (c == 0)
        {
            const auto baseline =
                BCRRegressor<S>(typename BCRRegressor<S>::Param(
                                    delta, beta, false,
                                    Strategy::SequentialFromZeroSolution,
                                    tol / S(20)))
                    .solve(A, b);
            close(baseline.solution.x, point.solution.x, tol,
                  "zero q baseline BCR");
        }
        if (c == S(.5))
        {
            const Vector<S> w = Vector<S>::Constant(2, S(.5));
            const auto weighted =
                WeightedBCRRegressor<S>(
                    typename WeightedBCRRegressor<S>::Param(
                        w, delta, beta, false,
                        Strategy::SequentialFromZeroSolution, tol / S(20)))
                    .solve(A, b);
            close(weighted.solution.x, point.solution.x, tol,
                  "uniform radial WBCR bridge");
        }
    }
    // Spectral endpoint with a flat coordinate: all aligned points in [0,t]
    // minimize.
    CurvatureCoordinate<S> flat;
    flat.diagonal = 16;
    flat.beta = 9;
    flat.kappa = 25;
    flat.delta = 4;
    flat.a = 15;
    flat.h = S(.6);
    flat.correlation = 60;
    const S threshold = flat.delta * flat.h;
    flat.current = threshold * S(.3);
    const auto closest =
        ExactCurvatureScalarSolver<S>{}.solve(flat, ClosestCurvatureTie{});
    const auto endpoint =
        ExactCurvatureScalarSolver<S>{}.solve(flat, ThresholdCurvatureTie{});
    require(closest.valid && endpoint.valid, "flat scalar endpoint invalid");
    close(closest.value, flat.current, tol, "flat closest tie");
    close(endpoint.value, threshold, tol, "flat threshold tie");
    // Distinct contact equality at an interior radial choice.
    options.q = d * S(.5);
    const Vector<S> contactKappa = (options.q.array() + beta).matrix();
    Vector<S> contact = (Vector<S>(2) << std::sqrt(rho / contactKappa[0]),
                         std::sqrt(rho / contactKappa[1]))
                            .finished();
    Vector<S> contactTargets(2);
    for (Index i = 0; i < 2; ++i)
        contactTargets[i] = (d[i] + beta) * contact[i] / A(i, i);
    close(CCD(options).solve(A, contactTargets).solution.x, contact, tol,
          "scalar threshold equality");
    options.q = S(1.01) * d;
    rejects([&] { CCD(options).solve(A, b); });
    rejects([&] { WBCRKSIQModel<S>{options.q}.coefficients(A, b, beta); });
    require(FixedCurvatureSelector<S>{options.q}.select({A, b, beta}).status ==
                CurvatureSelectionStatus::Infeasible,
            "invalid radial selector status");
    options.q.setZero();
    options.beta = 0;
    rejects([&] {
        CCD(options).solve(A, b);
    }); // Ridge-free target is not supported by this API.
}
template <class S> void totalCurvature()
{
    const S beta = S(.7), tol = std::is_same_v<S, float> ? S(8e-4) : S(1e-8);
    Matrix<S> A(2, 3);
    A << 1, 0, 1, 0, 1, 1; // All residual d are zero, but all eta are positive.
    const Vector<S> b = (Vector<S>(2) << S(.8), S(-.3)).finished();
    require(residualD(A).isZero(S(0)),
            "redundant residual direction must vanish");
    Matrix<S> augmented = Matrix<S>::Zero(A.rows() + A.cols(), A.cols());
    augmented.topRows(A.rows()) = A;
    augmented.bottomRows(A.cols()).diagonal().setConstant(std::sqrt(beta));
    const Vector<S> eta = residualD(augmented);
    require((eta.array() > 0).all(), "ridge eta confused with residual d");
    const auto bound = radialBound(augmented, eta);
    require(bound.status == Status::FiniteBound,
            "ridge radial reference failed");
    const Matrix<S> H = augmented.transpose() * augmented;
    const auto built = DenseOTRPolytopeBuilder<S>{}.build({A, beta});
    require(built.status == OTRBuildStatus::Built,
            "OTR radial atom construction");
    const auto &poly = built.polytope;
    for (Index i = 0; i < eta.size(); ++i)
    {
        require(poly.eta[i] <= eta[i] + tol && poly.etaUpper[i] >= eta[i] - tol,
                "OTR eta solve enclosure mismatch");
        require(poly.radial[i] <= eta[i] * bound.cMax + tol,
                "OTR safe atom beyond radial boundary");
    }
    for (S c : multipliers(bound, A.cols()))
    {
        const Vector<S> kappa = c * eta;
        Matrix<S> residual = H;
        residual.diagonal() -= kappa;
        const auto validation =
            DenseKappaValidator<S>{}.validate(A, kappa, beta);
        if (c > bound.cMax * S(1.005))
        {
            require(validation.status == CurvatureFeasibility::Infeasible &&
                        minimumEigenvalue(residual) < -psdTolerance(H),
                    "invalid OTR total radial direction accepted");
            rejects([&] { makeKappaCoefficients(A, b, kappa, beta); });
        }
        else
        {
            require(validation.status ==
                        CurvatureFeasibility::FeasibleWithinTolerance,
                    "valid OTR total radial rejected");
            const auto model = makeKappaCoefficients(A, b, kappa, beta);
            close(model.kappa, kappa, S(0),
                  "OTR boundary silently moved inward");
            if (c == 0)
                require(model.kappa.isZero(S(0)) &&
                            (model.q.array() == -beta).all(),
                        "OTR zero is not BCR kappa=beta");
        }
    }
}
// QR support enumeration is independent of production support-refit/BB
// utilities.
template <class S>
S paidOptimum(const BBProblem<S> &p, const CoordinateStates &states)
{
    S best = std::numeric_limits<S>::infinity();
    for (unsigned mask = 0; mask < (1U << p.data.cols()); ++mask)
    {
        std::vector<Index> support;
        bool valid = true;
        for (Index j = 0; j < p.data.cols(); ++j)
        {
            const bool active = (mask & (1U << j)) != 0;
            if ((states[j] == CoordinateState::Zero && active) ||
                (states[j] == CoordinateState::Nonzero && !active))
                valid = false;
            if (active)
                support.push_back(j);
        }
        if (!valid)
            continue;
        Matrix<S> augmented =
            Matrix<S>::Zero(p.data.rows() + support.size(), support.size());
        Vector<S> rhs = Vector<S>::Zero(augmented.rows());
        rhs.head(p.data.rows()) = p.targets;
        for (std::size_t j = 0; j < support.size(); ++j)
        {
            augmented.col(Index(j)).head(p.data.rows()) =
                p.data.col(support[j]);
            augmented(p.data.rows() + Index(j), Index(j)) = std::sqrt(p.beta);
        }
        Vector<S> x = Vector<S>::Zero(p.data.cols());
        if (!support.empty())
        {
            const Vector<S> fitted = augmented.colPivHouseholderQr().solve(rhs);
            for (std::size_t j = 0; j < support.size(); ++j)
                x[support[j]] = fitted[Index(j)];
        }
        S cost =
            (p.data * x - p.targets).squaredNorm() + p.beta * x.squaredNorm();
        for (Index j = 0; j < x.size(); ++j)
            if (states[j] == CoordinateState::Nonzero ||
                (states[j] == CoordinateState::Unknown && x[j] != 0))
                cost += p.rho;
        best = std::min(best, cost);
    }
    return best;
}
template <class S> void nodes()
{
    using CCD = DirectQWeightedBCRRegressor<S>;
    const S beta = S(.7), delta = S(.6),
            tol = std::is_same_v<S, float> ? S(.003) : S(2e-7);
    Matrix<S> A(5, 3);
    A << 1, S(.4), 0, 0, 1, S(.3), S(.2), 0, 1, 1, S(-.2), S(.5), S(.3), S(.7),
        S(-.2);
    Vector<S> b(5);
    b << 2, -1, S(.4), S(.8), S(-.3);
    for (bool intercept : {false, true})
    {
        BBProblem<S> p(A, b, beta, delta, intercept);
        const Vector<S> d = residualD(p.data);
        const auto root = radialBound(p.data, d);
        const Vector<S> q = S(.9) * root.cMax * d;
        // Geometry must follow actual centering, rather than using the raw
        // design.
        if (intercept)
            require((d - residualD(A)).stableNorm() > S(.01),
                    "centering fixture did not change residual geometry");
        for (unsigned code = 0; code < 27; ++code)
        {
            CoordinateStates states(3);
            unsigned bits = code;
            for (Index j = 0; j < 3; ++j)
            {
                states[j] = CoordinateState(bits % 3);
                bits /= 3;
            }
            typename CCD::Param options;
            options.beta = beta;
            options.delta = delta;
            options.q = q;
            options.absoluteTolerance = options.relativeTolerance =
                tol / S(100);
            const auto explicitPoint =
                CCD(options).solve(p.data, p.targets, nullptr, nullptr, states);
            require(explicitPoint.status != CCD::Status::NumericalFailure,
                    "inherited root curvature invalid in child");
            const S optimum = paidOptimum(p, states);
            require(explicitPoint.evaluation.numericalDualEstimate <=
                        optimum + tol,
                    "node lower exceeds exhaustive paid optimum");
            close(explicitPoint.evaluation.contactGap,
                  explicitPoint.evaluation.paidOriginalObjective -
                      explicitPoint.evaluation.relaxationPrimal,
                  tol, "node contact gap");
            PartitionedCurvatureSolver<S> solver;
            typename PartitionedCurvatureSolver<S>::Workspace workspace;
            const auto reduced =
                solver.solve(p.data, p.targets, options, states, workspace,
                             PartitionExecution::EliminateSelected);
            require(reduced.point.has_value(),
                    "node selected reduction failed");
            close(reduced.point->evaluation.relaxationPrimal,
                  explicitPoint.evaluation.relaxationPrimal, tol,
                  "explicit/reduced radial node objective");
            close(reduced.point->evaluation.selectedOffset,
                  S((states == CoordinateState::Nonzero).count()) * p.rho, tol,
                  "selected constant counted more than once");
            BBNode<S> node{states, code, 0, 0};
            BBDenseReducer<S> reducer;
            typename BBDenseReducer<S>::Workspace reductionWork;
            const auto model = reducer.reduce(p, node, reductionWork);
            if (!model.free.empty())
            {
                const auto child =
                    radialBound(model.data, residualD(model.data));
                require(child.status == Status::FiniteBound,
                        "reduced child radial domain");
                const Vector<S> local =
                    S(.9) * child.cMax * residualD(model.data);
                require(DenseCurvatureValidator<S>{}
                                .validate(model.data, local)
                                .status ==
                            CurvatureFeasibility::FeasibleWithinTolerance,
                        "node-specific reduced radial curvature invalid");
                Matrix<S> augmented = Matrix<S>::Zero(
                    model.data.rows() + model.data.cols(), model.data.cols());
                augmented.topRows(model.data.rows()) = model.data;
                augmented.bottomRows(model.data.cols())
                    .diagonal()
                    .setConstant(std::sqrt(beta));
                const Vector<S> eta = residualD(augmented);
                const auto total = radialBound(augmented, eta);
                require(DenseKappaValidator<S>{}
                                .validate(model.data,
                                          Vector<S>(S(.9) * total.cMax * eta),
                                          beta)
                                .status ==
                            CurvatureFeasibility::FeasibleWithinTolerance,
                        "reduced node total-curvature radial invalid");
            }
        }
        BBOptions<S> controls;
        controls.beta = beta;
        controls.delta = delta;
        controls.withIntercept = intercept;
        controls.absoluteTolerance = controls.relativeTolerance = tol;
        controls.innerTolerance = tol / S(100);
        const CoordinateStates unknown =
            CoordinateStates::Constant(3, CoordinateState::Unknown);
        const S global = paidOptimum(p, unknown);
        BranchAndBound<S, BBStateCurvatureBound<S>> search;
        search.bound.q = q;
        const auto result = search.solve(A, b, controls);
        close(result.upper, global, tol, "radial BB exhaustive optimum");
        require(result.lower <= global + tol && !result.rigorouslyCertified &&
                    !result.failures,
                "radial BB evidence validity");
        search.bound.q = S(1.02) * root.cMax * d;
        controls.stopOnFailure = true;
        const auto invalid = search.solve(A, b, controls);
        require(invalid.status == BBSearchStatus::BoundFailure &&
                    invalid.pruned == 0 && invalid.frontier.size() == 1,
                "invalid radial q used to prune");
    }
}
int main()
{
    try
    {
        pointAndPath<float>();
        pointAndPath<double>();
        totalCurvature<float>();
        totalCurvature<double>();
        nodes<float>();
        nodes<double>();
        std::cout << "Radial CCD/path/OTR/partition/BB fixtures passed "
                     "(float/double)\n";
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
