#include <cmath>
#include <iostream>
#include <l0l2/leastsquares/linear/partitioncontinuation.hpp>
#include <stdexcept>
#include <type_traits>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;

void require(bool value, const char *message)
{
    if (!value)
        throw std::runtime_error(message);
}

// Return an interior feasible witness instead of the LP boundary. Scaling
// toward the zero displacement preserves the fixed-anchor feasible segment.
template <class S> struct ShortWitnessLP
{
    PathLPResult<S> solve(const Matrix<S> &a, const Vector<S> &b,
                          const Vector<S> &c, S tolerance,
                          std::size_t maximumPivots,
                          std::stop_token cancellation = {},
                          bool firstPositive = false) const
    {
        auto result = DensePathSimplex<S>{}.solve(
            a, b, c, tolerance, maximumPivots, cancellation, firstPositive);
        if (firstPositive && (result.status == PathLPStatus::Positive ||
                              result.status == PathLPStatus::Optimal))
        {
            result.x *= S(.25);
            result.status = PathLPStatus::Positive;
        }
        return result;
    }
};

template <class S> void analyticRays()
{
    const S tolerance = std::same_as<S, float> ? S(2e-6) : S(1e-11);
    const Matrix<S> a = Matrix<S>::Identity(1, 1);
    Vector<S> b = Vector<S>::Ones(1);
    const auto coefficients = BCRKSIModel<S>{}.coefficients(a, b, S(1));
    Vector<S> anchor = Vector<S>::Constant(1, S(.5)), endpoint = anchor;
    auto extend = [&](S delta, int direction, S step, S bound) {
        return detail::extendOptimalityRay(a, b, coefficients, S(1), anchor,
                                           endpoint, delta, direction, step,
                                           bound, tolerance);
    };
    // The ridge plateau stops at delta=.5: after that the full small KKT
    // equation is violated, even though the coefficient ray stays constant.
    require(std::abs(extend(S(.25), 1, S(.1), S(1)) - S(.25)) < tolerance * 10,
            "general optimality did not stop at a transverse threshold");
    require(std::abs(extend(S(.25), -1, S(.1), S(.25)) - S(.25)) <
                tolerance * 10,
            "decreasing ridge plateau did not reach delta zero");
    anchor.setZero();
    endpoint.setZero();
    require(std::abs(extend(S(2), -1, S(.25), S(2)) - S(1)) < tolerance * 10,
            "zero-coordinate dual bound did not block extension");
    require(extend(S(1), 1, S(.25), S(4)) == S(4),
            "zero plateau was restricted by an unrelated LP regime");
    // An unrestricted selected ridge coordinate has no thresholds.
    auto selected = coefficients;
    selected.kappa.setZero();
    selected.a.setZero();
    anchor.setConstant(S(.5));
    endpoint = anchor;
    require(detail::extendOptimalityRay(a, b, selected, S(1), anchor, endpoint,
                                        S(.25), 1, S(.1), S(3),
                                        tolerance) == S(3),
            "selected coordinate received a threshold restriction");
    std::stop_source stop;
    stop.request_stop();
    require(detail::extendOptimalityRay(a, b, selected, S(1), anchor, endpoint,
                                        S(.25), 1, S(.1), S(3), tolerance,
                                        stop.get_token()) == S(.1),
            "cancelled ray extension did not retain witness");
    auto weighted = coefficients;
    weighted.kappa[0] = S(1.5);
    weighted.a[0] = std::sqrt(S(1.5));
    weighted.h[0] = 1 / weighted.a[0];
    b[0] = 2;
    anchor[0] = (2 - weighted.a[0] * S(1.5)) / S(.5);
    endpoint[0] = anchor[0] + S(.05) * weighted.a[0] / S(.5);
    const S weightedStep =
        detail::extendOptimalityRay(a, b, weighted, S(1), anchor, endpoint,
                                    S(1.5), -1, S(.05), S(1.5), tolerance);
    require(std::abs(weightedStep - (S(1.5) - weighted.a[0])) < tolerance * 20,
            "direct-curvature small ray stopped at the wrong ridge contact");
    b[0] = 1;
    anchor[0] = endpoint[0] = S(1) / 3;
    require(std::abs(detail::extendOptimalityRay(a, b, coefficients, S(2),
                                                 anchor, endpoint, S(.1), 1,
                                                 S(.05), S(1), tolerance) -
                     (S(1) / 3 - S(.1))) < tolerance * 20,
            "extra ridge was omitted from general stationarity");
}

template <class S> void nativeAndPartition()
{
    using Strategies =
        PathStrategies<S, EigenPathFactorization<S>, ShortWitnessLP<S>>;
    using Native = BCRNEW<S, BCRKSIModel<S>, Strategies>;
    using Partition = PartitionContinuation<S, BCRKSIModel<S>, Strategies>;
    Matrix<S> a = Matrix<S>::Ones(1, 2);
    Vector<S> b = Vector<S>::Constant(1, S(2));
    for (bool products : {false, true})
    {
        typename Native::Param p;
        require(!p.extendFirstPositive, "ray extension must default off");
        p.delta = S(1);
        p.tolerance = std::same_as<S, float> ? S(2e-6) : S(1e-10);
        p.stopping = Native::StoppingMode::FirstPositive;
        p.avoidGram = products;
        p.maximumSegments = 1;
        const auto baseline = Native(p).fit(a, b);
        p.extendFirstPositive = true;
        const auto extended = Native(p).fit(a, b);
        require(!baseline.segments.empty() && !extended.segments.empty(),
                "singular native witness missing");
        require(extended.segments.front().end.delta <
                        baseline.segments.front().end.delta - S(.1) &&
                    extended.status == Native::Status::Complete,
                "native first-positive option did not extend short witness");
        for (S delta : {S(1), S(1.3), S(1.8)})
        {
            const auto point = extended.solutionAt(delta);
            require(point && std::abs(point->x.sum() - (2 - delta)) <
                                 S(100) * p.tolerance,
                    "extended native path violates independent stationarity");
        }
        p.stopping = Native::StoppingMode::RegimeOptimal;
        const auto ignored = Native(p).fit(a, b);
        p.extendFirstPositive = false;
        const auto optimal = Native(p).fit(a, b);
        require(ignored.status == optimal.status &&
                    ignored.segments.size() == optimal.segments.size() &&
                    (ignored.solution.x - optimal.solution.x).norm() == 0,
                "ray option changed RegimeOptimal behavior");
    }
    // Selected/excluded coordinates exercise both node execution modes.
    a.resize(3, 4);
    a.setZero();
    a(0, 0) = a(0, 1) = a(1, 2) = a(2, 3) = 1;
    b.resize(3);
    b << 2, 1, 3;
    CoordinateStates states(4);
    states << CoordinateState::Unknown, CoordinateState::Unknown,
        CoordinateState::Nonzero, CoordinateState::Zero;
    for (auto execution : {PartitionExecution::ExplicitStates,
                           PartitionExecution::EliminateSelected})
    {
        typename Partition::Options options;
        options.execution = execution;
        options.path.delta = S(1);
        options.path.tolerance = std::same_as<S, float> ? S(2e-6) : S(1e-10);
        options.path.stopping = Native::StoppingMode::FirstPositive;
        options.path.maximumSegments = 1;
        const auto baseline = Partition(options).fit(a, b, states);
        options.path.extendFirstPositive = true;
        const auto extended = Partition(options).fit(a, b, states);
        require(!baseline.path.segments.empty() &&
                    !extended.path.segments.empty(),
                "partition witness missing");
        require(extended.path.segments.front().end.delta <
                        baseline.path.segments.front().end.delta - S(.1) &&
                    extended.status == PartitionPathStatus::Complete,
                "partition first-positive option did not extend witness");
        const auto point = extended.solutionAt(S(1.5));
        require(point && std::abs(point->x[2] - S(.5)) < S(1e-4) &&
                    point->x[3] == 0 &&
                    std::abs(point->x[0] + point->x[1] - S(.5)) < S(1e-4),
                "extended node ray lost selected/excluded semantics");
    }
}

template <class S> void directionFirst()
{
    const S tol = std::same_as<S, float> ? S(2e-6) : S(1e-10);
    Matrix<S> a(2, 2);
    a << 1, 2, 0, 1 / std::sqrt(S(10));
    Vector<S> b(2);
    b << 4, -9 / std::sqrt(S(10));
    const auto coefficients = BCRKSIModel<S>{}.coefficients(a, b, S(1));
    const Vector<S> c = a.transpose() * b;
    PartitionRegimeBuilder<S> builder;
    PartitionRegimeAdvance<S> advance;
    typename PartitionRegimeAdvance<S>::Workspace work;
    PartitionAdvanceRequest<S> request;
    request.anchor = Vector<S>::Ones(2);
    request.delta = 1;
    request.direction = 1;
    request.bound = 1;
    request.tolerance = request.rankTolerance = request.eventTolerance = tol;
    request.directionFirst = true;
    auto trial = [&](std::vector<int> key) {
        return advance.advance(builder.build(a, c, coefficients, S(1), key),
                               request, work);
    };
    const auto large = trial({3, 3});
    require(large.step == 0 && large.blockers.size() == 2,
            "both-large normalized direction should have two blockers");
    const auto small = trial({1, 1});
    require(small.step == 0 && small.blockers == std::vector<Index>{1},
            "both-small normalized direction should block coordinate two");
    const auto mixed = trial({1, 3});
    require(std::abs(mixed.step - S(11) / 51) < tol * 100 &&
                (mixed.endpoint -
                 (request.anchor +
                  mixed.step *
                      (Vector<S>(2) << -S(51) / 11, S(20) / 11).finished()))
                        .norm() < tol * 100,
            "mixed direction or maximal step differs from rational reference");
    // Independently check the small equation and large ridge equation.
    const Vector<S> g =
        a.transpose() * (a * mixed.endpoint - b) + mixed.endpoint;
    require(std::abs(g[0] - mixed.endpoint[0] + 1 + mixed.step) < tol * 100 &&
                std::abs(g[1]) < tol * 100,
            "direction endpoint fails independent KKT equations");
    // Exercise the actual global-switch controller, including its wide lift.
    for (bool wide : {false, true})
    {
        Matrix<S> design = Matrix<S>::Zero(wide ? 3 : 2, wide ? 4 : 2);
        design.topLeftCorner(2, 2) = a;
        Vector<S> target = Vector<S>::Zero(design.rows());
        target.head(2) = b;
        if (wide)
            design(2, 2) = design(2, 3) = 1;
        using CounterNative = BCRNEW<S>;
        typename CounterNative::Param controls;
        controls.directionFirst = true;
        controls.stopping = CounterNative::StoppingMode::FirstPositive;
        controls.strategy = Strategy::SequentialFromL2Solution;
        controls.delta = S(1.1);
        controls.tolerance = tol;
        const auto path = CounterNative(controls).fit(design, target);
        require(path.status == CounterNative::Status::Complete &&
                    path.relocations == 0 &&
                    std::abs(path.solution.x[0] - (1 - S(51) / 11 * S(.1))) <
                        tol * 100 &&
                    std::abs(path.solution.x[1] - (1 + S(20) / 11 * S(.1))) <
                        tol * 100,
                "global switching failed the rational counterexample");
        if (wide)
            require(path.solution.x.tail(2).isZero(tol * 100),
                    "wide counterexample activated the independent zero block");
        controls.maximumAssignments = 1;
        const auto limited = CounterNative(controls).fit(design, target);
        require(limited.status == CounterNative::Status::WorkLimit,
                "direction assignment budget was presented as exhaustion");
    }
    // Singular feasible directions must retain the nullspace freedom.
    a = Matrix<S>::Ones(1, 2);
    b = Vector<S>::Constant(1, 2);
    const auto singularCoefficients = BCRKSIModel<S>{}.coefficients(a, b, S(1));
    request.anchor.setZero();
    request.delta = 2;
    request.direction = -1;
    const Vector<S> singularC = a.transpose() * b;
    const auto singular = advance.advance(
        builder.build(a, singularC, singularCoefficients, S(1), {1, 1}),
        request, work);
    require(singular.singular && singular.status == PathLPStatus::Optimal &&
                std::abs(singular.step - 1) < tol * 100 &&
                std::abs(singular.endpoint.sum() - 1) < tol * 100,
            "singular normalized feasibility lost a feasible direction");
    using Native = BCRNEW<S>;
    typename Native::Param p;
    require(!p.directionFirst, "direction-first must default off");
    p.directionFirst = true;
    p.stopping = Native::StoppingMode::FirstPositive;
    p.tolerance = tol;
    p.delta = 1;
    p.avoidGram = true;
    const auto native = Native(p).fit(a, b);
    require(native.status == Native::Status::Complete &&
                std::abs(native.solution.x.sum() - 1) < tol * 100,
            "native direction-first singular integration failed");
    a.resize(3, 4);
    a.setZero();
    a(0, 0) = a(0, 1) = a(1, 2) = a(2, 3) = 1;
    b.resize(3);
    b << 2, 1, 3;
    CoordinateStates states(4);
    states << CoordinateState::Unknown, CoordinateState::Unknown,
        CoordinateState::Nonzero, CoordinateState::Zero;
    for (auto execution : {PartitionExecution::ExplicitStates,
                           PartitionExecution::EliminateSelected})
    {
        typename PartitionContinuation<S>::Options options;
        options.path = p;
        options.execution = execution;
        const auto node = PartitionContinuation<S>(options).fit(a, b, states);
        require(node.status == PartitionPathStatus::Complete &&
                    std::abs(node.path.solution.x[2] - S(.5)) < tol * 100 &&
                    node.path.solution.x[3] == 0,
                "partition direction-first recovery failed");
    }
}

template <class S> void zeroCurvatureDirections()
{
    using Native = BCRNEW<S, OTRKappaModel<S>>;
    const S tol = std::same_as<S, float> ? S(2e-6) : S(1e-10);
    Matrix<S> a(2, 2);
    a << 1, S(.3), 0, 1;
    Vector<S> b(2);
    b << 1, 2;
    for (bool allZero : {false, true})
        for (auto strategy : {Strategy::SequentialFromZeroSolution,
                              Strategy::SequentialFromL2Solution})
        {
            Vector<S> kappa(2);
            kappa << 0, allZero ? S(0) : S(1);
            typename Native::Param p;
            p.directionFirst = true;
            p.stopping = Native::StoppingMode::FirstPositive;
            p.tolerance = tol;
            p.strategy = strategy;
            const auto path = Native(p, OTRKappaModel<S>{kappa}).fit(a, b);
            require(path.status == Native::Status::Complete && path.fullPath,
                    "zero-curvature native direction path incomplete");
            for (S delta : {S(0), S(.2), S(.8), S(2), S(10)})
            {
                const auto point = path.solutionAt(delta);
                require(bool(point), "zero-curvature plateau query missing");
                const Vector<S> g =
                    a.transpose() * (a * point->x - b) + point->x;
                require(std::abs(g[0]) < tol * 100,
                        "zero-curvature coordinate was thresholded");
                S error = std::abs(g[1]);
                if (!allZero && std::abs(point->x[1]) <= tol * 10)
                    error = std::max(S(0), std::abs(g[1]) - delta);
                else if (!allZero && std::abs(point->x[1]) < delta)
                    error = std::abs(g[1] - point->x[1] +
                                     delta * (point->x[1] > 0 ? 1 : -1));
                require(error < tol * 100,
                        "mixed-curvature path violates independent KKT");
            }
        }
}

int main()
{
    try
    {
        zeroCurvatureDirections<float>();
        zeroCurvatureDirections<double>();
        directionFirst<float>();
        directionFirst<double>();
        analyticRays<float>();
        analyticRays<double>();
        nativeAndPartition<float>();
        nativeAndPartition<double>();
        std::cout << "General optimality ray tests passed (float/double)\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
