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

int main()
{
    try
    {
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
