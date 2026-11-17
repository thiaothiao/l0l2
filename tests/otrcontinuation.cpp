#include <iostream>
#include <l0l2/leastsquares/otrcontinuation.hpp>
#include <stdexcept>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;

void require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

template <class Function> void rejects(Function function)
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
    require(rejected, "invalid continuation input accepted");
}

template <class S> void diagonal()
{
    Matrix<S> A = S(.2) * Matrix<S>::Identity(2, 2);
    Vector<S> b(2);
    b << 2, S(-.7);
    OTRContinuationOptions<S> options;
    options.epsilon = S(.25);
    const S tolerance = std::is_same_v<S, float> ? S(.004) : S(2e-5);
    for (Strategy strategy : {Strategy::SequentialFromL2Solution,
                              Strategy::SequentialFromZeroSolution})
    {
        options.strategy = strategy;
        const auto result = OTRContinuation<S>(options).fit(A, b, S(.3));
        if (result.status != OTRContinuationStatus::Converged &&
            result.lastAttempt)
            std::cerr << "diagonal failure " << int(result.status) << " delta "
                      << result.lastAttempt->delta << " gap "
                      << result.lastAttempt->gap << " outer "
                      << result.lastAttempt->outerResidual << " corrections "
                      << result.lastAttempt->corrections << '\n';
        require(result.status == OTRContinuationStatus::Converged,
                "diagonal saddle continuation failed");
        require(result.points.back().delta == S(.3),
                "continuation missed target");
        require(!result.mathematicallyCertified,
                "numerical path labeled certified");
        for (const auto &point : result.points)
        {
            const auto &kappa = point.inner.coefficients.kappa;
            require((point.inner.coefficients.q.array() < 0).all(),
                    "negative q was clamped or rejected");
            const S h = S(1) + S(.2) * S(.2),
                    optimalKappa = (S(1) - options.epsilon) * h;
            Vector<S> reference(2);
            const Vector<S> c = A.transpose() * b;
            for (Index i = 0; i < 2; ++i)
            {
                const S magnitude = std::min(
                    std::abs(c[i]) / h,
                    std::max(S(0), (std::abs(c[i]) -
                                    point.delta * std::sqrt(optimalKappa)) /
                                       (h - optimalKappa)));
                reference[i] = std::copysign(magnitude, c[i]);
            }
            const auto objective = [&](const Vector<S> &x) {
                S value = (A * x - b).squaredNorm() + x.squaredNorm();
                const S rootRho = point.delta;
                for (S xi : x)
                {
                    const S contact = std::max(
                        S(0), rootRho - std::sqrt(optimalKappa) * std::abs(xi));
                    value += rootRho * rootRho - contact * contact;
                }
                return value;
            };
            const S optimum = objective(reference);
            const S rounding = S(64) * std::numeric_limits<S>::epsilon() *
                               (S(1) + std::abs(optimum));
            require(objective(point.inner.point.x) - optimum <=
                        point.gap + rounding,
                    "analytic saddle objective exceeds reported gap");
            require(point.lower <= optimum + rounding &&
                        point.upper + rounding >= optimum,
                    "analytic optimum outside numerical saddle bounds");
            require(
                options.epsilon * h *
                        (point.inner.point.x - reference).squaredNorm() <=
                    point.gap + rounding,
                "analytic coefficient error exceeds strong-convexity bound");
            require(point.gap <=
                        options.tolerance *
                            (S(1) +
                             std::abs(point.inner.evaluation.relaxationPrimal)),
                    "accepted saddle gap too large");
            require((kappa.array() <= optimalKappa + tolerance).all(),
                    "shrunken curvature violated");
            require(point.inner.evaluation.beta == options.beta,
                    "beta changed during continuation");
        }
        const auto resumed =
            OTRContinuation<S>(options).fit(A, b, S(0), &result.points.back());
        require(resumed.status == OTRContinuationStatus::Converged &&
                    resumed.points.back().delta == 0,
                "resume to ridge failed");
        const Vector<S> ridge = (A.transpose() * A + Matrix<S>::Identity(2, 2))
                                    .ldlt()
                                    .solve(A.transpose() * b);
        require((resumed.points.back().inner.point.x - ridge).norm() <
                    tolerance,
                "ridge endpoint disagreement");
        const auto zero =
            OTRContinuation<S>(options).fit(A, b, S(1), &result.points.back());
        require(zero.status == OTRContinuationStatus::Converged &&
                    zero.points.back().inner.point.x.isZero(tolerance),
                "zero endpoint disagreement");
    }
}

template <class S> void singularAndBudgets()
{
    Matrix<S> A(2, 3);
    A << 1, 0, 0, 0, 1, 1;
    Vector<S> b(2);
    b << S(.8), S(-.4);
    OTRContinuationOptions<S> options;
    options.beta = S(.7);
    options.epsilon = S(.2);
    const auto result = OTRContinuation<S>(options).fit(A, b, S(.6));
    if (result.status != OTRContinuationStatus::Converged && result.lastAttempt)
        std::cerr << "singular failure " << int(result.status) << " attempt "
                  << int(result.lastAttempt->status) << " delta "
                  << result.lastAttempt->delta << " gap "
                  << result.lastAttempt->gap << " outer "
                  << result.lastAttempt->outerResidual << '\n';
    require(result.status == OTRContinuationStatus::Converged,
            "singular saddle continuation failed");
    Matrix<S> H = A.transpose() * A;
    H.diagonal().array() += options.beta;
    bool negative = false, positive = false;
    for (const auto &point : result.points)
    {
        Matrix<S> slack = (S(1) - options.epsilon) * H;
        slack.diagonal() -= point.inner.coefficients.kappa;
        require(Eigen::SelfAdjointEigenSolver<Matrix<S>>(slack)
                        .eigenvalues()
                        .minCoeff() >=
                    -S(64) * std::numeric_limits<S>::epsilon() * H.norm(),
                "PSD shrink failed");
        negative |= (point.inner.coefficients.q.array() < 0).any();
        positive |= (point.inner.coefficients.q.array() > 0).any();
    }
    require(negative, "singular continuation did not retain negative q");
    require(positive, "mixed-sign q continuation was not exercised");
    options.maximumPoints = 1;
    const auto limited = OTRContinuation<S>(options).fit(A, b, S(.6));
    require(limited.status == OTRContinuationStatus::WorkLimit &&
                limited.points.size() == 1 && limited.points.back().delta == 0,
            "path budget concealed missing target");
    options.maximumPoints = 1000;
    options.maximumInnerWork = 1;
    const auto innerLimited = OTRContinuation<S>(options).fit(A, b, S(.6));
    require(innerLimited.status != OTRContinuationStatus::Converged,
            "inner budget ignored");
    auto bad = options;
    bad.epsilon = 0;
    rejects([&] { OTRContinuation<S> solver(bad); });
    bad.epsilon = 1;
    rejects([&] { OTRContinuation<S> solver(bad); });
    rejects([&] { OTRContinuation<S>(options).fit(A, b, S(-1)); });
    rejects([&] {
        OTRContinuation<S>(options).fit(A, b,
                                        std::numeric_limits<S>::infinity());
    });
    auto start = result.points.back();
    start.inner.coefficients.kappa.setConstant(S(100));
    rejects([&] { OTRContinuation<S>(options).fit(A, b, S(.3), &start); });
}

void correlatedReference()
{
    Matrix<double> A(2, 2);
    A << 1, .4, 0, .6;
    Vector<double> b(2);
    b << .8, -.4;
    OTRContinuationOptions<double> options;
    options.beta = .7;
    options.epsilon = .2;
    const auto result = OTRContinuation<double>(options).fit(A, b, .7);
    require(result.status == OTRContinuationStatus::Converged,
            "correlated saddle continuation failed");
    const auto &point = result.points.back();
    Matrix<double> H = A.transpose() * A;
    H.diagonal().array() += options.beta;
    const Matrix<double> domain = (1 - options.epsilon) * H;
    const double firstCap =
        domain(0, 0) - domain(0, 1) * domain(0, 1) / domain(1, 1);
    double reference = -std::numeric_limits<double>::infinity();
    using CCD = DirectQWeightedBCRRegressor<double>;
    // Independently enumerate the 2x2 PSD frontier. The inner reference is the
    // existing fixed-curvature CCD solver, with no continuation/barrier state.
    for (int j = 1; j < 400; ++j)
    {
        CCD::Param param;
        param.beta = options.beta;
        param.delta = point.delta;
        param.absoluteTolerance = param.relativeTolerance = 1e-12;
        param.kappa.resize(2);
        param.kappa[0] = firstCap * double(j) / 400;
        param.kappa[1] = domain(1, 1) - domain(0, 1) * domain(0, 1) /
                                            (domain(0, 0) - param.kappa[0]);
        const auto solved = CCD(param).solve(A, b);
        require(solved.status == CCD::Status::Converged,
                "independent frontier CCD failed");
        reference = std::max(reference, solved.evaluation.relaxationPrimal);
    }
    require(point.lower + point.gap >= reference - 1e-10,
            "frontier reference exceeds saddle upper");
    require(point.lower >=
                reference - options.tolerance * (1 + std::abs(reference)),
            "continuation missed enumerated curvature optimum");
    const auto reversed =
        OTRContinuation<double>(options).fit(A, b, .4, &point);
    const auto direct = OTRContinuation<double>(options).fit(A, b, .4);
    require(reversed.status == OTRContinuationStatus::Converged &&
                direct.status == OTRContinuationStatus::Converged,
            "correlated reverse continuation failed");
    const auto &left = reversed.points.back();
    const auto &right = direct.points.back();
    require(left.lower <= right.upper + 1e-10 &&
                right.lower <= left.upper + 1e-10,
            "opposite continuation directions disagree");
    Matrix<double> zero = Matrix<double>::Zero(2, 2);
    const auto flat = OTRContinuation<double>(options).fit(zero, b, .5);
    require(flat.status == OTRContinuationStatus::Converged &&
                flat.points.back().inner.point.x.isZero(),
            "zero design continuation failed");
}

int main()
try
{
    diagonal<float>();
    diagonal<double>();
    singularAndBudgets<float>();
    singularAndBudgets<double>();
    correlatedReference();
    std::cout << "OTR saddle continuation, negative q, endpoints and budgets "
                 "passed\n";
    return 0;
}
catch (const std::exception &error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
