#include <l0l2/leastsquares/l2regressor/solver.hpp>

#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;

void require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

template <class S> void compare()
{
    std::mt19937 generator(191126);
    std::normal_distribution<double> normal;
    const S tolerance = std::is_same_v<S, float> ? S(4e-4) : S(2e-11);
    for (const auto [m, n] :
         {std::pair{7, 3}, std::pair{3, 7}, std::pair{4, 4}, std::pair{1, 9}})
        for (unsigned fixture = 0; fixture < 4; ++fixture)
            for (bool intercept : {false, true})
                for (S beta : {S(.1), S(.7), S(5)})
                {
                    Matrix<S> data(m, n);
                    Vector<S> targets(m);
                    for (S &value : data.reshaped())
                        value = S(normal(generator));
                    for (S &value : targets)
                        value = S(normal(generator));
                    if (fixture == 1)
                        data.col(1) = data.col(0);
                    else if (fixture == 2)
                        data.setZero();
                    else if (fixture == 3)
                        targets.setZero();
                    if (intercept)
                    {
                        data.array() += S(3);
                        targets.array() += S(2);
                    }
                    const Matrix<S> saved = data;
                    const Vector<S> savedTargets = targets;
                    Matrix<S> centered = data;
                    Vector<S> response = targets;
                    if (intercept)
                    {
                        centered.rowwise() -= data.colwise().mean();
                        response.array() -= targets.mean();
                    }
                    // Independent least-squares reference, without normal
                    // equations: min ||[A;sqrt(beta)*I]x-[b;0]||^2.
                    Matrix<S> augmented = Matrix<S>::Zero(m + n, n);
                    augmented.topRows(m) = centered;
                    augmented.bottomRows(n).diagonal().array() =
                        std::sqrt(beta);
                    Vector<S> rhs = Vector<S>::Zero(m + n);
                    rhs.head(m) = response;
                    const Vector<S> reference =
                        augmented.householderQr().solve(rhs);
                    const S referenceIntercept =
                        intercept ? targets.mean() -
                                        data.colwise().mean().dot(reference)
                                  : S(0);
                    const auto check = [&](const Solution<S> &solution) {
                        require((solution.x - reference).norm() <=
                                    tolerance * (1 + reference.norm()),
                                "ridge coefficients differ from augmented QR");
                        require(
                            std::abs(solution.intercept - referenceIntercept) <=
                                tolerance * (1 + std::abs(referenceIntercept)),
                            "ridge intercept differs from centered reference");
                        const Vector<S> residual =
                            centered * solution.x - response;
                        const Vector<S> gradient =
                            centered.transpose() * residual + beta * solution.x;
                        require(gradient.norm() <=
                                    tolerance *
                                        (1 + centered.norm() * residual.norm() +
                                         beta * solution.x.norm()),
                                "ridge stationarity residual");
                    };
                    check(
                        LDLTL2Regressor<S>(beta, intercept).fit(data, targets));
                    check(QRL2Regressor<S>(beta, intercept).fit(data, targets));
                    check(LDLTL2Regressor<S>(beta, intercept, true)
                              .fit(data, targets));
                    check(QRL2Regressor<S>(beta, intercept, true)
                              .fit(data, targets));
                    check(
                        PCGL2Regressor<S>(beta, intercept)
                            .fit(data, targets,
                                 std::is_same_v<S, float> ? S(1e-6) : S(1e-13),
                                 1000));
                    require((data.array() == saved.array()).all() &&
                                (targets.array() == savedTargets.array()).all(),
                            "ridge modified borrowed inputs");
                }
}

template <class S> void wideAndFailures()
{
    constexpr Index n = 100'000;
    const Matrix<S> data = Matrix<S>::Ones(1, n);
    const Vector<S> targets = Vector<S>::Ones(1);
    const S beta = S(.7), expected = S(1) / (S(n) + beta);
    for (const auto &point :
         {LDLTL2Regressor<S>(beta, false, true).fit(data, targets),
          QRL2Regressor<S>(beta, false, true).fit(data, targets)})
        require((point.x.array() - expected).abs().maxCoeff() <=
                    S(8) * std::numeric_limits<S>::epsilon() * expected,
                "wide analytic ridge solution");
    Matrix<S> overflow = Matrix<S>::Ones(2, 2);
    overflow(0, 0) = std::numeric_limits<S>::max() / S(4);
    const Vector<S> response = Vector<S>::Ones(2);
    for (bool useQR : {false, true})
    {
        bool failed = false;
        try
        {
            if (useQR)
                QRL2Regressor<S>(beta, false, true).fit(overflow, response);
            else
                LDLTL2Regressor<S>(beta, false, true).fit(overflow, response);
        }
        catch (const std::overflow_error &)
        {
            failed = true;
        }
        require(failed, "sample-space ridge overflow was hidden");
    }
}

// A legacy user policy retains its original three-argument contract.
struct LegacyPolicy
{
    using Scalar = double;
    double beta;
    Solution<double> fitNoIntercept(const Matrix<double> &data,
                                    const Vector<double> &targets,
                                    const CoordinateStates &states) const
    {
        return LDLTImplementation<double>(beta).fitNoIntercept(data, targets,
                                                               states);
    }
};

int main()
{
    try
    {
        compare<float>();
        compare<double>();
        wideAndFailures<float>();
        wideAndFailures<double>();
        const Matrix<double> data = Matrix<double>::Identity(2, 2);
        const Vector<double> targets = Vector<double>::Ones(2);
        const auto legacy =
            L2RegressorDirect<LegacyPolicy>(1., false).fit(data, targets);
        require((legacy.x.array() - .5).abs().maxCoeff() < 1e-14,
                "legacy ridge policy compatibility");
        bool rejected = false;
        try
        {
            L2RegressorDirect<LegacyPolicy>(1., false, true).fit(data, targets);
        }
        catch (const std::invalid_argument &)
        {
            rejected = true;
        }
        require(rejected,
                "unsupported custom policy silently ignored avoidGram");
        std::cout
            << "Ridge feature/sample/PCG comparisons passed (float/double)\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
