#include <iostream>
#include <l0l2/leastsquares/cycliccoordinatedescent/bcr.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/elasticnet.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/weightedbcr.hpp>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;

void require(bool ok, const char *message)
{
    if (!ok)
        throw std::runtime_error(message);
}
template <class Exception, class F> void mustThrow(F &&f)
{
    try
    {
        f();
    }
    catch (const Exception &)
    {
        return;
    }
    throw std::runtime_error("missing expected exception");
}

template <std::floating_point T> void checkErrors()
{
    using B = BCRImplementation<T>;
    using L = LASSOImplementation<T>;
    using E = ELASTICNETImplementation<T>;
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const T inf = std::numeric_limits<T>::infinity();
    for (const T bad : {T(-1), nan, inf})
    {
        mustThrow<std::invalid_argument>([&] { typename B::Param p(bad); });
        mustThrow<std::invalid_argument>(
            [&] { typename B::Param p(T(1), bad); });
        mustThrow<std::invalid_argument>([&] { typename L::Param p(bad); });
        mustThrow<std::invalid_argument>([&] { typename E::Param p(bad); });
        mustThrow<std::invalid_argument>(
            [&] { typename E::Param p(T(1), bad); });
        mustThrow<std::invalid_argument>(
            [&] { LDLTL2Regressor<T> r(bad, false); });
        mustThrow<std::invalid_argument>(
            [&] { QRL2Regressor<T> r(bad, false); });
        mustThrow<std::invalid_argument>(
            [&] { PCGL2Regressor<T> r(bad, false); });
    }
    mustThrow<std::invalid_argument>([] { typename B::Param p(T(1), T(0)); });
    mustThrow<std::invalid_argument>([] { LDLTL2Regressor<T> r(T(0), false); });
    const auto invalidStrategy = static_cast<Strategy>(255);
    mustThrow<std::invalid_argument>(
        [&] { typename L::Param p(T(1), false, invalidStrategy); });
    mustThrow<std::invalid_argument>([] {
        typename B::Param p(T(1), T(1), false,
                            Strategy::SequentialFromZeroSolution, T(0));
    });
    mustThrow<std::invalid_argument>([] {
        typename E::Param p(T(1), T(1), false,
                            Strategy::SequentialFromZeroSolution, T(1e-4), 0);
    });
    mustThrow<std::invalid_argument>([&] {
        typename L::Param p(T(1), false, Strategy::SequentialFromZeroSolution,
                            T(1e-4), 10, nan);
    });
    mustThrow<std::invalid_argument>([] {
        typename B::Param p(T(1), T(1), false,
                            Strategy::SequentialFromZeroSolution, T(1e-4), 10,
                            T(1e-6), 0);
    });
    mustThrow<std::overflow_error>(
        [] { typename B::Param p(std::numeric_limits<T>::max(), T(2)); });

    Matrix<T> a = Matrix<T>::Identity(3, 3);
    Vector<T> b = Vector<T>::Ones(3);
    const auto invalidData = [&](const Matrix<T> &design,
                                 const Vector<T> &target) {
        mustThrow<std::invalid_argument>([&] {
            BCRRegressor<T>(typename B::Param(T(0.5))).fit(design, target);
        });
        mustThrow<std::invalid_argument>([&] {
            LASSORegressor<T>(typename L::Param(T(0.5))).fit(design, target);
        });
        mustThrow<std::invalid_argument>([&] {
            ELASTICNETRegressor<T>(typename E::Param(T(0.5)))
                .fit(design, target);
        });
        mustThrow<std::invalid_argument>(
            [&] { LDLTL2Regressor<T>(T(1), true).fit(design, target); });
        mustThrow<std::invalid_argument>(
            [&] { QRL2Regressor<T>(T(1), false).fit(design, target); });
        mustThrow<std::invalid_argument>([&] {
            PCGL2Regressor<T>(T(1), true).fit(design, target, T(1e-6), 10);
        });
    };
    invalidData(Matrix<T>(0, 0), Vector<T>(0));
    invalidData(Matrix<T>(3, 0), b);
    invalidData(a, Vector<T>::Zero(2));
    Matrix<T> badA = a;
    badA(0, 0) = nan;
    invalidData(badA, b);
    Vector<T> badB = b;
    badB[0] = inf;
    invalidData(a, badB);
    mustThrow<std::invalid_argument>(
        [&] { PCGL2Regressor<T>(T(1), false).fit(a, b, T(0), 10); });
    mustThrow<std::invalid_argument>(
        [&] { PCGL2Regressor<T>(T(1), false).fit(a, b, T(1e-6), 0); });
    mustThrow<std::invalid_argument>([&] {
        PCGL2Regressor<T>(T(1), false)
            .fit(a, b, T(1e-6), 10, Solution<T>(Index(2)));
    });
    const CoordinateStates states =
        CoordinateStates::Constant(2, CoordinateState::Unknown);
    mustThrow<std::invalid_argument>(
        [&] { LDLTL2Regressor<T>(T(1), false).fit(a, b, states); });

    badA = a;
    badA(0, 0) = std::numeric_limits<T>::max();
    mustThrow<std::overflow_error>(
        [&] { BCRRegressor<T>(typename B::Param(T(0.5))).fit(badA, b); });
    mustThrow<std::overflow_error>(
        [&] { LDLTL2Regressor<T>(T(1), false).fit(badA, b); });
    mustThrow<std::overflow_error>(
        [&] { QRL2Regressor<T>(T(1), false).fit(badA, b); });
    mustThrow<std::overflow_error>(
        [&] { PCGL2Regressor<T>(T(1), false).fit(badA, b, T(1e-6), 10); });
    const Vector<T> hugeTargets =
        Vector<T>::Constant(3, std::numeric_limits<T>::max());
    mustThrow<std::runtime_error>([&] {
        BCRRegressor<T>(typename B::Param(T(0.5))).fit(a, hugeTargets);
    });

    const T tolerance = T(100) * std::numeric_limits<T>::epsilon();
    for (const auto strategy :
         {Strategy::SequentialFromZeroSolution,
          Strategy::SequentialFromL2Solution, Strategy::Parallel})
    {
        // Legitimate endpoint cases must not turn 0/0 into an exception.
        const Vector<T> zero = Vector<T>::Zero(3);
        const auto s1 =
            BCRRegressor<T>({T(0), T(1), false, strategy}).fit(a, zero);
        const auto s2 = LASSORegressor<T>({T(0), false, strategy}).fit(a, zero);
        const auto s3 =
            ELASTICNETRegressor<T>({T(0), T(0), false, strategy}).fit(a, zero);
        require(s1.dualityGap == T(0) && s2.dualityGap == T(0) &&
                    s3.dualityGap == T(0),
                "zero-target certificates");
        const auto ridge =
            BCRRegressor<T>({T(0), T(1), false, strategy}).fit(a, b);
        const auto elastic =
            ELASTICNETRegressor<T>({T(0), T(1), false, strategy}).fit(a, b);
        require((ridge.x - b / T(2)).norm() < tolerance &&
                    ridge.dualityGap < tolerance,
                "BCR ridge endpoint");
        require((elastic.x - ridge.x).norm() < tolerance &&
                    elastic.dualityGap < tolerance,
                "Elastic Net ridge endpoint");
        const auto lasso = LASSORegressor<T>({T(0), false, strategy}).fit(a, b);
        require((lasso.x - b).norm() < tolerance &&
                    lasso.dualityGap < tolerance,
                "unpenalized Lasso");
        // Tied coordinates previously reached past the BCR breakpoint array.
        const auto tied =
            BCRRegressor<T>({T(0.6), T(1), false, strategy}).fit(a, b);
        require(std::isfinite(tied.dualityGap) && tied.dualityGap < tolerance,
                "tied BCR certificate");
        const Matrix<T> constant = Matrix<T>::Ones(4, 3);
        const Vector<T> target = Vector<T>::Constant(4, T(2));
        const auto centered = BCRRegressor<T>({T(0.5), T(1), true, strategy})
                                  .fit(constant, target);
        require(std::isfinite(centered.dualityGap) &&
                    std::abs(centered.intercept - T(2)) < tolerance,
                "intercept-only certificate");
    }
    Matrix<T> correlated(4, 3);
    correlated << 1, 2, 3, 2, -1, 1, 3, 1, -2, -1, 4, 2;
    const Vector<T> target = Vector<T>::LinSpaced(4, T(1), T(4));
    require(PCGL2Regressor<T>(T(1), false)
                .fit(correlated, target, T(1e-12), 1)
                .x.allFinite(),
            "finite iteration-limited ridge approximation");

    // A finite certificate must bound actual suboptimality, not merely avoid
    // NaN.
    Vector<T> data(3);
    data << T(2), T(-0.7), T(0.1);
    const typename B::Param p(T(0.6), T(0.7));
    const auto optimum = BCRRegressor<T>(p).fit(a, data);
    const Solution<T> wrong(Vector<T>::Constant(3, T(0.25)));
    const auto objective = [&](const Vector<T> &x) {
        T value = (a * x - data).squaredNorm();
        for (const T xi : x)
            value += std::abs(xi) >= p.delta
                         ? p.beta * (xi * xi + p.delta * p.delta)
                         : T(2) * p.deltaBeta * std::abs(xi);
        return value;
    };
    const T primal = objective(wrong.x);
    const T gap = B(p).computeDualityGap(a, data, {}, wrong) * primal;
    require(gap >= primal - objective(optimum.x) - tolerance,
            "BCR suboptimality certificate");
    const CoordinateStates forced =
        CoordinateStates::Constant(3, CoordinateState::Nonzero);
    const Solution<T> ridgeSolution(T(0), data / T(1.7));
    require(B(p).computeDualityGap(a, data, forced, ridgeSolution) < tolerance,
            "constrained BCR Fenchel certificate");
}

int main()
{
    try
    {
        checkErrors<float>();
        checkErrors<double>();
        std::cout << "error handling tests passed\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
