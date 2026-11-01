#include <iostream>
#include <l0l2/leastsquares/cycliccoordinatedescent/bcr.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/elasticnet.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/lasso.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/weightedbcr.hpp>
#include <random>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;
void require(bool ok, const char *message)
{
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void mustThrow(F f)
{
    bool threw = false;
    try
    {
        f();
    }
    catch (const std::exception &)
    {
        threw = true;
    }
    require(threw, "missing parameter/data exception");
}
using Implementation = WeightedBCRGeometry<double>;
static_assert(CyclicCoordinateDescentImplementationLike<
              WeightedBCRImplementation<double>>);
using Regressor = WeightedBCRRegressor<double>;
using Param = Regressor::Param;

void check(const Matrix<double> &a, const Vector<double> &b,
           const Vector<double> &weights, double beta, double delta,
           bool intercept = false)
{
    double reference = -1;
    for (auto strategy :
         {Strategy::SequentialFromZeroSolution,
          Strategy::SequentialFromL2Solution, Strategy::Parallel})
    {
        Param param(weights, delta, beta, intercept, strategy, 1e-11, 100000,
                    1e-12);
        Regressor solver(param);
        const auto solution = solver.fit(a, b);
        Implementation impl(param);
        impl.prepare(a, b);
        Vector<double> residual = a * solution.x - b;
        if (intercept)
            residual.array() += solution.intercept;
        const Vector<double> gradient = a.transpose() * residual;
        require((gradient - solution.grad).norm() < 1e-9, "gradient");
        require(solution.delta == delta, "delta metadata");
        if (intercept)
            require(std::abs(residual.sum()) < 1e-7, "intercept stationarity");
        double objective = residual.squaredNorm();
        for (Index j = 0; j < a.cols(); ++j)
        {
            const double x = solution.x[j], ax = std::abs(x);
            const double tol = 1e-7 * (1 + gradient.norm() + solution.x.norm());
            if (ax < 1e-8)
                require(std::abs(gradient[j]) <= impl.threshold[j] + tol,
                        "zero KKT");
            else if (ax <= impl.tau[j])
                require(std::abs(gradient[j] +
                                 std::copysign(impl.threshold[j], x) -
                                 impl.q[j] * x) < tol,
                        "inner KKT");
            else
                require(std::abs(gradient[j] + beta * x) < tol, "outer KKT");
            objective += ax <= impl.tau[j]
                             ? 2 * impl.threshold[j] * ax - impl.q[j] * x * x
                             : beta * (x * x + delta * delta);
        }
        require(std::isfinite(solution.dualityGap) &&
                    solution.dualityGap < 1e-8,
                "optimality certificate");
        if (reference >= 0)
            require(std::abs(objective - reference) < 1e-7 * (1 + objective),
                    "strategy objectives");
        reference = objective;
        // Exercise the same instance again, including resetting parallel state.
        require(std::isfinite(solver.fit(a, b).dualityGap), "repeated fit");
    }
}
int main()
{
    try
    {
        Matrix<double> a = Matrix<double>::Identity(3, 3);
        Vector<double> b(3);
        b << 2, -0.7, 0.1;
        Vector<double> w(3);
        w << 0.2, 0.3, 0.5;
        check(a, b, w, 0.7, 0.6);
        check(a, b, w, 0.7, 0);  // Ridge endpoint.
        check(a, b, w, 0.7, 20); // Zero plateau.
        Implementation impl(Param(w, 0.6, 0.7));
        impl.prepare(a, b);
        require((impl.q - w).norm() < 1e-12, "orthogonal projected curvature");
        const auto result =
            Regressor(Param(w, 0.6, 0.7, false,
                            Strategy::SequentialFromZeroSolution, 1e-12))
                .fit(a, b);
        require(std::abs(result.x[1] -
                         (-0.7 + impl.threshold[1]) / (1 - w[1])) < 1e-10,
                "analytic inner update");
        auto objective = [&](const Vector<double> &x) {
            double value = (a * x - b).squaredNorm();
            for (Index j = 0; j < x.size(); ++j)
                value += std::abs(x[j]) <= impl.tau[j]
                             ? 2 * impl.threshold[j] * std::abs(x[j]) -
                                   impl.q[j] * x[j] * x[j]
                             : 0.7 * (x[j] * x[j] + 0.36);
            return value;
        };
        Solution<double> wrong(Vector<double>::Constant(3, 0.25));
        const double wrongPrimal = objective(wrong.x);
        const double certificate =
            impl.computeDualityGap(a, b, {}, wrong) * std::max(1., wrongPrimal);
        require(certificate > 0 &&
                    certificate + 1e-10 >= wrongPrimal - objective(result.x),
                "certificate bounds suboptimality away from optimum");
        // Every scalar update minimizes its actual piecewise objective.
        for (Index j = 0; j < 3; ++j)
            for (double u : {-3., -impl.threshold[j], -0.4, 0.,
                             impl.threshold[j], 0.8, 3.})
            {
                const double x = impl.stepJ(1, u, j);
                auto value = [&](double t) {
                    return t * t - 2 * u * t +
                           (std::abs(t) <= impl.tau[j]
                                ? 2 * impl.threshold[j] * std::abs(t) -
                                      impl.q[j] * t * t
                                : 0.7 * (t * t + 0.36));
                };
                for (int k = -200; k <= 200; ++k)
                    require(value(x) <= value(k * 0.025) + 1e-10,
                            "coordinate minimization");
            }
        Matrix<double> correlated(2, 2);
        correlated << 1, 1, 0, 1;
        Vector<double> pairWeights(2);
        pairWeights << 0.4, 0.6;
        Implementation projected{Param(pairWeights)};
        projected.prepare(correlated, {});
        Vector<double> expectedQ(2);
        expectedQ << 0.2, 0.6;
        require((projected.q - expectedQ).norm() < 1e-12,
                "correlated projected curvature");
        // n=1, w=1: z=q, a flat inner coordinate interval at the threshold.
        a = Matrix<double>::Ones(1, 1);
        w = Vector<double>::Ones(1);
        Implementation flat(Param(w, 1, 1));
        flat.prepare(a, {});
        const double threshold = flat.threshold[0];
        require(flat.stepJ(1, threshold, 0) == 0,
                "flat threshold selects zero");
        for (double target : {0., threshold, 2., -2.})
        {
            b = Vector<double>::Constant(1, target);
            check(a, b, w, 1, 1);
        }
        // Dependent columns give d_i=0; a zero column remains zero.
        a.resize(4, 3);
        a << 1, 1, 0, 2, 2, 0, -1, -1, 0, 0, 0, 0;
        b = Vector<double>::LinSpaced(4, -1, 2);
        w = Vector<double>::Constant(3, 1. / 3);
        check(a, b, w, 1, 0.4);
        // Implementation parameters are immutable: inspect a new prepared
        // object.
        Implementation dependent(Param(w, 0.4, 1));
        dependent.prepare(a, b);
        require(dependent.q.norm() < 1e-20, "dependent curvature");
        check(Matrix<double>::Zero(4, 3), Vector<double>::Zero(4), w, 1, 1);
        check(Matrix<double>::Ones(4, 3), Vector<double>::Constant(4, 3), w, 1,
              1, true);
        std::mt19937 rng(19);
        std::normal_distribution<double> normal;
        for (int trial = 0; trial < 16; ++trial)
        {
            a.resize(trial % 2 ? 4 : 10, 6);
            b.resize(a.rows());
            for (Index i = 0; i < a.size(); ++i)
                a.data()[i] = normal(rng);
            for (Index i = 0; i < b.size(); ++i)
                b[i] = normal(rng) + 2;
            w = Vector<double>::LinSpaced(6, 0, 5);
            w /= w.sum();
            check(a, b, w, 0.8, trial % 3 ? 0.6 : 0, trial % 2 == 0);
        }
        mustThrow([] { Param(Vector<double>::Constant(2, 0.2)); });
        mustThrow([] { Param(Vector<double>::Constant(2, -0.5)); });
        mustThrow([] { Param(Vector<double>::Ones(1), -1); });
        mustThrow([] { Param(Vector<double>::Ones(1), 1, 0); });
        mustThrow([&] { Regressor(Param(Vector<double>::Ones(1))).fit(a, b); });
        a(0, 0) = std::numeric_limits<double>::quiet_NaN();
        mustThrow([&] { Regressor(Param(w)).fit(a, b); });
        // Existing two-argument stepJ implementations still use the generic
        // loop.
        a = Matrix<double>::Identity(2, 2);
        b = Vector<double>::Constant(2, 2);
        auto lasso =
            LASSORegressor<double>(LASSOImplementation<double>::Param(1))
                .fit(a, b);
        require((lasso.x - Vector<double>::Constant(2, 1.5)).norm() < 1e-10,
                "lasso regression");
        auto elastic = ELASTICNETRegressor<double>(
                           ELASTICNETImplementation<double>::Param(1, 1))
                           .fit(a, b);
        require((elastic.x - Vector<double>::Constant(2, 0.75)).norm() < 1e-10,
                "elastic net regression");
        b[1] = 3;
        const auto delta = 1.8;
        const auto beta = 1.0;
        auto baseline =
            BCRRegressor<double>(BCRImplementation<double>::Param(delta, beta))
                .fit(a, b);
        // require((baseline.x - b / 2).norm() < 1e-10, "baseline BCR
        // regression");
        const Vector<double> wf = Vector<double>::Constant(2, 0.5);
        // bf[1] = 3;
        auto bcr = WeightedBCRRegressor<double>({wf, delta, beta}).fit(a, b);
        require(bcr.x.allFinite(), "double solver");
        const auto obj = [&](const Vector<double> &x) {
            return (a * x - b).squaredNorm() + beta * x.squaredNorm() +
                   beta * delta * delta *
                       (x.cwiseAbs().array() > 0.00001).count();
        };
        std::cout << baseline.x.transpose() << " " << bcr.x.transpose() << "\n";
        std::cout << obj(baseline.x) << " " << obj(bcr.x) << "\n";
        std::cout << "weighted BCR tests passed\n";
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
