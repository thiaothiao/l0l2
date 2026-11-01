#include <array>
#include <iostream>
#include <l0l2/leastsquares/cycliccoordinatedescent/bcr.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/elasticnet.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/weightedbcr.hpp>
#include <vector>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;

namespace
{
    void require(bool condition, const char *message)
    {
        if (!condition)
            throw std::runtime_error(message);
    }

    enum class Penalty
    {
        BCR,
        Lasso,
        ElasticNet,
        Weighted
    };

    struct Problem
    {
        Penalty penalty;
        double beta = .7, delta = .6, gamma = .5;
        Vector<double> q;
    };

    double objective(const Matrix<double> &a, const Vector<double> &b,
                     const Vector<double> &x, const Problem &p,
                     const CoordinateStates &states = {})
    {
        double value = (a * x - b).squaredNorm();
        for (Index j = 0; j < x.size(); ++j)
        {
            const double u = std::abs(x[j]);
            if (p.penalty == Penalty::Lasso || p.penalty == Penalty::ElasticNet)
                value += p.gamma * u + (p.penalty == Penalty::ElasticNet
                                            ? p.beta * x[j] * x[j]
                                            : 0);
            else if (states.size() && states[j] == CoordinateState::Zero)
                require(x[j] == 0, "excluded BCR coordinate moved");
            else
            {
                const double q = p.q.size() ? p.q[j] : 0;
                const double threshold =
                    p.delta * std::sqrt(p.beta / (p.beta + q));
                value +=
                    (states.size() && states[j] == CoordinateState::Nonzero) ||
                            u >= threshold
                        ? p.beta * (x[j] * x[j] + p.delta * p.delta)
                        : 2 * p.delta * std::sqrt(p.beta * (p.beta + q)) * u -
                              q * x[j] * x[j];
            }
        }
        return value;
    }

    // Independent reference: enumerate all orthants/penalty regions and solve
    // their stationary linear systems. No CCD scalar update is used here.
    double exhaustive(const Matrix<double> &a, const Vector<double> &b,
                      const Problem &p, const CoordinateStates &states = {})
    {
        const Index n = a.cols();
        const Matrix<double> gram = a.transpose() * a;
        const Vector<double> correlation = a.transpose() * b;
        const bool bcr =
            p.penalty == Penalty::BCR || p.penalty == Penalty::Weighted;
        const int branches = bcr ? 5 : 3;
        int assignments = 1;
        for (Index j = 0; j < n; ++j)
            assignments *= branches;
        double best = std::numeric_limits<double>::infinity();
        for (int assignment = 0; assignment < assignments; ++assignment)
        {
            int code = assignment;
            std::vector<Index> free;
            std::vector<int> region(std::size_t(n), 0);
            for (Index j = 0; j < n; ++j)
            {
                region[std::size_t(j)] = code % branches;
                code /= branches;
                if (states.size() && states[j] != CoordinateState::Unknown)
                    region[std::size_t(j)] =
                        states[j] == CoordinateState::Zero ? 0 : 5;
                if (region[std::size_t(j)])
                    free.push_back(j);
            }
            Vector<double> x = Vector<double>::Zero(n);
            Matrix<double> h(free.size(), free.size());
            Vector<double> rhs(free.size());
            for (std::size_t i = 0; i < free.size(); ++i)
            {
                const Index j = free[i];
                const int r = region[std::size_t(j)];
                for (std::size_t k = 0; k < free.size(); ++k)
                    h(Index(i), Index(k)) = gram(j, free[k]);
                const double sign = r == 2 || r == 4 ? -1 : 1;
                const double q = p.q.size() ? p.q[j] : 0;
                h(Index(i), Index(i)) +=
                    bcr ? (r <= 2 ? -q : p.beta)
                        : (p.penalty == Penalty::ElasticNet ? p.beta : 0);
                rhs[Index(i)] =
                    correlation[j] -
                    (bcr ? (r <= 2 ? sign * p.delta *
                                         std::sqrt(p.beta * (p.beta + q))
                                   : 0)
                         : sign * p.gamma / 2);
            }
            if (!free.empty())
            {
                const Vector<double> y =
                    h.completeOrthogonalDecomposition().solve(rhs);
                if ((h * y - rhs).norm() > 1e-9 * (1 + rhs.norm()))
                    continue;
                for (std::size_t i = 0; i < free.size(); ++i)
                    x[free[i]] = y[Index(i)];
            }
            bool feasible = true;
            for (Index j : free)
            {
                const int r = region[std::size_t(j)];
                if (r == 5)
                    continue;
                const double aligned = (r == 2 || r == 4 ? -1 : 1) * x[j];
                const double q = p.q.size() ? p.q[j] : 0;
                const double threshold =
                    p.delta * std::sqrt(p.beta / (p.beta + q));
                feasible &= aligned >= -1e-9 &&
                            (!bcr || (r <= 2 ? aligned <= threshold + 1e-9
                                             : aligned >= threshold - 1e-9));
            }
            if (feasible)
                best = std::min(best, objective(a, b, x, p, states));
        }
        require(std::isfinite(best), "exhaustive reference has no candidate");
        return best;
    }

    template <class T>
    void check(const Matrix<T> &a, const Vector<T> &b,
               const Solution<T> &solution, const Problem &p, bool intercept,
               const CoordinateStates &states = {})
    {
        Matrix<double> centered = a.template cast<double>();
        Vector<double> targets = b.template cast<double>();
        if (intercept)
        {
            centered.rowwise() -= centered.colwise().mean().eval();
            targets.array() -= targets.mean();
        }
        const double best = exhaustive(centered, targets, p, states);
        const double actual = objective(
            centered, targets, solution.x.template cast<double>(), p, states);
        const double tolerance = std::is_same_v<T, float> ? 5e-5 : 2e-8;
        require(std::abs(actual - best) <= tolerance * (1 + std::abs(best)),
                "CCD objective differs from exhaustive reference");
        Vector<T> residual = a * solution.x - b;
        residual.array() += solution.intercept;
        const Vector<T> gradient = a.transpose() * residual;
        require(solution.grad.size() == a.cols() &&
                    (solution.grad - gradient).norm() <=
                        T(tolerance) * (1 + gradient.norm()),
                "CCD returned stale or incorrectly scaled gradient");
        require(solution.dualityGap >= 0 && solution.dualityGap < tolerance,
                "CCD normalized optimality gap");
        require(std::abs(residual.mean()) <= tolerance * (1 + b.norm()) ||
                    !intercept,
                "CCD intercept stationarity");
        require(solution.delta == T(p.penalty == Penalty::Lasso ||
                                            p.penalty == Penalty::ElasticNet
                                        ? 0
                                        : p.delta),
                "CCD threshold metadata");
    }

    template <class T> void regressions()
    {
        const T tolerance = std::is_same_v<T, float> ? T(1e-6) : T(1e-11);
        Matrix<T> a(7, 3);
        a << 1, 0, 2, 0, 1, -1, 2, -1, 0, -1, 2, 1, 1, 1, -2, 0, -1, 1, -2, 0,
            0;
        Vector<T> b(7);
        b << 2, -1, 1, 3, -2, 0, 1;
        for (int singular = 0; singular < 2; ++singular)
        {
            if (singular)
            {
                a.col(1) = a.col(0);
                a.col(2).setZero();
            }
            for (bool intercept : {false, true})
                for (auto strategy :
                     {Strategy::SequentialFromZeroSolution,
                      Strategy::SequentialFromL2Solution, Strategy::Parallel})
                    for (int repeat = 0; repeat < 2; ++repeat)
                    {
                        const Vector<T> target = b.array() + T(repeat) * T(.25);
                        check(a, target,
                              BCRRegressor<T>({T(.6), T(.7), intercept,
                                               strategy, tolerance})
                                  .fit(a, target),
                              Problem{Penalty::BCR}, intercept);
                        check(a, target,
                              LASSORegressor<T>(
                                  {T(.5), intercept, strategy, tolerance})
                                  .fit(a, target),
                              Problem{Penalty::Lasso}, intercept);
                        check(a, target,
                              ELASTICNETRegressor<T>({T(.5), T(.7), intercept,
                                                      strategy, tolerance})
                                  .fit(a, target),
                              Problem{Penalty::ElasticNet}, intercept);
                        typename DirectQWeightedBCRRegressor<T>::Param direct;
                        direct.q = Vector<T>::Zero(3);
                        direct.beta = T(.7);
                        direct.delta = T(.6);
                        direct.withIntercept = intercept;
                        direct.strategy = strategy;
                        direct.absoluteTolerance = direct.relativeTolerance =
                            tolerance;
                        check(a, target,
                              DirectQWeightedBCRRegressor<T>(direct).fit(
                                  a, target),
                              Problem{Penalty::BCR}, intercept);
                    }
        }
        a = Matrix<T>::Identity(3, 3);
        b.resize(3);
        b << 2, T(-.7), T(.1);
        Vector<T> weights(3);
        weights << 0, T(.25), T(.75);
        Problem weighted{Penalty::Weighted};
        weighted.q = weights.template cast<double>();
        for (auto strategy :
             {Strategy::SequentialFromZeroSolution,
              Strategy::SequentialFromL2Solution, Strategy::Parallel})
            check(a, b,
                  WeightedBCRRegressor<T>(
                      {weights, T(.6), T(.7), false, strategy, tolerance})
                      .fit(a, b),
                  weighted, false);
        for (int code = 0; code < 27; ++code)
        {
            CoordinateStates states(3);
            int assignment = code;
            for (Index j = 0; j < 3; ++j)
            {
                states[j] = static_cast<CoordinateState>(assignment % 3);
                assignment /= 3;
            }
            for (auto strategy :
                 {Strategy::SequentialFromZeroSolution,
                  Strategy::SequentialFromL2Solution, Strategy::Parallel})
            {
                const typename BCRRegressor<T>::Param controls(
                    T(.6), T(.7), false, strategy, tolerance);
                check(a, b,
                      CyclicCoordinateDescentDetails<
                          BCRImplementation<T>>::fitStates(controls, a, b,
                                                           states),
                      Problem{Penalty::BCR}, false, states);
            }
        }
        // Endpoint expectations are independent dense least-squares/ridge
        // solves.
        const auto ridge =
            BCRRegressor<T>({0, T(.7), false, Strategy::Parallel, tolerance})
                .fit(a, b);
        require((ridge.x - b / T(1.7)).norm() < T(1e-5), "BCR ridge endpoint");
        require((LASSORegressor<T>(typename LASSORegressor<T>::Param(0))
                     .fit(a, b)
                     .x -
                 b)
                        .norm() < T(1e-5),
                "Lasso least-squares endpoint");
        require((ELASTICNETRegressor<T>({T(.5), 0}).fit(a, b).x -
                 LASSORegressor<T>(typename LASSORegressor<T>::Param(T(.5)))
                     .fit(a, b)
                     .x)
                        .norm() < T(1e-5),
                "Elastic Net Lasso endpoint");
    }
} // namespace

int main()
{
    try
    {
        regressions<float>();
        regressions<double>();
        std::cout << "coordinate descent exhaustive regressions passed\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
