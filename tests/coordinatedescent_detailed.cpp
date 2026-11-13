#include <iostream>
#include <l0l2/leastsquares/cycliccoordinatedescent/bcr.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/elasticnet.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/weightedbcr.hpp>
#include <type_traits>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;
namespace
{
    void require(bool condition, const char *message)
    {
        if (!condition)
            throw std::runtime_error(message);
    }
    template <class Error, class Work> void rejects(Work work)
    {
        try
        {
            work();
        }
        catch (const Error &)
        {
            return;
        }
        throw std::runtime_error("expected documented solver exception");
    }

    template <class T, class Factory> void contract(Factory make)
    {
        const T tolerance = std::is_same_v<T, float> ? T(2e-6) : T(1e-10);
        Matrix<T> a(3, 3);
        a << 1, T(.9), T(.2), T(.1), 1, T(.3), T(.2), T(.1), 1;
        Vector<T> b(3);
        // Multiple active correlated coordinates require more than one sweep.
        b << 2, T(-2), T(1);
        const auto solver = make(Strategy::SequentialFromZeroSolution,
                                 tolerance, 10000U, true, false, T(1));
        using Solver = std::remove_cv_t<decltype(solver)>;
        static_assert(CyclicCoordinateDescentImplementationLike<
                      typename Solver::Implementation>);
        const auto solved = solver.solve(a, b);
        using Status = decltype(solved.status);
        require(solved.status == Status::Converged &&
                    solved.evaluation.normalizedKkt <= tolerance,
                "detailed convergence requires global optimality");
        require(solved.objectiveHistory.size() == solved.sweeps + 1,
                "history contains only completed iterates");
        for (std::size_t i = 1; i < solved.objectiveHistory.size(); ++i)
            require(solved.objectiveHistory[i] <=
                        solved.objectiveHistory[i - 1] +
                            T(32) * std::numeric_limits<T>::epsilon() *
                                (1 + std::abs(solved.objectiveHistory[i - 1])),
                    "coordinate descent increased the objective");
        require((solver.fit(a, b).x - solved.solution.x).norm() <= T(1e-5),
                "const fit/solve consistency");
        const auto warm = solver.solve(a, b, &solved);
        require(warm.warmStartAccepted && warm.sweeps == 0 &&
                    warm.status == Status::Converged,
                "matching optimal warm start was not reused");
        const Vector<T> initial = solved.solution.x;
        const auto seeded = solver.solve(a, b, &solved, &initial);
        require(!seeded.warmStartAccepted && seeded.sweeps == 0,
                "explicit seed did not override warm start");
        Vector<T> bad = Vector<T>::Zero(2);
        rejects<std::invalid_argument>(
            [&] { solver.solve(a, b, nullptr, &bad); });
        bad = initial;
        bad[0] = std::numeric_limits<T>::quiet_NaN();
        rejects<std::invalid_argument>(
            [&] { solver.solve(a, b, nullptr, &bad); });
        auto invalidWarm = solved;
        invalidWarm.solution.x[0] = std::numeric_limits<T>::quiet_NaN();
        require(!solver.solve(a, b, &invalidWarm).warmStartAccepted,
                "nonfinite warm start accepted");
        Matrix<T> changed = a;
        changed(0, 0) += T(.1);
        require(!solver.solve(changed, b, &solved).warmStartAccepted,
                "changed design reused warm state");
        const Vector<T> changedTargets = b.array() + T(.1);
        require(!solver.solve(a, changedTargets, &solved).warmStartAccepted,
                "changed targets reused warm state");
        const auto changedModel = make(Strategy::SequentialFromZeroSolution,
                                       tolerance, 10000U, false, false, T(2));
        require(!changedModel.solve(a, b, &solved).warmStartAccepted,
                "changed penalty accepted without opt-in");
        const auto allowedModel = make(Strategy::SequentialFromZeroSolution,
                                       tolerance, 10000U, false, true, T(2));
        const auto allowed = allowedModel.solve(a, b, &solved);
        require(allowed.warmStartAccepted &&
                    allowed.status == Status::Converged,
                "changed-model primal warm start failed");
        const auto limited = make(Strategy::SequentialFromZeroSolution,
                                  tolerance, 1U, true, false, T(1))
                                 .solve(a, b);
        require(limited.status == Status::SweepLimit && limited.sweeps == 1 &&
                    limited.objectiveHistory.size() == 2,
                "sweep cap must be exact and cannot imply convergence");
        const auto parallel =
            make(Strategy::Parallel, tolerance, 10000U, false, false, T(1))
                .solve(a, b);
        require(parallel.status == Status::Converged &&
                    (parallel.solution.x - solved.solution.x).norm() < T(2e-4),
                "independent parallel starts changed the unique solution");
        const Vector<T> huge =
            Vector<T>::Constant(3, std::numeric_limits<T>::max() / T(4));
        require(solver.solve(a, huge).status == Status::NumericalFailure,
                "numerical failure was hidden as convergence/work exhaustion");
        rejects<std::runtime_error>([&] { solver.fit(a, huge); });
    }

    template <class T> void families()
    {
        contract<T>([](Strategy s, T t, unsigned cap, bool history,
                       bool changed, T scale) {
            return BCRRegressor<T>({T(.3), T(.7) * scale, false, s, t, cap,
                                    T(1e-7), 1000, history, changed});
        });
        contract<T>([](Strategy s, T t, unsigned cap, bool history,
                       bool changed, T scale) {
            return LASSORegressor<T>({T(.5) * scale, false, s, t, cap, T(1e-7),
                                      1000, history, changed});
        });
        contract<T>([](Strategy s, T t, unsigned cap, bool history,
                       bool changed, T scale) {
            return ELASTICNETRegressor<T>({T(.5) * scale, T(.7), false, s, t,
                                           cap, T(1e-7), 1000, history,
                                           changed});
        });
        contract<T>([](Strategy s, T t, unsigned cap, bool history,
                       bool changed, T scale) {
            return WeightedBCRRegressor<T>(
                {Vector<T>::Constant(3, T(1) / T(3)), T(.3), T(.7) * scale,
                 false, s, t, cap, T(1e-7), 1000, history, changed});
        });
        contract<T>([](Strategy s, T t, unsigned cap, bool history,
                       bool changed, T scale) {
            typename DirectQWeightedBCRRegressor<T>::Param p;
            p.q = Vector<T>::Zero(3);
            p.delta = T(.3);
            p.beta = T(.7) * scale;
            p.strategy = s;
            p.absoluteTolerance = p.relativeTolerance = t;
            p.maximumSweeps = cap;
            p.recordHistory = history;
            p.allowChangedModelWarmStart = changed;
            return DirectQWeightedBCRRegressor<T>(p);
        });
        const Matrix<T> a = Matrix<T>::Identity(2, 2);
        const Vector<T> b = Vector<T>::Ones(2);
        CoordinateStates states(2);
        states << CoordinateState::Zero, CoordinateState::Nonzero;
        const BCRRegressor<T> bcr({T(.3), T(.7)});
        const auto restricted = bcr.solve(a, b, nullptr, nullptr, states);
        require(restricted.solution.x[0] == 0 &&
                    std::abs(restricted.solution.x[1] - T(1) / T(1.7)) <
                        T(1e-5),
                "detailed restricted BCR solve");
        require(!bcr.solve(a, b, &restricted).warmStartAccepted,
                "restriction identity was ignored");
        rejects<std::invalid_argument>([&] {
            LASSORegressor<T>({T(.5), false})
                .solve(a, b, nullptr, nullptr, states);
        });
        rejects<std::invalid_argument>([&] {
            ELASTICNETRegressor<T>({T(.5), T(.7)})
                .solve(a, b, nullptr, nullptr, states);
        });
        const auto weightedNode =
            WeightedBCRRegressor<T>({Vector<T>::Constant(2, T(.5))})
                .solve(a, b, nullptr, nullptr, states);
        require(weightedNode.solution.x[0] == 0 &&
                    weightedNode.partitionIdentity != 0,
                "weighted partition was ignored");
        Matrix<T> scaled(2, 2);
        scaled << T(1e6), T(9e5), 0, T(1e5);
        const Vector<T> target = (Vector<T>(2) << 1, 1).finished();
        const auto smallSteps =
            LASSORegressor<T>({T(.5), false,
                               Strategy::SequentialFromZeroSolution, T(1e-4),
                               1})
                .solve(scaled, target);
        require(
            smallSteps.status == CoordinateDescentStatus::SweepLimit &&
                smallSteps.evaluation.normalizedKkt > T(1e-4),
            "tiny coordinate movement was incorrectly treated as optimality");
    }

    void selection()
    {
        CoordinateDescentResult<double> usable, failure;
        usable.status = CoordinateDescentStatus::SweepLimit;
        usable.evaluation.normalizedKkt = .3;
        failure.status = CoordinateDescentStatus::NumericalFailure;
        require(detail::preferCoordinateResult(usable, failure),
                "failed ridge worker displaced a usable zero worker");
        require(!detail::preferCoordinateResult(failure, usable),
                "failed zero worker displaced a usable ridge worker");
        failure.status = CoordinateDescentStatus::Converged;
        require(detail::preferCoordinateResult(failure, usable),
                "converged worker was discarded");
    }
} // namespace
int main()
{
    try
    {
        families<float>();
        families<double>();
        selection();
        std::cout << "detailed coordinate descent contracts passed\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
