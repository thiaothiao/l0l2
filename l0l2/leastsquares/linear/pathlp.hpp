/** @file
 * @brief Worker-local two-phase simplex backend for canonical path cells.
 */
#pragma once
#include <cassert>
#include <functional>
#include <future>
#include <l0l2/leastsquares/linear/pathmodel.hpp>
#include <stop_token>
#include <vector>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Conclusive and inconclusive auxiliary LP outcomes. */
    enum class PathLPStatus
    {
        Optimal,  ///< Reduced costs certify a regime optimum within tolerance.
        Positive, ///< Early positive feasible objective.
        Infeasible,      ///< Phase-I optimum excludes primal feasibility within
                         ///< tolerance.
        Unbounded,       ///< Improving column has no finite leaving ratio.
        WorkLimit,       ///< Pivot budget exhausted.
        Cancelled,       ///< Cooperative stop requested.
        NumericalFailure ///< Nonfinite arithmetic or failed primal validation.
    };
    /** @brief Owned auxiliary LP result.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <std::floating_point Scalar> struct PathLPResult
    {
        PathLPStatus status =
            PathLPStatus::NumericalFailure; ///< Auxiliary termination reason.
        Vector<Scalar> x;       ///< Nonnegative primal variables when feasible.
        Scalar objective = 0;   ///< Maximized linear objective.
        std::size_t pivots = 0; ///< Total phase-I and phase-II pivots.
    };
    /** @brief Dense two-phase simplex for max c*x subject to A*x<=b and x>=0.
     * @details All tableau state belongs to one solve. Bland's variable
     * ordering breaks degeneracies; phase I uses a single auxiliary artificial
     * column.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <std::floating_point Scalar> struct DensePathSimplex
    {
        /** @brief Solve an inequality LP with bounded work and cancellation.
         * @param A Inequality matrix.
         * @param b Inequality upper bounds, possibly negative.
         * @param c Maximization objective coefficients.
         * @param tolerance Absolute tableau feasibility/pivot tolerance after
         * row scaling.
         * @param maximumPivots Total pivot budget.
         * @param cancellation Cooperative stop token.
         * @param firstPositive Stop phase II at a validated positive feasible
         * objective.
         * @return Primal solution, termination evidence and work counter.
         */
        PathLPResult<Scalar> solve(const Matrix<Scalar> &A,
                                   const Vector<Scalar> &b,
                                   const Vector<Scalar> &c, Scalar tolerance,
                                   std::size_t maximumPivots,
                                   std::stop_token cancellation = {},
                                   bool firstPositive = false) const
        {
            const Index m = b.size(), n = c.size();
            PathLPResult<Scalar> out;
            if (A.rows() != m || A.cols() != n || !A.allFinite() ||
                !b.allFinite() || !c.allFinite())
                return out;
            Matrix<Scalar> T = Matrix<Scalar>::Zero(m + 2, n + 2);
            std::vector<Index> basic(m), nonbasic(n + 1);
            for (Index i = 0; i < m; ++i)
            {
                const Scalar scale =
                    std::max(Scalar(1), A.row(i).cwiseAbs().maxCoeff());
                T.block(i, 0, 1, n) = A.row(i) / scale;
                T(i, n) = -1;
                T(i, n + 1) = b[i] / scale;
                basic[i] = n + i;
            }
            for (Index j = 0; j < n; ++j)
            {
                nonbasic[j] = j;
                T(m, j) = -c[j];
            }
            nonbasic[n] = -1;
            T(m + 1, n) = 1;
            auto pivot = [&](Index row, Index col) {
                assert(row >= 0 && row < m &&
                       "simplex leaving row must be a constraint row");
                assert(col >= 0 && col <= n &&
                       "simplex entering column must be a variable column");
                assert(T(row, col) != Scalar(0) &&
                       "simplex pivot selection must exclude zero pivots");
                const Scalar inv = Scalar(1) / T(row, col);
                for (Index i = 0; i < m + 2; ++i)
                    if (i != row)
                        for (Index j = 0; j < n + 2; ++j)
                            if (j != col)
                                T(i, j) -= T(row, j) * T(i, col) * inv;
                for (Index j = 0; j < n + 2; ++j)
                    if (j != col)
                        T(row, j) *= inv;
                for (Index i = 0; i < m + 2; ++i)
                    if (i != row)
                        T(i, col) *= -inv;
                T(row, col) = inv;
                std::swap(basic[row], nonbasic[col]);
                ++out.pivots;
            };
            auto iterate = [&](bool phaseOne) {
                const Index objective = phaseOne ? m + 1 : m;
                for (;;)
                {
                    if (cancellation.stop_requested())
                        return PathLPStatus::Cancelled;
                    if (!T.allFinite())
                        return PathLPStatus::NumericalFailure;
                    if (!phaseOne && firstPositive && T(m, n + 1) > tolerance)
                        return PathLPStatus::Positive;
                    Index col = -1;
                    for (Index j = 0; j <= n; ++j)
                        if ((phaseOne || nonbasic[j] != -1) &&
                            T(objective, j) < -tolerance &&
                            (col < 0 || nonbasic[j] < nonbasic[col]))
                            col = j;
                    if (col < 0)
                        return PathLPStatus::Optimal;
                    if (out.pivots >= maximumPivots)
                        return PathLPStatus::WorkLimit;
                    Index row = -1;
                    for (Index i = 0; i < m; ++i)
                        if (T(i, col) > tolerance)
                        {
                            if (row < 0)
                                row = i;
                            else
                            {
                                const Scalar l = T(i, n + 1) / T(i, col),
                                             r = T(row, n + 1) / T(row, col);
                                if (l < r - tolerance ||
                                    (std::abs(l - r) <= tolerance &&
                                     basic[i] < basic[row]))
                                    row = i;
                            }
                        }
                    if (row < 0)
                        return PathLPStatus::Unbounded;
                    pivot(row, col);
                }
            };
            Index low = 0;
            for (Index i = 1; i < m; ++i)
                if (T(i, n + 1) < T(low, n + 1))
                    low = i;
            if (m && T(low, n + 1) < -tolerance)
            {
                if (!maximumPivots)
                {
                    out.status = PathLPStatus::WorkLimit;
                    return out;
                }
                pivot(low, n);
                const auto status = iterate(true);
                if (status != PathLPStatus::Optimal)
                {
                    out.status = status;
                    return out;
                }
                if (T(m + 1, n + 1) < -tolerance)
                {
                    out.status = PathLPStatus::Infeasible;
                    return out;
                }
                if (std::abs(T(m + 1, n + 1)) > tolerance * Scalar(10))
                    return out;
                for (Index i = 0; i < m; ++i)
                    if (basic[i] == -1)
                    {
                        Index col = -1;
                        for (Index j = 0; j <= n; ++j)
                            if (nonbasic[j] != -1 &&
                                std::abs(T(i, j)) > tolerance &&
                                (col < 0 || nonbasic[j] < nonbasic[col]))
                                col = j;
                        if (col >= 0)
                        {
                            if (out.pivots >= maximumPivots)
                            {
                                out.status = PathLPStatus::WorkLimit;
                                return out;
                            }
                            pivot(i, col);
                        }
                    }
            }
            out.status = iterate(false);
            if (out.status != PathLPStatus::Optimal &&
                out.status != PathLPStatus::Positive)
                return out;
            out.x = Vector<Scalar>::Zero(n);
            for (Index i = 0; i < m; ++i)
                if (basic[i] >= 0 && basic[i] < n)
                    out.x[basic[i]] = T(i, n + 1);
            out.objective = c.dot(out.x);
            if (!out.x.allFinite() ||
                out.x.minCoeff() < -tolerance * Scalar(50) ||
                (A * out.x - b).maxCoeff() >
                    tolerance * Scalar(100) *
                        (1 + b.norm() + A.norm() * out.x.norm()))
                out.status = PathLPStatus::NumericalFailure;
            return out;
        }
    };
    /** @brief Syntactic auxiliary LP backend contract.
     * @tparam Backend Static LP implementation.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <class Backend, class Scalar>
    concept PathLPBackend =
        requires(const Backend &backend, const Matrix<Scalar> &A,
                 const Vector<Scalar> &b, const Vector<Scalar> &c,
                 Scalar tolerance, std::size_t budget, std::stop_token token) {
            {
                backend.solve(A, b, c, tolerance, budget, token, false)
            } -> std::same_as<PathLPResult<Scalar>>;
        };

    /** @brief Serial static search executor. */
    struct SerialPathExecutor
    {
        /** @brief Evaluate distinct candidate indices sequentially.
         * @param count Number of distinct candidates.
         * @param workers Requested concurrency, ignored by this serial policy.
         * @param work Candidate function, with worker-owned captures.
         * @return Results in stable index order.
         * @tparam Function Candidate callable type.
         */
        template <class Function>
        auto execute(std::size_t count, [[maybe_unused]] unsigned workers,
                     Function work) const
            -> std::vector<std::invoke_result_t<Function, std::size_t>>
        {
            std::vector<std::invoke_result_t<Function, std::size_t>> results;
            for (std::size_t i = 0; i < count; ++i)
                results.push_back(work(i));
            return results;
        }
    };
    /** @brief Parallel static executor, with a serial single-worker path. */
    struct AsyncPathExecutor
    {
        /** @brief Launch independent candidate work and join every task.
         * @param count Number of candidates, bounded by the caller's worker
         * limit.
         * @param workers Requested concurrency.
         * @param work Candidate function, with worker-owned captures.
         * @return Results in index order, independently of completion order.
         * @tparam Function Candidate callable type.
         */
        template <class Function>
        auto execute(std::size_t count, unsigned workers, Function work) const
            -> std::vector<std::invoke_result_t<Function, std::size_t>>
        {
            if (workers <= 1)
                return SerialPathExecutor{}.execute(count, workers,
                                                    std::move(work));
            std::vector<
                std::future<std::invoke_result_t<Function, std::size_t>>>
                futures;
            for (std::size_t i = 0; i < count; ++i)
                futures.push_back(std::async(std::launch::async, work, i));
            std::vector<std::invoke_result_t<Function, std::size_t>> results;
            for (auto &future : futures)
                results.push_back(future.get());
            return results;
        }
    };
    /** @brief Syntactic executor policy contract.
     * @tparam Executor Static candidate scheduler.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <class Executor, class Scalar>
    concept PathExecutor =
        requires(const Executor &executor,
                 std::function<PathLPResult<Scalar>(std::size_t)> work) {
            {
                executor.execute(std::size_t(1), 1u, work)
            } -> std::same_as<std::vector<PathLPResult<Scalar>>>;
        };

    /** @brief Complete statically constrained backend composition.
     * @tparam Scalar Floating-point coefficient type.
     * @tparam LinearAlgebra Rank-revealing factorization implementation.
     * @tparam LP Auxiliary regime/canonical-cell solver implementation.
     * @tparam Executor Serial or parallel candidate scheduler.
     */
    template <std::floating_point Scalar,
              class LinearAlgebra = EigenPathFactorization<Scalar>,
              class LP = DensePathSimplex<Scalar>,
              class Executor = AsyncPathExecutor>
        requires PathFactorization<LinearAlgebra, Scalar> &&
                 PathLPBackend<LP, Scalar> && PathExecutor<Executor, Scalar>
    struct PathStrategies
    {
        LinearAlgebra linearAlgebra; ///< Worker-local rank-revealing
                                     ///< factorization policy.
        LP regimeSolver; ///< Stateless or worker-copyable auxiliary LP backend.
        Executor searchExecutor; ///< Static candidate execution policy.
    };
    /** @brief Require both production backend contracts on a strategy bundle.
     * @tparam Strategies Static bundle type.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <class Strategies, class Scalar>
    concept PathStrategyBundle = requires(const Strategies &strategies) {
        requires PathFactorization<
            std::remove_cvref_t<decltype(strategies.linearAlgebra)>, Scalar>;
        requires PathLPBackend<
            std::remove_cvref_t<decltype(strategies.regimeSolver)>, Scalar>;
        requires PathExecutor<
            std::remove_cvref_t<decltype(strategies.searchExecutor)>, Scalar>;
    };
} // namespace l0l2::linearmodel::leastsquares
