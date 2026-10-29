/** @file
 * @brief Canonical-cell relocation with independent section and outgoing LPs.
 */
#pragma once
#include <atomic>
#include <future>
#include <l0l2/leastsquares/linear/pathlp.hpp>
#include <set>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Outgoing representative and canonical-cell certificate.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <std::floating_point Scalar> struct PathCellResult
    {
        PathLPStatus status =
            PathLPStatus::Infeasible; ///< Conclusive or inconclusive cell
                                      ///< outcome.
        Vector<Scalar>
            destination; ///< Optimal point at the unchanged anchor delta.
        Vector<Scalar> endpoint; ///< Same-cell positive-progress endpoint.
        Scalar step = 0;         ///< Outgoing parameter length.
        std::vector<int> key;    ///< Canonical five-state cell identity.
        std::size_t tested = 0;  ///< Number of canonical cells tested.
        std::size_t pivots = 0;  ///< Sum of auxiliary simplex pivots.
        bool exhaustive =
            false; ///< All nonexcluded cells were conclusively tested.
    };
    /** @brief Stateless canonical-cell assembler and search policy.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <std::floating_point Scalar> struct CanonicalPathSearch
    {
        /** @brief Solve one section and outgoing LP, preserving their
         * independent representatives.
         * @param Q Gram matrix of centered/original design.
         * @param c Target correlations.
         * @param coefficients Fixed model coefficients.
         * @param beta Construction ridge.
         * @param extraRidge Additional fixed ridge.
         * @param delta Current section threshold.
         * @param tau Traversal sign.
         * @param bound Remaining parameter distance.
         * @param key Five-state cell coordinates: zero, small +/-, large +/-.
         * @param backend Worker-owned auxiliary LP solver.
         * @param tolerance Numerical tolerance.
         * @param pivots Per-LP pivot limit.
         * @param token Cooperative cancellation token.
         * @return Section destination and outgoing certificate when positive.
         * @tparam Backend Static auxiliary LP backend.
         */
        template <class Backend>
            requires PathLPBackend<Backend, Scalar>
        PathCellResult<Scalar>
        cell(const Matrix<Scalar> &Q, const Vector<Scalar> &c,
             const PathCoefficients<Scalar> &coefficients, Scalar beta,
             Scalar extraRidge, Scalar delta, int tau, Scalar bound,
             const std::vector<int> &key, Backend backend, Scalar tolerance,
             std::size_t pivots, std::stop_token token) const
        {
            const Index n = c.size();
            Vector<Scalar> signs = Vector<Scalar>::Ones(n);
            for (Index i = 0; i < n; ++i)
                if (key[i] == 2 || key[i] == 4)
                    signs[i] = -1;
            const Matrix<Scalar> C =
                signs.asDiagonal() * Q * signs.asDiagonal();
            const Vector<Scalar> ct = signs.cwiseProduct(c);
            std::vector<Vector<Scalar>> rows;
            std::vector<Scalar> bounds;
            auto inequality = [&](const Vector<Scalar> &row, Scalar rhs) {
                rows.push_back(row);
                bounds.push_back(rhs);
            };
            auto equality = [&](const Vector<Scalar> &row, Scalar rhs) {
                inequality(row, rhs);
                inequality(-row, -rhs);
            };
            for (Index i = 0; i < n; ++i)
            {
                Vector<Scalar> row = Vector<Scalar>::Zero(n + 1);
                if (key[i] == 0)
                {
                    row[i] = 1;
                    inequality(row, 0);
                    row.head(n) = C.row(i).transpose();
                    row[n] = tau * coefficients.a[i];
                    inequality(row, ct[i] + coefficients.a[i] * delta);
                    row.head(n) = -C.row(i).transpose();
                    inequality(row, -ct[i] + coefficients.a[i] * delta);
                }
                else
                {
                    row.head(n) = C.row(i).transpose();
                    if (key[i] <= 2)
                    {
                        row[i] += extraRidge - coefficients.q[i];
                        row[n] = -tau * coefficients.a[i];
                        equality(row, ct[i] - coefficients.a[i] * delta);
                        row.setZero();
                        row[i] = 1;
                        row[n] = tau * coefficients.h[i];
                        inequality(row, coefficients.h[i] * delta);
                    }
                    else
                    {
                        row[i] += beta + extraRidge;
                        equality(row, ct[i]);
                        row.setZero();
                        row[i] = -1;
                        row[n] = -tau * coefficients.h[i];
                        inequality(row, -coefficients.h[i] * delta);
                    }
                }
            }
            Vector<Scalar> limit = Vector<Scalar>::Zero(n + 1);
            limit[n] = 1;
            inequality(limit, bound);
            Matrix<Scalar> A(rows.size(), n + 1);
            Vector<Scalar> b(bounds.size());
            for (Index i = 0; i < A.rows(); ++i)
            {
                A.row(i) = rows[i].transpose();
                b[i] = bounds[i];
            }
            Vector<Scalar> objective = Vector<Scalar>::Zero(n + 1);
            objective[n] = 1;
            auto endpoint =
                backend.solve(A, b, objective, tolerance, pivots, token, false);
            PathCellResult<Scalar> out;
            out.key = key;
            out.tested = 1;
            out.pivots = endpoint.pivots;
            out.status = endpoint.status;
            if (endpoint.status != PathLPStatus::Optimal)
                return out;
            if (endpoint.x[n] <= tolerance * (1 + delta))
                return out;
            // The section and endpoint are independent copies of the same
            // cell. This implements the two-point LP without freezing signs
            // from the incoming anchor or relocating it during preprocessing.
            b[b.size() - 1] = 0;
            objective.setZero();
            auto section =
                backend.solve(A, b, objective, tolerance, pivots, token, false);
            out.pivots += section.pivots;
            out.status = section.status;
            if (section.status != PathLPStatus::Optimal)
                return out;
            out.destination = signs.cwiseProduct(section.x.head(n));
            out.endpoint = signs.cwiseProduct(endpoint.x.head(n));
            out.step = endpoint.x[n];
            return out;
        }

        /** @brief Enumerate independent cells serially or with worker-local
         * solver copies.
         * @param Q Gram matrix.
         * @param c Target correlations.
         * @param coefficients Fixed model coefficients.
         * @param beta Construction ridge.
         * @param extraRidge Additional ridge.
         * @param delta Frozen section parameter.
         * @param tau Traversal sign.
         * @param bound Remaining parameter distance.
         * @param backend Copyable auxiliary LP backend.
         * @param tolerance Numerical tolerance.
         * @param maximumCells Canonical candidate budget.
         * @param maximumPivots Per-LP pivot budget.
         * @param workers Maximum simultaneously evaluated cells.
         * @param deterministic Select in enumeration order rather than
         * completion order.
         * @param token Cooperative cancellation token.
         * @param excluded Cells already optimized to their directional extreme.
         * @param executor Static serial or parallel scheduler.
         * @return Validated LP candidate or honest partial/inconclusive
         * outcome.
         * @tparam Backend Static auxiliary LP backend.
         * @tparam Executor Static candidate scheduler.
         */
        template <class Backend, class Executor = AsyncPathExecutor>
            requires PathLPBackend<Backend, Scalar> &&
                     PathExecutor<Executor, Scalar>
        PathCellResult<Scalar>
        search(const Matrix<Scalar> &Q, const Vector<Scalar> &c,
               const PathCoefficients<Scalar> &coefficients, Scalar beta,
               Scalar extraRidge, Scalar delta, int tau, Scalar bound,
               Backend backend, Scalar tolerance, std::size_t maximumCells,
               std::size_t maximumPivots, unsigned workers, bool deterministic,
               std::stop_token token,
               const std::set<std::vector<int>> &excluded = {},
               Executor executor = {}) const
        {
            PathCellResult<Scalar> total;
            std::vector<int> key(c.size(), 0);
            bool more = true;
            bool unresolved = false;
            while (more)
            {
                if (token.stop_requested())
                {
                    total.status = PathLPStatus::Cancelled;
                    return total;
                }
                std::vector<std::vector<int>> batch;
                while (more && batch.size() < workers &&
                       total.tested + batch.size() < maximumCells)
                {
                    if (!excluded.contains(key))
                        batch.push_back(key);
                    std::size_t i = 0;
                    for (; i < key.size() && key[i] == 4; ++i)
                        key[i] = 0;
                    if (i == key.size())
                        more = false;
                    else
                        ++key[i];
                }
                if (batch.empty() && more)
                {
                    total.status = PathLPStatus::WorkLimit;
                    return total;
                }
                std::atomic<std::size_t> winner{batch.size()};
                std::stop_source batchStop;
                std::stop_callback propagate(token,
                                             [&] { batchStop.request_stop(); });
                auto evaluate = [&](std::size_t i) {
                    auto result =
                        cell(Q, c, coefficients, beta, extraRidge, delta, tau,
                             bound, batch[i], backend, tolerance, maximumPivots,
                             batchStop.get_token());
                    if (result.step > 0)
                    {
                        auto expected = batch.size();
                        const bool selected =
                            winner.compare_exchange_strong(expected, i);
                        if (selected && !deterministic)
                            batchStop.request_stop();
                    }
                    return result;
                };
                auto results =
                    executor.execute(batch.size(), workers, evaluate);
                for (const auto &result : results)
                {
                    ++total.tested;
                    total.pivots += result.pivots;
                }
                std::size_t chosen = winner.load();
                if (deterministic)
                {
                    chosen = 0;
                    for (; chosen < results.size(); ++chosen)
                    {
                        if (results[chosen].status != PathLPStatus::Optimal &&
                            results[chosen].status != PathLPStatus::Infeasible)
                        {
                            total.status = results[chosen].status;
                            return total;
                        }
                        if (results[chosen].step > 0)
                            break;
                    }
                }
                if (chosen < results.size())
                {
                    auto result = std::move(results[chosen]);
                    result.tested = total.tested;
                    result.pivots = total.pivots;
                    return result;
                }
                for (const auto &result : results)
                    unresolved |= result.status != PathLPStatus::Optimal &&
                                  result.status != PathLPStatus::Infeasible;
            }
            total.exhaustive = !unresolved;
            total.status = unresolved ? PathLPStatus::NumericalFailure
                                      : PathLPStatus::Infeasible;
            return total;
        }
    };
} // namespace l0l2::linearmodel::leastsquares
