/** @file
 * @brief Fixed-anchor, rank-aware BCR continuation using Eigen.
 */
#pragma once
#include <atomic>
#include <future>
#include <l0l2/leastsquares/utils.hpp>
#include <optional>
#include <set>
#include <vector>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Piecewise-affine BCR continuation; searches never move the
     * anchor.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> class BCRNEW
    {
      public:
        /** @brief When to stop optimizing a singular regime LP. */
        enum class StoppingMode
        {
            FirstPositive, ///< Return its first positive feasible pivot.
            RegimeOptimal  ///< Maximize continuation within this assignment.
        };
        /** @brief Selection policy within each parallel assignment batch. */
        enum class Selection
        {
            Fast,         ///< Choose the first positive completed worker.
            Deterministic ///< Choose the first positive assignment in
                          ///< enumeration order.
        };
        /** @brief Completion and explicit continuation failure states. */
        enum class Status
        {
            Complete,        ///< Requested target or full finite path reached.
            ExhaustedSearch, ///< All assignments tested without positive
                             ///< escape.
            SegmentLimit,    ///< Configured segment budget reached.
            NumericalFailure ///< Nonfinite arithmetic, numerical cycling or
                             ///< failed validation.
        };
        /** @brief Continuation parameters; validated by the solver constructor.
         */
        struct Param
        {
            /** @brief Positive ridge coefficient. */
            Scalar beta = 1;
            /** @brief Target coefficient threshold; negative requests the full
             * path. */
            Scalar delta = -1; // Negative requests the whole path.
            /** @brief Positive numerical rank, feasibility and stationarity
             * tolerance. */
            Scalar tolerance = Utils<Scalar>::epsilon;
            /** @brief Zero or ridge traversal; Strategy::Parallel is
             * unsupported. */
            Strategy strategy = Strategy::SequentialFromZeroSolution;
            /** @brief Singular LP stopping policy. */
            StoppingMode stopping = StoppingMode::RegimeOptimal;
            /** @brief Parallel batch result policy. */
            Selection selection = Selection::Deterministic;
            /** @brief Number of exhaustive workers; one selects serial
             * execution. */
            unsigned workers = 1;
            /** @brief Maximum accepted segments, including stored plateaus. */
            std::size_t maximumSegments = 10000;
            /** @brief Center inputs and reconstruct an unpenalized intercept.
             */
            bool withIntercept = false;
            /** @brief Enable simultaneous pre-pivot blocker switching before
             * enumeration. */
            bool blockingAcceleration = true;
        };
        /** @brief Owned endpoints defining one affine solution segment. */
        struct Segment
        {
            /** @brief Segment start in traversal order. */
            Solution<Scalar> begin;
            /** @brief Segment end in traversal order. */
            Solution<Scalar> end;
            /** @brief Maximum normalized BCR residual at start, midpoint and
             * end. */
            Scalar optimalityResidual = 0;
            // Linear interpolation between the two owned endpoints.
        };
        /** @brief Accepted path, last solution and search diagnostics. */
        struct Result
        {
            /** @brief Completion or failure reason. */
            Status status = Status::Complete;
            /** @brief Accepted affine segments in traversal order. */
            std::vector<Segment> segments;
            /** @brief Target solution or last accepted anchor on failure. */
            Solution<Scalar> solution;
            /** @brief Number of evaluated assignments, including fast-phase
             * revisits across anchors. */
            std::size_t assignments = 0;
            /** @brief Number of rank-deficient prescribed systems evaluated. */
            std::size_t singularAssignments = 0;
            /** @brief Cached ridge endpoint; delta is its upper plateau
             * threshold. */
            std::optional<Solution<Scalar>> ridgePlateau;
            /** @brief Cached zero endpoint; delta is its lower plateau
             * threshold. */
            std::optional<Solution<Scalar>> zeroPlateau;

            /** @brief Look up an owned solution on the stored affine path.
             * @param delta Nonnegative, finite threshold to evaluate.
             * @return Exact stored endpoint or interpolated coefficients,
             * intercept and gradient, including the cached ridge and zero
             * plateaus; nullopt for an uncomputed interior interval.
             * No additional solve is performed.
             * @throws std::invalid_argument If delta is negative or nonfinite.
             */
            std::optional<Solution<Scalar>> solutionAt(Scalar delta) const
            {
                if (!std::isfinite(delta) || delta < Scalar(0))
                    throw std::invalid_argument(
                        "invalid BCRNEW lookup threshold");
                if (solution.x.size() && delta == solution.delta)
                    return solution;
                if (ridgePlateau && delta <= ridgePlateau->delta)
                {
                    auto value = *ridgePlateau;
                    value.delta = delta;
                    return value;
                }
                if (zeroPlateau && delta >= zeroPlateau->delta)
                {
                    auto value = *zeroPlateau;
                    value.delta = delta;
                    return value;
                }
                for (const auto &segment : segments)
                {
                    if (delta == segment.begin.delta)
                        return segment.begin;
                    if (delta == segment.end.delta)
                        return segment.end;
                    const Scalar first = segment.begin.delta;
                    const Scalar last = segment.end.delta;
                    if (delta <= std::min(first, last) ||
                        delta >= std::max(first, last))
                        continue;
                    const Scalar t = (delta - first) / (last - first);
                    Solution<Scalar> value(
                        delta,
                        Vector<Scalar>((Scalar(1) - t) * segment.begin.x +
                                       t * segment.end.x),
                        Vector<Scalar>((Scalar(1) - t) * segment.begin.grad +
                                       t * segment.end.grad));
                    value.intercept =
                        (Scalar(1) - t) * segment.begin.intercept +
                        t * segment.end.intercept;
                    return value;
                }
                return std::nullopt;
            }
        };

        /** @brief Store validated continuation parameters.
         * @param param Owned parameter values to validate and copy.
         * @throws std::invalid_argument If controls, strategy or scalar
         * parameters are invalid.
         */
        explicit BCRNEW(Param param = {}) : m_Param(param)
        {
            detail::validateRidgeBeta(param.beta);
            if (!std::isfinite(param.delta) ||
                !std::isfinite(param.tolerance) || param.tolerance <= 0 ||
                !param.workers || !param.maximumSegments ||
                (param.strategy != Strategy::SequentialFromZeroSolution &&
                 param.strategy != Strategy::SequentialFromL2Solution) ||
                (param.stopping != StoppingMode::FirstPositive &&
                 param.stopping != StoppingMode::RegimeOptimal) ||
                (param.selection != Selection::Fast &&
                 param.selection != Selection::Deterministic))
                throw std::invalid_argument("invalid BCRNEW parameters");
        }

        /** @brief Fit a target threshold or construct a full path, with
         * explicit failure status.
         * @param data Finite sample-by-feature design.
         * @param targets Finite sample targets.
         * @return Owned segments, last accepted solution and search
         * diagnostics.
         */
        Result fit(const Matrix<Scalar> &data,
                   const Vector<Scalar> &targets) const
        {
            detail::validateData(data, targets);
            Matrix<Scalar> a = data;
            Vector<Scalar> b = targets;
            if (m_Param.withIntercept)
            {
                a.rowwise() -= data.colwise().mean();
                b.array() -= targets.mean();
            }
            const Matrix<Scalar> Q = a.transpose() * a;
            const Vector<Scalar> c = a.transpose() * b;
            if (!Q.allFinite() || !c.allFinite())
                throw std::overflow_error("BCRNEW normal equations overflow");
            const Index n = c.size();
            const Scalar zeroDelta = c.cwiseAbs().maxCoeff() / m_Param.beta;
            if (!std::isfinite(zeroDelta))
                throw std::overflow_error("BCRNEW threshold overflow");
            const int tau =
                m_Param.strategy == Strategy::SequentialFromZeroSolution ? 1
                                                                         : -1;
            const Scalar target = m_Param.delta < 0
                                      ? (tau == 1 ? Scalar(0) : zeroDelta)
                                      : m_Param.delta;
            Result result;
            State state;
            Vector<Scalar> x = Vector<Scalar>::Zero(n);
            Vector<Scalar> ridgeX = x;
            Scalar delta = zeroDelta;
            Scalar ridgeDelta = zeroDelta;
            // Cache both endpoint plateaus even for target or partial paths.
            if (zeroDelta > 0)
            {
                Matrix<Scalar> ridge = Q;
                ridge.diagonal().array() += m_Param.beta;
                Eigen::LDLT<Matrix<Scalar>> factor(ridge);
                if (factor.info() != Eigen::Success)
                {
                    result.status = Status::NumericalFailure;
                    return result;
                }
                ridgeX = factor.solve(c);
                if (!ridgeX.allFinite())
                {
                    result.status = Status::NumericalFailure;
                    return result;
                }
                // A full-support ridge lift uses the same signed factorization.
                // Proper subsets are rebuilt, never extracted from an inverse.
                if (tau == -1 && (ridgeX.array() != Scalar(0)).all())
                {
                    const Vector<Scalar> signs = ridgeX.unaryExpr(
                        [](Scalar v) { return Utils<Scalar>::sign(v); });
                    state.S = signs.asDiagonal() * ridge * signs.asDiagonal();
                    Matrix<Scalar> ridgeInverse =
                        factor.solve(Matrix<Scalar>::Identity(n, n));
                    state.inverse =
                        signs.asDiagonal() * ridgeInverse * signs.asDiagonal();
                }
                for (Index i = 0; i < n; ++i)
                    if (ridgeX[i] != 0)
                        ridgeDelta = std::min(ridgeDelta, std::abs(ridgeX[i]));
            }
            if (tau == -1)
            {
                x = ridgeX;
                delta = ridgeDelta;
            }
            auto solution = [&](const Vector<Scalar> &v, Scalar d) {
                Solution<Scalar> s(d, v, Vector<Scalar>(Q * v - c));
                if (m_Param.withIntercept)
                    s.intercept = (targets - data * v).mean();
                return s;
            };
            result.solution = solution(x, delta);
            if (optimality(Q, c, x, delta) > m_Param.tolerance * Scalar(100) ||
                optimality(Q, c, ridgeX, Scalar(0)) >
                    m_Param.tolerance * Scalar(100))
            {
                result.status = Status::NumericalFailure;
                return result;
            }
            result.ridgePlateau = solution(ridgeX, ridgeDelta);
            result.zeroPlateau = solution(Vector<Scalar>::Zero(n), zeroDelta);
            if (zeroDelta == 0 || tau * (delta - target) <= 0)
            {
                result.solution = solution(x, target);
                return result;
            }
            if (tau == -1 && m_Param.delta < 0 && delta > 0)
                result.segments.push_back({solution(x, 0), result.solution,
                                           optimality(Q, c, x, delta)});
            std::vector<int> old(n, tau == 1 ? 5 : 0);
            std::vector<State> workerStates(m_Param.workers);
            while (tau * (delta - target) > 0)
            {
                if (result.segments.size() == m_Param.maximumSegments)
                {
                    result.status = Status::SegmentLimit;
                    break;
                }
                const Vector<Scalar> g = Q * x - c;
                Vector<Scalar> signs(n);
                std::vector<int> regimes(n);
                std::vector<Index> boundary;
                const Scalar eps =
                    m_Param.tolerance *
                    (1 + delta + x.norm() + g.norm() / m_Param.beta);
                for (Index i = 0; i < n; ++i)
                {
                    const Scalar u = std::abs(x[i]);
                    signs[i] = u > eps ? Utils<Scalar>::sign(x[i])
                                       : (g[i] != 0 ? -Utils<Scalar>::sign(g[i])
                                                    : Scalar(1));
                    if (u > eps)
                    {
                        if (std::abs(u - delta) <= eps)
                        {
                            regimes[i] = (old[i] <= 1 ? 1 : 2);
                            boundary.push_back(i);
                        }
                        else
                            regimes[i] = u > delta ? 0 : 3;
                    }
                    else if (std::abs(std::abs(g[i]) / m_Param.beta - delta) <=
                             eps)
                    {
                        regimes[i] = (old[i] <= 4 ? 4 : 5);
                        boundary.push_back(i);
                    }
                    else
                        regimes[i] =
                            std::abs(g[i]) / m_Param.beta <= eps ? 7 : 6;
                }
                Matrix<Scalar> C = signs.asDiagonal() * Q * signs.asDiagonal();
                const Vector<Scalar> ct = signs.cwiseProduct(c);
                const Scalar bound = tau * (delta - target);
                std::set<std::vector<int>> visited;
                Candidate accepted;
                bool numericalFailure = false;
                auto test = [&](const std::vector<int> &r, State &local) {
                    return evaluate(C, ct, x.cwiseAbs(), delta, tau, bound, r,
                                    local);
                };
                // Fast phase: blockers refer to the old basic variables. Switch
                // the frozen batch simultaneously, then recheck rank and
                // feasibility.
                while (visited.insert(regimes).second)
                {
                    Candidate trial = test(regimes, state);
                    ++result.assignments;
                    numericalFailure |= trial.numericalFailure;
                    result.singularAssignments += trial.singular;
                    if (trial.step > 0)
                    {
                        accepted = std::move(trial);
                        break;
                    }
                    if (!m_Param.blockingAcceleration || trial.blockers.empty())
                        break;
                    for (Index i : trial.blockers)
                        regimes[i] = switched(regimes[i]);
                }
                if (accepted.step <= 0)
                {
                    // A vector counter avoids overflow and imposes no 64-bit
                    // limit on the number of boundary coordinates. Memory is
                    // bounded by the fast-phase visited set plus one batch per
                    // worker.
                    std::vector<bool> bits(boundary.size(), false);
                    bool more = true;
                    while (more && accepted.step <= 0)
                    {
                        std::vector<std::vector<int>> batch;
                        while (more && batch.size() < m_Param.workers)
                        {
                            auto r = regimes;
                            for (std::size_t j = 0; j < boundary.size(); ++j)
                                r[boundary[j]] = r[boundary[j]] <= 2
                                                     ? (bits[j] ? 2 : 1)
                                                     : (bits[j] ? 5 : 4);
                            if (!visited.contains(r))
                                batch.push_back(std::move(r));
                            std::size_t j = 0;
                            for (; j < bits.size() && bits[j]; ++j)
                                bits[j] = false;
                            if (j == bits.size())
                                more = false;
                            else
                                bits[j] = true;
                        }
                        if (m_Param.workers == 1)
                        {
                            for (const auto &r : batch)
                            {
                                Candidate trial = test(r, state);
                                ++result.assignments;
                                numericalFailure |= trial.numericalFailure;
                                result.singularAssignments += trial.singular;
                                if (trial.step > 0)
                                {
                                    accepted = std::move(trial);
                                    regimes = r;
                                    break;
                                }
                            }
                        }
                        else
                        {
                            std::atomic<std::size_t> winner{batch.size()};
                            std::vector<std::future<Candidate>> futures;
                            for (std::size_t j = 0; j < batch.size(); ++j)
                                futures.push_back(
                                    std::async(std::launch::async, [&, j] {
                                        auto trial =
                                            test(batch[j], workerStates[j]);
                                        if (trial.step > 0)
                                        {
                                            auto expected = batch.size();
                                            winner.compare_exchange_strong(
                                                expected, j);
                                        }
                                        return trial;
                                    }));
                            std::vector<Candidate> trials;
                            for (auto &future : futures)
                            {
                                trials.push_back(future.get());
                                ++result.assignments;
                                numericalFailure |=
                                    trials.back().numericalFailure;
                                result.singularAssignments +=
                                    trials.back().singular;
                            }
                            std::size_t chosen = winner.load();
                            if (m_Param.selection == Selection::Deterministic)
                            {
                                chosen = 0;
                                while (chosen < trials.size() &&
                                       trials[chosen].step <= 0)
                                    ++chosen;
                            }
                            if (chosen < trials.size())
                            {
                                accepted = std::move(trials[chosen]);
                                regimes = batch[chosen];
                            }
                        }
                    }
                }
                if (accepted.step <= 0)
                {
                    result.status = numericalFailure ? Status::NumericalFailure
                                                     : Status::ExhaustedSearch;
                    break;
                }
                Vector<Scalar> next = signs.cwiseProduct(accepted.u);
                const Scalar nextDelta = accepted.step == bound
                                             ? target
                                             : delta - tau * accepted.step;
                Scalar residual = 0;
                for (Scalar t : {Scalar(0), Scalar(0.5), Scalar(1)})
                    residual = std::max(
                        residual, optimality(Q, c, (1 - t) * x + t * next,
                                             (1 - t) * delta + t * nextDelta));
                if (!next.allFinite() ||
                    residual > m_Param.tolerance * Scalar(100))
                {
                    result.status = Status::NumericalFailure;
                    break;
                }
                auto end = solution(next, nextDelta);
                result.segments.push_back({result.solution, end, residual});
                result.solution = end;
                x = std::move(next);
                delta = nextDelta;
                old = regimes;
            }
            return result;
        }

      private:
        /** @brief Worker-local signed dictionary cache. */
        struct State
        {
            /** @brief Previously processed signed coefficient matrix. */
            Matrix<Scalar> S;
            /** @brief Guarded inverse, empty following a singular assignment.
             */
            Matrix<Scalar> inverse;
            /** @brief Evaluations since the last full factorization. */
            unsigned updates = 0;
        };
        /** @brief One assignment's candidate endpoint and pre-pivot blockers.
         */
        struct Candidate
        {
            /** @brief Positive parameter distance, or zero for no candidate. */
            Scalar step = 0;
            /** @brief Signed-coordinate coefficient magnitudes at the endpoint.
             */
            Vector<Scalar> u;
            /** @brief Frozen identities of zero-step blocking boundary
             * variables. */
            std::vector<Index> blockers;
            /** @brief Whether rank preprocessing was required. */
            bool singular = false;
            /** @brief Whether numerical failure prevented complete LP
             * evaluation. */
            bool numericalFailure = false;
        };
        /** @brief Exchange the two assignments at a boundary coordinate.
         * @param r Boundary regime label, one of 1, 2, 4 or 5.
         * @return Opposite boundary assignment.
         */
        static int switched(int r)
        {
            return r == 1 ? 2 : r == 2 ? 1 : r == 4 ? 5 : 4;
        }

        /** @brief Compute normalized BCR stationarity violation.
         * @param Q Gram matrix.
         * @param c Design-target correlations.
         * @param x Coefficients to validate.
         * @param delta Nonnegative BCR threshold.
         * @return Maximum stationarity violation divided by problem scale.
         */
        Scalar optimality(const Matrix<Scalar> &Q, const Vector<Scalar> &c,
                          const Vector<Scalar> &x, Scalar delta) const
        {
            const Vector<Scalar> g = Q * x - c;
            Scalar residual = 0;
            for (Index i = 0; i < x.size(); ++i)
            {
                Scalar e =
                    std::abs(x[i]) <= m_Param.tolerance
                        ? std::max(Scalar(0),
                                   std::abs(g[i]) - m_Param.beta * delta)
                        : std::abs(g[i] + m_Param.beta *
                                              Utils<Scalar>::sign(x[i]) *
                                              std::max(delta, std::abs(x[i])));
                residual = std::max(residual, e);
            }
            const Scalar scale = 1 + c.norm() + Q.norm() * x.norm() +
                                 m_Param.beta * (delta + x.norm());
            if (!g.allFinite() || !std::isfinite(scale) ||
                !std::isfinite(residual))
                return std::numeric_limits<Scalar>::infinity();
            return residual / scale;
        }

        /** @brief Solve one regime LP while preserving the input anchor.
         * @param C Signed Gram matrix.
         * @param c Signed target correlations.
         * @param anchor Immutable coefficient magnitudes at the anchor.
         * @param delta Anchor threshold.
         * @param tau Traversal sign, plus one from zero or minus one from
         * ridge.
         * @param bound Remaining positive distance to the requested target.
         * @param r Fixed coordinate regime assignments.
         * @param state Worker-local factorization and update cache.
         * @return Feasible candidate, blockers or explicit numerical failure
         * information.
         */
        Candidate evaluate(const Matrix<Scalar> &C, const Vector<Scalar> &c,
                           const Vector<Scalar> &anchor, Scalar delta, int tau,
                           Scalar bound, const std::vector<int> &r,
                           State &state) const
        {
            const Index n = c.size();
            Matrix<Scalar> S = Matrix<Scalar>::Zero(n, n);
            Vector<Scalar> a = Vector<Scalar>::Zero(n), p = anchor, D(n), q(n),
                           rhs = c;
            for (Index i = 0; i < n; ++i)
            {
                D[i] = r[i] <= 1 ? -1 : 1;
                if (r[i] <= 4)
                {
                    S.col(i) = C.col(i);
                    if (r[i] <= 1)
                        S(i, i) += m_Param.beta;
                    else
                    {
                        a[i] = -tau * m_Param.beta;
                        rhs[i] -= delta * m_Param.beta;
                    }
                }
                else
                {
                    S(i, i) = r[i] == 7 ? -2 * m_Param.beta : m_Param.beta;
                    p[i] = r[i] == 7
                               ? delta / 2
                               : (c[i] - C.row(i).dot(anchor)) / m_Param.beta;
                    if (r[i] == 7)
                    {
                        a[i] = -tau * m_Param.beta;
                        rhs[i] -= delta * m_Param.beta;
                    }
                }
            }
            q = D.cwiseProduct(Vector<Scalar>::Constant(n, delta) - p);
            const Scalar tol = m_Param.tolerance;
            Candidate out;
            if ((S * p - rhs).norm() > tol * Scalar(50) * (1 + rhs.norm()) ||
                p.minCoeff() < -tol * Scalar(50) ||
                q.minCoeff() < -tol * Scalar(50))
                return out;
            Matrix<Scalar> inverse;
            bool reused = state.S.rows() == n && state.inverse.rows() == n &&
                          state.updates < 32;
            if (reused)
            {
                inverse = state.inverse;
                for (Index i = 0; i < n; ++i)
                {
                    Vector<Scalar> v = S.col(i) - state.S.col(i);
                    if (v.squaredNorm() == 0)
                        continue;
                    Vector<Scalar> k = inverse * v;
                    Scalar rho = 1 + k[i];
                    if (std::abs(rho) <= tol)
                    {
                        reused = false;
                        break;
                    }
                    inverse -= (k * inverse.row(i) / rho).eval();
                }
                if (reused &&
                    (S * inverse - Matrix<Scalar>::Identity(n, n)).norm() >
                        tol * Scalar(50) * (1 + S.norm() * inverse.norm()))
                    reused = false;
            }
            Eigen::FullPivLU<Matrix<Scalar>> lu;
            if (!reused)
            {
                bool diagonal = true;
                for (Index i = 0; i < n && diagonal; ++i)
                    for (Index j = 0; j < n; ++j)
                        if (i != j && S(i, j) != 0)
                        {
                            diagonal = false;
                            break;
                        }
                if (diagonal && (S.diagonal().array().abs() >
                                 tol * S.diagonal().cwiseAbs().maxCoeff())
                                    .all())
                    inverse = S.diagonal().cwiseInverse().asDiagonal();
                else
                {
                    lu.compute(S);
                    lu.setThreshold(tol);
                    if (lu.rank() == n)
                        inverse = lu.inverse();
                    else
                        out.singular = true;
                }
            }
            Vector<Scalar> v;
            Matrix<Scalar> N(n, 0);
            if (out.singular)
            {
                state = State{};
                v = lu.solve(-a);
                if ((S * v + a).norm() > tol * Scalar(50) * (1 + a.norm()))
                    return out;
                N = lu.kernel();
            }
            else
            {
                state.S = S;
                state.inverse = inverse;
                state.updates = reused ? state.updates + 1 : 0;
                v = -inverse * a;
            }
            Vector<Scalar> w =
                D.cwiseProduct(Vector<Scalar>::Constant(n, -tau) - v);
            Scalar step = bound;
            if (!out.singular)
            {
                for (Index i = 0; i < n; ++i)
                {
                    if (v[i] < -tol)
                        step =
                            std::min(step, std::max(Scalar(0), p[i]) / -v[i]);
                    if (w[i] < -tol)
                        step =
                            std::min(step, std::max(Scalar(0), q[i]) / -w[i]);
                    if ((r[i] == 1 || r[i] == 2 || r[i] == 5) &&
                        q[i] <= tol * Scalar(10) && w[i] < -tol)
                        out.blockers.push_back(i);
                    if (r[i] == 4 && p[i] <= tol * Scalar(10) && v[i] < -tol)
                        out.blockers.push_back(i);
                }
                p += step * v;
            }
            else
            {
                // Rank preprocessing eliminates redundant equalities. Free
                // kernel coordinates are split into nonnegative variables. The
                // initial slack basis is the exact anchor, so no phase-I
                // relocation occurs.
                const Index k = N.cols(), vars = 1 + 2 * k, rows = 2 * n + 1;
                Matrix<Scalar> T =
                    Matrix<Scalar>::Zero(rows + 1, vars + rows + 1);
                T.block(0, 0, n, 1) = -v;
                T.block(n, 0, n, 1) = -w;
                T.block(0, 1, n, k) = -N;
                T.block(0, 1 + k, n, k) = N;
                Matrix<Scalar> DN = D.asDiagonal() * N;
                T.block(n, 1, n, k) = DN;
                T.block(n, 1 + k, n, k) = -DN;
                T(2 * n, 0) = 1;
                T.block(0, vars, rows, rows).setIdentity();
                T.block(0, vars + rows, n, 1) = p.cwiseMax(0);
                T.block(n, vars + rows, n, 1) = q.cwiseMax(0);
                T(2 * n, vars + rows) = bound;
                T(rows, 0) = -1;
                std::vector<Index> basis(rows);
                for (Index i = 0; i < rows; ++i)
                    basis[i] = vars + i;
                std::set<std::vector<Index>> bases;
                // Bland entering and leaving rules prevent exact-arithmetic
                // cycling.
                for (;;)
                {
                    if (!T.allFinite() || !bases.insert(basis).second)
                    {
                        out.numericalFailure = true;
                        return out;
                    }
                    Index enter = 0;
                    while (enter < vars + rows && T(rows, enter) >= -tol)
                        ++enter;
                    if (enter == vars + rows)
                        break;
                    Index leave = -1;
                    Scalar ratio = std::numeric_limits<Scalar>::infinity();
                    for (Index i = 0; i < rows; ++i)
                        if (T(i, enter) > tol)
                        {
                            Scalar value = T(i, vars + rows) / T(i, enter);
                            if (value < ratio - tol ||
                                (std::abs(value - ratio) <= tol &&
                                 (leave < 0 || basis[i] < basis[leave])))
                            {
                                leave = i;
                                ratio = value;
                            }
                        }
                    if (leave < 0)
                        return out;
                    T.row(leave) /= T(leave, enter);
                    for (Index i = 0; i <= rows; ++i)
                        if (i != leave)
                        {
                            Scalar f = T(i, enter);
                            T.row(i) -= f * T.row(leave);
                        }
                    basis[leave] = enter;
                    if (m_Param.stopping == StoppingMode::FirstPositive &&
                        T(rows, vars + rows) > tol)
                        break;
                }
                Vector<Scalar> z = Vector<Scalar>::Zero(vars);
                for (Index i = 0; i < rows; ++i)
                    if (basis[i] < vars)
                        z[basis[i]] = T(i, vars + rows);
                step = z[0];
                p += v * step + N * (z.segment(1, k) - z.segment(1 + k, k));
            }
            if (std::abs(step - bound) <= tol * (1 + delta) && step > 0)
                step = bound;
            if (step > 0 && std::isfinite(step))
            {
                out.step = step;
                out.u = Vector<Scalar>::Zero(n);
                for (Index i = 0; i < n; ++i)
                    if (r[i] <= 4)
                        out.u[i] = p[i];
            }
            return out;
        }
        /** @brief Owned validated parameters. */
        Param m_Param;
    };
} // namespace l0l2::linearmodel::leastsquares
