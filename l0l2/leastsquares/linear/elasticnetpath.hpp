/** @file
 * @brief Fixed-ridge Elastic Net continuation in the L1 coefficient gamma.
 */
#pragma once
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <l0l2/leastsquares/l2regressor/solver.hpp>
#include <l0l2/leastsquares/linear/pathcardinality.hpp>
#include <l0l2/leastsquares/linear/pathlp.hpp>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Numerical Elastic Net diagnostics; gaps are not rigorous
     * certificates.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <std::floating_point Scalar> struct ElasticNetPathEvaluation
    {
        Scalar loss = 0;        ///< Unregularized squared-residual loss.
        Scalar primal = 0;      ///< Loss + betaPrime*||x||^2 + gamma*||x||_1.
        Scalar dual = 0;        ///< Numerical Fenchel dual value.
        Scalar gap = 0;         ///< Signed numerical primal-minus-dual gap.
        Scalar kktResidual = 0; ///< Absolute half-gradient KKT violation.
        Scalar normalizedKkt =
            0; ///< KKT violation divided by its problem scale.
    };

    /** @brief Owned Elastic Net point, with an explicit gamma parameter.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <std::floating_point Scalar> struct ElasticNetPathPoint
    {
        Scalar gamma =
            0; ///< Nonnegative L1 coefficient, with no loss normalization.
        Vector<Scalar> x;        ///< Coefficients, excluding the intercept.
        Scalar intercept = 0;    ///< Unpenalized fitted intercept.
        Vector<Scalar> gradient; ///< A^T(A*x+intercept-b)+betaPrime*x.
        ElasticNetPathEvaluation<Scalar>
            evaluation; ///< Original-model diagnostics.
    };

    namespace detail
    {
        /** @brief Reconstruct numerical point diagnostics from product
         * geometry.
         * @param point Owned point with coefficients and regularized
         * half-gradient.
         * @param loss Raw squared-residual loss.
         * @param beta Fixed positive ridge.
         * @param cInfinity Infinity norm of the centered A^T*b.
         * @return Original objective, numerical dual gap and exact-zero KKT
         * residual.
         * @tparam Scalar Floating-point coefficient type.
         */
        template <std::floating_point Scalar>
        ElasticNetPathEvaluation<Scalar>
        elasticNetPathEvaluation(const ElasticNetPathPoint<Scalar> &point,
                                 Scalar loss, Scalar beta, Scalar cInfinity)
        {
            ElasticNetPathEvaluation<Scalar> out;
            out.loss = loss;
            const Scalar squared = point.x.squaredNorm();
            const Scalar l1 = point.x.template lpNorm<1>();
            out.primal = loss + beta * squared + point.gamma * l1;
            Scalar conjugate = 0, scale = 1 + cInfinity + point.gamma / 2;
            for (Index i = 0; i < point.x.size(); ++i)
            {
                const Scalar g = point.gradient[i], x = point.x[i];
                const Scalar violation =
                    x == 0 ? std::max(Scalar(0), std::abs(g) - point.gamma / 2)
                           : std::abs(g + std::copysign(point.gamma / 2, x));
                out.kktResidual = std::max(out.kktResidual, violation);
                scale = std::max(scale,
                                 1 + cInfinity + point.gamma / 2 + std::abs(g));
                const Scalar soft = std::max(
                    Scalar(0), std::abs(2 * (beta * x - g)) - point.gamma);
                // Divide before squaring to avoid an unnecessary soft^2
                // overflow.
                conjugate += (soft / (2 * std::sqrt(beta))) *
                             (soft / (2 * std::sqrt(beta)));
            }
            out.normalizedKkt = out.kktResidual / scale;
            out.gap = beta * squared + point.gamma * l1 + conjugate +
                      2 * point.x.dot(point.gradient) - 2 * beta * squared;
            out.dual = out.primal - out.gap;
            return out;
        }
    } // namespace detail

    /** @brief Piecewise-affine Elastic Net path for fixed betaPrime>0.
     * @tparam Scalar Floating-point coefficient type.
     * @tparam Executor Existing static path batch execution policy.
     */
    template <std::floating_point Scalar, class Executor = AsyncPathExecutor>
        requires PathExecutor<Executor, Scalar>
    class ElasticNetPath
    {
      public:
        using Point =
            ElasticNetPathPoint<Scalar>; ///< Owned gamma solution type.
        using Evaluation =
            ElasticNetPathEvaluation<Scalar>; ///< Numerical diagnostics.
        /** @brief Stopping within one signed regime LP. */
        enum class StoppingMode
        {
            FirstPositive, ///< Return a feasible positive regime step.
            RegimeOptimal  ///< Maximize progress in the chosen signed regime.
        };
        /** @brief Positive candidate selection within a fallback batch. */
        enum class Selection
        {
            Fast, ///< First validated completion in a joined bounded batch.
            Deterministic ///< Earliest qualifying unvisited enumeration rank.
        };
        /** @brief Completion, budget and numerical outcomes. */
        enum class Status
        {
            Complete,        ///< Requested target or full finite path reached.
            ExhaustedSearch, ///< All compatible assignments conclusively
                             ///< tested.
            SearchInconclusive, ///< Rank/anchor decisions prevent exhaustion.
            NumericalFailure,   ///< Nonfinite arithmetic or failed path
                                ///< validation.
            SegmentLimit,       ///< Accepted segment budget reached.
            WorkLimit,          ///< Per-anchor assignment budget reached.
            Cancelled           ///< Cooperative cancellation requested.
        };
        /** @brief Validated continuation controls; betaPrime remains fixed. */
        struct Param
        {
            Scalar betaPrime =
                1; ///< Finite strictly positive squared-L2 coefficient.
            Scalar gamma =
                -1; ///< Negative requests a full path; otherwise a target.
            Scalar tolerance =
                Utils<Scalar>::epsilon; ///< Scaled KKT/feasibility tolerance.
            Strategy strategy =
                Strategy::SequentialFromZeroSolution; ///< Endpoint start.
            StoppingMode stopping =
                StoppingMode::RegimeOptimal; ///< Analytic LP stopping.
            Selection selection =
                Selection::Deterministic; ///< Batch selection policy.
            bool withIntercept =
                false; ///< Eliminate and recover an unpenalized intercept.
            bool avoidGram = true; ///< Omit the full feature Gram; active
                                   ///< blocks remain dense.
            bool reuseFactors =
                true; ///< Guarded active Cholesky updates and reuse.
            bool blockingAcceleration =
                true; ///< Try simultaneous switches before enumeration.
            unsigned workers = 1; ///< Maximum concurrent fallback candidates.
            std::size_t maximumSegments =
                10000; ///< Accepted finite segment budget.
            std::size_t maximumAssignments =
                1000000; ///< Per-anchor candidate budget.
            std::size_t maximumFactorUpdates =
                32; ///< Updates before a cold refactorization.
            std::stop_token
                cancellation; ///< Optional cooperative stop request.
        };
        /** @brief Owned affine segment in traversal or increasing-gamma order.
         */
        struct Segment
        {
            Point begin;             ///< First endpoint.
            Point end;               ///< Last endpoint.
            std::vector<int> regime; ///< Inactive 0 or active sign +/-1.
            Scalar lossLinear =
                0; ///< Linear loss coefficient in the endpoint fraction.
            Scalar lossQuadratic =
                0; ///< Quadratic loss coefficient in that fraction.
            Scalar optimalityResidual =
                0; ///< Worst normalized endpoint/midpoint KKT residual.
            std::vector<Index>
                blockers; ///< Pre-switch blocked original coordinate indices.
            bool blockersAtBegin =
                false; ///< Canonical reversal moves blockers to begin.
        };
        /** @brief Stored coverage, endpoint caches and numerical work counters.
         */
        struct Result
        {
            Status status = Status::Complete; ///< Completion or failure reason.
            std::string
                message; ///< Numerical/search failure context, when available.
            std::vector<Segment>
                segments; ///< Accepted traversal-order segments.
            std::vector<Segment>
                curve; ///< Canonical increasing-gamma coverage.
            std::optional<Point>
                solution; ///< Target or last verified accepted anchor.
            std::optional<Point>
                ridge; ///< Ridge point at gamma zero, when verified.
            std::optional<Point> zero; ///< Analytic zero-tail representative.
            Scalar gammaZero = 0; ///< First gamma admitting the zero solution.
            Scalar betaPrime = 1; ///< Fixed objective ridge coefficient.
            Scalar cInfinity =
                0; ///< Centered A^T*b scale used for diagnostics.
            bool fullPath =
                false; ///< Finite ridge-to-zero interval is connected.
            std::size_t assignments = 0; ///< Candidate regime solves.
            std::size_t factorizations =
                0; ///< Ridge, cold active and QR factorizations.
            std::size_t updates =
                0; ///< Successful local active-factor updates.
            std::size_t factorReuses =
                0; ///< Unchanged active-factor reuse count.
            std::size_t rankFallbacks =
                0; ///< Augmented rank-revealing QR attempts.
            std::size_t boundarySearches =
                0; ///< Exhaustive fallback invocations.

            /** @brief Group stored gamma coverage by coefficient cardinality
             * and raw/regularized loss, without running an optimization.
             * @param data Original or held-out evaluation design with matching
             * columns; stored intercepts are applied unchanged.
             * @param targets Matching evaluation response.
             * @param zeroTolerance Nonnegative absolute support threshold;
             * abs(x_i)>zeroTolerance counts as nonzero.
             * @return Owned slices and loss infimum/supremum records keyed by
             * found cardinality. Shared delta fields store gamma. Open-end
             * limits have no attaining solution. Includes known ridge at zero
             * and the analytic zero tail, without bridging uncomputed gaps.
             * Regularized records use betaPrime and an unpenalized intercept.
             */
            std::map<Index, PathCardinalityGroup<Scalar>>
            solutionsByCardinality(const Matrix<Scalar> &data,
                                   const Vector<Scalar> &targets,
                                   Scalar zeroTolerance = 0) const
            {
                detail::PathCardinalityCollector<Scalar> collector(
                    data, targets, zeroTolerance, betaPrime);
                using Piece = PathCardinalitySegment<Scalar>;
                const auto convert = [](const Point &point) {
                    Solution<Scalar> value(point.gamma, point.x);
                    value.intercept = point.intercept;
                    return value;
                };
                const auto &sources = curve.empty() ? segments : curve;
                for (std::size_t i = 0; i < sources.size(); ++i)
                {
                    Piece piece;
                    piece.begin = convert(sources[i].begin);
                    piece.end = convert(sources[i].end);
                    piece.sourceSegment = i;
                    piece.sourceInCurve = !curve.empty();
                    collector.add(std::move(piece));
                }
                if (ridge)
                {
                    Piece piece;
                    piece.begin = piece.end = convert(*ridge);
                    piece.analytic = true;
                    collector.add(std::move(piece));
                }
                if (zero)
                {
                    Piece piece;
                    piece.begin = piece.end = convert(*zero);
                    piece.begin.delta = piece.end.delta = gammaZero;
                    piece.deltaLower = gammaZero;
                    piece.deltaUpper = std::numeric_limits<Scalar>::infinity();
                    piece.analytic = true;
                    collector.add(std::move(piece));
                }
                if (sources.empty() && solution &&
                    !(ridge && solution->gamma == 0) &&
                    !(zero && solution->gamma >= gammaZero))
                {
                    Piece piece;
                    piece.begin = piece.end = convert(*solution);
                    collector.add(std::move(piece));
                }
                return collector.finish();
            }

            /** @brief Query stored coverage without computing a path or point
             * solve.
             * @param gamma Finite nonnegative L1 coefficient.
             * @return Owned point, including known analytic endpoints; nullopt
             * in gaps.
             */
            std::optional<Point> solutionAtGamma(Scalar gamma) const
            {
                if (!std::isfinite(gamma) || gamma < 0)
                    throw std::invalid_argument("Elastic Net query gamma must "
                                                "be finite and nonnegative");
                if (zero && gamma >= gammaZero)
                {
                    auto point = *zero;
                    point.gamma = gamma;
                    point.evaluation = detail::elasticNetPathEvaluation(
                        point, point.evaluation.loss, betaPrime, cInfinity);
                    return point;
                }
                if (gamma == 0 && ridge)
                    return ridge;
                if (solution && solution->gamma == gamma)
                    return solution;
                const auto &source = curve.empty() ? segments : curve;
                for (const auto &segment : source)
                {
                    const Scalar a = segment.begin.gamma, b = segment.end.gamma;
                    if (gamma < std::min(a, b) || gamma > std::max(a, b))
                        continue;
                    if (gamma == a)
                        return segment.begin;
                    if (gamma == b)
                        return segment.end;
                    if (a == b)
                        continue;
                    const Scalar fraction = (gamma - a) / (b - a);
                    Point point;
                    point.gamma = gamma;
                    point.x = (1 - fraction) * segment.begin.x +
                              fraction * segment.end.x;
                    point.gradient = (1 - fraction) * segment.begin.gradient +
                                     fraction * segment.end.gradient;
                    point.intercept = (1 - fraction) * segment.begin.intercept +
                                      fraction * segment.end.intercept;
                    const Scalar loss =
                        segment.begin.evaluation.loss +
                        fraction * (segment.lossLinear +
                                    fraction * segment.lossQuadratic);
                    point.evaluation = detail::elasticNetPathEvaluation(
                        point, loss, betaPrime, cInfinity);
                    return point;
                }
                return std::nullopt;
            }
        };

        /** @brief Own and validate fixed-model configuration and executor.
         * @param param Finite controls; betaPrime must be strictly positive.
         * @param executor Existing statically dispatched batch scheduler.
         */
        explicit ElasticNetPath(Param param = {}, Executor executor = {})
            : param_(std::move(param)), executor_(std::move(executor))
        {
            if (!std::isfinite(param_.betaPrime) || param_.betaPrime <= 0 ||
                !std::isfinite(param_.gamma) ||
                !std::isfinite(param_.tolerance) || param_.tolerance <= 0 ||
                !param_.workers || !param_.maximumAssignments ||
                !param_.maximumSegments || !param_.maximumFactorUpdates ||
                (param_.strategy != Strategy::SequentialFromZeroSolution &&
                 param_.strategy != Strategy::SequentialFromL2Solution) ||
                (param_.stopping != StoppingMode::FirstPositive &&
                 param_.stopping != StoppingMode::RegimeOptimal) ||
                (param_.selection != Selection::Fast &&
                 param_.selection != Selection::Deterministic))
                throw std::invalid_argument("invalid ElasticNetPath controls "
                                            "(betaPrime must be positive)");
        }

        /** @brief Compute a full path or the configured target in gamma.
         * @param data Finite nonempty design; borrowed only for this call.
         * @param targets Finite response matching the design rows.
         * @return Owned accepted coverage and explicit completion/failure
         * status.
         */
        Result fit(const Matrix<Scalar> &data,
                   const Vector<Scalar> &targets) const
        {
            return compute(data, targets, param_.gamma);
        }

        /** @brief Compute continuation only as far as a requested gamma.
         * @param data Finite nonempty design.
         * @param targets Matching finite response.
         * @param gamma Finite nonnegative target, including analytic endpoints.
         * @return Target/partial result; distinct from stored-path lookup.
         */
        Result fitAt(const Matrix<Scalar> &data, const Vector<Scalar> &targets,
                     Scalar gamma) const
        {
            if (!std::isfinite(gamma) || gamma < 0)
                throw std::invalid_argument(
                    "Elastic Net target gamma must be finite and nonnegative");
            return compute(data, targets, gamma);
        }

      private:
        Param param_;       ///< Immutable per-call controls.
        Executor executor_; ///< Stateless or call-copyable execution strategy.

        /** @brief Borrowed design and optional owned feature Gram. */
        struct Geometry
        {
            const Matrix<Scalar> &data; ///< Borrowed original design.
            Vector<Scalar> means;       ///< Feature centering means.
            Vector<Scalar> response;    ///< Centered target buffer.
            Vector<Scalar> c;           ///< Centered A^T*b correlations.
            Scalar targetMean = 0;      ///< Intercept target mean.
            Scalar beta = 1;            ///< Fixed positive ridge.
            Matrix<Scalar> gram;        ///< Optional full feature Hessian.
            /** @brief Prepare implicit centering and optional Gram geometry.
             * @param a Original finite design.
             * @param b Original finite response.
             * @param p Validated solver controls.
             */
            Geometry(const Matrix<Scalar> &a, const Vector<Scalar> &b,
                     const Param &p)
                : data(a), means(Vector<Scalar>::Zero(a.cols())), response(b),
                  beta(p.betaPrime)
            {
                if (p.withIntercept)
                {
                    means = a.colwise().mean().transpose();
                    targetMean = b.mean();
                    response.array() -= targetMean;
                }
                c = transpose(response);
                if (!p.avoidGram)
                {
                    gram = a.transpose() * a;
                    gram.noalias() -=
                        Scalar(a.rows()) * means * means.transpose();
                    gram.diagonal().array() += beta;
                }
                if (!c.allFinite() || !response.allFinite() ||
                    !gram.allFinite())
                    throw std::overflow_error("nonfinite Elastic Net geometry");
            }
            /** @brief Apply the implicitly centered design.
             * @param x Feature vector.
             * @return Centered sample-space product.
             */
            Vector<Scalar> product(const Vector<Scalar> &x) const
            {
                Vector<Scalar> value = data * x;
                value.array() -= means.dot(x);
                return value;
            }
            /** @brief Apply the transpose of the centered design.
             * @param u Sample-space vector.
             * @return Feature product.
             */
            Vector<Scalar> transpose(const Vector<Scalar> &u) const
            {
                Vector<Scalar> value = data.transpose() * u;
                value.noalias() -= means * u.sum();
                return value;
            }
            /** @brief Obtain one original active-Hessian entry.
             * @param i First feature index.
             * @param j Second feature index.
             * @return Centered column inner product plus diagonal ridge.
             */
            Scalar entry(Index i, Index j) const
            {
                return gram.size()
                           ? gram(i, j)
                           : data.col(i).dot(data.col(j)) -
                                 Scalar(data.rows()) * means[i] * means[j] +
                                 (i == j ? beta : Scalar(0));
            }
            /** @brief Evaluate a point through original product geometry.
             * @param x Coefficients to own.
             * @param gamma Actual L1 parameter.
             * @return Point with loss, intercept, half-gradient and
             * diagnostics.
             */
            Point point(Vector<Scalar> x, Scalar gamma) const
            {
                Point out;
                out.gamma = gamma;
                out.x = std::move(x);
                out.intercept = targetMean - means.dot(out.x);
                const Vector<Scalar> residual = product(out.x) - response;
                out.gradient = transpose(residual) + beta * out.x;
                out.evaluation = detail::elasticNetPathEvaluation(
                    out, residual.squaredNorm(), beta,
                    c.template lpNorm<Eigen::Infinity>());
                return out;
            }
        };

        /** @brief Worker-owned active Cholesky state and work counters. */
        struct Workspace
        {
            std::vector<Index> active;      ///< Ordered factor coordinates.
            Matrix<Scalar> matrix;          ///< Original active block.
            Matrix<Scalar> lower;           ///< Owned Cholesky factor.
            std::size_t factorizations = 0; ///< Cold numerical factorizations.
            std::size_t updates = 0;        ///< Local active-factor updates.
            std::size_t reuses = 0;         ///< Unchanged factor reuse count.
            std::size_t fallbacks = 0;      ///< Augmented QR attempts.
            std::size_t chain = 0; ///< Current guarded update-chain length.
            /** @brief Cold-factor an already assembled original block.
             * @return Whether Cholesky succeeded with finite positive pivots.
             */
            bool cold()
            {
                ++factorizations;
                chain = 0;
                Eigen::LLT<Matrix<Scalar>> factor(matrix);
                if (factor.info() != Eigen::Success)
                {
                    lower.resize(0, 0);
                    return false;
                }
                lower = factor.matrixL();
                return lower.allFinite() &&
                       (lower.diagonal().array() > 0).all();
            }
            /** @brief Remove a factor coordinate using orthogonal row
             * rotations.
             * @param index Position in the current active ordering.
             */
            void erase(Index index)
            {
                const Index n = Index(active.size());
                assert(index >= 0 && index < n &&
                       "active Cholesky deletion index is valid");
                Matrix<Scalar> r = lower.transpose(), cut(n, n - 1),
                               block(n - 1, n - 1);
                for (Index i = 0, ii = 0; i < n; ++i)
                {
                    if (i == index)
                        continue;
                    for (Index j = 0, jj = 0; j < n; ++j)
                        if (j != index)
                            block(ii, jj++) = matrix(i, j);
                    ++ii;
                }
                if (index)
                    cut.leftCols(index) = r.leftCols(index);
                if (index < n - 1)
                    cut.rightCols(n - index - 1) = r.rightCols(n - index - 1);
                for (Index k = index; k < n - 1; ++k)
                {
                    const Scalar radius = std::hypot(cut(k, k), cut(k + 1, k));
                    if (radius == 0)
                        continue;
                    const Scalar cosine = cut(k, k) / radius,
                                 sine = cut(k + 1, k) / radius;
                    for (Index j = k; j < n - 1; ++j)
                    {
                        const Scalar a = cut(k, j), b = cut(k + 1, j);
                        cut(k, j) = cosine * a + sine * b;
                        cut(k + 1, j) = -sine * a + cosine * b;
                    }
                }
                lower = cut.topRows(n - 1).transpose();
                matrix = std::move(block);
                active.erase(active.begin() + index);
                ++updates;
                ++chain;
            }
            /** @brief Prepare a reusable or locally updated active factor.
             * @param labels Proposed signed coordinate states.
             * @param geometry Immutable original geometry.
             * @param p Validated reuse controls.
             * @return Whether a usable Cholesky factor is present.
             */
            bool prepare(const std::vector<int> &labels,
                         const Geometry &geometry, const Param &p)
            {
                std::vector<Index> desired;
                for (Index i = 0; i < Index(labels.size()); ++i)
                    if (labels[i])
                        desired.push_back(i);
                if (p.reuseFactors && lower.rows() == Index(active.size()) &&
                    !active.empty() && active.size() == desired.size() &&
                    std::all_of(active.begin(), active.end(),
                                [&](Index i) { return labels[i] != 0; }))
                {
                    ++reuses;
                    return true;
                }
                const std::size_t retained = std::count_if(
                    active.begin(), active.end(),
                    [&](Index index) { return labels[index] != 0; });
                const std::size_t changes =
                    (active.size() - retained) + (desired.size() - retained);
                bool update =
                    p.reuseFactors && lower.rows() == Index(active.size()) &&
                    !active.empty() && chain < p.maximumFactorUpdates &&
                    changes <= p.maximumFactorUpdates - chain;
                if (update)
                {
                    for (Index i = Index(active.size()); i-- > 0;)
                        if (!labels[active[i]])
                            erase(i);
                    for (Index index : desired)
                    {
                        if (std::find(active.begin(), active.end(), index) !=
                            active.end())
                            continue;
                        const Index n = Index(active.size());
                        Vector<Scalar> cross(n);
                        for (Index k = 0; k < n; ++k)
                            cross[k] = geometry.entry(active[k], index);
                        Vector<Scalar> solved =
                            lower.template triangularView<Eigen::Lower>().solve(
                                cross);
                        const Scalar diagonal = geometry.entry(index, index);
                        const Scalar pivot = diagonal - solved.squaredNorm();
                        if (!std::isfinite(pivot) ||
                            pivot <=
                                Scalar(16) *
                                    std::numeric_limits<Scalar>::epsilon() *
                                    std::abs(diagonal))
                        {
                            update = false;
                            break;
                        }
                        matrix.conservativeResize(n + 1, n + 1);
                        lower.conservativeResize(n + 1, n + 1);
                        if (n)
                        {
                            matrix.topRightCorner(n, 1) = cross;
                            matrix.bottomLeftCorner(1, n) = cross.transpose();
                            lower.topRightCorner(n, 1).setZero();
                            lower.bottomLeftCorner(1, n) = solved.transpose();
                        }
                        matrix(n, n) = diagonal;
                        lower(n, n) = std::sqrt(pivot);
                        active.push_back(index);
                        ++updates;
                        ++chain;
                    }
                    if (update && lower.allFinite())
                        return true;
                }
                active = std::move(desired);
                const Index n = Index(active.size());
                matrix.resize(n, n);
                for (Index i = 0; i < n; ++i)
                    for (Index j = 0; j <= i; ++j)
                        matrix(i, j) = matrix(j, i) =
                            geometry.entry(active[i], active[j]);
                if (!n)
                {
                    lower.resize(0, 0);
                    return true;
                }
                return cold();
            }
        };

        /** @brief One independent signed-regime advance result. */
        struct Candidate
        {
            bool positive = false; ///< Validated positive progress.
            bool inconclusive =
                false;              ///< Unresolved feasibility/rank evidence.
            bool numerical = false; ///< Failed finite arithmetic or validation.
            std::string message;    ///< Candidate failure context.
            Segment segment; ///< Validated proposed segment, when positive.
            std::size_t completion =
                0; ///< Completion rank within a joined worker batch.
        };

        /** @brief Validate finite diagnostics and scaled primal optimality.
         * @param point Point evaluated against the original geometry.
         * @return Whether coefficients and numerical diagnostics meet controls.
         */
        bool valid(const Point &point) const
        {
            const auto &e = point.evaluation;
            return point.x.allFinite() && point.gradient.allFinite() &&
                   std::isfinite(point.intercept) && std::isfinite(e.loss) &&
                   std::isfinite(e.primal) && std::isfinite(e.dual) &&
                   std::isfinite(e.gap) &&
                   e.normalizedKkt <= param_.tolerance * Scalar(20) &&
                   e.gap >= -param_.tolerance * Scalar(40) *
                                (1 + std::abs(e.primal));
        }

        /** @brief Solve one regime LP analytically at an unchanged anchor.
         * @param geometry Original product geometry.
         * @param anchor Fixed original accepted point.
         * @param labels Signed closed-regime assignment.
         * @param direction Gamma traversal sign.
         * @param target Finite target/end parameter.
         * @param work Worker-local factor/cache state.
         * @return Validated positive affine segment or a
         * conclusive/inconclusive rejection.
         */
        Candidate advance(const Geometry &geometry, const Point &anchor,
                          const std::vector<int> &labels, int direction,
                          Scalar target, Workspace &work) const
        {
            Candidate result;
            if (param_.cancellation.stop_requested())
                return result;
            const Index n = anchor.x.size();
            const Scalar tol = param_.tolerance;
            const Scalar scale = 1 +
                                 geometry.c.template lpNorm<Eigen::Infinity>() +
                                 anchor.gamma / 2;
            for (Index i = 0; i < n; ++i)
            {
                if (labels[i])
                {
                    if (labels[i] * anchor.x[i] < -tol * scale ||
                        std::abs(anchor.gradient[i] +
                                 anchor.gamma * Scalar(labels[i]) / 2) >
                            tol * Scalar(20) * scale)
                    {
                        result.inconclusive = true;
                        return result;
                    }
                }
                else if (anchor.x[i] != 0)
                    return result;
            }
            const bool factored = work.prepare(labels, geometry, param_);
            Vector<Scalar> velocity = Vector<Scalar>::Zero(n);
            const Index k = Index(work.active.size());
            if (k)
            {
                Vector<Scalar> rhs(k), local;
                for (Index i = 0; i < k; ++i)
                    rhs[i] = -Scalar(direction * labels[work.active[i]]) / 2;
                const auto solve = [&]() {
                    Vector<Scalar> lower =
                        work.lower.template triangularView<Eigen::Lower>()
                            .solve(rhs);
                    return Vector<Scalar>(
                        work.lower.transpose()
                            .template triangularView<Eigen::Upper>()
                            .solve(lower));
                };
                if (factored)
                    local = solve();
                const auto accurate = [&]() {
                    return local.size() == k && local.allFinite() &&
                           (work.matrix * local - rhs).norm() <=
                               tol * Scalar(5) * (1 + rhs.norm());
                };
                if (!accurate() && factored && param_.reuseFactors &&
                    work.cold())
                    local = solve();
                if (!accurate())
                {
                    work.lower.resize(0, 0);
                    ++work.fallbacks;
                    ++work.factorizations;
                    Matrix<Scalar> augmented =
                        Matrix<Scalar>::Zero(geometry.data.rows() + k, k);
                    for (Index i = 0; i < k; ++i)
                        augmented.col(i).head(geometry.data.rows()) =
                            geometry.data.col(work.active[i]).array() -
                            geometry.means[work.active[i]];
                    augmented.bottomRows(k).diagonal().setConstant(
                        std::sqrt(geometry.beta));
                    Eigen::ColPivHouseholderQR<Matrix<Scalar>> qr(augmented);
                    qr.setThreshold(std::numeric_limits<Scalar>::epsilon() *
                                    Scalar(std::max(augmented.rows(), k)));
                    if (qr.rank() != k)
                    {
                        result.inconclusive = true;
                        return result;
                    }
                    const Matrix<Scalar> r =
                        qr.matrixR()
                            .topRows(k)
                            .template triangularView<Eigen::Upper>();
                    const Vector<Scalar> permuted =
                        qr.colsPermutation().transpose() * rhs;
                    const Vector<Scalar> first =
                        r.transpose()
                            .template triangularView<Eigen::Lower>()
                            .solve(permuted);
                    local = qr.colsPermutation() *
                            Vector<Scalar>(
                                r.template triangularView<Eigen::Upper>().solve(
                                    first));
                    if (!accurate())
                    {
                        result.inconclusive = true;
                        return result;
                    }
                }
                for (Index i = 0; i < k; ++i)
                    velocity[work.active[i]] = local[i];
            }
            const Vector<Scalar> av = geometry.product(velocity);
            const Vector<Scalar> dg =
                geometry.transpose(av) + geometry.beta * velocity;
            if (!velocity.allFinite() || !dg.allFinite())
            {
                result.numerical = true;
                return result;
            }
            struct Row
            {
                Scalar slack, rate;
                Index index;
            };
            std::vector<Row> rows;
            for (Index i = 0; i < n; ++i)
                if (labels[i])
                    rows.push_back(
                        {labels[i] * anchor.x[i], labels[i] * velocity[i], i});
                else
                {
                    rows.push_back({anchor.gamma / 2 - anchor.gradient[i],
                                    Scalar(direction) / 2 - dg[i], i});
                    rows.push_back({anchor.gamma / 2 + anchor.gradient[i],
                                    Scalar(direction) / 2 + dg[i], i});
                }
            Scalar step = std::abs(target - anchor.gamma);
            for (const auto &row : rows)
            {
                if (!std::isfinite(row.slack) || !std::isfinite(row.rate))
                {
                    result.numerical = true;
                    return result;
                }
                if (row.slack < -tol * Scalar(20) * scale)
                {
                    result.inconclusive = true;
                    return result;
                }
                // A reached event can have a sub-ulp negative product slack.
                // Retain unresolved evidence beyond a precision-scaled band,
                // rather than treating every rounded boundary as infeasible.
                const Scalar roundoff =
                    std::min(tol, Scalar(32) *
                                      std::numeric_limits<Scalar>::epsilon() *
                                      Scalar(n + 1)) *
                    scale;
                if (row.slack < -roundoff)
                {
                    result.inconclusive = true;
                    result.message =
                        "Negative anchor slack in tolerance units: " +
                        std::to_string(row.slack / (tol * scale));
                }
                if (row.rate < 0)
                {
                    const Scalar ratio =
                        std::max(Scalar(0), row.slack) / (-row.rate);
                    if (row.slack > 0 && ratio == 0)
                    {
                        result.numerical = true;
                        result.message = "Positive regime progress underflowed "
                                         "in the selected scalar precision";
                        return result;
                    }
                    step = std::min(step, ratio);
                }
            }
            if (!(step > 0) || !std::isfinite(step))
                return result;
            Scalar gamma = anchor.gamma + Scalar(direction) * step;
            if (gamma == anchor.gamma || gamma < 0)
            {
                result.numerical = true;
                return result;
            }
            if (step == std::abs(target - anchor.gamma))
                gamma = target;
            Vector<Scalar> x = anchor.x + step * velocity;
            std::vector<Index> blockers;
            for (const auto &row : rows)
            {
                if (row.rate >= 0)
                    continue;
                const Scalar ratio =
                    std::max(Scalar(0), row.slack) / (-row.rate);
                if (std::abs(ratio - step) <=
                    tol * Scalar(4) * std::max(step, Scalar(1)))
                {
                    blockers.push_back(row.index);
                    if (labels[row.index] &&
                        std::abs(x[row.index]) <=
                            tol * Scalar(4) * (1 + anchor.x.norm()))
                        x[row.index] = 0;
                }
            }
            Segment segment;
            segment.begin = anchor;
            segment.end = geometry.point(std::move(x), gamma);
            segment.regime = labels;
            segment.blockers = std::move(blockers);
            const Vector<Scalar> residual =
                geometry.product(anchor.x) - geometry.response;
            const Vector<Scalar> difference =
                geometry.product(segment.end.x - anchor.x);
            segment.lossLinear = 2 * residual.dot(difference);
            segment.lossQuadratic = difference.squaredNorm();
            Point midpoint =
                geometry.point(Vector<Scalar>((anchor.x + segment.end.x) / 2),
                               (anchor.gamma + gamma) / 2);
            if (!valid(segment.begin) || !valid(segment.end) ||
                !valid(midpoint))
            {
                result.numerical = true;
                return result;
            }
            // Check the original closed regime at both ends, not a different
            // support.
            for (Index i = 0; i < n; ++i)
                if (labels[i] && (labels[i] * segment.end.x[i] < -tol * scale ||
                                  std::abs(segment.end.gradient[i] +
                                           gamma * Scalar(labels[i]) / 2) >
                                      tol * Scalar(20) * scale))
                {
                    result.numerical = true;
                    return result;
                }
            segment.optimalityResidual =
                std::max({segment.begin.evaluation.normalizedKkt,
                          segment.end.evaluation.normalizedKkt,
                          midpoint.evaluation.normalizedKkt});
            result.segment = std::move(segment);
            result.positive = true;
            return result;
        }

        /** @brief Search compatible assignments without changing an accepted
         * anchor.
         * @param geometry Immutable product geometry.
         * @param anchor Fixed accepted original point.
         * @param proposal Initial simultaneous-switch proposal, owned locally.
         * @param direction Requested gamma direction.
         * @param target Finite gamma target or endpoint.
         * @param fast Serial fast-phase factor workspace.
         * @param workers Distinct bounded-batch factor workspaces.
         * @param result Accumulated counters and failure status; solution is
         * unchanged.
         * @return Validated positive segment, or a failed candidate with status
         * in result.
         */
        Candidate search(const Geometry &geometry, const Point &anchor,
                         std::vector<int> proposal, int direction,
                         Scalar target, Workspace &fast,
                         std::vector<Workspace> &workers, Result &result) const
        {
            std::set<std::vector<int>> visited;
            std::size_t attempts = 0;
            bool inconclusive = false, numerical = false;
            std::string failure;
            Candidate accepted;
            // All compatible assignments retain the exact same
            // anchor.
            const auto test = [&](const std::vector<int> &labels,
                                  Workspace &workspace) {
                ++attempts;
                ++result.assignments;
                visited.insert(labels);
                auto candidate = advance(geometry, anchor, labels, direction,
                                         target, workspace);
                inconclusive |= candidate.inconclusive;
                numerical |= candidate.numerical;
                if (!candidate.message.empty())
                    failure = candidate.message;
                return candidate;
            };
            if (param_.blockingAcceleration)
            {
                while (attempts < param_.maximumAssignments &&
                       !visited.contains(proposal))
                {
                    auto candidate = test(proposal, fast);
                    if (candidate.positive)
                    {
                        accepted = std::move(candidate);
                        break;
                    }
                    // Boundary-gradient/sign proposal is a
                    // simultaneous update.
                    auto next = proposal;
                    for (Index i = 0; i < anchor.x.size(); ++i)
                        if (anchor.x[i] == 0 && anchor.gamma > 0 &&
                            std::abs(std::abs(anchor.gradient[i]) -
                                     anchor.gamma / 2) <=
                                param_.tolerance *
                                    (1 + result.cInfinity + anchor.gamma / 2))
                            next[i] = anchor.gradient[i] > 0 ? -1 : 1;
                    if (next == proposal)
                        break;
                    proposal = std::move(next);
                }
            }
            if (!accepted.positive)
            {
                ++result.boundarySearches;
                std::vector<std::vector<int>> choices(anchor.x.size());
                bool uncertain = false;
                const Scalar band = param_.tolerance *
                                    (1 + result.cInfinity + anchor.gamma / 2);
                for (Index i = 0; i < anchor.x.size(); ++i)
                {
                    if (anchor.x[i] != 0)
                        choices[i] = {anchor.x[i] > 0 ? 1 : -1};
                    else
                    {
                        choices[i] = {0};
                        if (anchor.gamma == 0)
                            choices[i] = {0, -1, 1};
                        else if (std::abs(std::abs(anchor.gradient[i]) -
                                          anchor.gamma / 2) <= band)
                            choices[i].push_back(anchor.gradient[i] > 0 ? -1
                                                                        : 1);
                        else if (std::abs(anchor.gradient[i]) >
                                 anchor.gamma / 2)
                            uncertain = true;
                    }
                }
                std::vector<std::size_t> digit(anchor.x.size(), 0);
                bool end = false;
                while (!end && !accepted.positive &&
                       attempts < param_.maximumAssignments &&
                       !param_.cancellation.stop_requested())
                {
                    std::vector<std::vector<int>> batch;
                    while (!end && batch.size() < param_.workers &&
                           attempts + batch.size() < param_.maximumAssignments)
                    {
                        std::vector<int> labels(anchor.x.size());
                        for (Index i = 0; i < anchor.x.size(); ++i)
                            labels[i] = choices[i][digit[i]];
                        if (!visited.contains(labels))
                        {
                            visited.insert(labels);
                            batch.push_back(std::move(labels));
                        }
                        for (Index i = anchor.x.size(); i-- > 0;)
                        {
                            if (++digit[i] < choices[i].size())
                                break;
                            digit[i] = 0;
                            if (i == 0)
                                end = true;
                        }
                    }
                    if (batch.empty())
                        continue;
                    std::atomic<std::size_t> completed{0};
                    auto candidates = executor_.execute(
                        batch.size(), param_.workers, [&](std::size_t i) {
                            auto candidate =
                                advance(geometry, anchor, batch[i], direction,
                                        target, workers[i]);
                            candidate.completion = completed.fetch_add(1);
                            return candidate;
                        });
                    attempts += batch.size();
                    result.assignments += batch.size();
                    std::optional<std::size_t> best;
                    bool earlierUnresolved = false;
                    for (std::size_t i = 0; i < candidates.size(); ++i)
                    {
                        auto &candidate = candidates[i];
                        inconclusive |= candidate.inconclusive;
                        numerical |= candidate.numerical;
                        if (!candidate.message.empty())
                            failure = candidate.message;
                        if (candidate.positive &&
                            !(param_.selection == Selection::Deterministic &&
                              earlierUnresolved) &&
                            (!best || (param_.selection == Selection::Fast &&
                                       candidate.completion <
                                           candidates[*best].completion)))
                            best = i;
                        earlierUnresolved |=
                            candidate.inconclusive || candidate.numerical;
                    }
                    if (best)
                        accepted = std::move(candidates[*best]);
                    if (param_.selection == Selection::Deterministic &&
                        earlierUnresolved && !best)
                        break;
                }
                inconclusive |= uncertain;
                if (!accepted.positive)
                {
                    result.status =
                        param_.cancellation.stop_requested() ? Status::Cancelled
                        : attempts >= param_.maximumAssignments && !end
                            ? Status::WorkLimit
                        : numerical    ? Status::NumericalFailure
                        : inconclusive ? Status::SearchInconclusive
                                       : Status::ExhaustedSearch;
                    result.message = std::move(failure);
                    return accepted;
                }
            }
            return accepted;
        }

        /** @brief Compute verified coverage with serial fast search and
         * optional batch fallback.
         * @param data Finite original design.
         * @param targets Matching finite original response.
         * @param requested Negative for full path, otherwise a finite target
         * gamma.
         * @return Owned result with truthful partial-coverage status.
         */
        Result compute(const Matrix<Scalar> &data,
                       const Vector<Scalar> &targets, Scalar requested) const
        {
            if (data.rows() <= 0 || data.cols() <= 0 ||
                targets.size() != data.rows() || !data.allFinite() ||
                !targets.allFinite())
                throw std::invalid_argument(
                    "ElasticNetPath requires a finite nonempty design and "
                    "matching response");
            Result result;
            result.betaPrime = param_.betaPrime;
            Workspace fast;
            std::vector<Workspace> workers(param_.workers);
            try
            {
                Geometry geometry(data, targets, param_);
                result.cInfinity =
                    geometry.c.template lpNorm<Eigen::Infinity>();
                result.gammaZero = 2 * result.cInfinity;
                if (!std::isfinite(result.gammaZero))
                    throw std::overflow_error("Elastic Net gammaZero overflow");
                auto zero = geometry.point(Vector<Scalar>::Zero(data.cols()),
                                           result.gammaZero);
                if (!valid(zero))
                    throw std::runtime_error(
                        "Elastic Net zero endpoint failed validation");
                result.zero = std::move(zero);
                result.solution = result.zero;
                if (param_.cancellation.stop_requested())
                    result.status = Status::Cancelled;
                else if (result.gammaZero == 0)
                {
                    result.ridge = result.zero;
                    result.ridge->gamma = 0;
                    result.fullPath = true;
                    result.solution = result.ridge;
                    if (requested >= 0)
                        result.solution = result.solutionAtGamma(requested);
                }
                else if (requested >= result.gammaZero)
                    result.solution = result.solutionAtGamma(requested);
                else
                {
                    ++result.factorizations;
                    auto ridge = LDLTL2Regressor<Scalar>(param_.betaPrime,
                                                         param_.withIntercept,
                                                         param_.avoidGram)
                                     .fit(data, targets);
                    auto ridgePoint = geometry.point(std::move(ridge.x), 0);
                    if (!valid(ridgePoint))
                        throw std::runtime_error(
                            "Elastic Net ridge endpoint failed validation");
                    result.ridge = std::move(ridgePoint);
                    if (requested == 0)
                    {
                        result.solution = result.ridge;
                        return result;
                    }
                    const int direction =
                        param_.strategy == Strategy::SequentialFromZeroSolution
                            ? -1
                            : 1;
                    result.solution =
                        direction > 0 ? result.ridge : result.zero;
                    const Scalar target =
                        requested >= 0
                            ? requested
                            : (direction > 0 ? result.gammaZero : Scalar(0));
                    std::vector<int> proposal(data.cols(), 0);
                    for (Index i = 0; i < data.cols(); ++i)
                        if (result.solution->x[i] != 0)
                            proposal[i] = result.solution->x[i] > 0 ? 1 : -1;
                    while (result.solution->gamma != target)
                    {
                        if (param_.cancellation.stop_requested())
                        {
                            result.status = Status::Cancelled;
                            break;
                        }
                        if (result.segments.size() >= param_.maximumSegments)
                        {
                            result.status = Status::SegmentLimit;
                            break;
                        }
                        auto accepted =
                            search(geometry, *result.solution, proposal,
                                   direction, target, fast, workers, result);
                        if (!accepted.positive)
                            break;
                        const Point *endpoint =
                            accepted.segment.end.gamma == 0 ? &*result.ridge
                            : accepted.segment.end.gamma == result.gammaZero
                                ? &*result.zero
                                : nullptr;
                        if (endpoint &&
                            (endpoint->x - accepted.segment.end.x).norm() >
                                param_.tolerance * Scalar(20) *
                                    (1 + endpoint->x.norm()))
                        {
                            result.status = Status::NumericalFailure;
                            result.message =
                                "Continuation and cached endpoint disagree; "
                                "active geometry is ill-conditioned";
                            break;
                        }
                        proposal = accepted.segment.regime;
                        for (Index index : accepted.segment.blockers)
                        {
                            if (proposal[index])
                                proposal[index] = 0;
                            else
                                proposal[index] =
                                    accepted.segment.end.gradient[index] > 0
                                        ? -1
                                        : 1;
                        }
                        result.solution = accepted.segment.end;
                        result.segments.push_back(std::move(accepted.segment));
                    }
                    result.fullPath =
                        result.status == Status::Complete &&
                        (requested < 0 ||
                         (direction > 0 ? target == result.gammaZero
                                        : target == 0));
                }
            }
            catch (const std::runtime_error &error)
            {
                result.status = Status::NumericalFailure;
                result.message = error.what();
            }
            result.factorizations += fast.factorizations;
            result.updates += fast.updates;
            result.factorReuses += fast.reuses;
            result.rankFallbacks += fast.fallbacks;
            for (const auto &worker : workers)
            {
                result.factorizations += worker.factorizations;
                result.updates += worker.updates;
                result.factorReuses += worker.reuses;
                result.rankFallbacks += worker.fallbacks;
            }
            result.curve = result.segments;
            for (auto &segment : result.curve)
                if (segment.begin.gamma > segment.end.gamma)
                {
                    std::swap(segment.begin, segment.end);
                    segment.blockersAtBegin = true;
                    segment.lossLinear =
                        -segment.lossLinear - 2 * segment.lossQuadratic;
                }
            std::sort(result.curve.begin(), result.curve.end(),
                      [](const Segment &a, const Segment &b) {
                          return a.begin.gamma < b.begin.gamma;
                      });
            return result;
        }
    };
} // namespace l0l2::linearmodel::leastsquares
