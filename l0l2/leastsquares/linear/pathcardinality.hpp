/** @file
 * @brief Cardinality slices and raw/regularized loss extrema of stored paths.
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <l0l2/leastsquares/utils.hpp>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief An owned affine slice of constant coefficient cardinality.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <std::floating_point Scalar> struct PathCardinalitySegment
    {
        Solution<Scalar> begin; ///< Finite first endpoint or endpoint limit.
        Solution<Scalar> end;   ///< Finite last endpoint or endpoint limit.
        bool beginClosed =
            true;              ///< First endpoint has this slice's cardinality.
        bool endClosed = true; ///< Last endpoint has this slice's cardinality.
        Scalar deltaLower = 0; ///< Lower covered threshold or its limit.
        Scalar deltaUpper =
            0; ///< Upper covered threshold; infinity for a tail.
        bool analytic = false;   ///< Cached constant ridge/high plateau.
        bool relocation = false; ///< Slice lies on a fixed-delta connection.
        std::optional<std::size_t>
            sourceSegment; ///< Source index, empty for cached
                           ///< plateaus/standalone anchors.
        bool sourceInCurve =
            false; ///< Source index refers to curve, otherwise segments.
        Scalar fractionBegin =
            0; ///< First interpolation fraction in the source segment.
        Scalar fractionEnd =
            1; ///< Last interpolation fraction in the source segment.
    };

    /** @brief A raw or ridge-regularized loss bound with attainment
     * information.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <std::floating_point Scalar> struct PathLossExtremum
    {
        Scalar loss = 0; ///< Infimum/supremum of the owning field's objective.
        std::optional<Solution<Scalar>>
            solution; ///< Attaining solution, empty for an open-end limit.
        Solution<Scalar>
            limit; ///< Finite coefficient/intercept limit witnessing the bound.
        /** @brief Inspect whether an actual solution attains this bound.
         * @return True when solution is present.
         */
        bool attained() const { return solution.has_value(); }
    };

    /** @brief All known slices and loss extrema for one found cardinality.
     * @tparam Scalar Floating-point coefficient type.
     */
    template <std::floating_point Scalar> struct PathCardinalityGroup
    {
        Index cardinality =
            0; ///< Count of coefficients with abs(x_i)>zeroTolerance.
        std::vector<PathCardinalitySegment<Scalar>>
            segments; ///< Owned intervals and isolated points; shared source
                      ///< endpoints may recur.
        PathLossExtremum<Scalar>
            minimum; ///< Minimum loss or unattained infimum.
        PathLossExtremum<Scalar>
            maximum;     ///< Maximum loss or unattained supremum.
        Scalar beta = 0; ///< Ridge coefficient used by regularized extrema.
        PathLossExtremum<Scalar>
            minimumRegularized; ///< Infimum of loss + beta*||x||^2.
        PathLossExtremum<Scalar>
            maximumRegularized; ///< Supremum of loss + beta*||x||^2.
    };

    namespace detail
    {
        /** @brief Scalar-only analysis kernel, independent of model/search
         * policies.
         * @tparam Scalar Floating-point coefficient type.
         */
        template <std::floating_point Scalar> class PathCardinalityCollector
        {
            using Work = long double; ///< Extra precision for crossing
                                      ///< ratios/dot products.
            using Piece = PathCardinalitySegment<Scalar>; ///< Owned slice type.
            const Matrix<Scalar> &data_;    ///< Borrowed evaluation design.
            const Vector<Scalar> &targets_; ///< Borrowed evaluation targets.
            Scalar tolerance_;              ///< Absolute support threshold.
            Scalar beta_;                   ///< Nonnegative evaluation ridge.
            std::map<Index, PathCardinalityGroup<Scalar>>
                groups_; ///< Accumulated output.

            /** @brief Count actual coefficients under the requested convention.
             * @param point Owned point to classify.
             * @return Its support cardinality.
             */
            Index count(const Solution<Scalar> &point) const
            {
                return (point.x.array().abs() > tolerance_).count();
            }

            /** @brief Validate a finite stored coefficient/intercept point.
             * @param point Source endpoint.
             */
            void validate(const Solution<Scalar> &point) const
            {
                if (point.x.size() != data_.cols() || !point.x.allFinite() ||
                    !std::isfinite(point.intercept) ||
                    !std::isfinite(point.delta) || point.delta < 0)
                    throw std::invalid_argument(
                        "invalid stored cardinality-path point");
            }

            /** @brief Interpolate owned values without retaining Eigen
             * expressions.
             * @param a First endpoint.
             * @param b Last endpoint.
             * @param t Interpolation fraction.
             * @return Interpolated finite point.
             */
            Solution<Scalar> interpolate(const Solution<Scalar> &a,
                                         const Solution<Scalar> &b,
                                         Work t) const
            {
                if (t == 0)
                    return a;
                if (t == 1)
                    return b;
                auto result = a;
                for (Index i = 0; i < a.x.size(); ++i)
                    result.x[i] =
                        Scalar((1 - t) * Work(a.x[i]) + t * Work(b.x[i]));
                result.delta =
                    Scalar((1 - t) * Work(a.delta) + t * Work(b.delta));
                result.intercept =
                    Scalar((1 - t) * Work(a.intercept) + t * Work(b.intercept));
                if (a.grad.size() == b.grad.size() && a.grad.allFinite() &&
                    b.grad.allFinite())
                    result.grad =
                        (Scalar(1) - Scalar(t)) * a.grad + Scalar(t) * b.grad;
                else
                    result.grad.resize(0);
                validate(result);
                return result;
            }

            /** @brief Evaluate a raw residual without a feature Gram matrix.
             * @param point Coefficients/intercept to evaluate.
             * @return Owned finite residual vector.
             */
            Vector<Scalar> residual(const Solution<Scalar> &point) const
            {
                Vector<Scalar> value = data_ * point.x;
                value.array() += point.intercept;
                value -= targets_;
                if (!value.allFinite())
                    throw std::overflow_error(
                        "nonfinite path least-squares residual");
                return value;
            }

            /** @brief Accumulate a dot product in working precision.
             * @param a First vector.
             * @param b Second equal-sized vector.
             * @return Dot product in working precision.
             */
            static Work dot(const Vector<Scalar> &a, const Vector<Scalar> &b)
            {
                Work result = 0;
                for (Index i = 0; i < a.size(); ++i)
                    result += Work(a[i]) * Work(b[i]);
                return result;
            }

            /** @brief Consider one endpoint bound or interior stationary point.
             * @param bound Existing extremum to update.
             * @param point Bound witness or actual attaining point.
             * @param loss Raw/regularized loss evaluated in working precision.
             * @param included Whether this point belongs to the slice.
             * @param minimum Select minimization instead of maximization.
             * @param initial Initialize the bound unconditionally.
             */
            void consider(PathLossExtremum<Scalar> &bound,
                          const Solution<Scalar> &point, Work loss,
                          bool included, bool minimum, bool initial) const
            {
                if (!std::isfinite(loss) ||
                    loss > Work(std::numeric_limits<Scalar>::max()))
                    throw std::overflow_error(
                        "unrepresentable path cardinality loss");
                const Scalar value = Scalar(std::max(Work(0), loss));
                if (initial ||
                    (minimum ? value < bound.loss : value > bound.loss) ||
                    (value == bound.loss && included && !bound.attained()))
                {
                    bound.loss = value;
                    bound.limit = point;
                    bound.solution =
                        included ? std::optional(point) : std::nullopt;
                }
            }

            /** @brief Append one constant-cardinality slice and update its
             * exact quadratic extrema.
             * @param piece Owned closed/open slice.
             * @param cardinality Cardinality throughout its included points.
             */
            void append(Piece piece, Index cardinality)
            {
                auto &group = groups_[cardinality];
                const bool initial = group.segments.empty();
                group.cardinality = cardinality;
                group.beta = beta_;
                const auto first = residual(piece.begin),
                           last = residual(piece.end);
                const Vector<Scalar> direction = last - first;
                const Work rawFirst = dot(first, first),
                           rawLast = dot(last, last),
                           rawQuadratic = dot(direction, direction),
                           rawSlope = dot(first, direction);
                for (bool regularized : {false, true})
                {
                    if (regularized && beta_ == 0)
                    {
                        group.minimumRegularized = group.minimum;
                        group.maximumRegularized = group.maximum;
                        continue;
                    }
                    auto &minimum =
                        regularized ? group.minimumRegularized : group.minimum;
                    auto &maximum =
                        regularized ? group.maximumRegularized : group.maximum;
                    Work firstLoss = rawFirst, lastLoss = rawLast,
                         quadratic = rawQuadratic, slope = rawSlope;
                    if (regularized)
                    {
                        const Vector<Scalar> change =
                            piece.end.x - piece.begin.x;
                        firstLoss +=
                            Work(beta_) * dot(piece.begin.x, piece.begin.x);
                        lastLoss += Work(beta_) * dot(piece.end.x, piece.end.x);
                        quadratic += Work(beta_) * dot(change, change);
                        slope += Work(beta_) * dot(piece.begin.x, change);
                    }
                    consider(minimum, piece.begin, firstLoss, piece.beginClosed,
                             true, initial);
                    consider(maximum, piece.begin, firstLoss, piece.beginClosed,
                             false, initial);
                    consider(minimum, piece.end, lastLoss, piece.endClosed,
                             true, false);
                    consider(maximum, piece.end, lastLoss, piece.endClosed,
                             false, false);
                    if (!std::isfinite(quadratic) || !std::isfinite(slope))
                        throw std::overflow_error(
                            "unrepresentable path loss quadratic");
                    const Work stationary =
                        quadratic > 0 ? -slope / quadratic : Work(.5);
                    if (stationary > 0 && stationary < 1)
                    {
                        const auto point =
                            interpolate(piece.begin, piece.end, stationary);
                        if (count(point) != cardinality)
                            throw std::runtime_error(
                                "unrepresentable cardinality-slice stationary "
                                "point");
                        const auto value = residual(point);
                        Work loss = dot(value, value);
                        if (regularized)
                            loss += Work(beta_) * dot(point.x, point.x);
                        consider(minimum, point, loss, true, true, false);
                        if (quadratic == 0)
                            consider(maximum, point, loss, true, false, false);
                    }
                }
                group.segments.push_back(std::move(piece));
            }

          public:
            /** @brief Borrow a validated evaluation target for one analysis.
             * @param data Evaluation design, original or held-out.
             * @param targets Evaluation targets.
             * @param tolerance Nonnegative absolute coefficient zero tolerance.
             * @param beta Nonnegative finite ridge coefficient; intercepts
             * are unpenalized. Zero gives identical raw/regularized extrema.
             */
            PathCardinalityCollector(const Matrix<Scalar> &data,
                                     const Vector<Scalar> &targets,
                                     Scalar tolerance, Scalar beta = 0)
                : data_(data), targets_(targets), tolerance_(tolerance),
                  beta_(beta)
            {
                validateData(data, targets);
                if (!std::isfinite(tolerance) || tolerance < 0)
                    throw std::invalid_argument(
                        "invalid path cardinality zero tolerance");
                if (!std::isfinite(beta) || beta < 0)
                    throw std::invalid_argument(
                        "invalid path cardinality ridge coefficient");
            }

            /** @brief Split one finite affine source at every support boundary.
             * @param source Finite affine segment or isolated point.
             */
            void add(Piece source)
            {
                validate(source.begin);
                validate(source.end);
                struct Event
                {
                    Work t;           ///< Source interpolation fraction.
                    Index coordinate; ///< Crossing coordinate, -1 for a plain
                                      ///< endpoint.
                    Scalar value;     ///< Exact boundary coefficient.
                };
                std::vector<Event> events{{0, -1, 0}, {1, -1, 0}};
                for (Index i = 0; i < data_.cols(); ++i)
                {
                    const Work a = source.begin.x[i],
                               slope = Work(source.end.x[i]) - a;
                    if (slope == 0)
                        continue;
                    for (Scalar boundary : {-tolerance_, tolerance_})
                    {
                        const Work t = (Work(boundary) - a) / slope;
                        if (t >= 0 && t <= 1)
                            events.push_back({t, i, boundary});
                        if (tolerance_ == 0)
                            break;
                    }
                }
                std::sort(
                    events.begin(), events.end(),
                    [](const Event &a, const Event &b) { return a.t < b.t; });
                std::vector<Work> cuts;
                std::vector<Solution<Scalar>> points;
                for (const auto &event : events)
                {
                    if (cuts.empty() || event.t != cuts.back())
                    {
                        cuts.push_back(event.t);
                        points.push_back(
                            interpolate(source.begin, source.end, event.t));
                    }
                    if (event.coordinate >= 0)
                        points.back().x[event.coordinate] = event.value;
                }
                std::vector<Index> interiors;
                for (std::size_t j = 1; j < cuts.size(); ++j)
                {
                    const auto midpoint = interpolate(
                        source.begin, source.end, (cuts[j - 1] + cuts[j]) / 2);
                    const Index k = count(midpoint);
                    interiors.push_back(k);
                    auto piece = source;
                    piece.begin = points[j - 1];
                    piece.end = points[j];
                    piece.beginClosed = count(piece.begin) == k;
                    piece.endClosed = count(piece.end) == k;
                    piece.fractionBegin = Scalar(cuts[j - 1]);
                    piece.fractionEnd = Scalar(cuts[j]);
                    if (!source.analytic)
                    {
                        piece.deltaLower =
                            std::min(piece.begin.delta, piece.end.delta);
                        piece.deltaUpper =
                            std::max(piece.begin.delta, piece.end.delta);
                    }
                    append(std::move(piece), k);
                }
                for (std::size_t j = 0; j < cuts.size(); ++j)
                {
                    const Index k = count(points[j]);
                    if ((j > 0 && interiors[j - 1] == k) ||
                        (j < interiors.size() && interiors[j] == k))
                        continue;
                    auto piece = source;
                    piece.begin = piece.end = points[j];
                    piece.beginClosed = piece.endClosed = true;
                    piece.deltaLower = piece.deltaUpper = points[j].delta;
                    piece.fractionBegin = piece.fractionEnd = Scalar(cuts[j]);
                    append(std::move(piece), k);
                }
            }

            /** @brief Transfer completed groups to the caller.
             * @return Owned groups sorted by found cardinality.
             */
            std::map<Index, PathCardinalityGroup<Scalar>> finish()
            {
                return std::move(groups_);
            }
        };

        /** @brief Analyze only stored affine coverage and independently known
         * constant tails.
         * @param path Inner convex-relaxation continuation result.
         * @param data Evaluation design; no centering is reapplied.
         * @param targets Evaluation response.
         * @param tolerance Absolute support threshold.
         * @return Owned groups with raw and ridge-regularized loss extrema,
         * using path.beta without any separate extra ridge.
         * @tparam Scalar Floating-point coefficient type.
         * @tparam Path Inner path result exposing owned segments and cached
         * plateaus.
         */
        template <std::floating_point Scalar, class Path>
        std::map<Index, PathCardinalityGroup<Scalar>>
        collectPathCardinalities(const Path &path, const Matrix<Scalar> &data,
                                 const Vector<Scalar> &targets,
                                 Scalar tolerance)
        {
            PathCardinalityCollector<Scalar> collector(data, targets, tolerance,
                                                       path.beta);
            using Piece = PathCardinalitySegment<Scalar>;
            const auto same = [](const Solution<Scalar> &a,
                                 const Solution<Scalar> &b) {
                return a.x.size() == b.x.size() &&
                       (a.x.array() == b.x.array()).all() &&
                       a.intercept == b.intercept;
            };
            const auto plateau = [&](const Solution<Scalar> &point,
                                     Scalar first, Scalar last) {
                Piece piece;
                piece.begin = piece.end = point;
                piece.begin.delta = first;
                piece.end.delta = std::isfinite(last) ? last : first;
                piece.deltaLower = first;
                piece.deltaUpper = last;
                piece.analytic = true;
                collector.add(std::move(piece));
            };
            bool infiniteRidge = false;
            if (path.ridgePlateau)
            {
                if (std::isnan(path.ridgePlateau->delta) ||
                    path.ridgePlateau->delta < 0)
                    throw std::invalid_argument(
                        "invalid ridge plateau threshold");
                infiniteRidge = std::isinf(path.ridgePlateau->delta);
                plateau(*path.ridgePlateau, 0, path.ridgePlateau->delta);
            }
            if (path.zeroPlateau && !infiniteRidge)
                plateau(*path.zeroPlateau, path.zeroPlateau->delta,
                        std::numeric_limits<Scalar>::infinity());
            const auto &sources =
                path.curve.empty() ? path.segments : path.curve;
            for (std::size_t i = 0; i < sources.size(); ++i)
            {
                const auto &s = sources[i];
                if (same(s.begin, s.end) &&
                    ((path.ridgePlateau && same(s.begin, *path.ridgePlateau) &&
                      std::max(s.begin.delta, s.end.delta) <=
                          path.ridgePlateau->delta) ||
                     (path.zeroPlateau && same(s.begin, *path.zeroPlateau) &&
                      std::min(s.begin.delta, s.end.delta) >=
                          path.zeroPlateau->delta)))
                    continue;
                Piece piece;
                piece.begin = s.begin;
                piece.end = s.end;
                piece.relocation = s.relocation;
                piece.sourceSegment = i;
                piece.sourceInCurve = !path.curve.empty();
                collector.add(std::move(piece));
            }
            if (sources.empty() && path.solution.x.size() &&
                !(path.ridgePlateau &&
                  same(path.solution, *path.ridgePlateau) &&
                  path.solution.delta <= path.ridgePlateau->delta) &&
                !(path.zeroPlateau && same(path.solution, *path.zeroPlateau) &&
                  path.solution.delta >= path.zeroPlateau->delta))
            {
                Piece piece;
                piece.begin = piece.end = path.solution;
                collector.add(std::move(piece));
            }
            return collector.finish();
        }
    } // namespace detail
} // namespace l0l2::linearmodel::leastsquares
