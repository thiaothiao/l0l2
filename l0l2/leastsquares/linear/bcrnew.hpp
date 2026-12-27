/** @file
 * @brief Fixed-anchor, rank-aware BCR continuation using Eigen.
 */
#pragma once
#include <atomic>
#include <cassert>
#include <chrono>
#include <iostream>
#include <l0l2/leastsquares/gramfree.hpp>
#include <l0l2/leastsquares/l2regressor/solver.hpp>
#include <l0l2/leastsquares/linear/partitionregime.hpp>
#include <l0l2/leastsquares/linear/pathcardinality.hpp>
#include <l0l2/leastsquares/linear/pathcells.hpp>
#include <l0l2/leastsquares/linear/pathlp.hpp>
#include <l0l2/leastsquares/linear/pathray.hpp>
#include <l0l2/leastsquares/utils.hpp>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <vector>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Piecewise-affine BCR continuation; searches never move the
     * anchor.
     * @tparam Scalar Floating-point data type.
     * @tparam Model Fixed-curvature model policy.
     * @tparam Strategies Existing numerical and execution strategies.
     * @tparam DirectionBackend Checked direction dictionary, lazy by default.
     * @tparam BlockerSelection Eligible virtual exchange selection policy.
     */
    template <std::floating_point Scalar, class Model = BCRKSIModel<Scalar>,
              class Strategies = PathStrategies<Scalar>,
              class DirectionBackend = VirtualDirectionQR<Scalar>,
              class BlockerSelection = LowestIndexVirtualBlocker>
        requires DirectionBasisBackend<DirectionBackend, Scalar> &&
                 VirtualBlockerSelection<BlockerSelection> &&
                 PathModel<Model, Scalar> &&
                 PathStrategyBundle<Strategies, Scalar>
    class BCRNEW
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
            Complete,         ///< Requested target or full finite path reached.
            ExhaustedSearch,  ///< All assignments tested without positive
                              ///< escape.
            SegmentLimit,     ///< Configured segment budget reached.
            NumericalFailure, ///< Nonfinite arithmetic, numerical cycling or
                              ///< failed validation.
            RelocationRequired,     ///< Partial path requiring a representative
                                    ///< change.
            SearchInconclusive,     ///< Unresolved auxiliary decisions prevent
                                    ///< exhaustion.
            WorkLimit,              ///< Assignment, cell or LP budget reached.
            Cancelled,              ///< Cooperative cancellation requested.
            UnsupportedBoundaryPath ///< Exact-zero or unrepresentable-threshold
                                    ///< path regimes are not implemented.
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
            Scalar extraRidge =
                0; ///< Fixed extra ridge, separate from model construction.
            PathRelocation relocation =
                PathRelocation::Disabled; ///< Accepted representative-change
                                          ///< policy.
            PathProgress progress =
                PathProgress::Hybrid; ///< Local or certified canonical
                                      ///< progress.
            std::size_t maximumAssignments =
                1000000; ///< Per-anchor assignment budget.
            std::size_t maximumCells =
                100000; ///< Per-search canonical-cell budget.
            std::size_t maximumPivots = 100000; ///< Per-LP pivot budget.
            Scalar relocationDuration =
                1; ///< Positive xi duration for each nontrivial relocation.
            std::stop_token
                cancellation; ///< Optional cooperative cancellation token.
            Scalar rankTolerance =
                0; ///< Relative rank tolerance; zero inherits tolerance.
            Scalar feasibilityTolerance =
                0; ///< Equality/LP feasibility tolerance; zero inherits
                   ///< tolerance.
            Scalar stationarityTolerance =
                0; ///< Normalized KKT tolerance; zero inherits tolerance.
            Scalar eventTolerance = 0; ///< Scaled boundary grouping tolerance;
                                       ///< zero inherits tolerance.
            Scalar progressTolerance =
                0; ///< Positive canonical progress tolerance; zero inherits
                   ///< tolerance.
            bool reuseDictionary = true; ///< Enable guarded inverse updates;
                                         ///< false forces cold assembly/solves.
            /** @brief Use raw products and cached active Gram columns during
             * traversal. Dense models and exhaustive relocation may still
             * assemble Grams; false preserves legacy boundary arithmetic. */
            bool avoidGram = false;
            /** @brief Extend FirstPositive physical rays using general model
             * optimality rather than the originating regime's bounds. */
            bool extendFirstPositive = false;
            /** @brief Normalize outgoing directions before the maximal-step
             * test. */
            bool directionFirst = false;
            /** @brief Preserve common-coordinate dictionaries and exchange one
             * boundary alternative at a time under FirstPositive. */
            bool virtualAlternatives = false;
            /** @brief Maximum QR update chain before a rank-revealing rebuild.
             */
            unsigned maximumDirectionUpdates = 32;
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
            bool relocation =
                false; ///< True for an accepted fixed-delta connection.
            Scalar xiBegin = 0; ///< Canonical ridge-to-zero xi start.
            Scalar xiEnd = 0;   ///< Canonical ridge-to-zero xi end.
            std::optional<CurvatureEvaluation<Scalar>>
                beginEvaluation{}; ///< Start objectives and numerical gap
                                   ///< estimates.
            std::optional<CurvatureEvaluation<Scalar>>
                endEvaluation{}; ///< End objectives and numerical gap
                                 ///< estimates.
            // Linear interpolation between the two owned endpoints.
        };
        /** @brief Owned accepted relocation with its source and xi provenance.
         */
        struct RelocationInfo
        {
            Segment
                segment; ///< Endpoints, xi bounds, residual and evaluations.
            std::size_t sourceSegment =
                0; ///< Index in the source segment list.
            bool sourceInCurve =
                false;            ///< Source is curve rather than segments.
            bool xiKnown = false; ///< Xi has a known ridge-origin offset.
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
            /** @brief Cached high-parameter endpoint; delta is its lower
             * plateau threshold. Zero-curvature coordinates may be nonzero. */
            std::optional<Solution<Scalar>> zeroPlateau;
            std::vector<Segment>
                curve; ///< Canonical increasing ridge-to-zero xi segments.
            Scalar xiZero =
                0; ///< Start of the analytic zero tail for a full curve.
            bool fullPath =
                false; ///< Both plateau representatives are connected.
            bool xiOriginKnown =
                false; ///< Stored xi values have a known ridge-origin offset.
            std::size_t cells =
                0; ///< Number of canonical-cell candidate solves.
            std::size_t pivots = 0; ///< Auxiliary simplex pivot count.
            std::size_t relocations =
                0; ///< Number of accepted nontrivial fixed-delta connections.
            std::size_t factorizations =
                0; ///< Ridge and full signed dictionary decompositions.
            std::size_t updates =
                0;           ///< Successful guarded single-column updates.
            std::size_t directionReuses =
                0; ///< Compatible direction dictionary solves.
            std::size_t virtualRefreshes =
                0; ///< Refreshed inactive equation transforms.
            std::size_t directionRetries =
                0;           ///< Unsuccessful updates retried by fresh QR.
            Scalar beta = 0; ///< Model construction ridge.
            Scalar extraRidge =
                0; ///< Fixed extra ridge used throughout this solve.
            PathCoefficients<Scalar>
                coefficients; ///< Fixed coefficient metadata.
            std::uint64_t modelVersion =
                0; ///< Fixed q/beta/extra-ridge identity.
            std::uint64_t dataIdentity = 0; ///< Design/target identity; never
                                            ///< shared across changed models.
            std::optional<CurvatureEvaluation<Scalar>>
                evaluation; ///< Last point's original/relaxation values and
                            ///< nonrigorous gap estimates.
            Vector<Scalar> omega; ///< Fixed simplex weights, empty for the
                                  ///< unweighted model.

            /** @brief Extract distinct stored relocation thresholds.
             * @return Sorted unique delta values of accepted relocation
             * segments. Uses curve when present, otherwise traversal segments.
             * No new solve or inference about uncomputed coverage is performed.
             */
            std::vector<Scalar> relocationDeltas() const
            {
                std::set<Scalar> deltas;
                const auto &source = curve.empty() ? segments : curve;
                for (const auto &segment : source)
                    if (segment.relocation)
                        deltas.insert(segment.begin.delta);
                return {deltas.begin(), deltas.end()};
            }

            /** @brief Extract accepted relocation information by threshold.
             * @return Owned records keyed by exact stored delta, in source
             * order within each key. Curve is preferred over traversal
             * segments. Separate segments are retained, including disconnected
             * pieces; no merged xi interval or additional optimality claim is
             * inferred.
             */
            std::map<Scalar, std::vector<RelocationInfo>>
            relocationsByDelta() const
            {
                std::map<Scalar, std::vector<RelocationInfo>> result;
                const bool inCurve = !curve.empty();
                const auto &source = inCurve ? curve : segments;
                for (std::size_t i = 0; i < source.size(); ++i)
                    if (source[i].relocation)
                        result[source[i].begin.delta].push_back(
                            {source[i], i, inCurve, xiOriginKnown});
                return result;
            }

            /** @brief Query accepted relocations at an exact stored threshold.
             * @param delta Finite nonnegative threshold; no tolerance grouping.
             * @return Owned records in source order, or an empty list when no
             * accepted relocation exists at delta. Uses the same source and
             * provenance as relocationsByDelta; performs no optimization.
             */
            std::vector<RelocationInfo> relocationsAt(Scalar delta) const
            {
                if (!std::isfinite(delta) || delta < 0)
                    throw std::invalid_argument(
                        "Relocation delta must be finite and nonnegative");
                std::vector<RelocationInfo> result;
                const bool inCurve = !curve.empty();
                const auto &source = inCurve ? curve : segments;
                for (std::size_t i = 0; i < source.size(); ++i)
                    if (source[i].relocation && source[i].begin.delta == delta)
                        result.push_back(
                            {source[i], i, inCurve, xiOriginKnown});
                return result;
            }

            /** @brief Group stored solutions by cardinality and raw/regularized
             * least-squares loss.
             * @param data Original or held-out evaluation design, with matching
             * columns.
             * @param targets Evaluation response; stored intercepts are used
             * unchanged.
             * @param zeroTolerance Absolute threshold: abs(x_i)>zeroTolerance
             * is nonzero.
             * @return Owned slice lists and infimum/supremum records keyed by
             * found cardinality. Open-end limits have no attaining solution.
             * Known analytic plateaus are included, but uncomputed gaps are
             * never bridged. No optimization is run.
             * Regularized records use this result's beta, excluding extraRidge,
             * and never penalize the intercept.
             */
            std::map<Index, PathCardinalityGroup<Scalar>>
            solutionsByCardinality(const Matrix<Scalar> &data,
                                   const Vector<Scalar> &targets,
                                   Scalar zeroTolerance = 0) const
            {
                return detail::collectPathCardinalities<Scalar>(
                    *this, data, targets, zeroTolerance);
            }

            /** @brief Choice of representative at a fixed-delta relocation. */
            enum class Representative
            {
                Left,     ///< Ridge-side endpoint of the inverse interval.
                Right,    ///< Zero-side endpoint of the inverse interval.
                Midpoint, ///< Middle of the inverse xi interval.
                Interval  ///< Return the interval without a point selection.
            };
            /** @brief Delta lookup with explicit inverse-parameter ambiguity.
             */
            struct DeltaEvaluation
            {
                std::optional<Solution<Scalar>>
                    value; ///< Selected point, empty for an interval-only
                           ///< relocation query.
                Scalar xiBegin = 0; ///< Beginning of the inverse xi interval.
                Scalar xiEnd = 0;   ///< End of the inverse xi interval.
                bool ambiguous = false; ///< True when delta has a nontrivial
                                        ///< relocation interval.
                bool xiKnown = true;    ///< False when xi coordinates are only
                                        ///< relative to a partial component.
            };

            /** @brief Evaluate the single-valued canonical curve.
             * @param xi Finite nonnegative curve coordinate.
             * @return Interpolated solution and threshold, or nullopt outside
             * known coverage.
             * @throws std::invalid_argument If xi is negative or nonfinite.
             */
            std::optional<Solution<Scalar>> evaluateXi(Scalar xi) const
            {
                if (!std::isfinite(xi) || xi < 0)
                    throw std::invalid_argument("invalid path xi");
                if (ridgePlateau && xi <= ridgePlateau->delta)
                {
                    auto value = *ridgePlateau;
                    value.delta = xi;
                    return value;
                }
                if (!xiOriginKnown)
                    return std::nullopt;
                if (fullPath && zeroPlateau && xi >= xiZero)
                {
                    auto value = *zeroPlateau;
                    value.delta += xi - xiZero;
                    return value;
                }
                const auto it =
                    std::lower_bound(curve.begin(), curve.end(), xi,
                                     [](const Segment &s, Scalar value) {
                                         return s.xiEnd < value;
                                     });
                if (it == curve.end() || xi < it->xiBegin)
                    return std::nullopt;
                const Scalar t = (xi - it->xiBegin) / (it->xiEnd - it->xiBegin);
                Solution<Scalar> value(
                    (1 - t) * it->begin.delta + t * it->end.delta,
                    Vector<Scalar>((1 - t) * it->begin.x + t * it->end.x),
                    Vector<Scalar>((1 - t) * it->begin.grad +
                                   t * it->end.grad));
                value.intercept =
                    (1 - t) * it->begin.intercept + t * it->end.intercept;
                return value;
            }

            /** @brief Query delta with an explicit representative convention.
             * @param delta Finite nonnegative threshold.
             * @param choice Left, right, midpoint or inverse-interval-only
             * selection.
             * @return Selected solution or relocation interval, or nullopt in a
             * coverage gap.
             * @throws std::invalid_argument If delta or choice is invalid.
             */
            std::optional<DeltaEvaluation>
            evaluateDelta(Scalar delta, Representative choice) const
            {
                if (!std::isfinite(delta) || delta < 0 ||
                    (choice != Representative::Left &&
                     choice != Representative::Right &&
                     choice != Representative::Midpoint &&
                     choice != Representative::Interval))
                    throw std::invalid_argument("invalid path delta query");
                const auto first =
                    std::lower_bound(curve.begin(), curve.end(), delta,
                                     [](const Segment &s, Scalar value) {
                                         return s.end.delta < value;
                                     });
                auto relocation = first;
                while (relocation != curve.end() &&
                       relocation->begin.delta <= delta &&
                       !(relocation->relocation &&
                         relocation->begin.delta == delta))
                    ++relocation;
                if (relocation != curve.end() && relocation->relocation &&
                    relocation->begin.delta == delta)
                {
                    auto last = relocation;
                    while (last + 1 != curve.end() && (last + 1)->relocation &&
                           (last + 1)->begin.delta == delta)
                        ++last;
                    DeltaEvaluation out;
                    out.ambiguous = true;
                    out.xiKnown = xiOriginKnown;
                    out.xiBegin = relocation->xiBegin;
                    out.xiEnd = last->xiEnd;
                    if (choice != Representative::Interval)
                    {
                        if (choice == Representative::Left)
                            out.value = relocation->begin;
                        else if (choice == Representative::Right)
                            out.value = last->end;
                        else
                        {
                            const Scalar middle = (out.xiBegin + out.xiEnd) / 2;
                            auto it = relocation;
                            while (it->xiEnd < middle)
                                ++it;
                            const Scalar t = (middle - it->xiBegin) /
                                             (it->xiEnd - it->xiBegin);
                            Solution<Scalar> value(
                                delta,
                                Vector<Scalar>((1 - t) * it->begin.x +
                                               t * it->end.x),
                                Vector<Scalar>((1 - t) * it->begin.grad +
                                               t * it->end.grad));
                            value.intercept = (1 - t) * it->begin.intercept +
                                              t * it->end.intercept;
                            out.value = std::move(value);
                        }
                    }
                    return out;
                }
                auto value = solutionAt(delta);
                if (!value)
                    return std::nullopt;
                Scalar xi = delta;
                bool known = xiOriginKnown;
                if (ridgePlateau && delta <= ridgePlateau->delta)
                    known = true;
                else if (zeroPlateau && delta >= zeroPlateau->delta)
                {
                    xi = xiZero + delta - zeroPlateau->delta;
                    known = fullPath;
                }
                else if (first != curve.end())
                    xi = first->xiBegin + delta - first->begin.delta;
                return DeltaEvaluation{std::move(value), xi, xi, false, known};
            }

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
                const auto containing =
                    std::lower_bound(curve.begin(), curve.end(), delta,
                                     [](const Segment &segment, Scalar value) {
                                         return segment.end.delta < value;
                                     });
                auto boundary = containing;
                while (boundary != curve.end() &&
                       boundary->begin.delta <= delta)
                {
                    if (boundary->relocation && boundary->begin.delta == delta)
                        return std::nullopt;
                    if (boundary->end.delta > delta)
                        break;
                    ++boundary;
                }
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
                const auto &ordered = curve.empty() ? segments : curve;
                const std::size_t begin =
                    curve.empty() ? 0 : std::size_t(containing - curve.begin());
                const std::size_t end =
                    curve.empty() ? ordered.size()
                                  : std::min(begin + 1, ordered.size());
                for (std::size_t i = begin; i < end; ++i)
                {
                    const auto &segment = ordered[i];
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
         * @param model Fixed coefficient adapter, owning any simplex weights.
         * @param strategies Constrained static backend implementations.
         * @throws std::invalid_argument If controls, strategy or scalar
         * parameters are invalid.
         */
        explicit BCRNEW(Param param = {}, Model model = {},
                        Strategies strategies = {})
            : m_Param(param), m_Model(std::move(model)),
              m_Strategies(std::move(strategies))
        {
            detail::validateRidgeBeta(param.beta);
            for (Scalar value :
                 {param.rankTolerance, param.feasibilityTolerance,
                  param.stationarityTolerance, param.eventTolerance,
                  param.progressTolerance})
                if (!std::isfinite(value) || value < 0)
                    throw std::invalid_argument(
                        "invalid path numerical tolerance");
            if (!std::isfinite(param.delta) ||
                !std::isfinite(param.tolerance) || param.tolerance <= 0 ||
                !param.workers || !param.maximumSegments ||
                !std::isfinite(param.extraRidge) || param.extraRidge < 0 ||
                !std::isfinite(param.relocationDuration) ||
                param.relocationDuration <= 0 || !param.maximumAssignments ||
                !param.maximumCells || !param.maximumPivots ||
                (param.relocation != PathRelocation::Disabled &&
                 param.relocation != PathRelocation::Exhaustive) ||
                (param.progress != PathProgress::Fast &&
                 param.progress != PathProgress::Hybrid &&
                 param.progress != PathProgress::CertifiedFullCell) ||
                (param.progress == PathProgress::CertifiedFullCell &&
                 param.relocation == PathRelocation::Disabled) ||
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
            return fitObserved(data, targets, [](const Segment &) {});
        }

        /** @brief Stream accepted traversal segments before continuation
         * finishes.
         * @param data Finite sample-by-feature design.
         * @param targets Finite sample targets.
         * @param accepted Synchronous const-segment callback, including
         * relocations. Endpoint evaluations and canonical xi coordinates are
         * finalized in the returned result. Callback exceptions propagate; the
         * callback must not reenter this solve.
         * @return Ordinary continuation result, including partial status.
         * @tparam Accepted Concrete segment consumer.
         */
        template <class Accepted>
        Result fitObserved(const Matrix<Scalar> &data,
                           const Vector<Scalar> &targets,
                           Accepted accepted) const
        {
            detail::validateData(data, targets);
            if (m_Param.cancellation.stop_requested())
            {
                Result result;
                result.status = Status::Cancelled;
                return result;
            }
            auto &a = data;
            auto &b = targets;
            /*if (m_Param.withIntercept)
            {
                a.rowwise() -= data.colwise().mean();
                b.array() -= targets.mean();
            }*/
            // const Vector<Scalar> c =
            // (b.transpose()*a).transpose();
            // std::optional<Matrix<Scalar>> gram;
            const bool directionFirst =
                m_Param.directionFirst &&
                m_Param.stopping == StoppingMode::FirstPositive &&
                m_Param.progress != PathProgress::CertifiedFullCell;
            /*if (!m_Param.avoidGram && !directionFirst)
            {
                gram.emplace(a.transpose() * a);
                // if (!gram->allFinite())
                //     throw std::overflow_error(
                //         "BCRNEW normal equations overflow");
            }*/
            // if (!c.allFinite())
            //     throw std::overflow_error("BCRNEW normal equations
            //     overflow");
            const Index n = a.cols();
            const auto coefficients = m_Model.coefficients(a, b, m_Param.beta);
            for (const auto *vector : {&coefficients.q, &coefficients.kappa,
                                       &coefficients.a, &coefficients.h})
            {
                if (vector->size() != n) // || !vector->allFinite())
                    throw std::invalid_argument(
                        "invalid path model coefficient dimensions");
            }

            if ((coefficients.kappa.array() < 0).any())
            {
                throw std::invalid_argument("negative canonical curvature");
            }

            /*if ((!coefficients.finitePositiveThresholds ||
                 (coefficients.kappa.array() == 0).any()) &&
                !directionFirst)
            {
                Result result;
                result.status = Status::UnsupportedBoundaryPath;
                result.beta = m_Param.beta;
                result.extraRidge = m_Param.extraRidge;
                result.coefficients = coefficients;
                result.modelVersion = curvatureIdentity(
                    coefficients.modelVersion, m_Param.extraRidge);
                result.dataIdentity = coefficients.dataIdentity;
                if (m_Param.delta == 0)
                {
                    const Vector<Scalar> x =
                        detail::fitDirectRidge<Scalar, true>(
                            a, b, m_Param.beta + m_Param.extraRidge,
                            a.rows() < a.cols())
                            .x;
                    // if (!x.allFinite())
                    //{
                    //     result.status = Status::NumericalFailure;
                    //     return result;
                    // }
                    result.solution = Solution<Scalar>(
                        0, x,
                        Vector<Scalar>(((a * x - b).transpose() * a))
                            .transpose());
                    if (m_Param.withIntercept)
                        result.solution.intercept = (targets - data * x).mean();
                    result.evaluation = evaluateCurvature(
                        data, targets, coefficients, result.solution,
                        m_Param.beta, m_Param.extraRidge,
                        m_Param.withIntercept);
                    result.ridgePlateau = result.solution;
                    result.xiOriginKnown = true;
                    result.status = Status::Complete;
                }
                return result;
            }*/

            const Scalar stationarityTolerance =
                m_Param.stationarityTolerance > 0
                    ? m_Param.stationarityTolerance
                    : m_Param.tolerance;
            const Scalar eventTolerance = m_Param.eventTolerance > 0
                                              ? m_Param.eventTolerance
                                              : m_Param.tolerance;
            const Scalar gramNorm = /*
                 gram ? gram->norm() : */
                detail::gramFrobeniusNorm(a);
            const Scalar correlationNorm =
                (b.transpose() * a).norm(); // c.norm();
            auto rawGradient = [&](const Vector<Scalar> &value) {
                const Vector<Scalar> gradient =
                    ((a * value - b).transpose() * a).transpose();
                return gradient;
            };
            auto normalGradient =
                [&](const Vector<Scalar> &value) -> Vector<Scalar> {
                // if (gram)
                //     return *gram * value - c;
                return rawGradient(value);
            };
            auto validateWithGradient = [&](const Vector<Scalar> &value,
                                            Scalar threshold,
                                            const Vector<Scalar> &gradient) {
                return optimality(value, threshold, coefficients, gramNorm,
                                  correlationNorm, gradient);
            };
            auto validate = [&](const Vector<Scalar> &value, Scalar threshold) {
                const Vector<Scalar> gradient = rawGradient(value);
                return validateWithGradient(value, threshold, gradient);
            };
            Vector<Scalar> highX = Vector<Scalar>::Zero(n);
            const auto numberOfZeros =
                (coefficients.kappa.array() == 0).count();
            if (directionFirst && numberOfZeros != 0)
            {
                std::vector<Index> free;
                free.reserve(numberOfZeros);
                for (Index i = 0; i < n; ++i)
                {
                    if (coefficients.kappa[i] == 0)
                    {
                        free.push_back(i);
                    }
                }
                Matrix<Scalar> freeData(a.rows(), Index(free.size()));
                for (Index j = 0; j < Index(free.size()); ++j)
                {
                    freeData.col(j) = a.col(free[std::size_t(j)]);
                }
                const Vector<Scalar> freeX =
                    detail::fitDirectRidge<Scalar, true>(
                        freeData, b, m_Param.beta + m_Param.extraRidge,
                        freeData.rows() < freeData.cols())
                        .x;
                for (Index j = 0; j < Index(free.size()); ++j)
                {
                    highX[free[std::size_t(j)]] = freeX[j];
                }
            }
            // Vector<Scalar> highGradient = -c;
            // if (!highX.isZero(Scalar(0)))
            //{
            //     highGradient = rawGradient(highX);
            // }
            Vector<Scalar> highGradient = rawGradient(highX);
            Scalar zeroDelta = 0;
            for (Index i = 0; i < n; ++i)
            {
                if (coefficients.kappa[i] > 0)
                {
                    if (!(coefficients.a[i] > 0) || !(coefficients.h[i] > 0))
                    {
                        throw std::invalid_argument(
                            "unrepresentable positive path threshold");
                    }
                    zeroDelta = std::max(zeroDelta, std::abs(highGradient[i]) /
                                                        coefficients.a[i]);
                }
            }
            // if (!std::isfinite(zeroDelta))
            //{
            //     throw std::overflow_error("BCRNEW threshold overflow");
            // }
            const int tau =
                m_Param.strategy == Strategy::SequentialFromZeroSolution ? 1
                                                                         : -1;
            const Scalar target = m_Param.delta < 0
                                      ? (tau == 1 ? Scalar(0) : zeroDelta)
                                      : m_Param.delta;

            Result result;
            result.segments.reserve(m_Param.maximumSegments);
            auto appendSegment = [&](Segment segment) {
                result.segments.push_back(std::move(segment));
                accepted(result.segments.back());
            };
            result.beta = m_Param.beta;
            result.extraRidge = m_Param.extraRidge;
            result.coefficients = coefficients;
            result.modelVersion = curvatureIdentity(coefficients.modelVersion,
                                                    m_Param.extraRidge);
            result.dataIdentity = coefficients.dataIdentity;
            if constexpr (requires { m_Model.omega; })
            {
                result.omega = m_Model.omega;
            }
            State state;
            state.ambient.reserve(n);
            Vector<Scalar> x = highX;
            Vector<Scalar> ridgeX = highX;
            Scalar delta = zeroDelta;
            Scalar ridgeDelta = zeroDelta;

            // Cache both endpoint plateaus even for target or partial paths.
            if (zeroDelta > 0 || directionFirst)
            {
                const bool samples =
                    (m_Param.avoidGram || directionFirst) && a.rows() < n;
                Matrix<Scalar> ridge;
                if (samples)
                {
                    ridge.noalias() = a * a.transpose();
                }
                // else if (gram)
                //{
                //     ridge = *gram;
                // }
                else
                {
                    ridge.noalias() = a.transpose() * a;
                }
                ridge.diagonal().array() += m_Param.beta + m_Param.extraRidge;
                // if (!ridge.allFinite())
                //{
                //     throw std::overflow_error("BCRNEW ridge system
                //     overflow");
                // }
                Eigen::LDLT<Matrix<Scalar>> factor(ridge);
                ++result.factorizations;
                if (factor.info() != Eigen::Success)
                {
                    result.status = Status::NumericalFailure;
                    return result;
                }
                if (samples)
                {
                    ridgeX = a.transpose() * factor.solve(b);
                }
                else
                {
                    ridgeX = factor.solve(
                        (b.transpose() * a).transpose()); // factor.solve(c);
                }
                // if (!ridgeX.allFinite())
                //{
                //     result.status = Status::NumericalFailure;
                //     return result;
                // }
                //  A full-support ridge lift uses the same signed
                //  factorization. Proper subsets are rebuilt, never extracted
                //  from an inverse.
                /*if (!directionFirst && !samples && tau == -1 &&
                    (ridgeX.array() != Scalar(0)).all())
                {
                    const Vector<Scalar> signs = ridgeX.unaryExpr(
                        [](Scalar v) { return Utils<Scalar>::sign(v); });
                    state.S = signs.asDiagonal() * ridge * signs.asDiagonal();
                    Matrix<Scalar> ridgeInverse =
                        factor.solve(Matrix<Scalar>::Identity(n, n));
                    state.inverse =
                        signs.asDiagonal() * ridgeInverse * signs.asDiagonal();
                }*/
                for (Index i = 0; i < n; ++i)
                {
                    if (ridgeX[i] != 0 && coefficients.kappa[i] > 0)
                    {
                        ridgeDelta =
                            std::min(ridgeDelta,
                                     std::abs(ridgeX[i]) / coefficients.h[i]);
                    }
                }
            }
            if (tau == -1)
            {
                x = ridgeX;
                delta = ridgeDelta;
            }
            auto solution = [&](const Vector<Scalar> &v, Scalar d) {
                return Solution<Scalar>{d, v, normalGradient(v),
                                        m_Param.withIntercept
                                            ? (targets - data * v).mean()
                                            : Scalar(0)};
                // if (m_Param.withIntercept)
                //     s.intercept = (targets - data * v).mean();
                // return s;
            };
            result.solution = solution(x, delta);
            Vector<Scalar> anchorGradient = rawGradient(x);
            if (validateWithGradient(x, delta, anchorGradient) >
                    stationarityTolerance * Scalar(100) ||
                validate(ridgeX, Scalar(0)) >
                    stationarityTolerance * Scalar(100))
            {
                result.status = Status::NumericalFailure;
                return result;
            }
            result.ridgePlateau = solution(ridgeX, ridgeDelta);
            result.zeroPlateau = solution(highX, zeroDelta);
            auto finish = [&]() {
                if (m_Param.delta < 0 && result.status == Status::Complete)
                {
                    auto terminal =
                        tau == 1 ? *result.ridgePlateau : *result.zeroPlateau;
                    terminal.delta = result.solution.delta;
                    if ((terminal.x - result.solution.x).norm() >
                        m_Param.tolerance * Scalar(50) *
                            (1 + terminal.x.norm()))
                    {
                        if (m_Param.relocation == PathRelocation::Disabled)
                        {
                            result.status = Status::RelocationRequired;
                        }
                        else if (result.segments.size() >=
                                 m_Param.maximumSegments)
                        {
                            result.status = Status::SegmentLimit;
                        }
                        else
                        {
                            const Scalar residual =
                                validate((terminal.x + result.solution.x) / 2,
                                         terminal.delta);
                            if (residual > stationarityTolerance * Scalar(100))
                            {
                                result.status = Status::NumericalFailure;
                            }
                            else
                            {
                                appendSegment({result.solution, terminal,
                                               residual, true});
                                result.solution = terminal;
                                ++result.relocations;
                            }
                        }
                    }
                }
                result.fullPath = (m_Param.delta < 0 || zeroDelta == 0) &&
                                  result.status == Status::Complete;
                result.evaluation = evaluateCurvature(
                    data, targets, coefficients, result.solution, m_Param.beta,
                    m_Param.extraRidge, m_Param.withIntercept);
                for (auto &segment : result.segments)
                {
                    segment.beginEvaluation = evaluateCurvature(
                        data, targets, coefficients, segment.begin,
                        m_Param.beta, m_Param.extraRidge,
                        m_Param.withIntercept);
                    segment.endEvaluation = evaluateCurvature(
                        data, targets, coefficients, segment.end, m_Param.beta,
                        m_Param.extraRidge, m_Param.withIntercept);
                }
                result.curve = result.segments;
                if (tau == 1)
                {
                    std::reverse(result.curve.begin(), result.curve.end());
                    for (auto &segment : result.curve)
                    {
                        std::swap(segment.begin, segment.end);
                        std::swap(segment.beginEvaluation,
                                  segment.endEvaluation);
                    }
                }
                Scalar xi = result.curve.empty()
                                ? ridgeDelta
                                : result.curve.front().begin.delta;
                result.xiOriginKnown =
                    tau == -1 || result.fullPath || zeroDelta == 0;
                Scalar duration = 0;
                for (auto &segment : result.curve)
                {
                    segment.xiBegin = xi;
                    const Scalar length =
                        segment.relocation
                            ? m_Param.relocationDuration
                            : segment.end.delta - segment.begin.delta;
                    xi += length;
                    segment.xiEnd = xi;
                    if (segment.relocation)
                    {
                        duration += length;
                    }
                }
                result.xiZero = zeroDelta + duration;
            };
            if (zeroDelta == 0 || tau * (delta - target) <= 0)
            {
                result.solution = solution(x, target);
                finish();
                return result;
            }
            if (tau == -1 && m_Param.delta < 0 && delta > 0)
            {
                appendSegment(
                    {solution(x, 0), result.solution, validate(x, delta)});
            }

            const auto start = std::chrono::high_resolution_clock::now();
            RegimeLabels old(n, tau == 1 ? 5 : 0);
            RegimeLabels regimes(n);
            std::vector<State> workerStates(m_Param.workers);
            std::set<RegimeLabels> exhaustedCells;
            Vector<Scalar> signs(n);
            while (tau * (delta - target) > 0)
            {
                if (m_Param.cancellation.stop_requested())
                {
                    result.status = Status::Cancelled;
                    break;
                }
                if (result.segments.size() == m_Param.maximumSegments)
                {
                    result.status = Status::SegmentLimit;
                    break;
                }
                const Vector<Scalar> g = normalGradient(x);
                // Vector<Scalar> signs(n);
                // RegimeLabels regimes(n);
                // std::vector<Index> boundary;
                std::size_t boundarySize = 0;
                const Scalar eps = eventTolerance * (1 + delta + x.norm() +
                                                     g.norm() / m_Param.beta);
                for (Index i = 0; i < n; ++i)
                {
                    const Scalar u = std::abs(x[i]);
                    signs[i] = u > eps ? Utils<Scalar>::sign(x[i])
                                       : (g[i] != 0 ? -Utils<Scalar>::sign(g[i])
                                                    : Scalar(1));
                    if (coefficients.kappa[i] == 0)
                    {
                        regimes[i] = 8; // Unrestricted ridge stationarity.
                    }
                    else if (u > eps)
                    {
                        if (std::abs(u - coefficients.h[i] * delta) <= eps)
                        {
                            regimes[i] = (old[i] <= 1 ? 1 : 2);
                            ++boundarySize;
                        }
                        else
                        {
                            regimes[i] = u > coefficients.h[i] * delta ? 0 : 3;
                        }
                    }
                    else if (std::abs(std::abs(g[i]) / coefficients.a[i] -
                                      delta) <= eps)
                    {
                        regimes[i] = (old[i] <= 4 ? 4 : 5);
                        ++boundarySize;
                    }
                    else
                    {
                        regimes[i] =
                            std::abs(g[i]) / coefficients.a[i] <= eps ? 7 : 6;
                    }
                }

                std::vector<Index> boundary;
                boundary.reserve(boundarySize);
                for (Index i = 0; i < n; ++i)
                {
                    if (regimes[i] == 1 || regimes[i] == 2 || regimes[i] == 4 ||
                        regimes[i] == 5)
                    {
                        boundary.push_back(i);
                    }
                }
                state.ambient.clear();
                if (directionFirst && m_Param.virtualAlternatives)
                {
                    for (Index i = 0; i < n; ++i)
                    {
                        if (regimes[i] <= 5 || regimes[i] == 8)
                        {
                            state.ambient.push_back(i);
                        }
                    }
                }
                // Vector<Scalar> signedGramAnchor = Vector<Scalar>::Zero(n);
                // std::optional<Matrix<Scalar>> signedGram;
                // if (gram)
                //{
                //     signedGram.emplace(signs.asDiagonal() * *gram *
                //                        signs.asDiagonal());
                // }
                // else
                //{
                // Near-zero sign selection need not agree with sign(x).
                // Match D*Q*D*abs(x), the unchanged regime anchor.
                // const Vector<Scalar> signedAnchor =
                // signs.cwiseProduct(x.cwiseAbs());
                const Vector<Scalar> signedGramAnchor = signs.cwiseProduct(
                    Vector<Scalar>(a.transpose() *
                                   (a * signs.cwiseProduct(x.cwiseAbs()))));
                //}
                const Vector<Scalar> ct =
                    signs.cwiseProduct((b.transpose() * a).transpose());
                const Scalar bound = tau * (delta - target);
                const detail::BoundaryKeyLayout boundaryLayout(
                    regimes,
                    directionFirst && m_Param.virtualAlternatives ||
                            m_Param.progress == PathProgress::CertifiedFullCell
                        ? std::span<const Index>{}
                        : std::span<const Index>{boundary},
                    switched);
                std::set<detail::BoundaryKey> visited;
                std::vector<detail::BoundaryKey> pending;
                std::set<detail::BoundaryKey> scheduled;
                auto queueBranches = [&](const RegimeLabels &parent,
                                         const std::vector<Index> &blockers) {
                    const auto packed = boundaryLayout.encode(parent);
                    for (auto it = blockers.rbegin(); it != blockers.rend();
                         ++it)
                    {
                        auto child = packed;
                        boundaryLayout.replace(child, std::size_t(*it),
                                               switched(parent[*it]));
                        if (!visited.contains(child) &&
                            scheduled.insert(child).second)
                            pending.push_back(std::move(child));
                    }
                };
                Candidate accepted;
                bool numericalFailure = false;
                auto test = [&](const RegimeLabels &r, State &local,
                                std::stop_token token = {}) {
                    auto trial = evaluate(
                        a, signs, signedGramAnchor, nullptr, ct, x.cwiseAbs(),
                        delta, tau, bound, r, local, coefficients,
                        token.stop_possible() ? token : m_Param.cancellation,
                        &x);

                    if (trial.step > 0)
                    {
                        const Vector<Scalar> next = signs.cwiseProduct(trial.u);
                        for (Scalar t : {Scalar(0), Scalar(.5), Scalar(1)})
                        {
                            const Vector<Scalar> value = (1 - t) * x + t * next;
                            const Vector<Scalar> *gradient = &anchorGradient;
                            if (t == Scalar(.5))
                            {
                                trial.midpointGradient = rawGradient(value);
                                gradient = &trial.midpointGradient;
                            }
                            else if (t == Scalar(1))
                            {
                                trial.endpointGradient = rawGradient(value);
                                gradient = &trial.endpointGradient;
                            }
                            if (validateWithGradient(
                                    value, delta - tau * t * trial.step,
                                    *gradient) >
                                stationarityTolerance * Scalar(100))
                            {
                                trial.step = 0;
                                trial.numericalFailure = true;
                                break;
                            }
                        }
                    }
                    if (trial.step > 0 && m_Param.extendFirstPositive &&
                        m_Param.stopping == StoppingMode::FirstPositive)
                    {
                        const Vector<Scalar> endpoint =
                            signs.cwiseProduct(trial.u);
                        const Scalar extended = detail::extendOptimalityRay(
                            a, b, coefficients,
                            m_Param.beta + m_Param.extraRidge, x, endpoint,
                            delta, -tau, trial.step, bound,
                            stationarityTolerance,
                            token.stop_possible() ? token
                                                  : m_Param.cancellation);
                        if (extended > trial.step)
                        {
                            const Vector<Scalar> next =
                                x + extended * ((endpoint - x) / trial.step);
                            const Vector<Scalar> midpoint = (x + next) / 2;
                            const Vector<Scalar> endGradient =
                                rawGradient(next);
                            const Vector<Scalar> midGradient =
                                rawGradient(midpoint);
                            if (validateWithGradient(next,
                                                     delta - tau * extended,
                                                     endGradient) <=
                                    stationarityTolerance * Scalar(100) &&
                                validateWithGradient(midpoint,
                                                     delta - tau * extended / 2,
                                                     midGradient) <=
                                    stationarityTolerance * Scalar(100))
                            {
                                trial.u = signs.cwiseProduct(next);
                                trial.step = extended;
                                trial.endpointGradient = std::move(endGradient);
                                trial.midpointGradient = std::move(midGradient);
                            }
                        }
                        if (m_Param.cancellation.stop_requested() ||
                            token.stop_requested())
                        {
                            trial.step = 0;
                            trial.lpStatus = PathLPStatus::Cancelled;
                        }
                    }
                    return trial;
                };
                auto classify = [&](const Candidate &trial) {
                    if (trial.lpStatus == PathLPStatus::WorkLimit)
                    {
                        result.status = Status::WorkLimit;
                    }
                    if (trial.lpStatus == PathLPStatus::Cancelled)
                    {
                        result.status = Status::Cancelled;
                    }
                    if (trial.numericalFailure &&
                        !(directionFirst && m_Param.virtualAlternatives) &&
                        m_Param.selection == Selection::Deterministic &&
                        result.status == Status::Complete)
                    {
                        result.status = Status::SearchInconclusive;
                    }
                };
                auto account = [&](const Candidate &trial,
                                   bool recordStatus = true) {
                    result.pivots += trial.pivots;
                    result.factorizations += trial.factorizations;
                    result.updates += trial.updates;
                    result.directionReuses += trial.directionReuses;
                    result.virtualRefreshes += trial.virtualRefreshes;
                    result.directionRetries += trial.directionRetries;
                    if (recordStatus)
                    {
                        classify(trial);
                    }
                };
                // Fast phase: blockers refer to the old basic variables. Switch
                // the frozen batch simultaneously, then recheck rank and
                // feasibility.
                const auto assignmentsBefore = result.assignments;
                if (directionFirst && m_Param.virtualAlternatives)
                {
                    std::vector<RegimeLabels> choices(std::size_t(n),
                                                      RegimeLabels{});
                    for (Index i = 0; i < n; ++i)
                    {
                        choices[std::size_t(i)].push_back(regimes[i]);
                        if (std::binary_search(boundary.begin(), boundary.end(),
                                               i))
                        {
                            choices[std::size_t(i)].push_back(
                                switched(regimes[i]));
                        }
                    }
                    std::vector<Index> blockers;
                    const auto search = detail::searchVirtualAssignments(
                        choices, regimes, m_Param.maximumAssignments,
                        m_Param.cancellation,
                        [&](const RegimeLabels &key) {
                            if (result.status != Status::Complete)
                                return false;
                            auto trial = test(key, state);
                            account(trial);
                            ++result.assignments;
                            result.singularAssignments += trial.singular;
                            numericalFailure |= trial.numericalFailure;
                            blockers = trial.blockers;
                            if (trial.step > 0)
                            {
                                accepted = std::move(trial);
                                return true;
                            }
                            return false;
                        },
                        [&] { return blockers; }, BlockerSelection{},
                        [&]() -> std::optional<detail::VirtualSearchStatus> {
                            if (result.status == Status::WorkLimit)
                            {
                                return detail::VirtualSearchStatus::WorkLimit;
                            }
                            if (result.status == Status::Cancelled)
                            {
                                return detail::VirtualSearchStatus::Cancelled;
                            }
                            return std::nullopt;
                        });
                    if (result.status == Status::Complete && accepted.step <= 0)
                    {
                        result.status =
                            search == detail::VirtualSearchStatus::Cancelled
                                ? Status::Cancelled
                            : search == detail::VirtualSearchStatus::WorkLimit
                                ? Status::WorkLimit
                                : Status::Complete;
                    }
                    if (search == detail::VirtualSearchStatus::Unresolved)
                    {
                        numericalFailure = true;
                    }
                }
                while (!(directionFirst && m_Param.virtualAlternatives) &&
                       m_Param.progress != PathProgress::CertifiedFullCell &&
                       visited.insert(boundaryLayout.encode(regimes)).second)
                {
                    if (m_Param.cancellation.stop_requested())
                    {
                        result.status = Status::Cancelled;
                        break;
                    }
                    if (result.assignments - assignmentsBefore >=
                        m_Param.maximumAssignments)
                    {
                        result.status = Status::WorkLimit;
                        break;
                    }
                    Candidate trial = test(regimes, state);
                    account(trial);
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
                    queueBranches(regimes, trial.blockers);
                    for (Index i : trial.blockers)
                    {
                        regimes[i] = switched(regimes[i]);
                    }
                }
                // Restore independent individual alternatives after a repeated
                // simultaneous batch. Every child gets fresh current blockers.
                while (accepted.step <= 0 && !pending.empty() &&
                       result.status == Status::Complete)
                {
                    if (m_Param.cancellation.stop_requested())
                    {
                        result.status = Status::Cancelled;
                        break;
                    }
                    auto packed = std::move(pending.back());
                    pending.pop_back();
                    if (!visited.insert(packed).second)
                    {
                        continue;
                    }
                    if (result.assignments - assignmentsBefore >=
                        m_Param.maximumAssignments)
                    {
                        result.status = Status::WorkLimit;
                        break;
                    }
                    auto child = regimes;
                    boundaryLayout.decode(packed, child);
                    auto trial = test(child, state);
                    account(trial);
                    ++result.assignments;
                    numericalFailure |= trial.numericalFailure;
                    result.singularAssignments += trial.singular;
                    if (trial.step > 0)
                    {
                        accepted = std::move(trial);
                        regimes = std::move(child);
                        break;
                    }
                    queueBranches(child, trial.blockers);
                }
                if (!(directionFirst && m_Param.virtualAlternatives) &&
                    accepted.step <= 0 &&
                    m_Param.progress != PathProgress::CertifiedFullCell &&
                    result.status == Status::Complete)
                {
                    // A vector counter avoids overflow and imposes no 64-bit
                    // limit on the number of boundary coordinates. Memory is
                    // bounded by the fast-phase visited set plus one batch per
                    // worker.
                    std::vector<bool> bits(boundary.size(), false);
                    bool more = true;
                    while (more && accepted.step <= 0 &&
                           result.status == Status::Complete)
                    {
                        if (m_Param.cancellation.stop_requested())
                        {
                            result.status = Status::Cancelled;
                            break;
                        }
                        if (result.assignments - assignmentsBefore >=
                            m_Param.maximumAssignments)
                        {
                            result.status = Status::WorkLimit;
                            break;
                        }
                        std::vector<RegimeLabels> batch;
                        while (more && batch.size() < m_Param.workers &&
                               result.assignments - assignmentsBefore +
                                       batch.size() <
                                   m_Param.maximumAssignments)
                        {
                            auto r = regimes;
                            for (std::size_t j = 0; j < boundary.size(); ++j)
                                r[boundary[j]] = r[boundary[j]] <= 2
                                                     ? (bits[j] ? 2 : 1)
                                                     : (bits[j] ? 5 : 4);
                            if (!visited.contains(boundaryLayout.encode(r)))
                            {
                                batch.push_back(std::move(r));
                            }
                            std::size_t j = 0;
                            for (; j < bits.size() && bits[j]; ++j)
                            {
                                bits[j] = false;
                            }
                            if (j == bits.size())
                            {
                                more = false;
                            }
                            else
                            {
                                bits[j] = true;
                            }
                        }
                        if (m_Param.workers == 1)
                        {
                            for (const auto &r : batch)
                            {
                                Candidate trial = test(r, state);
                                account(trial);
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
                            std::stop_source batchStop;
                            std::stop_callback propagate(
                                m_Param.cancellation,
                                [&] { batchStop.request_stop(); });
                            auto trials = m_Strategies.searchExecutor.execute(
                                batch.size(), m_Param.workers,
                                [&](std::size_t j) {
                                    auto trial = test(batch[j], workerStates[j],
                                                      batchStop.get_token());
                                    if (trial.step > 0)
                                    {
                                        auto expected = batch.size();
                                        const bool selected =
                                            winner.compare_exchange_strong(
                                                expected, j);
                                        if (selected && m_Param.selection ==
                                                            Selection::Fast)
                                            batchStop.request_stop();
                                    }
                                    return trial;
                                });
                            for (const auto &trial : trials)
                            {
                                account(trial, false);
                                ++result.assignments;
                                numericalFailure |= trial.numericalFailure;
                                result.singularAssignments += trial.singular;
                            }
                            std::size_t chosen = winner.load();
                            if (m_Param.selection == Selection::Deterministic)
                            {
                                chosen = 0;
                                while (chosen < trials.size() &&
                                       trials[chosen].step <= 0)
                                {
                                    classify(trials[chosen]);
                                    if (result.status != Status::Complete)
                                        break;
                                    ++chosen;
                                }
                            }
                            if (chosen < trials.size() &&
                                result.status == Status::Complete)
                            {
                                classify(trials[chosen]);
                                accepted = std::move(trials[chosen]);
                                regimes = batch[chosen];
                            }
                            else if (chosen == trials.size())
                            {
                                for (const auto &trial : trials)
                                    classify(trial);
                            }
                        }
                    }
                }
                if (result.status != Status::Complete)
                {
                    break;
                }
                if (accepted.step <= 0 &&
                    m_Param.relocation == PathRelocation::Exhaustive &&
                    m_Param.progress != PathProgress::Fast)
                {
                    CanonicalPathSearch<Scalar> search;
                    // Exhaustive relocation still uses the dense cell backend.
                    auto cell = search.search(
                        a.transpose() * a, (b.transpose() * a).transpose(),
                        coefficients, m_Param.beta, m_Param.extraRidge, delta,
                        tau, bound, m_Strategies.regimeSolver,
                        m_Param.tolerance, m_Param.maximumCells,
                        m_Param.maximumPivots, m_Param.workers,
                        m_Param.selection == Selection::Deterministic,
                        m_Param.cancellation, exhaustedCells,
                        m_Strategies.searchExecutor);
                    result.cells += cell.tested;
                    result.pivots += cell.pivots;
                    if (cell.step > 0 && m_Param.progressTolerance > 0 &&
                        cell.step <= m_Param.progressTolerance * (1 + delta))
                    {
                        result.status = Status::SearchInconclusive;
                        break;
                    }
                    if (cell.step > 0)
                    {
                        const Scalar newDelta =
                            (std::abs(cell.step - bound) <=
                             m_Param.tolerance * (1 + delta))
                                ? target
                                : (delta - tau * cell.step);
                        Scalar residual = 0;
                        const Vector<Scalar> destinationGradient =
                            rawGradient(cell.destination);
                        Vector<Scalar> endpointGradient =
                            rawGradient(cell.endpoint);
                        for (Scalar t : {Scalar(0), Scalar(0.5), Scalar(1)})
                        {
                            const Vector<Scalar> connection =
                                (1 - t) * x + t * cell.destination;
                            const Vector<Scalar> continuation =
                                (1 - t) * cell.destination + t * cell.endpoint;
                            const Vector<Scalar> connectionGradient =
                                t == 0   ? anchorGradient
                                : t == 1 ? destinationGradient
                                         : rawGradient(connection);
                            const Vector<Scalar> continuationGradient =
                                t == 0   ? destinationGradient
                                : t == 1 ? endpointGradient
                                         : rawGradient(continuation);
                            residual = std::max(
                                residual,
                                validateWithGradient(connection, delta,
                                                     connectionGradient));
                            residual = std::max(
                                residual, validateWithGradient(
                                              continuation,
                                              (1 - t) * delta + t * newDelta,
                                              continuationGradient));
                        }
                        if (residual > stationarityTolerance * Scalar(100))
                        {
                            result.status = Status::NumericalFailure;
                            break;
                        }
                        const bool relocate =
                            (cell.destination - x).norm() >
                            m_Param.tolerance * Scalar(10) * (1 + x.norm());
                        if (result.segments.size() + 1 + (relocate ? 1 : 0) >
                            m_Param.maximumSegments)
                        {
                            result.status = Status::SegmentLimit;
                            break;
                        }
                        auto destination = solution(cell.destination, delta);
                        if (relocate)
                        {
                            appendSegment(
                                {result.solution, destination, residual, true});
                            ++result.relocations;
                        }
                        auto endpoint = solution(cell.endpoint, newDelta);
                        appendSegment({relocate ? destination : result.solution,
                                       endpoint, residual});
                        result.solution = endpoint;
                        x = cell.endpoint;
                        anchorGradient = std::move(endpointGradient);
                        delta = newDelta;
                        state = State{};
                        if (m_Param.progress == PathProgress::CertifiedFullCell)
                            exhaustedCells.insert(cell.key);
                        for (Index i = 0; i < n; ++i)
                            old[i] = cell.key[i] == 0   ? 6
                                     : cell.key[i] <= 2 ? 3
                                                        : 0;
                        continue;
                    }
                    result.status = cell.status == PathLPStatus::Cancelled
                                        ? Status::Cancelled
                                    : cell.status == PathLPStatus::WorkLimit
                                        ? Status::WorkLimit
                                        : Status::SearchInconclusive;
                    break;
                }
                if (accepted.step <= 0)
                {
                    result.status =
                        directionFirst && m_Param.virtualAlternatives
                            ? Status::SearchInconclusive
                        : numericalFailure
                            ? Status::NumericalFailure
                            : (std::same_as<Model, BCRKSIModel<Scalar>>
                                   ? Status::ExhaustedSearch
                                   : Status::RelocationRequired);
                    break;
                }
                Vector<Scalar> next = signs.cwiseProduct(accepted.u);
                const Scalar nextDelta = accepted.step == bound
                                             ? target
                                             : delta - tau * accepted.step;
                Scalar residual = 0;
                assert(
                    accepted.midpointGradient.size() == n &&
                    accepted.endpointGradient.size() == n &&
                    "accepted segments must own their raw validation products");
                for (Scalar t : {Scalar(0), Scalar(0.5), Scalar(1)})
                {
                    const Vector<Scalar> &gradient =
                        t == 0            ? anchorGradient
                        : t == Scalar(.5) ? accepted.midpointGradient
                                          : accepted.endpointGradient;
                    residual = std::max(
                        residual,
                        validateWithGradient((1 - t) * x + t * next,
                                             (1 - t) * delta + t * nextDelta,
                                             gradient));
                }
                if (residual > stationarityTolerance * Scalar(100))
                {
                    result.status = Status::NumericalFailure;
                    break;
                }
                auto end = solution(next, nextDelta);
                appendSegment({result.solution, end, residual});
                result.solution = std::move(end);
                x = std::move(next);
                anchorGradient = std::move(accepted.endpointGradient);
                delta = nextDelta;
                std::swap(old, regimes); // old = regimes;
            }
            const auto stop = std::chrono::high_resolution_clock::now();
            const auto durationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(stop -
                                                                      start);
            std::cout << "\n processed in " << durationUs << "\n";
            finish();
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
            /** @brief Unsigned active Gram columns for the fixed fit design. */
            detail::GramColumns<Scalar> columns;
            typename PartitionRegimeAdvance<Scalar, Strategies,
                                            DirectionBackend>::Workspace
                direction; ///< Worker-local direction dictionary.
            std::vector<Index>
                ambient; ///< Fixed support of the current anchor alternatives.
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
            /** @brief Raw-operator midpoint gradient. */
            Vector<Scalar> midpointGradient;
            /** @brief Raw-operator endpoint gradient. */
            Vector<Scalar> endpointGradient;
            /** @brief Frozen identities of zero-step blocking boundary
             * variables. */
            std::vector<Index> blockers;
            /** @brief Whether rank preprocessing was required. */
            bool singular = false;
            /** @brief Whether numerical failure prevented complete LP
             * evaluation. */
            bool numericalFailure = false;
            PathLPStatus lpStatus =
                PathLPStatus::Optimal; ///< Auxiliary outcome when a generic
                                       ///< solve was required.
            std::size_t pivots =
                0; ///< Generic LP pivots consumed by this assignment.
            std::size_t factorizations =
                0;                   ///< Full rank-revealing decompositions.
            std::size_t updates = 0; ///< Successful column update attempts.
            std::size_t directionReuses = 0;  ///< Reused direction dictionary.
            std::size_t virtualRefreshes = 0; ///< Virtual transform refreshes.
            std::size_t directionRetries = 0; ///< Checked-update retries.
        };
        /** @brief Exchange the two assignments at a boundary coordinate.
         * @param r Boundary regime label, one of 1, 2, 4 or 5.
         * @return Opposite boundary assignment.
         */
        static RegimeCode switched(RegimeCode r)
        {
            assert((r == 1 || r == 2 || r == 4 || r == 5) &&
                   "only boundary assignments can be switched");
            return static_cast<RegimeCode>(r == 1   ? 2
                                           : r == 2 ? 1
                                           : r == 4 ? 5
                                                    : 4);
        }

        /** @brief Compute normalized BCR stationarity violation.
         * @param x Coefficients to validate.
         * @param delta Nonnegative BCR threshold.
         * @param coefficients Fixed model construction coefficients.
         * @param gramNorm Frobenius norm of the fixed Gram matrix.
         * @param correlationNorm Norm of the fixed design-target correlations.
         * @param originalGradient Gradient evaluated using the original
         * operator.
         * @return Maximum stationarity violation divided by problem scale.
         */
        Scalar optimality(const Vector<Scalar> &x, Scalar delta,
                          const PathCoefficients<Scalar> &coefficients,
                          Scalar gramNorm, Scalar correlationNorm,
                          const Vector<Scalar> &originalGradient) const
        {
            const auto &g = originalGradient;
            Scalar residual = 0;
            for (Index i = 0; i < x.size(); ++i)
            {
                Scalar e =
                    coefficients.kappa[i] == 0
                        ? std::abs(g[i] +
                                   (m_Param.beta + m_Param.extraRidge) * x[i])
                    : std::abs(x[i]) <= m_Param.tolerance
                        ? std::max(Scalar(0),
                                   std::abs(g[i]) - coefficients.a[i] * delta)
                        : std::abs(
                              g[i] +
                              (std::abs(x[i]) >= coefficients.h[i] * delta
                                   ? (m_Param.beta + m_Param.extraRidge) * x[i]
                                   : (m_Param.extraRidge - coefficients.q[i]) *
                                             x[i] +
                                         coefficients.a[i] * delta *
                                             Utils<Scalar>::sign(x[i])));
                residual = std::max(residual, e);
            }
            const Scalar scale = 1 + correlationNorm + gramNorm * x.norm() +
                                 m_Param.beta * (delta + x.norm());
            if (!g.allFinite() || !std::isfinite(scale) ||
                !std::isfinite(residual))
                return std::numeric_limits<Scalar>::infinity();
            return residual / scale;
        }

        /** @brief Solve one regime LP while preserving the input anchor.
         * @param data Centered or original design.
         * @param signs Coordinate signs at the fixed anchor.
         * @param signedGramAnchor Signed Gram product at the fixed anchor.
         * @param signedGram Optional legacy signed Gram for unchanged
         * arithmetic.
         * @param c Signed target correlations.
         * @param anchor Immutable coefficient magnitudes at the anchor.
         * @param delta Anchor threshold.
         * @param tau Traversal sign, plus one from zero or minus one from
         * ridge.
         * @param bound Remaining positive distance to the requested target.
         * @param r Fixed coordinate regime assignments.
         * @param state Worker-local factorization and update cache.
         * @param coefficients Fixed model construction coefficients.
         * @param token External or batch-local cooperative cancellation token.
         * @param physicalAnchor Original signed coefficients; direction
         * searches preserve this point even when near-zero sign classification
         * differs.
         * @return Feasible candidate, blockers or explicit numerical failure
         * information.
         */
        Candidate evaluate(const Matrix<Scalar> &data,
                           const Vector<Scalar> &signs,
                           const Vector<Scalar> &signedGramAnchor,
                           const Matrix<Scalar> *signedGram,
                           const Vector<Scalar> &c,
                           const Vector<Scalar> &anchor, Scalar delta, int tau,
                           Scalar bound, const RegimeLabels &r, State &state,
                           const PathCoefficients<Scalar> &coefficients,
                           std::stop_token token,
                           const Vector<Scalar> *physicalAnchor = nullptr) const
        {
            if (token.stop_requested())
            {
                Candidate out;
                out.lpStatus = PathLPStatus::Cancelled;
                return out;
            }
            if (m_Param.directionFirst &&
                m_Param.stopping == StoppingMode::FirstPositive &&
                m_Param.progress != PathProgress::CertifiedFullCell)
            {
                const Index n = anchor.size();
                RegimeLabels key(std::size_t(n), 0);
                for (Index i = 0; i < n; ++i)
                {
                    if (r[i] == 8)
                        key[i] = 5;
                    else if (r[i] <= 1)
                        key[i] = signs[i] > 0 ? 3 : 4;
                    else if (r[i] <= 4)
                        key[i] = signs[i] > 0 ? 1 : 2;
                }

                auto system = PartitionRegimeBuilder<Scalar>{}.build(
                    data, c, coefficients, m_Param.beta + m_Param.extraRidge,
                    key, state.columns,
                    m_Param.virtualAlternatives ? &state.ambient : nullptr,
                    signs);

                PartitionAdvanceRequest<Scalar> request;
                request.anchor =
                    physicalAnchor ? *physicalAnchor
                                   : Vector<Scalar>(signs.cwiseProduct(anchor));
                request.delta = delta;
                request.direction = -tau;
                request.bound = bound;
                request.tolerance = m_Param.feasibilityTolerance > 0
                                        ? m_Param.feasibilityTolerance
                                        : m_Param.tolerance;
                request.rankTolerance = m_Param.rankTolerance > 0
                                            ? m_Param.rankTolerance
                                            : m_Param.tolerance;
                request.eventTolerance = m_Param.eventTolerance > 0
                                             ? m_Param.eventTolerance
                                             : m_Param.tolerance;
                request.progressTolerance = m_Param.progressTolerance;
                request.maximumPivots = m_Param.maximumPivots;
                request.directionFirst = true;
                request.firstPositive = true;
                request.virtualAlternatives = m_Param.virtualAlternatives;
                request.maximumDirectionUpdates =
                    m_Param.maximumDirectionUpdates;
                request.reuse = m_Param.reuseDictionary;
                request.cancellation = token;

                const auto trial =
                    PartitionRegimeAdvance<Scalar, Strategies,
                                           DirectionBackend>{m_Strategies}
                        .advance(system, request, state.direction);

                Candidate out;
                out.step = trial.step;
                out.lpStatus = trial.status;
                out.singular = trial.singular;
                out.pivots = trial.pivots;
                out.factorizations = trial.factorizations;
                out.updates = trial.updates;
                out.directionReuses = trial.reuses;
                out.virtualRefreshes = trial.virtualRefreshes;
                out.directionRetries = trial.directionRetries;
                out.numericalFailure =
                    trial.status == PathLPStatus::NumericalFailure ||
                    trial.status == PathLPStatus::Unbounded;
                if (trial.step > 0)
                    out.u = signs.cwiseProduct(trial.endpoint);
                for (Index i : trial.blockers)
                    if (r[i] == 1 || r[i] == 2 || r[i] == 4 || r[i] == 5)
                        out.blockers.push_back(i);
                return out;
            }

            const Index n = c.size();
            Matrix<Scalar> S = Matrix<Scalar>::Zero(n, n);
            assert(data.cols() == n && signs.size() == n &&
                   signedGramAnchor.size() == n && anchor.size() == n &&
                   "regime solve must preserve anchor dimensions");
            assert(static_cast<Index>(r.size()) == n &&
                   coefficients.a.size() == n && coefficients.q.size() == n &&
                   coefficients.h.size() == n &&
                   "regime data must cover every coordinate");
            assert((tau == -1 || tau == 1) &&
                   "continuation direction must be signed unit traversal");
            std::vector<Index> active;
            for (Index i = 0; i < n; ++i)
                if (r[i] <= 4)
                    active.push_back(i);
            if (!signedGram)
                state.columns.update(data, active);
            const auto &products = state.columns.products;
            Index column = 0;
            Vector<Scalar> a = Vector<Scalar>::Zero(n), p = anchor, D(n), q(n),
                           rhs = c, ell = Vector<Scalar>::Ones(n);
            for (Index i = 0; i < n; ++i)
            {
                assert(r[i] <= 7 && "unknown BCR regime label");
                D[i] = r[i] <= 1 ? -1 : 1;
                if (r[i] <= 4)
                {
                    if (signedGram)
                        S.col(i) = signedGram->col(i);
                    else
                        S.col(i) = signs.cwiseProduct(products.col(column++)) *
                                   signs[i];
                    ell[i] = coefficients.h[i];
                    if (r[i] <= 1)
                        S(i, i) += m_Param.beta + m_Param.extraRidge;
                    else
                    {
                        S(i, i) += m_Param.extraRidge - coefficients.q[i];
                        a[i] = -tau * coefficients.a[i];
                        rhs[i] -= delta * coefficients.a[i];
                    }
                }
                else
                {
                    S(i, i) =
                        r[i] == 7 ? -2 * coefficients.a[i] : coefficients.a[i];
                    p[i] = r[i] == 7
                               ? delta / 2
                               : (c[i] - (signedGram
                                              ? signedGram->row(i).dot(anchor)
                                              : signedGramAnchor[i])) /
                                     coefficients.a[i];
                    if (r[i] == 7)
                    {
                        a[i] = -tau * coefficients.a[i];
                        rhs[i] -= delta * coefficients.a[i];
                    }
                }
            }
            q = D.cwiseProduct(delta * ell - p);
            const Scalar tol = m_Param.feasibilityTolerance > 0
                                   ? m_Param.feasibilityTolerance
                                   : m_Param.tolerance;
            const Scalar rankTolerance = m_Param.rankTolerance > 0
                                             ? m_Param.rankTolerance
                                             : m_Param.tolerance;
            Candidate out;
            // The upper slack subtracts threshold-sized quantities, including
            // gradients divided by small model coefficients. Test its relative
            // feasibility in those units, rather than against an absolute
            // tolerance. Keep the anchor fixed and validate accepted segments.
            const bool infeasibleSlack =
                (q.array() < -tol * Scalar(50) *
                                 (Scalar(1) + (delta * ell).array().abs() +
                                  p.array().abs()))
                    .any();
            if ((S * p - rhs).norm() > tol * Scalar(50) * (1 + rhs.norm()) ||
                p.minCoeff() < -tol * Scalar(50) || infeasibleSlack)
            {
                out.numericalFailure = true;
                return out;
            }
            Matrix<Scalar> inverse;
            bool reused = m_Param.reuseDictionary && state.S.rows() == n &&
                          state.inverse.rows() == n && state.updates < 32;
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
                    ++out.updates;
                }
                // A full inverse residual is cubic. Audit periodically; every
                // direction actually used below receives a quadratic residual
                // check, independently of this audit and segment validation.
                if (reused &&
                    (!inverse.allFinite() ||
                     (state.updates % 8 == 7 &&
                      (S * inverse - Matrix<Scalar>::Identity(n, n)).norm() >
                          tol * Scalar(50) * (1 + S.norm() * inverse.norm()))))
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
                if (diagonal &&
                    (S.diagonal().array().abs() >
                     rankTolerance * S.diagonal().cwiseAbs().maxCoeff())
                        .all())
                    inverse = S.diagonal().cwiseInverse().asDiagonal();
                else
                {
                    auto linearAlgebra = m_Strategies.linearAlgebra;
                    lu = linearAlgebra.factor(S, rankTolerance);
                    ++out.factorizations;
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
                // Column updates can lose digits when a small diagonal is
                // replaced by a data column. Refine the direction against the
                // actual dictionary before extending it over a long interval.
                const Vector<Scalar> directionResidual = S * v + a;
                v -= inverse * directionResidual;
                const Scalar directionScale =
                    1 + a.norm() + S.norm() * v.norm();
                if (!v.allFinite() || !std::isfinite(directionScale) ||
                    (S * v + a).norm() > tol * Scalar(50) * directionScale)
                {
                    state = State{};
                    if (reused)
                    {
                        // Retry this same fixed-anchor assignment once with
                        // no cached inverse. A cold failure cannot recurse.
                        auto retry =
                            evaluate(data, signs, signedGramAnchor, signedGram,
                                     c, anchor, delta, tau, bound, r, state,
                                     coefficients, token);
                        retry.updates += out.updates;
                        retry.factorizations += out.factorizations;
                        return retry;
                    }
                    out.numericalFailure = true;
                    return out;
                }
            }
            Vector<Scalar> w = D.cwiseProduct(-tau * ell - v);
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
                Matrix<Scalar> A = Matrix<Scalar>::Zero(rows, vars);
                A.block(0, 0, n, 1) = -v;
                A.block(n, 0, n, 1) = -w;
                A.block(0, 1, n, k) = -N;
                A.block(0, 1 + k, n, k) = N;
                const Matrix<Scalar> DN = D.asDiagonal() * N;
                A.block(n, 1, n, k) = DN;
                A.block(n, 1 + k, n, k) = -DN;
                A(2 * n, 0) = 1;
                Vector<Scalar> b(rows);
                b.head(n) = p.cwiseMax(0);
                b.segment(n, n) = q.cwiseMax(0);
                b[2 * n] = bound;
                Vector<Scalar> objective = Vector<Scalar>::Zero(vars);
                objective[0] = 1;
                auto backend = m_Strategies.regimeSolver;
                auto solved = backend.solve(
                    A, b, objective, tol, m_Param.maximumPivots, token,
                    m_Param.stopping == StoppingMode::FirstPositive);
                out.pivots = solved.pivots;
                if (solved.status != PathLPStatus::Optimal &&
                    solved.status != PathLPStatus::Positive)
                {
                    out.numericalFailure = true;
                    out.lpStatus = solved.status;
                    return out;
                }
                const auto &z = solved.x;
                step = z[0];
                p += v * step + N * (z.segment(1, k) - z.segment(1 + k, k));
            }
            if (std::abs(step - bound) <= tol * (1 + delta) && step > 0)
                step = bound;
            // A rounded, unchanged threshold is not parameter progress. Its
            // pre-pivot blockers still drive switches/exhaustive alternatives.
            if (delta - tau * step == delta)
                step = 0;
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
        Model m_Model;           ///< Owned fixed model adapter.
        Strategies m_Strategies; ///< Static solver backend composition.
    };
} // namespace l0l2::linearmodel::leastsquares
