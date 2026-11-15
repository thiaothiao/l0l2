/** @file
 * @brief Cardinality-first path state, exact coverage, completion and
 * observation contracts.
 */
#pragma once
#include <l0l2/leastsquares/cardinality/exact.hpp>
#include <set>
#include <span>
#include <type_traits>
#include <variant>
#include <vector>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Explicit value-search termination. */
    enum class CardinalityPathStatus
    {
        Ready,
        Partial,
        Complete,
        Cancelled,
        Failure,
        RecordingFailure
    };
    /** @brief Activity-proven representative, including a symbolic zero tail.
     */
    struct CardinalitySegment
    {
        CardinalityRegion domain; ///< Exact original parameter scope.
        std::size_t support = 0;  ///< Actual witness ID.
        std::size_t proof = 0;    ///< Scoped proof dependency.
    };
    /** @brief Connected value coverage for one exact representative, retaining
     * the original scoped certificates. */
    struct CardinalityMergedSegment
    {
        CardinalityRegion domain; ///< Union of the source coverage domains.
        std::size_t support = 0;  ///< Shared exact witness ID.
        std::vector<std::size_t>
            proofs; ///< Source proof IDs in segment order; each retains its
                    ///< original domain in the result's proof graph.
    };
    /** @brief Several discovered cardinalities can share one exact handshake.
     */
    struct CardinalityHandshake
    {
        CardinalityRational rho = 0;   ///< Exact parameter.
        CardinalityRational value = 0; ///< Exact original optimum.
        std::vector<std::size_t>
            witnesses;         ///< All explicitly discovered tied supports.
        std::size_t proof = 0; ///< Point/value certificate.
    };
    /** @brief Suspended original value interval with its valid current point
     * bounds. */
    struct CardinalityPendingInterval
    {
        std::size_t task = 0;     ///< Stable task owner.
        std::size_t version = 0;  ///< Geometry generation at dispatch.
        CardinalityRegion domain; ///< Required unresolved original domain.
        std::size_t left = 0;     ///< Certified left witness.
        std::size_t right = 0;    ///< Certified right witness.
        std::optional<CardinalityRational> rho; ///< Fixed query, if prepared.
        CardinalityRational lower =
            0; ///< Valid query lower bound, or zero before preparation.
        CardinalityRational upper =
            0; ///< Actual candidate value at the prepared query.
    };
    /** @brief Committed stopping metadata, distinct from mathematical
     * certificates. */
    struct CardinalityRunState
    {
        CardinalityPathStatus status =
            CardinalityPathStatus::Ready; ///< Search termination.
        bool pathComplete = false;        ///< Full value coverage.
        bool classificationComplete =
            false;                  ///< All actual cardinalities classified.
        bool traceComplete = true;  ///< Observation completeness.
        std::size_t valueNodes = 0; ///< Original value-search work.
        std::size_t completionNodes = 0; ///< Optional classification work.
        std::vector<CardinalityPendingInterval>
            pending; ///< Every unresolved original interval.
    };
    /** @brief Numerical continuation diagnostics; these never certify the
     * original value path. */
    struct CardinalityRelaxationObservation
    {
        std::string backend; ///< Caller-supplied relaxation/model label.
        CardinalityRational deltaBegin =
            0; ///< Exact encoding of the numerical starting threshold.
        CardinalityRational deltaEnd =
            0; ///< Exact encoding of the numerical ending threshold.
        std::vector<std::size_t>
            supports; ///< Original-target refits of endpoints and midpoint.
        bool relocation = false; ///< Fixed-threshold representative change.
    };
    /** @brief Separate completion-query request, never created by default. */
    struct CardinalityCompletionTask
    {
        Index cardinality = 0;       ///< Actual cardinality to investigate.
        CardinalityRational rho = 0; ///< Known possible singleton handshake.
    };
    /** @brief Read-only optional completion context; constructed only in
     * enabled specializations. */
    struct CardinalityCompletionContext
    {
        std::span<const CardinalityRecord> records; ///< Current primary vector.
        std::size_t maximumTasks = 0; ///< Remaining scheduling allowance.
    };
    /** @brief Default policy adds no tie-search tasks or contexts. */
    struct NoCardinalityCompletion
    {
        static constexpr bool enabled =
            false; ///< Discard optional search code at compile time.
        /** @brief Disabled policy implementation.
         * @param context Unused completion context.
         * @return No tasks.
         */
        std::vector<CardinalityCompletionTask>
        propose(const CardinalityCompletionContext &context) const
        {
            (void)context;
            return {};
        }
    };
    /** @brief Optional fixed-handshake witness searches, separate from
     * value-path stopping. */
    struct CompleteUnknownCardinalities
    {
        static constexpr bool enabled =
            true; ///< Optional completion is enabled.
        /** @brief Propose only undecided singleton locations after value
         * coverage is complete.
         * @param context Immutable current vector and task cap.
         * @return Fixed-cardinality queries sharing the normal executor.
         */
        std::vector<CardinalityCompletionTask>
        propose(const CardinalityCompletionContext &context) const
        {
            std::vector<CardinalityCompletionTask> out;
            for (std::size_t k = 0; k < context.records.size() &&
                                    out.size() < context.maximumTasks;
                 ++k)
            {
                const auto &record = context.records[k];
                if (record.status == CardinalityStatus::Unknown &&
                    !record.possibleActivity.empty &&
                    record.possibleActivity.upper &&
                    record.possibleActivity.lower ==
                        *record.possibleActivity.upper)
                    out.push_back({Index(k), record.possibleActivity.lower});
            }
            return out;
        }
    };
    /** @brief Static optional-completion contract.
     * @tparam Policy Concrete completion policy.
     */
    template <class Policy>
    concept CardinalityCompletionPolicy =
        requires(Policy &policy, const CardinalityCompletionContext &context) {
            typename std::bool_constant<Policy::enabled>;
            {
                policy.propose(context)
            } -> std::same_as<std::vector<CardinalityCompletionTask>>;
        };

    /** @brief Current observable state, independent of the selected execution
     * order.
     * @tparam Scalar Approximation precision.
     */
    template <CardinalityScalar Scalar> struct CardinalityPathResult
    {
        std::uint64_t target = 0; ///< Original target hash, verified against
                                  ///< its complete signature internally.
        CardinalityPathStatus status =
            CardinalityPathStatus::Ready; ///< Value-work status.
        bool pathComplete =
            false; ///< Exact coverage of every rho through the symbolic tail.
        bool cardinalityClassificationComplete =
            false; ///< All n+1 records terminal, independently of pathComplete.
        bool traceComplete = true; ///< False after optional recording failure.
        std::size_t processedValueNodes = 0; ///< Actual original point work.
        std::size_t processedCompletionNodes =
            0; ///< Separately budgeted optional work.
        std::size_t unresolvedIntervals =
            0; ///< Includes all required work, including in-flight tasks before
               ///< a public return.
        std::vector<CardinalityPendingInterval>
            pending; ///< Required gaps and scoped fixed-query bounds.
        std::vector<CardinalitySupport<Scalar>>
            supports; ///< Owned actual witnesses and same-cardinality
                      ///< alternatives.
        std::vector<CardinalityRecord>
            cardinalities; ///< Primary n+1 public view.
        std::vector<CardinalitySegment>
            segments; ///< Scoped certified value coverage.
        std::vector<CardinalityHandshake>
            handshakes; ///< Shared exact ties discovered so far.
        std::vector<CardinalityProof>
            proofs; ///< Ordered proof dependency graph.
        /** @brief Merge consecutive coverage intervals sharing one exact
         * support without changing the stored certificates or search state.
         *
         * Uses the lower-endpoint order produced by the engine. Overlapping
         * domains and touching domains with at least one included boundary
         * merge. Gaps, different support IDs and explicit empty domains remain
         * separate. Equal value lines alone do not establish equal solutions.
         * @return Owned merged domains and their original scoped proof IDs.
         */
        std::vector<CardinalityMergedSegment> mergedSegments() const
        {
            std::vector<CardinalityMergedSegment> merged;
            merged.reserve(segments.size());
            for (const auto &segment : segments)
            {
                merged.push_back(
                    {segment.domain, segment.support, {segment.proof}});
                while (merged.size() > 1)
                {
                    auto &last = merged[merged.size() - 2];
                    const auto &nextPiece = merged.back();
                    const auto &next = nextPiece.domain;
                    const bool connected =
                        !last.domain.upper || next.lower < *last.domain.upper ||
                        (next.lower == *last.domain.upper &&
                         (last.domain.includeUpper || next.includeLower));
                    if (last.support == nextPiece.support &&
                        !last.domain.empty && !next.empty && connected &&
                        next.lower >= last.domain.lower)
                    {
                        if (next.lower == last.domain.lower)
                            last.domain.includeLower |= next.includeLower;
                        if (last.domain.upper)
                        {
                            if (!next.upper || *next.upper > *last.domain.upper)
                            {
                                last.domain.upper = next.upper;
                                last.domain.includeUpper = next.includeUpper;
                            }
                            else if (*next.upper == *last.domain.upper)
                                last.domain.includeUpper |= next.includeUpper;
                        }
                        last.proofs.insert(last.proofs.end(),
                                           nextPiece.proofs.begin(),
                                           nextPiece.proofs.end());
                        merged.pop_back();
                    }
                    else
                        break;
                }
            }
            return merged;
        }
        /** @brief Query an already certified representative without
         * extrapolating through gaps.
         * @param rho Finite exact nonnegative original penalty.
         * @return Owned actual witness, or nullopt on unresolved value
         * coverage.
         */
        std::optional<CardinalitySupport<Scalar>>
        solutionAt(const CardinalityRational &rho) const
        {
            if (rho < 0)
                throw std::invalid_argument("negative original rho");
            for (const auto &segment : segments)
                if (segment.domain.contains(rho))
                    return supports.at(segment.support);
            return std::nullopt;
        }
    };
    /** @brief A proposed endpoint intersection or its exact candidate
     * refutation. */
    struct CardinalityConnection
    {
        std::size_t task = 0;           ///< Stable proposal owner.
        CardinalityRegion domain;       ///< Endpoint assumptions' scope.
        std::size_t left = 0;           ///< Registered left endpoint line.
        std::size_t right = 0;          ///< Registered right endpoint line.
        CardinalityRational rho = 0;    ///< Exact proposed intersection.
        CardinalityRational height = 0; ///< Endpoint common height.
        std::optional<std::size_t>
            improving; ///< Strictly improving actual witness when refuted.
    };
    /** @brief Typed committed observation. */
    enum class CardinalityEventKind
    {
        Header,
        Support,
        Proof,
        CardinalityUpdated,
        CardinalityExcluded,
        CardinalityUnknown,
        Segment,
        Handshake,
        TaskSuspended,
        Finished,
        RunState,
        Relaxation,
        HandshakeProposed,
        HandshakeRefuted
    };
    /** @brief Owned, versioned event payload; no borrowed Eigen views.
     * @tparam Scalar Approximation precision.
     */
    template <CardinalityScalar Scalar> struct CardinalityEvent
    {
        std::uint64_t target = 0; ///< Original target identity.
        std::size_t sequence = 0; ///< Unique ordered event ID.
        std::size_t task = 0; ///< Stable source task, zero for initialization.
        CardinalityEventKind kind =
            CardinalityEventKind::Header; ///< Typed payload interpretation.
        std::variant<std::string, CardinalitySupport<Scalar>, CardinalityProof,
                     CardinalityRecord, CardinalitySegment,
                     CardinalityHandshake, CardinalityRunState,
                     CardinalityRelaxationObservation, CardinalityConnection>
            payload; ///< Owned committed data.
        std::optional<Index>
            cardinality; ///< Primary-vector index for record events.
        std::size_t geometryVersion =
            0; ///< Committed geometry generation; sequence orders replay.
    };
    /** @brief Observation outcome, never an optimization certificate. */
    enum class CardinalitySinkResult
    {
        Success,
        Failed
    };
    /** @brief Empty default observer. */
    struct NullCardinalitySink
    {
        static constexpr bool enabled =
            false; ///< No observation payloads, calls or state.
        /** @brief Ignore a committed observation.
         * @param event Unused event.
         * @return Success.
         * @tparam Event Event type.
         */
        template <class Event>
        CardinalitySinkResult publish(const Event &event) const noexcept
        {
            (void)event;
            return CardinalitySinkResult::Success;
        }
        /** @brief No-op flush.
         * @return Success.
         */
        CardinalitySinkResult flush() const noexcept
        {
            return CardinalitySinkResult::Success;
        }
    };
    /** @brief Concrete sink capability.
     * @tparam Sink Observation strategy.
     * @tparam Scalar Input precision.
     */
    template <class Sink, class Scalar>
    concept CardinalitySink =
        requires(Sink &sink, const CardinalityEvent<Scalar> &event) {
            typename std::bool_constant<Sink::enabled>;
            { sink.publish(event) } -> std::same_as<CardinalitySinkResult>;
            { sink.flush() } -> std::same_as<CardinalitySinkResult>;
        };
    /** @brief Observation-only state, present only in enabled specializations.
     */
    struct CardinalityObservationState
    {
        std::size_t sequence = 0; ///< Next log ID.
        bool failed = false;      ///< Sticky optional-observation failure.
        std::set<std::size_t>
            refuted; ///< Optional once-per-proposal refutation diagnostics.
    };
    /** @brief Empty compile-time disabled optional state. */
    struct CardinalityEmptyState
    {
    };
} // namespace l0l2::linearmodel::leastsquares
