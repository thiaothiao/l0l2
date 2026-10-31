/** @file
 * @brief Cardinality-indexed certified original sparse full path and disjoint
 * interval coordination.
 */
#pragma once
#include <chrono>
#include <l0l2/leastsquares/cardinality/execution.hpp>
#include <l0l2/leastsquares/cardinality/oracle.hpp>
#include <l0l2/leastsquares/cardinality/state.hpp>
#include <string_view>
#include <typeinfo>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Target and finite query controls; concurrency belongs to the
     * execution policy.
     * @tparam Scalar Original input precision.
     */
    template <CardinalityScalar Scalar> struct CardinalityPathOptions
    {
        Scalar beta = 1;              ///< Original positive ridge.
        bool withIntercept = false;   ///< Exact free-intercept centering.
        std::size_t nodeQuantum = 32; ///< Worker checkpoint granularity.
        std::size_t innerWork =
            256; ///< Optional existing numerical solver work per node.
        bool strictRecording = false; ///< Suspend after optional sink failure.
    };
    /** @brief Shared-record, exact-rho engine; optional features have
     * compile-time capabilities.
     * @tparam Scalar Original input precision.
     * @tparam Execution Sequential or bounded pool execution.
     * @tparam Proposal Existing numerical proposal backend.
     * @tparam Completion Disabled-by-default actual-cardinality completion.
     * @tparam Sink Disabled-by-default ordered observation.
     */
    template <CardinalityScalar Scalar,
              class Execution = CardinalitySequentialExecution,
              class Proposal = CardinalityNumericalProposal<Scalar>,
              class Completion = NoCardinalityCompletion,
              class Sink = NullCardinalitySink>
        requires CardinalityExecution<Execution> &&
                 CardinalityProposal<Proposal, Scalar> &&
                 CardinalityCompletionPolicy<Completion> &&
                 CardinalitySink<Sink, Scalar>
    class CardinalityPath
    {
        friend struct CardinalityCheckpoint; ///< Exact frontier persistence,
                                             ///< implemented in checkpoint.hpp.
        using Support =
            CardinalitySupport<Scalar>; ///< Immutable actual witness type.
        using Session = CardinalityPointSession<
            Scalar, Proposal>; ///< Concrete worker-local point state.
        /** @brief One coordinator-owned disjoint interval or optional existence
         * task. */
        struct Task
        {
            std::size_t id = 0; ///< Stable ownership ID.
            CardinalityRegion
                domain; ///< Owned interior and shared certified boundaries.
            std::size_t left = 0;        ///< Left actual support.
            std::size_t right = 0;       ///< Right actual support.
            std::size_t leftProof = 0;   ///< Left optimality dependency.
            std::size_t rightProof = 0;  ///< Right optimality dependency.
            CardinalityRational rho = 0; ///< Fixed point query once prepared.
            std::shared_ptr<Session>
                session; ///< Exclusively worker-mutated while busy.
            std::shared_ptr<const Session>
                inherited; ///< Quiescent parent cache; immutable factors only
                           ///< are shared by child workers.
            std::optional<Index>
                completion;    ///< Optional actual-cardinality existence query.
            bool busy = false; ///< Counted in value termination until joined.
            std::size_t processedBefore =
                0; ///< Cumulative worker count at dispatch, including
                   ///< exceptional work.
            bool done = false; ///< Prevent duplicate splitting/retirement.
            std::size_t version = 0; ///< Immutable dispatch generation.
        };
        /** @brief Essential cross-worker discovery, independent of optional
         * observation. */
        struct Discovery
        {
            std::uint64_t target = 0;               ///< Fixed original target.
            std::size_t task = 0;                   ///< Source owner.
            std::shared_ptr<const Support> support; ///< Owned immutable refit.
        };
        /** @brief Essential coordinator mailbox, never a numerical-work lock.
         */
        struct Mailbox
        {
            std::mutex mutex; ///< Protect only short message transfers.
            std::deque<Discovery>
                discoveries; ///< Validated by the coordinator.
        };
        /** @brief Optional completion state, absent in the default
         * specialization. */
        struct CompletionState
        {
            std::map<Index, Task> tasks; ///< Independent optional searches.
        };
        /** @brief Scoped original lower sample and its exact derivation. */
        struct Sample
        {
            CardinalityRational rho;   ///< Exact original sample parameter.
            CardinalityRational lower; ///< Certified global lower value.
            std::size_t proof;         ///< Lower provenance.
        };
        /** @brief Coordinator ownership of one reserved, in-flight worker
         * quantum. */
        struct Flight
        {
            std::size_t task; ///< Stable source owner.
            std::optional<Index>
                completion; ///< Which budget/accounting domain owns the task.
            std::size_t reserved; ///< Reserved global work units.
            std::future<CardinalityPointProgress>
                result; ///< Worker completion synchronization.
        };
        std::shared_ptr<const CardinalityModel<Scalar>>
            model_; ///< Shared immutable exact target.
        CardinalityPathOptions<Scalar>
            options_;           ///< Immutable execution controls.
        Execution executor_;    ///< One global concurrency budget.
        Proposal proposal_;     ///< Copied into each numerical worker session.
        Completion completion_; ///< Optional completion strategy.
        CardinalityRefitter<Scalar>
            refitter_; ///< Coordinator-local bulk/endpoint refit cache.
        CardinalityPathResult<Scalar>
            state_; ///< Core public mathematical state.
        std::map<std::vector<Index>, std::size_t>
            supportIndex_; ///< Collision-checked support identity.
        std::vector<std::shared_ptr<const Support>>
            supports_; ///< Immutable registry alternatives.
        std::vector<std::size_t>
            supportProof_; ///< Refit proof per immutable support.
        std::map<std::size_t, Task>
            tasks_; ///< All value-task ownership, including retired parents.
        std::vector<Sample>
            samples_; ///< Scoped exact original lower information.
        std::shared_ptr<Mailbox> mailbox_ =
            std::make_shared<Mailbox>(); ///< Owned across worker exceptions.
        std::size_t nextTask_ = 1;       ///< Never-reused ownership IDs.
        std::size_t geometryVersion_ =
            0;                  ///< Monotone committed geometry generation.
        std::size_t ridge_ = 0; ///< Actual unrestricted ridge witness.
        std::size_t uniqueness_ = 0; ///< Rho-zero exact uniqueness proof.
        std::size_t sourceTask_ =
            0; ///< Core ownership used for task accounting and diagnostics.
        [[no_unique_address]] std::conditional_t<
            Completion::enabled, CompletionState, CardinalityEmptyState>
            completionState_; ///< No default completion queues.
        [[no_unique_address]] std::conditional_t<
            Sink::enabled, CardinalityObservationState, CardinalityEmptyState>
            observation_; ///< No default observation buffers.
        /** @brief Publish lazily after committing a mathematical state
         * transition.
         * @param kind Typed transition.
         * @param payload Lazy owned payload factory.
         * @param k Optional cardinality index.
         * @tparam Payload Factory type.
         */
        template <class Payload>
        void emit(CardinalityEventKind kind, Payload payload,
                  std::optional<Index> k = {})
        {
            if constexpr (Sink::enabled)
            {
                if (observation_.failed)
                    return;
                try
                {
                    CardinalityEvent<Scalar> event{
                        model_->identity, observation_.sequence++,
                        sourceTask_,      kind,
                        payload(),        k};
                    event.geometryVersion = geometryVersion_;
                    observation_.failed =
                        sink.publish(event) != CardinalitySinkResult::Success;
                }
                catch (...)
                {
                    observation_.failed = true;
                }
                if (observation_.failed)
                    state_.traceComplete = false;
            }
        }
        /** @brief Add an auditable scoped proof, checking definition order.
         * @param kind Exact rule.
         * @param domain Parameter scope.
         * @param dependencies Earlier proof IDs.
         * @param witnesses Already registered actual support IDs.
         * @param lower Original lower evidence.
         * @param upper Original upper evidence.
         * @return Stable proof ID.
         */
        std::size_t proof(CardinalityProofKind kind, CardinalityRegion domain,
                          std::vector<std::size_t> dependencies = {},
                          std::vector<std::size_t> witnesses = {},
                          CardinalityRational lower = 0,
                          CardinalityRational upper = 0)
        {
            const auto id = state_.proofs.size();
            for (auto dependency : dependencies)
                if (dependency >= id)
                    throw std::logic_error("proof dependency not defined");
            for (auto support : witnesses)
                if (support >= supports_.size())
                    throw std::logic_error("proof witness not defined");
            state_.proofs.push_back({id, kind, std::move(domain),
                                     std::move(dependencies),
                                     std::move(witnesses), std::move(lower),
                                     std::move(upper), sourceTask_});
            {
                if constexpr (Sink::enabled)
                    emit(CardinalityEventKind::Proof,
                         [&] { return state_.proofs.back(); });
            }
            return id;
        }
        /** @brief Commit every actual-cardinality discovery without waiting for
         * point completion.
         * @param candidate Worker-owned exact refit.
         * @return Stable actual-support ID.
         */
        std::size_t publish(std::shared_ptr<const Support> candidate)
        {
            if (auto found = supportIndex_.find(candidate->indices);
                found != supportIndex_.end())
            {
                if (supports_[found->second]->cost != candidate->cost ||
                    supports_[found->second]->coefficients !=
                        candidate->coefficients)
                    throw std::logic_error("same-target refit mismatch");
                return found->second;
            }
            auto record = std::make_shared<Support>(*candidate);
            record->id = supports_.size();
            const auto id = record->id;
            supportIndex_.emplace(record->indices, id);
            supports_.push_back(record);
            ++geometryVersion_;
            {
                if constexpr (Sink::enabled)
                    emit(CardinalityEventKind::Support,
                         [&] { return *record; });
            }
            const auto refit = proof(CardinalityProofKind::Refit, {}, {}, {id},
                                     record->cost, record->cost);
            supportProof_.push_back(refit);
            const auto k = record->indices.size();
            auto &entry = state_.cardinalities[k];
            if (!entry.interceptUpper || record->cost < *entry.interceptUpper)
            {
                entry.interceptUpper = record->cost;
                entry.bestActualCandidate = id;
            }
            if (entry.status == CardinalityStatus::Initial)
                entry.status = CardinalityStatus::InProgress;
            entry.evidence.push_back(refit);
            ++entry.version;
            {
                if constexpr (Sink::enabled)
                    emit(
                        CardinalityEventKind::CardinalityUpdated,
                        [&] { return entry; }, Index(k));
            }
            if constexpr (Sink::enabled)
            {
                for (const auto &[taskId, item] : tasks_)
                    if (item.session && !item.done &&
                        value(id, item.rho) < value(item.left, item.rho) &&
                        observation_.refuted.insert(taskId).second)
                    {
                        if constexpr (Sink::enabled)
                            emit(CardinalityEventKind::HandshakeRefuted, [&] {
                                return CardinalityConnection{
                                    taskId,    item.domain,
                                    item.left, item.right,
                                    item.rho,  value(item.left, item.rho),
                                    id};
                            });
                    }
            }
            return id;
        }
        /** @brief Drain only core messages, retaining stale-version candidates
         * for the same target. */
        void discoveries()
        {
            std::deque<Discovery> pending;
            {
                std::lock_guard lock(mailbox_->mutex);
                pending.swap(mailbox_->discoveries);
            }
            for (auto &message : pending)
            {
                if (message.target != model_->identity)
                    throw std::logic_error("foreign worker target");
                sourceTask_ = message.task;
                publish(std::move(message.support));
            }
            if (!pending.empty())
                classify();
        }
        /** @brief Evaluate a registered actual upper line.
         * @param id Witness identity.
         * @param rho Exact original penalty.
         * @return Exact original value.
         */
        CardinalityRational value(std::size_t id,
                                  const CardinalityRational &rho) const
        {
            return supports_.at(id)->cost + rho * supports_[id]->indices.size();
        }
        /** @brief Select the shared best original candidate without discarding
         * alternatives.
         * @param rho Exact original query.
         * @return Stable upper witness.
         */
        std::shared_ptr<const Support>
        incumbent(const CardinalityRational &rho) const
        {
            auto best = supports_.front();
            for (const auto &support : supports_)
                if (support->cost + rho * support->indices.size() <
                    best->cost + rho * best->indices.size())
                    best = support;
            return best;
        }
        /** @brief Commit a scoped exact lower sample and propagate paid/actual
         * intercept lower bounds.
         * @param rho Original query parameter.
         * @param lower Global original lower certificate.
         * @param source Existing provenance.
         */
        void sample(const CardinalityRational &rho,
                    const CardinalityRational &lower, std::size_t source)
        {
            auto found =
                std::find_if(samples_.begin(), samples_.end(),
                             [&](const auto &old) { return old.rho == rho; });
            if (found != samples_.end() && found->lower >= lower)
                return;
            if (found == samples_.end())
                samples_.push_back({rho, lower, source});
            else
                *found = {rho, lower, source};
            for (std::size_t k = 0; k < state_.cardinalities.size(); ++k)
            {
                auto &record = state_.cardinalities[k];
                CardinalityRational bound = lower - rho * k;
                if (bound > record.interceptLower)
                {
                    record.interceptLower = bound;
                    record.evidence.push_back(
                        proof(CardinalityProofKind::InterceptLower, {},
                              {source}, {}, bound));
                    ++record.version;
                    {
                        if constexpr (Sink::enabled)
                            emit(
                                CardinalityEventKind::CardinalityUpdated,
                                [&] { return record; }, Index(k));
                    }
                }
            }
            ++geometryVersion_;
        }
        /** @brief Commit certified value coverage and retain its
         * witness/derivation.
         * @param domain Exact original domain.
         * @param support Actual representative.
         * @param source Endpoint/point geometry certificate.
         */
        void segment(CardinalityRegion domain, std::size_t support,
                     std::size_t source)
        {
            const auto evidence =
                proof(CardinalityProofKind::Segment, domain,
                      {source, supportProof_.at(support)}, {support});
            CardinalitySegment piece{std::move(domain), support, evidence};
            auto position = std::upper_bound(
                state_.segments.begin(), state_.segments.end(),
                piece.domain.lower, [](const auto &lower, const auto &old) {
                    return lower < old.domain.lower;
                });
            state_.segments.insert(position, piece);
            ++geometryVersion_;
            {
                if constexpr (Sink::enabled)
                    emit(CardinalityEventKind::Segment, [&] { return piece; });
            }
        }
        /** @brief Check exact coverage independently of cardinality statuses.
         * @return Whether the committed domains cover zero through the symbolic
         * tail.
         */
        bool coverage() const
        {
            std::vector<CardinalityRegion> domains;
            for (const auto &piece : state_.segments)
                if (!piece.domain.empty)
                    domains.push_back(piece.domain);
            std::sort(
                domains.begin(), domains.end(),
                [](const auto &a, const auto &b) { return a.lower < b.lower; });
            CardinalityRational covered = 0;
            bool started = false;
            for (const auto &domain : domains)
            {
                if (domain.lower > covered)
                    return false;
                if (!started && (!domain.contains(0)))
                    continue;
                started = true;
                if (!domain.upper)
                    return true;
                covered = std::max(covered, *domain.upper);
            }
            return false;
        }
        /** @brief Certify every registered tie at an exact globally optimal
         * point.
         * @param rho Certified original parameter.
         * @param height Certified value.
         * @param source Exact global point proof.
         */
        void handshake(const CardinalityRational &rho,
                       const CardinalityRational &height, std::size_t source)
        {
            auto found = std::find_if(
                state_.handshakes.begin(), state_.handshakes.end(),
                [&](const auto &point) { return point.rho == rho; });
            if (found == state_.handshakes.end())
            {
                state_.handshakes.push_back({rho, height, {}, source});
                found = std::prev(state_.handshakes.end());
            }
            if (found->value != height)
                throw std::logic_error("conflicting exact handshake values");
            for (const auto &support : supports_)
                if (value(support->id, rho) == height &&
                    std::find(found->witnesses.begin(), found->witnesses.end(),
                              support->id) == found->witnesses.end())
                    found->witnesses.push_back(support->id);
            {
                if constexpr (Sink::enabled)
                    emit(CardinalityEventKind::Handshake,
                         [&] { return *found; });
            }
        }
        /** @brief Collect bounds, upper-line refits and coverage assumptions
         * for a global classification.
         * @param local Existing record evidence.
         * @return Deduplicated prior proof references.
         */
        std::vector<std::size_t>
        classificationEvidence(const std::vector<std::size_t> &local) const
        {
            auto dependencies = local;
            dependencies.insert(dependencies.end(), supportProof_.begin(),
                                supportProof_.end());
            dependencies.push_back(uniqueness_);
            for (const auto &piece : state_.segments)
                dependencies.push_back(piece.proof);
            std::sort(dependencies.begin(), dependencies.end());
            dependencies.erase(
                std::unique(dependencies.begin(), dependencies.end()),
                dependencies.end());
            return dependencies;
        }
        /** @brief Derive complete activity or globally scoped exclusion without
         * optional tie searches. */
        void classify()
        {
            for (auto &point : state_.handshakes)
            {
                bool changed = false;
                for (const auto &support : supports_)
                    if (value(support->id, point.rho) == point.value &&
                        std::find(point.witnesses.begin(),
                                  point.witnesses.end(),
                                  support->id) == point.witnesses.end())
                    {
                        point.witnesses.push_back(support->id);
                        changed = true;
                    }
                if (changed)
                {
                    if constexpr (Sink::enabled)
                        emit(CardinalityEventKind::Handshake,
                             [&] { return point; });
                }
            }
            const bool complete = coverage();
            for (std::size_t k = 0; k < state_.cardinalities.size(); ++k)
            {
                auto &record = state_.cardinalities[k];
                auto before = record;
                record.possibleActivity = {};
                for (const auto &support : supports_)
                    record.possibleActivity.restrict(
                        record.interceptLower - support->cost,
                        Index(k) - Index(support->indices.size()));
                if (k != supports_[ridge_]->indices.size() &&
                    record.possibleActivity.lower == 0)
                {
                    record.possibleActivity.includeLower = false;
                    if (record.possibleActivity.upper &&
                        *record.possibleActivity.upper == 0)
                        record.possibleActivity.empty = true;
                }
                if (before.status == CardinalityStatus::SolvedEmpty)
                    record.possibleActivity.empty = true;
                if (record.interceptUpper &&
                    record.interceptLower > *record.interceptUpper)
                    throw std::logic_error(
                        "invalid actual intercept certificate");
                if (record.bestActualCandidate)
                {
                    const auto id = *record.bestActualCandidate;
                    for (const auto &piece : state_.segments)
                    {
                        CardinalityRegion active = piece.domain;
                        const Index difference =
                            Index(k) -
                            Index(supports_[piece.support]->indices.size());
                        const CardinalityRational constant =
                            supports_[id]->cost -
                            supports_[piece.support]->cost;
                        if (difference == 0)
                        {
                            if (constant != 0)
                                continue;
                        }
                        else
                        {
                            CardinalityRational crossing =
                                -constant / difference;
                            if (!active.contains(crossing))
                                continue;
                            active = {crossing, crossing};
                        }
                        if (std::find(record.certifiedActivity.begin(),
                                      record.certifiedActivity.end(),
                                      active) == record.certifiedActivity.end())
                        {
                            record.certifiedActivity.push_back(active);
                            record.evidence.push_back(proof(
                                CardinalityProofKind::FullActivity, active,
                                {piece.proof, supportProof_[id]}, {id}));
                        }
                    }
                }
                if (complete && record.status != CardinalityStatus::Solved &&
                    record.status != CardinalityStatus::SolvedEmpty)
                {
                    std::vector<CardinalityRegion> active =
                        record.certifiedActivity;
                    if (!active.empty())
                    {
                        auto domain = active.front();
                        for (const auto &part : active)
                        {
                            domain.lower = std::min(domain.lower, part.lower);
                            if (!domain.upper || !part.upper)
                                domain.upper.reset();
                            else
                                domain.upper =
                                    std::max(*domain.upper, *part.upper);
                        }
                        record.completeActivity = domain;
                        record.status = CardinalityStatus::Solved;
                        record.interceptLower = *record.interceptUpper;
                        record.evidence.push_back(proof(
                            CardinalityProofKind::FullActivity, domain,
                            classificationEvidence(record.evidence),
                            {*record.bestActualCandidate},
                            *record.interceptUpper, *record.interceptUpper));
                    }
                    else
                    {
                        std::optional<CardinalityRational> location;
                        for (const auto &point : state_.handshakes)
                        {
                            Index minimum = Index(state_.cardinalities.size()),
                                  maximum = -1;
                            for (auto id : point.witnesses)
                            {
                                const auto size =
                                    Index(supports_[id]->indices.size());
                                minimum = std::min(minimum, size);
                                maximum = std::max(maximum, size);
                            }
                            if (minimum < Index(k) && Index(k) < maximum)
                            {
                                if (location && *location != point.rho)
                                    throw std::logic_error(
                                        "nonlocal actual cardinality activity");
                                location = point.rho;
                            }
                        }
                        if (location &&
                            record.possibleActivity.contains(*location))
                            record.possibleActivity = {*location, *location};
                        else
                            record.possibleActivity.empty = true;
                        if (!record.possibleActivity.empty)
                        {
                            bool activeCompletion = false;
                            if constexpr (Completion::enabled)
                            {
                                auto found =
                                    completionState_.tasks.find(Index(k));
                                activeCompletion =
                                    found != completionState_.tasks.end() &&
                                    !found->second.done;
                            }
                            record.status = activeCompletion
                                                ? CardinalityStatus::InProgress
                                                : CardinalityStatus::Unknown;
                        }
                    }
                }
                if (record.possibleActivity.empty &&
                    record.status != CardinalityStatus::SolvedEmpty)
                {
                    if (!record.certifiedActivity.empty())
                        throw std::logic_error(
                            "excluded a witnessed active cardinality");
                    record.status = CardinalityStatus::SolvedEmpty;
                    CardinalityRegion empty;
                    empty.empty = true;
                    record.completeActivity = empty;
                    auto dependencies = classificationEvidence(record.evidence);
                    record.evidence.push_back(proof(
                        CardinalityProofKind::GlobalExclusion, {},
                        std::move(dependencies), {}, record.interceptLower));
                }
                if (record.status == CardinalityStatus::SolvedEmpty &&
                    before.status == CardinalityStatus::SolvedEmpty)
                    record.completeActivity = before.completeActivity;
                if (record != before)
                {
                    ++record.version;
                    const auto kind =
                        record.status == CardinalityStatus::SolvedEmpty
                            ? CardinalityEventKind::CardinalityExcluded
                        : record.status == CardinalityStatus::Unknown
                            ? CardinalityEventKind::CardinalityUnknown
                            : CardinalityEventKind::CardinalityUpdated;
                    {
                        if constexpr (Sink::enabled)
                            emit(kind, [&] { return record; }, Index(k));
                    }
                }
            }
            state_.pathComplete = complete;
            state_.cardinalityClassificationComplete = std::all_of(
                state_.cardinalities.begin(), state_.cardinalities.end(),
                [](const auto &record) {
                    return record.status == CardinalityStatus::Solved ||
                           record.status == CardinalityStatus::SolvedEmpty;
                });
        }
        /** @brief Exact global lower geometry from intercepts and sampled
         * concavity chords.
         * @param rho Original query parameter.
         * @return Certified original lower value.
         */
        CardinalityRational globalLower(const CardinalityRational &rho) const
        {
            std::optional<CardinalityRational> lower;
            for (std::size_t k = 0; k < state_.cardinalities.size(); ++k)
            {
                CardinalityRational line =
                    state_.cardinalities[k].interceptLower + rho * k;
                lower = lower ? std::min(*lower, line) : line;
            }
            for (const auto &a : samples_)
            {
                if (a.rho == rho)
                    *lower = std::max(*lower, a.lower);
                for (const auto &b : samples_)
                    if (a.rho < b.rho && a.rho <= rho && rho <= b.rho)
                    {
                        CardinalityRational t = (rho - a.rho) / (b.rho - a.rho);
                        *lower = std::max(*lower,
                                          CardinalityRational(
                                              (1 - t) * a.lower + t * b.lower));
                    }
            }
            return lower.value_or(CardinalityRational(0));
        }
        /** @brief Allocate a child only from certified endpoint assumptions.
         * @param a Left parameter.
         * @param b Right parameter.
         * @param left Left witness.
         * @param right Right witness.
         * @param leftProof Left certificate.
         * @param rightProof Right certificate.
         * @param inherited Quiescent parent session providing reusable exact
         * factors and refits.
         */
        void task(const CardinalityRational &a, const CardinalityRational &b,
                  std::size_t left, std::size_t right, std::size_t leftProof,
                  std::size_t rightProof,
                  std::shared_ptr<const Session> inherited = {})
        {
            if (a >= b)
                return;
            Task item;
            item.id = nextTask_++;
            item.domain = {a, b};
            item.left = left;
            item.right = right;
            item.leftProof = leftProof;
            item.rightProof = rightProof;
            item.version = geometryVersion_;
            item.inherited = std::move(inherited);
            tasks_.emplace(item.id, std::move(item));
        }
        /** @brief Resolve direct affine geometry or prepare an owned
         * fixed-query session.
         * @param item Coordinator-owned interval.
         * @return Whether a point-search dispatch is required.
         */
        bool prepare(Task &item)
        {
            sourceTask_ = item.id;
            if (item.session)
                return true;
            const auto &left = *supports_[item.left];
            const auto &right = *supports_[item.right];
            const Index drop =
                Index(left.indices.size()) - Index(right.indices.size());
            if (drop < 0 || (drop == 0 && left.cost != right.cost))
                throw std::logic_error("invalid certified endpoint order");
            if (drop == 0)
            {
                const auto source = proof(
                    CardinalityProofKind::AdjacentSlopes, item.domain,
                    {item.leftProof, item.rightProof}, {item.left, item.right});
                segment(item.domain, item.left, source);
                item.done = true;
                return false;
            }
            item.rho = (right.cost - left.cost) / drop;
            if (!item.domain.contains(item.rho))
                throw std::logic_error("certified intersection outside task");
            {
                if constexpr (Sink::enabled)
                    emit(CardinalityEventKind::HandshakeProposed, [&] {
                        return CardinalityConnection{
                            item.id,    item.domain, item.left,
                            item.right, item.rho,    value(item.left, item.rho),
                            {}};
                    });
            }
            if (drop == 1)
            {
                const auto height = value(item.left, item.rho);
                const auto source =
                    proof(CardinalityProofKind::AdjacentSlopes, item.domain,
                          {item.leftProof, item.rightProof},
                          {item.left, item.right}, height, height);
                segment({item.domain.lower, item.rho}, item.left, source);
                segment({item.rho, item.domain.upper}, item.right, source);
                sample(item.rho, height, source);
                handshake(item.rho, height, source);
                item.done = true;
                return false;
            }
            for (Index k = Index(right.indices.size()) + 1;
                 k < Index(left.indices.size()); ++k)
            {
                auto &record = state_.cardinalities[std::size_t(k)];
                if (record.status == CardinalityStatus::Initial)
                    record.status = CardinalityStatus::InProgress;
                record.queryRho = item.rho;
                ++record.version;
                {
                    if constexpr (Sink::enabled)
                        emit(
                            CardinalityEventKind::CardinalityUpdated,
                            [&] { return record; }, k);
                }
            }
            item.session = std::make_shared<Session>(
                model_, item.rho, incumbent(item.rho), proposal_, std::nullopt,
                std::nullopt, item.inherited.get());
            return true;
        }
        /** @brief Merge one exact point result after its worker has
         * relinquished ownership.
         * @param item Source task.
         * @param progress Exact additional-work result.
         */
        void commit(Task &item, const CardinalityPointProgress &progress)
        {
            sourceTask_ = item.id;
            item.busy = false;
            if (item.session->best)
                publish(item.session->best);
            if (item.completion)
            {
                if (!progress.complete)
                    return;
                auto &record =
                    state_.cardinalities[std::size_t(*item.completion)];
                if (!progress.witness)
                {
                    record.possibleActivity.empty = true;
                    record.completeActivity = record.possibleActivity;
                    record.status = CardinalityStatus::SolvedEmpty;
                    record.evidence.push_back(
                        proof(CardinalityProofKind::CompletionExhausted,
                              item.domain, record.evidence));
                    record.evidence.push_back(
                        proof(CardinalityProofKind::GlobalExclusion, {},
                              classificationEvidence(record.evidence), {},
                              record.interceptLower));
                    ++record.version;
                    {
                        if constexpr (Sink::enabled)
                            emit(
                                CardinalityEventKind::CardinalityExcluded,
                                [&] { return record; }, *item.completion);
                    }
                }
                item.done = true;
                classify();
                return;
            }
            const auto upper = item.session->value(*item.session->best);
            const auto lower = item.session->lower();
            if (lower > upper)
                throw std::logic_error(
                    "original lower exceeds actual incumbent");
            const auto source = proof(
                progress.complete ? CardinalityProofKind::PointOptimal
                                  : CardinalityProofKind::PointLower,
                {item.rho, item.rho}, {item.leftProof, item.rightProof},
                {supportIndex_.at(item.session->best->indices)}, lower, upper);
            sample(item.rho, lower, source);
            if (!progress.complete)
            {
                classify();
                return;
            }
            if (lower != upper)
                throw std::logic_error("inexact point completion");
            const auto best = supportIndex_.at(item.session->best->indices);
            const auto height = value(item.left, item.rho);
            if (upper == height)
            {
                const auto connection =
                    proof(CardinalityProofKind::Handshake, item.domain,
                          {item.leftProof, item.rightProof, source},
                          {item.left, item.right}, height, height);
                segment({item.domain.lower, item.rho}, item.left, connection);
                segment({item.rho, item.domain.upper}, item.right, connection);
                handshake(item.rho, height, source);
            }
            else
            {
                if (upper > height || item.rho <= item.domain.lower ||
                    !item.domain.upper || item.rho >= *item.domain.upper)
                    throw std::logic_error(
                        "point certificate cannot split interval");
                task(item.domain.lower, item.rho, item.left, best,
                     item.leftProof, source, item.session);
                task(item.rho, *item.domain.upper, best, item.right, source,
                     item.rightProof, item.session);
            }
            item.done = true;
            classify();
        }

      public:
        static constexpr bool completionEnabled =
            Completion::enabled; ///< Portable checkpoint capability.
        [[no_unique_address]] Sink
            sink; ///< Optional observation, outside numerical decisions.
        /** @brief Refit and publish a heuristic support in the unchanged
         * original target.
         * @param coefficients Finite original-coordinate proposal; literal
         * zeros define its support.
         * @return Stable actual-support ID after exact-zero canonicalization.
         */
        std::size_t addCandidate(const Vector<Scalar> &coefficients)
        {
            if (coefficients.size() != model_->rawData.cols() ||
                !coefficients.allFinite())
                throw std::invalid_argument(
                    "invalid cardinality candidate dimensions or coefficients");
            std::vector<Index> support;
            for (Index i = 0; i < coefficients.size(); ++i)
                if (coefficients[i] != 0)
                    support.push_back(i);
            sourceTask_ = 0;
            auto id = publish(refitter_.fit(std::move(support)));
            classify();
            return id;
        }
        /** @brief Stream existing BCR/WBCR/OTR accepted segments into the
         * original support registry.
         * @param continuation Concrete fixed-model solver exposing fitObserved.
         * @param backend Diagnostic model label, used only when recording is
         * enabled.
         * @return Original continuation result, including any stall, relocation
         * or budget status. No numerical relaxation value is imported as an
         * original lower certificate.
         * @tparam Continuation Existing concrete continuation solver type.
         */
        template <class Continuation>
        auto seedContinuation(const Continuation &continuation,
                              std::string_view backend = "BCRNEW")
        {
            return continuation.fitObserved(
                model_->rawData, model_->rawTargets, [&](const auto &segment) {
                    addRelaxationSegment(segment, backend);
                });
        }
        /** @brief Read the immutable original target used by all certificates.
         * @return Const model view, valid for the lifetime of this engine.
         */
        const CardinalityModel<Scalar> &originalModel() const noexcept
        {
            return *model_;
        }
        /** @brief Refit accepted relaxation endpoints and midpoint without
         * importing lower estimates.
         * @param segment Existing accepted traversal or relocation segment.
         * @param backend Optional diagnostic model label.
         * @tparam Segment Existing concrete continuation segment type.
         */
        template <class Segment>
        void addRelaxationSegment(const Segment &segment,
                                  std::string_view backend = "BCRNEW")
        {
            const auto first = addCandidate(segment.begin.x),
                       last = addCandidate(segment.end.x);
            const Vector<Scalar> middle = (segment.begin.x + segment.end.x) / 2;
            const auto center = addCandidate(middle);
            {
                if constexpr (Sink::enabled)
                    emit(CardinalityEventKind::Relaxation, [&] {
                        return CardinalityRelaxationObservation{
                            std::string(backend),
                            cardinalityExact(segment.begin.delta),
                            cardinalityExact(segment.end.delta),
                            {first, last, center},
                            segment.relocation};
                    });
            }
        }

        /** @brief Initialize exact endpoint certificates and the primary
         * cardinality vector.
         * @param A Original binary-valued design.
         * @param b Original response.
         * @param options Original target and query controls.
         * @param execution Global execution policy.
         * @param proposal Numerical backend prototype.
         * @param completion Optional cardinality-completion policy.
         * @param observer Optional ordered sink.
         */
        CardinalityPath(const Matrix<Scalar> &A, const Vector<Scalar> &b,
                        CardinalityPathOptions<Scalar> options = {},
                        Execution execution = {}, Proposal proposal = {},
                        Completion completion = {}, Sink observer = {})
            : model_(std::make_shared<const CardinalityModel<Scalar>>(
                  A, b, options.beta, options.withIntercept)),
              options_(options), executor_(std::move(execution)),
              proposal_(std::move(proposal)),
              completion_(std::move(completion)), refitter_(model_),
              sink(std::move(observer))
        {
            if (!options.nodeQuantum || !options.innerWork ||
                !executor_.capacity())
                throw std::invalid_argument(
                    "invalid cardinality execution controls");
            state_.target = model_->identity;
            state_.cardinalities.resize(std::size_t(A.cols()) + 1);
            {
                if constexpr (Sink::enabled)
                    emit(CardinalityEventKind::Header, [&] {
                        std::ostringstream header;
                        header.imbue(std::locale::classic());
                        header
                            << "cardinality-v1 " << model_->signature
                            << "| arithmetic=exact-rational; "
                               "loss=squared-norm; "
                               "parameter=rho; beta-delta-squared; run="
                            << std::chrono::steady_clock::now()
                                   .time_since_epoch()
                                   .count()
                            << '-' << reinterpret_cast<std::uintptr_t>(this)
                            << "; execution=" << typeid(Execution).name()
                            << "; proposal=" << typeid(Proposal).name()
                            << "; completion=" << Completion::enabled
                            << "; quantum=" << options.nodeQuantum
                            << "; innerWork=" << options.innerWork
                            << "; randomSeed=none; cplusplus=" << __cplusplus;
                        return header.str();
                    });
            }
            const auto zero = publish(refitter_.fit({}));
            std::vector<Index> all(std::size_t(A.cols()));
            std::iota(all.begin(), all.end(), Index(0));
            ridge_ = publish(refitter_.fit(std::move(all)));
            uniqueness_ = proof(
                CardinalityProofKind::RidgeUniqueness,
                {0, CardinalityRational(0)}, {supportProof_[ridge_]}, {ridge_},
                supports_[ridge_]->cost, supports_[ridge_]->cost);
            std::vector<CardinalityRational> squares;
            for (const auto &x : supports_[ridge_]->coefficients)
                squares.push_back(x * x);
            std::sort(squares.begin(), squares.end());
            for (std::size_t k = 0; k < state_.cardinalities.size(); ++k)
            {
                CardinalityRational sum = 0;
                for (std::size_t i = 0; i < squares.size() - k; ++i)
                    sum += squares[i];
                auto &record = state_.cardinalities[k];
                record.interceptLower =
                    supports_[ridge_]->cost + model_->beta * sum;
                record.evidence.push_back(
                    proof(CardinalityProofKind::RidgeGrowth, {}, {uniqueness_},
                          {ridge_}, record.interceptLower));
                ++record.version;
                {
                    if constexpr (Sink::enabled)
                        emit(
                            CardinalityEventKind::CardinalityUpdated,
                            [&] { return record; }, Index(k));
                }
            }
            if (supports_[ridge_]->indices.empty())
            {
                const auto source = proof(CardinalityProofKind::RidgeEndpoint,
                                          {}, {uniqueness_}, {ridge_},
                                          model_->constant, model_->constant);
                segment({}, zero, source);
                classify();
                state_.status = CardinalityPathStatus::Complete;
                return;
            }
            std::optional<CardinalityRational> rhoR;
            for (Index i : supports_[ridge_]->indices)
            {
                CardinalityRational value =
                    model_->beta *
                    supports_[ridge_]->coefficients[std::size_t(i)] *
                    supports_[ridge_]->coefficients[std::size_t(i)];
                rhoR = rhoR ? std::min(*rhoR, value) : value;
            }
            CardinalityRational rhoZ = 0;
            for (const auto &c : model_->correlation)
                rhoZ =
                    std::max(rhoZ, CardinalityRational(c * c / model_->beta));
            const auto left = proof(CardinalityProofKind::RidgeEndpoint,
                                    {0, *rhoR}, {uniqueness_}, {ridge_},
                                    value(ridge_, *rhoR), value(ridge_, *rhoR));
            const auto right = proof(CardinalityProofKind::ZeroEndpoint,
                                     {rhoZ, {}}, {supportProof_[zero]}, {zero},
                                     model_->constant, model_->constant);
            segment({0, *rhoR}, ridge_, left);
            segment({rhoZ, {}}, zero, right);
            sample(*rhoR, value(ridge_, *rhoR), left);
            sample(rhoZ, model_->constant, right);
            task(*rhoR, rhoZ, ridge_, zero, left, right);
            classify();
        }
        /** @brief Advance disjoint interval tasks under separate
         * value/completion budgets.
         * @param valueBudget Maximum additional original point nodes.
         * @param completionBudget Optional fixed-cardinality node budget;
         * ignored at compile time when disabled.
         * @param cancellation Cooperative cancellation source.
         * @return Owned primary vector, coverage, proofs and independent
         * completion flags.
         */
        CardinalityPathResult<Scalar> advance(std::size_t valueBudget = 100000,
                                              std::size_t completionBudget = 0,
                                              std::stop_token cancellation = {})
        {
            std::stop_source stop;
            std::stop_callback forward(cancellation,
                                       [&] { stop.request_stop(); });
            std::size_t valueUsed = 0, completionUsed = 0, valueReserved = 0,
                        completionReserved = 0;
            std::vector<Flight> flights;
            flights.reserve(executor_.capacity());
            bool failure = false;
            for (;;)
            {
                discoveries();
                for (std::size_t i = 0; i < flights.size();)
                {
                    auto &flight = flights[i];
                    if (flight.result.wait_for(std::chrono::milliseconds(0)) !=
                        std::future_status::ready)
                    {
                        ++i;
                        continue;
                    }
                    Task *item = nullptr;
                    if (flight.completion)
                    {
                        if constexpr (Completion::enabled)
                            item =
                                &completionState_.tasks.at(*flight.completion);
                    }
                    else
                        item = &tasks_.at(flight.task);
                    bool charged = false;
                    auto charge = [&](std::size_t processed) {
                        if (flight.completion)
                        {
                            completionReserved -= flight.reserved;
                            completionUsed += processed;
                            state_.processedCompletionNodes += processed;
                        }
                        else
                        {
                            valueReserved -= flight.reserved;
                            valueUsed += processed;
                            state_.processedValueNodes += processed;
                        }
                        charged = true;
                    };
                    try
                    {
                        auto progress = flight.result.get();
                        charge(progress.processed);
                        discoveries();
                        commit(*item, progress);
                    }
                    catch (...)
                    {
                        if (!charged)
                            charge(item->session->processed -
                                   item->processedBefore);
                        item->busy = false;
                        failure = true;
                        stop.request_stop();
                    }
                    flights.erase(flights.begin() + Index(i));
                }
                classify();
                if constexpr (Sink::enabled)
                    if (options_.strictRecording && observation_.failed)
                        stop.request_stop();
                if (!stop.stop_requested())
                {
                    for (auto &[id, item] : tasks_)
                    {
                        if (item.done || item.busy ||
                            flights.size() >= executor_.capacity())
                            continue;
                        if (!prepare(item))
                        {
                            classify();
                            continue;
                        }
                        if (valueUsed + valueReserved >= valueBudget)
                            continue;
                        item.session->improve(incumbent(item.rho));
                        item.session->applyLower(globalLower(item.rho));
                        const auto allocation =
                            std::min(options_.nodeQuantum,
                                     valueBudget - valueUsed - valueReserved);
                        item.busy = true;
                        item.processedBefore = item.session->processed;
                        item.version = geometryVersion_;
                        valueReserved += allocation;
                        auto session = item.session;
                        auto mailbox = mailbox_;
                        auto token = stop.get_token();
                        const auto target = model_->identity;
                        const auto inner = options_.innerWork;
                        flights.push_back(
                            {id,
                             {},
                             allocation,
                             executor_.submit([session, mailbox, token, target,
                                               id, inner, allocation] {
                                 return session->advance(
                                     allocation, inner, token,
                                     [&](auto support) {
                                         std::lock_guard lock(mailbox->mutex);
                                         mailbox->discoveries.push_back(
                                             {target, id, std::move(support)});
                                     });
                             })});
                    }
                    if constexpr (Completion::enabled)
                    {
                        if (state_.pathComplete &&
                            completionUsed + completionReserved <
                                completionBudget)
                        {
                            const CardinalityCompletionContext context{
                                state_.cardinalities, executor_.capacity()};
                            for (const auto &request :
                                 completion_.propose(context))
                            {
                                if (request.cardinality < 0 ||
                                    std::size_t(request.cardinality) >=
                                        state_.cardinalities.size())
                                    throw std::invalid_argument(
                                        "completion cardinality out of range");
                                auto &record = state_.cardinalities[std::size_t(
                                    request.cardinality)];
                                if (completionState_.tasks.contains(
                                        request.cardinality) ||
                                    record.status != CardinalityStatus::Unknown)
                                    continue;
                                if (!record.possibleActivity.upper ||
                                    record.possibleActivity.lower !=
                                        *record.possibleActivity.upper ||
                                    request.rho !=
                                        record.possibleActivity.lower)
                                    throw std::invalid_argument(
                                        "completion lacks global localization");
                                std::shared_ptr<const Support> representative;
                                for (const auto &piece : state_.segments)
                                    if (piece.domain.contains(request.rho))
                                    {
                                        representative =
                                            supports_[piece.support];
                                        break;
                                    }
                                if (!representative)
                                    throw std::logic_error(
                                        "completion on uncovered value domain");
                                Task item;
                                item.id = nextTask_++;
                                item.completion = request.cardinality;
                                item.rho = request.rho;
                                item.domain = {request.rho, request.rho};
                                item.session = std::make_shared<Session>(
                                    model_, request.rho, incumbent(request.rho),
                                    proposal_, request.cardinality,
                                    representative->cost +
                                        request.rho *
                                            representative->indices.size());
                                completionState_.tasks.emplace(
                                    request.cardinality, std::move(item));
                                record.status = CardinalityStatus::InProgress;
                                ++record.version;
                                {
                                    if constexpr (Sink::enabled)
                                        emit(
                                            CardinalityEventKind::
                                                CardinalityUpdated,
                                            [&] { return record; },
                                            request.cardinality);
                                }
                            }
                            for (auto &[k, item] : completionState_.tasks)
                            {
                                if (item.done || item.busy ||
                                    flights.size() >= executor_.capacity() ||
                                    completionUsed + completionReserved >=
                                        completionBudget)
                                    continue;
                                const auto &record =
                                    state_.cardinalities[std::size_t(k)];
                                if (record.status ==
                                        CardinalityStatus::Solved ||
                                    record.status ==
                                        CardinalityStatus::SolvedEmpty)
                                {
                                    item.done = true;
                                    continue;
                                }
                                const auto allocation =
                                    std::min(options_.nodeQuantum,
                                             completionBudget - completionUsed -
                                                 completionReserved);
                                item.busy = true;
                                item.processedBefore = item.session->processed;
                                completionReserved += allocation;
                                auto session = item.session;
                                auto mailbox = mailbox_;
                                auto token = stop.get_token();
                                const auto target = model_->identity,
                                           id = item.id;
                                const auto inner = options_.innerWork;
                                flights.push_back(
                                    {id, k, allocation,
                                     executor_.submit([session, mailbox, token,
                                                       target, id, inner,
                                                       allocation] {
                                         return session->advance(
                                             allocation, inner, token,
                                             [&](auto support) {
                                                 std::lock_guard lock(
                                                     mailbox->mutex);
                                                 mailbox->discoveries.push_back(
                                                     {target, id,
                                                      std::move(support)});
                                             });
                                     })});
                            }
                        }
                    }
                }
                if (flights.empty())
                    break;
                flights.front().result.wait_for(std::chrono::milliseconds(1));
            }
            discoveries();
            classify();
            state_.unresolvedIntervals = 0;
            for (const auto &[id, item] : tasks_)
                if (!item.done)
                    ++state_.unresolvedIntervals;
            state_.pathComplete = coverage() && state_.unresolvedIntervals == 0;
            state_.status =
                failure                 ? CardinalityPathStatus::Failure
                : state_.pathComplete   ? CardinalityPathStatus::Complete
                : stop.stop_requested() ? CardinalityPathStatus::Cancelled
                                        : CardinalityPathStatus::Partial;
            state_.pending.clear();
            for (const auto &[id, item] : tasks_)
                if (!item.done)
                {
                    CardinalityPendingInterval pending{
                        id, item.version, item.domain, item.left, item.right};
                    if (item.session)
                    {
                        pending.rho = item.rho;
                        pending.lower = item.session->lower();
                        pending.upper =
                            value(incumbent(item.rho)->id, item.rho);
                    }
                    state_.pending.push_back(std::move(pending));
                }
            {
                if constexpr (Sink::enabled)
                    emit(CardinalityEventKind::RunState, [&] {
                        return CardinalityRunState{
                            state_.status,
                            state_.pathComplete,
                            state_.cardinalityClassificationComplete,
                            state_.traceComplete,
                            state_.processedValueNodes,
                            state_.processedCompletionNodes,
                            state_.pending};
                    });
            }
            if (state_.pathComplete)
            {
                if constexpr (Sink::enabled)
                    emit(CardinalityEventKind::Finished, [&] {
                        return std::string(
                            state_.cardinalityClassificationComplete
                                ? "classified"
                                : "value-complete");
                    });
            }
            else
            {
                if constexpr (Sink::enabled)
                    emit(CardinalityEventKind::TaskSuspended, [&] {
                        return std::string("pending ") +
                               std::to_string(state_.unresolvedIntervals);
                    });
            }
            if constexpr (Sink::enabled)
            {
                try
                {
                    if (!observation_.failed)
                        observation_.failed =
                            sink.flush() != CardinalitySinkResult::Success;
                }
                catch (...)
                {
                    observation_.failed = true;
                }
                if (observation_.failed)
                {
                    state_.traceComplete = false;
                    if (options_.strictRecording)
                        state_.status = CardinalityPathStatus::RecordingFailure;
                }
            }
            state_.supports.clear();
            for (const auto &support : supports_)
                state_.supports.push_back(*support);
            return state_;
        }
    };
} // namespace l0l2::linearmodel::leastsquares
