/** @file
 * @brief Portable exact target-checked frontier checkpoints; numerical caches
 * rebuild on load.
 */
#pragma once
#include <l0l2/leastsquares/cardinality/recording.hpp>
#include <l0l2/leastsquares/cardinality/solver.hpp>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Checkpoint access to committed, quiescent original-search state.
     * Checkpoints require observation disabled; a trace is a separate replay
     * artifact. Call only between advance calls. No active numerical worker may
     * access the engine.
     */
    struct CardinalityCheckpoint
    {
      private:
        /** @brief Fixed-target exact-text checksum for accidental file damage.
         * @param text Complete archive body.
         * @return Stable checksum, not a cryptographic authenticity guarantee.
         */
        static std::uint64_t checksum(const std::string &text)
        {
            std::uint64_t value = 1469598103934665603ULL;
            for (unsigned char c : text)
            {
                value ^= c;
                value *= 1099511628211ULL;
            }
            return value;
        }
        /** @brief Archive a primary result without duplicating the support
         * registry.
         * @param archive Field archive.
         * @param state Current result.
         * @tparam Archive Reader or writer.
         * @tparam State Const or mutable result.
         */
        template <class Archive, class State>
        static void result(Archive &archive, State &state)
        {
            archive(state.target, state.status, state.pathComplete,
                    state.cardinalityClassificationComplete,
                    state.traceComplete, state.processedValueNodes,
                    state.processedCompletionNodes, state.unresolvedIntervals,
                    state.pending, state.cardinalities, state.segments,
                    state.handshakes, state.proofs);
        }
        /** @brief Write one worker-local exact search, including an interrupted
         * active node.
         * @param archive Output fields.
         * @param session Fixed-query session.
         * @tparam Session Concrete session type.
         */
        template <class Session>
        static void writeSession(cardinality_io::Writer &archive,
                                 const Session &session)
        {
            archive(session.rho, session.requestedCardinality,
                    session.targetValue, session.processed,
                    session.witnessFound, session.nextNode_);
            archive(bool(session.best));
            if (session.best)
                archive(*session.best);
            std::vector<std::vector<Index>> published(
                session.published_.begin(), session.published_.end());
            archive(published);
            archive(session.frontier.size() +
                    std::size_t(bool(session.active)));
            auto node = [&](const auto &item) {
                std::vector<int> states;
                for (auto state : item.states)
                    states.push_back(int(state));
                archive(states, item.lower, item.id);
            };
            if (session.active)
                node(*session.active);
            for (const auto &item : session.frontier)
                node(item);
        }
        /** @brief Read and rebuild worker-local state for an already verified
         * target.
         * @param archive Input fields.
         * @param engine Target owner and concrete proposal prototype.
         * @return Owned private session; no nonportable numerical cache is
         * deserialized.
         * @tparam Engine Concrete engine.
         */
        template <class Engine>
        static auto readSession(cardinality_io::Reader &archive, Engine &engine)
        {
            using Session = typename Engine::Session;
            using Support = typename Engine::Support;
            CardinalityRational rho;
            std::optional<Index> cardinality;
            std::optional<CardinalityRational> height;
            std::size_t processed = 0;
            bool witness = false;
            std::uint64_t next = 0;
            archive(rho, cardinality, height, processed, witness, next);
            bool hasBest = false;
            archive(hasBest);
            std::shared_ptr<const Support> best;
            if (hasBest)
            {
                Support stored;
                archive(stored);
                auto verified = engine.refitter_.fit(stored.indices);
                if (verified->cost != stored.cost ||
                    verified->coefficients != stored.coefficients ||
                    verified->intercept != stored.intercept)
                    throw std::invalid_argument(
                        "checkpoint point refit mismatch");
                best = std::make_shared<const Support>(std::move(stored));
            }
            auto session = std::make_shared<Session>(engine.model_, rho, best,
                                                     engine.proposal_,
                                                     cardinality, height);
            session->processed = processed;
            session->witnessFound = witness;
            session->nextNode_ = next;
            session->frontier.clear();
            std::vector<std::vector<Index>> published;
            archive(published);
            session->published_.insert(published.begin(), published.end());
            std::size_t count = 0;
            archive(count);
            if (count > archive.maximumItems)
                throw std::invalid_argument("checkpoint frontier too large");
            std::set<std::uint64_t> ids;
            for (std::size_t i = 0; i < count; ++i)
            {
                typename Session::Node node;
                std::vector<int> states;
                archive(states, node.lower, node.id);
                if (states.size() != engine.model_->correlation.size() ||
                    node.id >= next || !ids.insert(node.id).second)
                    throw std::invalid_argument(
                        "invalid checkpoint node ownership");
                node.states.resize(Index(states.size()));
                for (std::size_t j = 0; j < states.size(); ++j)
                {
                    if (states[j] != int(CoordinateState::Unknown) &&
                        states[j] != int(CoordinateState::Zero) &&
                        states[j] != int(CoordinateState::Nonzero))
                        throw std::invalid_argument(
                            "invalid checkpoint coordinate state");
                    node.states[Index(j)] = CoordinateState(states[j]);
                }
                session->frontier.insert(std::move(node));
            }
            return session;
        }

      public:
        /** @brief Save every support, proof, ownership record and unresolved
         * exact subtree.
         * @param engine Quiescent engine with observation disabled.
         * @param filename Checkpoint destination; overwritten explicitly.
         * @tparam Engine Concrete exact engine type.
         */
        template <class Engine>
        static void save(const Engine &engine, const std::string &filename)
        {
            static_assert(!decltype(engine.sink)::enabled,
                          "checkpoint replay and observation logs are "
                          "separate; save the observation-free specialization");
            std::ostringstream body;
            body.imbue(std::locale::classic());
            cardinality_io::Writer archive{body};
            archive(engine.model_->signature, engine.options_.nodeQuantum,
                    engine.options_.innerWork, engine.options_.strictRecording,
                    Engine::completionEnabled);
            result(archive, engine.state_);
            archive(engine.supports_.size());
            for (const auto &support : engine.supports_)
                archive(*support);
            archive(engine.supportProof_, engine.nextTask_,
                    engine.geometryVersion_, engine.ridge_, engine.uniqueness_);
            archive(engine.samples_.size());
            for (const auto &sample : engine.samples_)
                archive(sample.rho, sample.lower, sample.proof);
            auto tasks = [&](const auto &entries) {
                archive(entries.size());
                for (const auto &[key, item] : entries)
                {
                    if (item.busy)
                        throw std::logic_error(
                            "cannot checkpoint in-flight work");
                    archive(key, item.id, item.domain, item.left, item.right,
                            item.leftProof, item.rightProof, item.rho,
                            item.completion, item.done, item.version,
                            bool(item.session));
                    if (item.session)
                        writeSession(archive, *item.session);
                }
            };
            tasks(engine.tasks_);
            if constexpr (Engine::completionEnabled)
                tasks(engine.completionState_.tasks);
            const auto data = body.str();
            std::ofstream output(filename, std::ios::binary | std::ios::trunc);
            output << "CPC1 " << checksum(data) << '\n' << data;
            output.flush();
            if (!output)
                throw std::runtime_error("cardinality checkpoint write failed");
        }
        /** @brief Restore a matching target and policy, validating definitions
         * before committing state.
         * @param engine Quiescent destination constructed with the same raw
         * inputs, beta and centering.
         * @param filename Previously saved checkpoint.
         * @tparam Engine Concrete observation-free engine with the original
         * completion capability.
         */
        template <class Engine>
        static void restore(Engine &engine, const std::string &filename)
        {
            static_assert(!decltype(engine.sink)::enabled,
                          "restore requires observation disabled");
            std::ifstream input(filename, std::ios::binary);
            std::string header;
            std::getline(input, header);
            std::istringstream prefix(header);
            std::string schema;
            std::uint64_t digest = 0;
            prefix >> schema >> digest;
            if (!prefix || schema != "CPC1")
                throw std::invalid_argument(
                    "unsupported cardinality checkpoint");
            std::ostringstream content;
            content << input.rdbuf();
            const auto data = content.str();
            if (checksum(data) != digest)
                throw std::invalid_argument("damaged cardinality checkpoint");
            std::istringstream body(data);
            body.imbue(std::locale::classic());
            cardinality_io::Reader archive{body};
            std::string signature;
            std::size_t quantum = 0, inner = 0;
            bool strict = false, completion = false;
            archive(signature, quantum, inner, strict, completion);
            if (signature != engine.model_->signature ||
                completion != Engine::completionEnabled || !quantum || !inner)
                throw std::invalid_argument(
                    "cardinality checkpoint target or policy mismatch");
            auto state = engine.state_;
            result(archive, state);
            if (state.target != engine.model_->identity ||
                state.cardinalities.size() !=
                    engine.model_->correlation.size() + 1)
                throw std::invalid_argument(
                    "invalid checkpoint primary vector");
            decltype(engine.supports_) supports;
            decltype(engine.supportIndex_) index;
            std::size_t count = 0;
            archive(count);
            if (count > archive.maximumItems)
                throw std::invalid_argument(
                    "checkpoint support registry too large");
            for (std::size_t i = 0; i < count; ++i)
            {
                typename Engine::Support stored;
                archive(stored);
                auto verified = engine.refitter_.fit(stored.indices);
                if (stored.id != i || verified->indices != stored.indices ||
                    verified->cost != stored.cost ||
                    verified->coefficients != stored.coefficients ||
                    verified->intercept != stored.intercept ||
                    !index.emplace(stored.indices, i).second)
                    throw std::invalid_argument(
                        "checkpoint support definition mismatch");
                supports.push_back(
                    std::make_shared<const typename Engine::Support>(
                        std::move(stored)));
            }
            decltype(engine.supportProof_) supportProof;
            std::size_t next = 0, version = 0, ridge = 0, uniqueness = 0;
            archive(supportProof, next, version, ridge, uniqueness);
            if (supportProof.size() != supports.size() ||
                ridge >= supports.size() || uniqueness >= state.proofs.size())
                throw std::invalid_argument(
                    "invalid checkpoint endpoint references");
            for (std::size_t i = 0; i < state.proofs.size(); ++i)
            {
                const auto &p = state.proofs[i];
                if (p.id != i)
                    throw std::invalid_argument(
                        "invalid checkpoint proof identity");
                for (auto id : p.dependencies)
                    if (id >= i)
                        throw std::invalid_argument(
                            "invalid checkpoint proof dependency");
                for (auto id : p.supports)
                    if (id >= supports.size())
                        throw std::invalid_argument(
                            "invalid checkpoint proof witness");
            }
            decltype(engine.samples_) samples;
            archive(count);
            if (count > archive.maximumItems)
                throw std::invalid_argument("checkpoint samples too large");
            for (std::size_t i = 0; i < count; ++i)
            {
                typename Engine::Sample sample;
                archive(sample.rho, sample.lower, sample.proof);
                if (sample.proof >= state.proofs.size())
                    throw std::invalid_argument("invalid checkpoint sample");
                samples.push_back(std::move(sample));
            }
            auto tasks = [&](auto &entries) {
                archive(count);
                if (count > archive.maximumItems)
                    throw std::invalid_argument("checkpoint tasks too large");
                for (std::size_t i = 0; i < count; ++i)
                {
                    typename std::remove_reference_t<
                        decltype(entries)>::key_type key;
                    typename Engine::Task task;
                    bool session = false;
                    archive(key, task.id, task.domain, task.left, task.right,
                            task.leftProof, task.rightProof, task.rho,
                            task.completion, task.done, task.version, session);
                    if (task.id >= next || task.left >= supports.size() ||
                        task.right >= supports.size() ||
                        task.leftProof >= state.proofs.size() ||
                        task.rightProof >= state.proofs.size())
                        throw std::invalid_argument(
                            "invalid checkpoint task references");
                    if (session)
                        task.session = readSession(archive, engine);
                    if (!entries.emplace(key, std::move(task)).second)
                        throw std::invalid_argument(
                            "duplicate checkpoint task");
                }
            };
            decltype(engine.tasks_) pending;
            tasks(pending);
            decltype(engine.completionState_) completionState;
            if constexpr (Engine::completionEnabled)
                tasks(completionState.tasks);
            body >> std::ws;
            if (!body.eof())
                throw std::invalid_argument("trailing checkpoint data");
            engine.state_ = std::move(state);
            engine.supports_ = std::move(supports);
            engine.supportIndex_ = std::move(index);
            engine.supportProof_ = std::move(supportProof);
            engine.nextTask_ = next;
            engine.geometryVersion_ = version;
            engine.ridge_ = ridge;
            engine.uniqueness_ = uniqueness;
            engine.samples_ = std::move(samples);
            engine.tasks_ = std::move(pending);
            engine.completionState_ = std::move(completionState);
            engine.options_.nodeQuantum = quantum;
            engine.options_.innerWork = inner;
            engine.options_.strictRecording = strict;
            engine.sourceTask_ = 0;
        }
    };
} // namespace l0l2::linearmodel::leastsquares
