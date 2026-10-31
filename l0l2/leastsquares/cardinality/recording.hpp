/** @file
 * @brief Optional versioned exact-text recording and deterministic prefix
 * replay.
 */
#pragma once
#include <fstream>
#include <iomanip>
#include <l0l2/leastsquares/cardinality/state.hpp>
#include <sstream>
#include <tuple>

namespace l0l2::linearmodel::leastsquares
{
    namespace cardinality_io
    {
        /** @brief Proposed/refuted connection fields.
         * @param v Connection view.
         * @return Stable serialization fields.
         * @tparam T Connection cv-qualified type.
         */
        template <class T>
            requires std::same_as<std::remove_cv_t<T>, CardinalityConnection>
        auto members(T &v)
        {
            return std::tie(v.task, v.domain, v.left, v.right, v.rho, v.height,
                            v.improving);
        }
        /** @brief Numerical-only continuation field order.
         * @param v Diagnostic view.
         * @return Stable serialization fields.
         * @tparam T Diagnostic cv-qualified type.
         */
        template <class T>
            requires std::same_as<std::remove_cv_t<T>,
                                  CardinalityRelaxationObservation>
        auto members(T &v)
        {
            return std::tie(v.backend, v.deltaBegin, v.deltaEnd, v.supports,
                            v.relocation);
        }
        /** @brief Exact region field order.
         * @param v Owned record or const committed view.
         * @return Stable serialization fields.
         * @tparam T Region cv-qualified type.
         */
        template <class T>
            requires std::same_as<std::remove_cv_t<T>, CardinalityRegion>
        auto members(T &v)
        {
            return std::tie(v.lower, v.upper, v.includeLower, v.includeUpper,
                            v.empty);
        }
        /** @brief Exact proof field order.
         * @param v Proof view.
         * @return Stable serialization fields.
         * @tparam T Proof cv-qualified type.
         */
        template <class T>
            requires std::same_as<std::remove_cv_t<T>, CardinalityProof>
        auto members(T &v)
        {
            return std::tie(v.id, v.kind, v.domain, v.dependencies, v.supports,
                            v.lower, v.upper, v.sourceTask);
        }
        /** @brief Primary record field order.
         * @param v Cardinality view.
         * @return Stable serialization fields.
         * @tparam T Record cv-qualified type.
         */
        template <class T>
            requires std::same_as<std::remove_cv_t<T>, CardinalityRecord>
        auto members(T &v)
        {
            return std::tie(v.status, v.bestActualCandidate, v.interceptLower,
                            v.interceptUpper, v.queryRho, v.possibleActivity,
                            v.certifiedActivity, v.completeActivity, v.evidence,
                            v.version);
        }
        /** @brief Segment field order.
         * @param v Segment view.
         * @return Stable serialization fields.
         * @tparam T Segment cv-qualified type.
         */
        template <class T>
            requires std::same_as<std::remove_cv_t<T>, CardinalitySegment>
        auto members(T &v)
        {
            return std::tie(v.domain, v.support, v.proof);
        }
        /** @brief Shared handshake field order.
         * @param v Handshake view.
         * @return Stable serialization fields.
         * @tparam T Handshake cv-qualified type.
         */
        template <class T>
            requires std::same_as<std::remove_cv_t<T>, CardinalityHandshake>
        auto members(T &v)
        {
            return std::tie(v.rho, v.value, v.witnesses, v.proof);
        }
        /** @brief Suspended interval field order.
         * @param v Interval view.
         * @return Stable serialization fields.
         * @tparam T Interval cv-qualified type.
         */
        template <class T>
            requires std::same_as<std::remove_cv_t<T>,
                                  CardinalityPendingInterval>
        auto members(T &v)
        {
            return std::tie(v.task, v.version, v.domain, v.left, v.right, v.rho,
                            v.lower, v.upper);
        }
        /** @brief Stopping metadata field order.
         * @param v Run-state view.
         * @return Stable serialization fields.
         * @tparam T Run-state cv-qualified type.
         */
        template <class T>
            requires std::same_as<std::remove_cv_t<T>, CardinalityRunState>
        auto members(T &v)
        {
            return std::tie(v.status, v.pathComplete, v.classificationComplete,
                            v.traceComplete, v.valueNodes, v.completionNodes,
                            v.pending);
        }
        /** @brief Actual support field order.
         * @param v Support view.
         * @return Stable serialization fields.
         * @tparam T Support cv-qualified type.
         */
        template <class T>
            requires requires(T &v) {
                v.coefficients;
                v.cost;
                v.indices;
                v.intercept;
                v.id;
            }
        auto members(T &v)
        {
            return std::tie(v.id, v.indices, v.coefficients, v.cost,
                            v.intercept);
        }
        /** @brief Standard-library-only, locale-independent exact field writer.
         */
        struct Writer
        {
            std::ostream &stream; ///< Caller-owned output.
            /** @brief Write a whitespace-delimited scalar or record.
             * @param value Committed field.
             * @tparam T Field type.
             */
            template <class T> void field(const T &value)
            {
                if constexpr (std::same_as<T, CardinalityRational>)
                    stream << std::quoted(value.str()) << ' ';
                else if constexpr (std::same_as<T, std::string>)
                {
                    constexpr char digits[] = "0123456789abcdef";
                    std::string escaped;
                    for (unsigned char byte : value)
                    {
                        if (byte == '\\')
                            escaped += "\\\\";
                        else if (byte < 32)
                        {
                            escaped += "\\x";
                            escaped += digits[byte >> 4];
                            escaped += digits[byte & 15];
                        }
                        else
                            escaped += char(byte);
                    }
                    stream << std::quoted(escaped) << ' ';
                }
                else if constexpr (std::is_enum_v<T>)
                    stream << static_cast<int>(value) << ' ';
                else if constexpr (std::is_arithmetic_v<T>)
                    stream << value << ' ';
                else if constexpr (requires { value.has_value(); })
                {
                    field(bool(value));
                    if (value)
                        field(*value);
                }
                else if constexpr (requires {
                                       value.begin();
                                       value.size();
                                   })
                {
                    field(value.size());
                    for (const auto &item : value)
                        field(item);
                }
                else
                    std::apply(
                        [&](const auto &...fields) { (*this)(fields...); },
                        members(value));
            }
            /** @brief Write ordered fields.
             * @param values Exact fields.
             * @tparam T Field types.
             */
            template <class... T> void operator()(const T &...values)
            {
                (field(values), ...);
            }
        };
        /** @brief Bounded field reader; malformed data always fails explicitly.
         */
        struct Reader
        {
            std::istream &stream; ///< Caller-owned input.
            std::size_t maximumItems =
                1000000; ///< Per-container allocation ceiling.
            /** @brief Read one exact scalar or owned record.
             * @param value Destination.
             * @tparam T Field type.
             */
            template <class T> void field(T &value)
            {
                if constexpr (std::same_as<T, CardinalityRational>)
                {
                    std::string text;
                    stream >> std::quoted(text);
                    if (stream)
                        value = CardinalityRational(text);
                }
                else if constexpr (std::same_as<T, std::string>)
                {
                    std::string escaped;
                    stream >> std::quoted(escaped);
                    value.clear();
                    auto digit = [](char c) {
                        if (c >= '0' && c <= '9')
                            return c - '0';
                        if (c >= 'a' && c <= 'f')
                            return c - 'a' + 10;
                        throw std::invalid_argument(
                            "invalid cardinality string escape");
                    };
                    for (std::size_t i = 0; i < escaped.size(); ++i)
                    {
                        if (escaped[i] != '\\')
                            value += escaped[i];
                        else if (i + 1 < escaped.size() &&
                                 escaped[i + 1] == '\\')
                        {
                            value += '\\';
                            ++i;
                        }
                        else if (i + 3 < escaped.size() &&
                                 escaped[i + 1] == 'x')
                        {
                            value += char(16 * digit(escaped[i + 2]) +
                                          digit(escaped[i + 3]));
                            i += 3;
                        }
                        else
                            throw std::invalid_argument(
                                "invalid cardinality string escape");
                    }
                }
                else if constexpr (std::is_enum_v<T>)
                {
                    int raw = 0;
                    stream >> raw;
                    value = static_cast<T>(raw);
                }
                else if constexpr (std::is_arithmetic_v<T>)
                    stream >> value;
                else if constexpr (requires { value.has_value(); })
                {
                    bool present = false;
                    field(present);
                    if (present)
                    {
                        value.emplace();
                        field(*value);
                    }
                    else
                        value.reset();
                }
                else if constexpr (requires {
                                       value.resize(std::size_t(0));
                                       value.begin();
                                   })
                {
                    std::size_t count = 0;
                    field(count);
                    if (count > maximumItems)
                        throw std::invalid_argument(
                            "cardinality record exceeds allocation limit");
                    value.resize(count);
                    for (auto &item : value)
                        field(item);
                }
                else
                    std::apply([&](auto &...fields) { (*this)(fields...); },
                               members(value));
                if (!stream)
                    throw std::invalid_argument("malformed cardinality record");
            }
            /** @brief Read ordered fields.
             * @param values Destination fields.
             * @tparam T Field types.
             */
            template <class... T> void operator()(T &...values)
            {
                (field(values), ...);
            }
        };
    } // namespace cardinality_io
    /** @brief Serialize one self-contained version-one event without numeric
     * rounding.
     * @param event Committed owned event.
     * @return One exact-text line, with symbolic infinity represented by an
     * absent upper endpoint.
     * @tparam Scalar Input precision.
     */
    template <CardinalityScalar Scalar>
    std::string cardinalityEncode(const CardinalityEvent<Scalar> &event)
    {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << "CFE1 ";
        cardinality_io::Writer archive{out};
        archive(event.target, event.sequence, event.task, event.kind,
                event.cardinality, event.geometryVersion,
                event.payload.index());
        std::visit([&](const auto &value) { archive(value); }, event.payload);
        return out.str();
    }
    /** @brief Decode one bounded version-one event; validation of cross-record
     * references is separate.
     * @param line Exact-text event.
     * @return Owned typed event.
     * @tparam Scalar Expected input precision, checked by the replay header.
     */
    template <CardinalityScalar Scalar>
    CardinalityEvent<Scalar> cardinalityDecode(const std::string &line)
    {
        if (line.size() > 16 * 1024 * 1024)
            throw std::invalid_argument("cardinality event exceeds size limit");
        std::istringstream input(line);
        input.imbue(std::locale::classic());
        std::string schema;
        input >> schema;
        if (schema != "CFE1")
            throw std::invalid_argument("unsupported cardinality log schema");
        cardinality_io::Reader archive{input};
        CardinalityEvent<Scalar> event;
        std::size_t tag = 0;
        archive(event.target, event.sequence, event.task, event.kind,
                event.cardinality, event.geometryVersion, tag);
        switch (tag)
        {
        case 0:
            event.payload.template emplace<0>();
            break;
        case 1:
            event.payload.template emplace<1>();
            break;
        case 2:
            event.payload.template emplace<2>();
            break;
        case 3:
            event.payload.template emplace<3>();
            break;
        case 4:
            event.payload.template emplace<4>();
            break;
        case 5:
            event.payload.template emplace<5>();
            break;
        case 6:
            event.payload.template emplace<6>();
            break;
        case 7:
            event.payload.template emplace<7>();
            break;
        case 8:
            event.payload.template emplace<8>();
            break;
        default:
            throw std::invalid_argument("unknown cardinality payload");
        }
        std::visit([&](auto &value) { archive(value); }, event.payload);
        input >> std::ws;
        if (!input.eof())
            throw std::invalid_argument("trailing cardinality event data");
        return event;
    }
    /** @brief Synchronous optional durable recording; no dependency in the
     * numerical engine.
     * @tparam Scalar Input precision.
     */
    template <CardinalityScalar Scalar> class CardinalityRecordingSink
    {
        std::ofstream stream_;     ///< Sole owned output, never accessed by
                                   ///< numerical workers.
        std::size_t frequency_;    ///< Flush interval in events.
        std::size_t maximumBytes_; ///< Bounded record size, compatible with the
                                   ///< replay reader.
        std::size_t count_ = 0;    ///< Observation-only counter.
      public:
        static constexpr bool enabled =
            true; ///< Recording opts into payload construction and I/O.
        /** @brief Create a new trace.
         * @param filename Output file, truncated explicitly at run creation.
         * @param flushEvery Positive synchronous flush interval.
         * @param maximumBytes Positive per-record limit, at most 16 MiB.
         */
        explicit CardinalityRecordingSink(const std::string &filename,
                                          std::size_t flushEvery = 1,
                                          std::size_t maximumBytes = 16 * 1024 *
                                                                     1024)
            : frequency_(flushEvery), maximumBytes_(maximumBytes)
        {
            if (!frequency_ || !maximumBytes_ ||
                maximumBytes_ > 16 * 1024 * 1024)
                throw std::invalid_argument(
                    "recording needs a positive flush frequency and a record "
                    "limit between 1 byte and 16 MiB");
            stream_.open(filename, std::ios::binary | std::ios::trunc);
            if (!stream_)
                throw std::runtime_error("cannot create cardinality event log");
        }
        /** @brief Append an owned committed event.
         * @param event Ordered coordinator event.
         * @return Sticky output failure or success; never a mathematical
         * status.
         */
        CardinalitySinkResult publish(const CardinalityEvent<Scalar> &event)
        {
            if (!stream_)
                return CardinalitySinkResult::Failed;
            const auto line = cardinalityEncode(event);
            if (line.size() > maximumBytes_)
            {
                stream_.setstate(std::ios::failbit);
                return CardinalitySinkResult::Failed;
            }
            stream_ << line << '\n';
            if (++count_ % frequency_ == 0)
                stream_.flush();
            return stream_ ? CardinalitySinkResult::Success
                           : CardinalitySinkResult::Failed;
        }
        /** @brief Flush all committed records.
         * @return Output status.
         */
        CardinalitySinkResult flush()
        {
            stream_.flush();
            return stream_ ? CardinalitySinkResult::Success
                           : CardinalitySinkResult::Failed;
        }
    };
    /** @brief Deterministic reducer of accepted events; it never reruns a
     * numerical solver.
     * @tparam Scalar Expected input precision.
     */
    template <CardinalityScalar Scalar> class CardinalityReplay
    {
        std::size_t geometryVersion_ =
            0;                 ///< Latest accepted geometry generation.
        std::size_t next_ = 0; ///< Required next sequence.
        std::string
            signature_; ///< Collision-checkable binary target definition.
        bool finished_ =
            false; ///< A final stopping marker was explicitly recorded.
        CardinalityPathResult<Scalar> state_; ///< Current prefix only.
        std::map<std::size_t, CardinalityConnection>
            connections_; ///< Current proposed/refuted prefix only.
        /** @brief Validate a previously defined proof.
         * @param id Referenced proof.
         */
        void proof(std::size_t id) const
        {
            if (id >= state_.proofs.size())
                throw std::invalid_argument(
                    "missing cardinality proof dependency");
        }
        /** @brief Validate a previously defined support.
         * @param id Referenced support.
         */
        void support(std::size_t id) const
        {
            if (id >= state_.supports.size())
                throw std::invalid_argument(
                    "missing cardinality support definition");
        }

      public:
        /** @brief Apply exactly one committed event, checking order, target and
         * references.
         * @param event Owned accepted event.
         */
        void apply(const CardinalityEvent<Scalar> &event)
        {
            if (event.geometryVersion < geometryVersion_)
                throw std::invalid_argument(
                    "stale cardinality replay generation");
            if (event.sequence != next_)
                throw std::invalid_argument(
                    "unordered cardinality replay sequence");
            if (next_ == 0)
            {
                if (event.kind != CardinalityEventKind::Header ||
                    event.payload.index() != 0)
                    throw std::invalid_argument(
                        "cardinality replay needs a header");
                std::istringstream header(std::get<0>(event.payload));
                std::string schema;
                std::size_t bytes = 0, rows = 0, columns = 0;
                header >> schema >> bytes >> rows >> columns;
                if (schema != "cardinality-v1" || bytes != sizeof(Scalar) ||
                    !rows || columns > 1000000)
                    throw std::invalid_argument(
                        "incompatible cardinality replay header");
                signature_ =
                    std::get<0>(event.payload).substr(schema.size() + 1);
                if (auto metadata = signature_.find('|');
                    metadata != std::string::npos)
                    signature_.resize(metadata);
                std::uint64_t hash = 1469598103934665603ULL;
                for (unsigned char c : signature_)
                {
                    hash ^= c;
                    hash *= 1099511628211ULL;
                }
                if (hash != event.target)
                    throw std::invalid_argument(
                        "cardinality header identity mismatch");
                state_.target = event.target;
                state_.cardinalities.resize(columns + 1);
                geometryVersion_ = event.geometryVersion;
                ++next_;
                return;
            }
            if (event.target != state_.target ||
                event.kind == CardinalityEventKind::Header)
                throw std::invalid_argument(
                    "cardinality replay target mismatch");
            if (event.kind != CardinalityEventKind::Finished)
                finished_ = false;
            switch (event.kind)
            {
            case CardinalityEventKind::HandshakeProposed:
            case CardinalityEventKind::HandshakeRefuted: {
                const auto &v = std::get<CardinalityConnection>(event.payload);
                support(v.left);
                support(v.right);
                if (event.kind == CardinalityEventKind::HandshakeProposed)
                {
                    if (v.improving || connections_.contains(v.task))
                        throw std::invalid_argument(
                            "duplicate replay proposal");
                    connections_.emplace(v.task, v);
                }
                else
                {
                    if (!v.improving || !connections_.contains(v.task))
                        throw std::invalid_argument(
                            "refutation without proposal");
                    support(*v.improving);
                    const auto &candidate = state_.supports[*v.improving];
                    if (candidate.cost + v.rho * candidate.indices.size() >=
                        v.height)
                        throw std::invalid_argument(
                            "invalid handshake refutation");
                    connections_[v.task] = v;
                }
                break;
            }
            case CardinalityEventKind::Support: {
                const auto &v =
                    std::get<CardinalitySupport<Scalar>>(event.payload);
                if (v.id != state_.supports.size() ||
                    v.coefficients.size() + 1 != state_.cardinalities.size() ||
                    !std::is_sorted(v.indices.begin(), v.indices.end()) ||
                    std::adjacent_find(v.indices.begin(), v.indices.end()) !=
                        v.indices.end())
                    throw std::invalid_argument("invalid replay support");
                for (auto i : v.indices)
                    if (i < 0 || std::size_t(i) >= v.coefficients.size() ||
                        v.coefficients[std::size_t(i)] == 0)
                        throw std::invalid_argument(
                            "invalid actual replay support");
                state_.supports.push_back(v);
                break;
            }
            case CardinalityEventKind::Proof: {
                const auto &v = std::get<CardinalityProof>(event.payload);
                if (v.id != state_.proofs.size() || int(v.kind) < 0 ||
                    int(v.kind) > int(CardinalityProofKind::RidgeGrowth))
                    throw std::invalid_argument("invalid replay proof");
                for (auto id : v.dependencies)
                    proof(id);
                for (auto id : v.supports)
                    support(id);
                state_.proofs.push_back(v);
                break;
            }
            case CardinalityEventKind::CardinalityUpdated:
            case CardinalityEventKind::CardinalityExcluded:
            case CardinalityEventKind::CardinalityUnknown: {
                if (!event.cardinality || *event.cardinality < 0 ||
                    std::size_t(*event.cardinality) >=
                        state_.cardinalities.size())
                    throw std::invalid_argument("invalid replay cardinality");
                const auto &v = std::get<CardinalityRecord>(event.payload);
                auto &old =
                    state_.cardinalities[std::size_t(*event.cardinality)];
                if (v.version <= old.version || int(v.status) < 0 ||
                    int(v.status) > int(CardinalityStatus::Unknown))
                    throw std::invalid_argument(
                        "invalid cardinality version or status");
                for (auto id : v.evidence)
                    proof(id);
                if (v.bestActualCandidate)
                {
                    support(*v.bestActualCandidate);
                    if (state_.supports[*v.bestActualCandidate]
                            .indices.size() != std::size_t(*event.cardinality))
                        throw std::invalid_argument(
                            "paid support used as actual witness");
                }
                old = v;
                break;
            }
            case CardinalityEventKind::Segment: {
                const auto &v = std::get<CardinalitySegment>(event.payload);
                proof(v.proof);
                support(v.support);
                auto position = std::upper_bound(
                    state_.segments.begin(), state_.segments.end(),
                    v.domain.lower, [](const auto &lower, const auto &old) {
                        return lower < old.domain.lower;
                    });
                state_.segments.insert(position, v);
                break;
            }
            case CardinalityEventKind::Handshake: {
                const auto &v = std::get<CardinalityHandshake>(event.payload);
                proof(v.proof);
                for (auto id : v.witnesses)
                    support(id);
                auto old = std::find_if(
                    state_.handshakes.begin(), state_.handshakes.end(),
                    [&](const auto &h) { return h.rho == v.rho; });
                if (old == state_.handshakes.end())
                    state_.handshakes.push_back(v);
                else
                {
                    if (old->value != v.value ||
                        !std::includes(v.witnesses.begin(), v.witnesses.end(),
                                       old->witnesses.begin(),
                                       old->witnesses.end()))
                        throw std::invalid_argument(
                            "replay handshake lost a tie");
                    *old = v;
                }
                break;
            }
            case CardinalityEventKind::RunState: {
                const auto &v = std::get<CardinalityRunState>(event.payload);
                state_.status = v.status;
                state_.pathComplete = v.pathComplete;
                state_.cardinalityClassificationComplete =
                    v.classificationComplete;
                state_.traceComplete = v.traceComplete;
                state_.processedValueNodes = v.valueNodes;
                state_.processedCompletionNodes = v.completionNodes;
                state_.pending = v.pending;
                state_.unresolvedIntervals = v.pending.size();
                for (const auto &pending : v.pending)
                {
                    support(pending.left);
                    support(pending.right);
                }
                break;
            }
            case CardinalityEventKind::Finished:
                if (event.payload.index() != 0 || !state_.pathComplete)
                    throw std::invalid_argument(
                        "final marker lacks completed value coverage");
                finished_ = true;
                break;
            case CardinalityEventKind::Relaxation: {
                const auto &v =
                    std::get<CardinalityRelaxationObservation>(event.payload);
                for (auto id : v.supports)
                    support(id);
                break;
            }
            case CardinalityEventKind::TaskSuspended:
                finished_ = false;
                break;
            default:
                throw std::invalid_argument("unknown cardinality event kind");
            }
            geometryVersion_ = event.geometryVersion;
            ++next_;
        }
        /** @brief Current observable prefix; no future data is inferred.
         * @return Owned-state const view.
         */
        const CardinalityPathResult<Scalar> &state() const noexcept
        {
            return state_;
        }
        /** @brief Whether a final marker and complete observation were
         * explicitly recorded.
         * @return False for unfinished prefixes and suspended runs.
         */
        bool finished() const noexcept
        {
            return finished_ && state_.traceComplete;
        }
        /** @brief Read a trace, rejecting malformed records and exposing a
         * truncated final line.
         * @param filename Existing trace.
         * @return True if every physical line was complete and a final marker
         * was present.
         */
        bool read(const std::string &filename)
        {
            std::ifstream input(filename, std::ios::binary);
            if (!input)
                throw std::runtime_error("cannot open cardinality trace");
            std::string line;
            while (std::getline(input, line))
            {
                if (input.eof())
                {
                    state_.traceComplete = false;
                    return false;
                }
                apply(cardinalityDecode<Scalar>(line));
            }
            if (!input.eof())
                throw std::runtime_error("cardinality trace read failed");
            if (!finished_)
                state_.traceComplete = false;
            return finished();
        }
    };
} // namespace l0l2::linearmodel::leastsquares
