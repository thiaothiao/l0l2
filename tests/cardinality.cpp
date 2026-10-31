#include <iostream>
#include <l0l2/leastsquares/branchandbound/solver.hpp>
#include <l0l2/leastsquares/cardinality/checkpoint.hpp>
#include <l0l2/leastsquares/cardinality/execution.hpp>
#include <l0l2/leastsquares/cardinality/oracle.hpp>
#include <l0l2/leastsquares/cardinality/recording.hpp>
#include <l0l2/leastsquares/cardinality/solver.hpp>
#include <latch>
#include <random>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;
void require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}
template <class Scalar> void kernel()
{
    Matrix<Scalar> A = Matrix<Scalar>::Identity(3, 3);
    Vector<Scalar> b(3);
    b << 2, 2, 2;
    auto model = std::make_shared<const CardinalityModel<Scalar>>(
        A, b, Scalar(1), false);
    CardinalityRefitter<Scalar> fit(model);
    auto ridge = fit.fit({0, 1, 2});
    auto zero = fit.fit({});
    require(ridge->cost == 6 && zero->cost == 12, "exact ridge cost mismatch");
    CardinalityPointSession<Scalar, CardinalityNoProposal<Scalar>> query(
        model, 2, ridge);
    auto progress = query.advance(1, 10, {}, [](auto) {});
    require(progress.complete && query.lower() == 12,
            "exact point certificate failed");
    CardinalityPointSession<Scalar, CardinalityNoProposal<Scalar>> inherited(
        model, 1, ridge, {}, std::nullopt, std::nullopt, &query);
    auto inheritedProgress = inherited.advance(1, 10, {}, [](auto) {});
    require(inheritedProgress.complete && inherited.lower() == 9 &&
                query.rho == 2 && query.lower() == 12,
            "inherited factors changed the fixed parent query");
    CardinalityRefitter<Scalar> copied(fit);
    require(copied.fit({0, 1, 2}) == ridge,
            "copied cache did not retain immutable exact refits");
    CardinalityPointSession<Scalar, CardinalityNoProposal<Scalar>> completion(
        model, 2, zero, {}, 1, CardinalityRational(12));
    progress = completion.advance(100, 10, {}, [](auto) {});
    require(progress.complete && progress.witness &&
                completion.best->indices.size() == 1,
            "actual singleton-cardinality witness not found");
    b << 2, 0, 0;
    model = std::make_shared<const CardinalityModel<Scalar>>(A, b, Scalar(1),
                                                             false);
    CardinalityRefitter<Scalar> zeros(model);
    require(zeros.fit({0, 1, 2})->indices.size() == 1,
            "paid zeros became actual witnesses");
    const Scalar small = std::numeric_limits<Scalar>::denorm_min();
    require(cardinalityExact(small) > 0,
            "subnormal input conversion lost exact value");
}
void vectorStates()
{
    Matrix<double> A = Matrix<double>::Identity(3, 3);
    Vector<double> b(3);
    b << 2, 2, 2;
    CardinalityPath<double, CardinalitySequentialExecution,
                    CardinalityNoProposal<double>>
        engine(A, b);
    auto result = engine.advance(1000);
    require(result.pathComplete && !result.cardinalityClassificationComplete,
            "value completion incorrectly required all cardinalities");
    require(result.cardinalities[1].status == CardinalityStatus::Unknown &&
                result.cardinalities[2].status == CardinalityStatus::Unknown,
            "undiscovered singleton ties were classified");
    require(result.supports.size() == 2,
            "default policy searched tied cardinalities");
    const auto work = result.processedValueNodes;
    Vector<double> singleton(3);
    singleton << 1, 0, 0;
    engine.addCandidate(singleton);
    result = engine.advance(0);
    require(result.pathComplete &&
                result.cardinalities[1].status == CardinalityStatus::Solved &&
                result.cardinalities[2].status == CardinalityStatus::Unknown &&
                result.handshakes.front().witnesses.size() == 3 &&
                result.processedValueNodes == work,
            "ordinary discovery did not update the singleton tie without extra "
            "search");
    CardinalityPath<double, CardinalityThreadPoolExecution,
                    CardinalityNoProposal<double>, CompleteUnknownCardinalities>
        complete(A, b, {}, CardinalityThreadPoolExecution(2));
    result = complete.advance(1000, 1000);
    require(result.pathComplete && result.cardinalityClassificationComplete,
            "enabled completion failed");
    require(result.cardinalities[1].completeActivity->lower == 2 &&
                *result.cardinalities[1].completeActivity->upper == 2,
            "singleton activity missing");
    b << 2, 0, 0;
    CardinalityPath<double, CardinalitySequentialExecution,
                    CardinalityNoProposal<double>>
        zeros(A, b);
    result = zeros.advance();
    require(
        result.pathComplete &&
            result.cardinalities[2].status == CardinalityStatus::SolvedEmpty &&
            result.cardinalities[3].status == CardinalityStatus::SolvedEmpty,
        "paid padding created actual-cardinality solutions");
    Matrix<double> coupled(2, 2);
    coupled << 4, 4, 1, -1;
    Vector<double> response(2);
    response << 0, 2;
    CardinalityPath<double, CardinalitySequentialExecution,
                    CardinalityNoProposal<double>, CompleteUnknownCardinalities>
        strict(coupled, response);
    auto undecided = strict.advance(10000);
    require(undecided.pathComplete &&
                undecided.cardinalities[1].status == CardinalityStatus::Unknown,
            "equality was used as a cardinality existence/exclusion proof");
    auto excluded = strict.advance(0, 10000);
    require(
        excluded.pathComplete &&
            excluded.cardinalities[1].status == CardinalityStatus::SolvedEmpty,
        "strict original support bounds did not exclude an absent singleton");
    bool scoped = false;
    for (const auto &proof : excluded.proofs)
        if (proof.kind == CardinalityProofKind::CompletionExhausted)
        {
            scoped = !proof.domain.empty && proof.domain.upper &&
                     proof.domain.lower == CardinalityRational("4/3") &&
                     *proof.domain.upper == proof.domain.lower;
        }
    require(scoped, "exhausted-query proof lost its exact singleton scope");
    const auto &global =
        excluded.proofs.at(excluded.cardinalities[1].evidence.back());
    require(
        global.kind == CardinalityProofKind::GlobalExclusion &&
            !global.domain.empty,
        "local completion exhaustion was not lifted through global coverage");
    for (const auto &piece : excluded.segments)
        require(std::find(global.dependencies.begin(),
                          global.dependencies.end(),
                          piece.proof) != global.dependencies.end(),
                "global exclusion lost a value-coverage dependency");
}
// Independent exhaustive reference: Gauss-Jordan elimination rather than the
// production selected-system LDL' refitter or its cache.
template <class Scalar>
std::vector<std::pair<CardinalityRational, Index>>
reference(const Matrix<Scalar> &A, const Vector<Scalar> &b, Scalar beta,
          bool intercept)
{
    const Index n = A.cols(), m = A.rows();
    std::vector<std::vector<CardinalityRational>> design(
        static_cast<std::size_t>(m),
        std::vector<CardinalityRational>(static_cast<std::size_t>(n)));
    std::vector<CardinalityRational> response(std::size_t(m), 0),
        mean(std::size_t(n), 0);
    CardinalityRational average = 0, constant = 0;
    for (Index i = 0; i < m; ++i)
    {
        response[std::size_t(i)] = cardinalityExact(b[i]);
        average += response[std::size_t(i)];
        for (Index j = 0; j < n; ++j)
        {
            design[std::size_t(i)][std::size_t(j)] = cardinalityExact(A(i, j));
            mean[std::size_t(j)] += design[std::size_t(i)][std::size_t(j)];
        }
    }
    if (intercept)
    {
        average /= m;
        for (auto &value : mean)
            value /= m;
    }
    else
    {
        average = 0;
        std::fill(mean.begin(), mean.end(), CardinalityRational(0));
    }
    for (Index i = 0; i < m; ++i)
    {
        response[std::size_t(i)] -= average;
        constant += response[std::size_t(i)] * response[std::size_t(i)];
        for (Index j = 0; j < n; ++j)
            design[std::size_t(i)][std::size_t(j)] -= mean[std::size_t(j)];
    }
    std::vector<std::pair<CardinalityRational, Index>> lines;
    for (unsigned mask = 0; mask < (1U << unsigned(n)); ++mask)
    {
        std::vector<Index> selected;
        for (Index j = 0; j < n; ++j)
            if (mask & (1U << unsigned(j)))
                selected.push_back(j);
        const auto k = selected.size();
        std::vector<std::vector<CardinalityRational>> system(
            k, std::vector<CardinalityRational>(k + 1));
        for (std::size_t p = 0; p < k; ++p)
        {
            for (std::size_t q = 0; q < k; ++q)
            {
                if (p == q)
                    system[p][q] = cardinalityExact(beta);
                for (Index i = 0; i < m; ++i)
                    system[p][q] +=
                        design[std::size_t(i)][std::size_t(selected[p])] *
                        design[std::size_t(i)][std::size_t(selected[q])];
            }
            for (Index i = 0; i < m; ++i)
                system[p][k] +=
                    design[std::size_t(i)][std::size_t(selected[p])] *
                    response[std::size_t(i)];
        }
        for (std::size_t p = 0; p < k; ++p)
        {
            const auto pivot = system[p][p];
            require(pivot != 0, "independent ridge pivot singular");
            for (std::size_t q = p; q <= k; ++q)
                system[p][q] /= pivot;
            for (std::size_t r = 0; r < k; ++r)
                if (r != p)
                {
                    const auto multiple = system[r][p];
                    for (std::size_t q = p; q <= k; ++q)
                        system[r][q] -= multiple * system[p][q];
                }
        }
        CardinalityRational cost = 0;
        Index actual = 0;
        for (std::size_t p = 0; p < k; ++p)
        {
            cost += cardinalityExact(beta) * system[p][k] * system[p][k];
            actual += system[p][k] != 0;
        }
        for (Index i = 0; i < m; ++i)
        {
            CardinalityRational residual = -response[std::size_t(i)];
            for (std::size_t p = 0; p < k; ++p)
                residual += design[std::size_t(i)][std::size_t(selected[p])] *
                            system[p][k];
            cost += residual * residual;
        }
        lines.emplace_back(cost, actual);
    }
    return lines;
}
template <class Scalar, class Engine>
void compare(Engine &engine, const Matrix<Scalar> &A, const Vector<Scalar> &b,
             Scalar beta, bool intercept)
{
    auto result = engine.advance(100000, 100000);
    require(result.pathComplete, "small exhaustive run did not complete");
    const auto lines = reference(A, b, beta, intercept);
    std::set<CardinalityRational> points{0};
    for (const auto &a : lines)
        for (const auto &c : lines)
            if (a.second != c.second)
            {
                CardinalityRational rho =
                    (c.first - a.first) / (a.second - c.second);
                if (rho >= 0)
                    points.insert(rho);
            }
    std::vector<CardinalityRational> probes(points.begin(), points.end());
    for (auto it = points.begin(); it != points.end(); ++it)
    {
        auto next = std::next(it);
        if (next != points.end())
            probes.push_back((*it + *next) / 2);
    }
    probes.push_back(*points.rbegin() + 1);
    std::vector<bool> active(std::size_t(A.cols()) + 1, false);
    for (const auto &rho : probes)
    {
        auto best = lines.front().first + rho * lines.front().second;
        for (const auto &line : lines)
            best = std::min(
                best, CardinalityRational(line.first + rho * line.second));
        auto solution = result.solutionAt(rho);
        require(bool(solution), "certified coverage missed reference probe");
        require(solution->cost + rho * solution->indices.size() == best,
                "path disagrees with exhaustive exact support oracle");
        for (const auto &line : lines)
            if (line.first + rho * line.second == best)
                active[std::size_t(line.second)] = true;
    }
    for (std::size_t k = 0; k < active.size(); ++k)
    {
        const auto &entry = result.cardinalities[k];
        require(entry.status != CardinalityStatus::Solved || active[k],
                "inactive cardinality marked Solved");
        require(entry.status != CardinalityStatus::SolvedEmpty || !active[k],
                "active cardinality excluded");
        if (entry.status == CardinalityStatus::Solved)
            require(entry.bestActualCandidate &&
                        result.supports[*entry.bestActualCandidate]
                                .indices.size() == k,
                    "incorrect actual witness size");
    }
}
void exhaustive()
{
    Matrix<double> nonnested(4, 4);
    nonnested << 1, -1, 1, -2, -1, 3, 1, 3, 0, 2, 2, -2, 2, -2, -2, 3;
    Vector<double> response(4);
    response << 2, 3, 2, 1;
    CardinalityPathOptions<double> controls;
    controls.beta = .5;
    CardinalityPath<double, CardinalitySequentialExecution,
                    CardinalityNoProposal<double>>
        changing(nonnested, response, controls);
    compare(changing, nonnested, response, .5, false);
    auto referencePath = changing.advance(0);
    require(
        referencePath.solutionAt(1)->indices == std::vector<Index>({0, 2, 3}) &&
            referencePath.solutionAt(4)->indices == std::vector<Index>({0, 1}),
        "nonnested support transition was lost");
    std::mt19937 generator(1729);
    std::uniform_int_distribution<int> value(-3, 3);
    for (int trial = 0; trial < 12; ++trial)
    {
        Matrix<double> A(4, 4);
        Vector<double> b(4);
        for (auto &a : A.reshaped())
            a = double(value(generator));
        for (auto &a : b)
            a = double(value(generator));
        if (trial == 1)
            A.col(2) = A.col(1);
        const bool intercept = trial % 2;
        CardinalityPathOptions<double> options;
        options.withIntercept = intercept;
        options.beta = 0.5;
        options.nodeQuantum = 2;
        CardinalityPath<double, CardinalitySequentialExecution,
                        CardinalityNoProposal<double>>
            serial(A, b, options);
        compare(serial, A, b, options.beta, intercept);
        CardinalityPath<double, CardinalityThreadPoolExecution,
                        CardinalityNoProposal<double>,
                        CompleteUnknownCardinalities>
            parallel(A, b, options, CardinalityThreadPoolExecution(3));
        compare(parallel, A, b, options.beta, intercept);
        if (trial < 2)
        {
            CardinalityPath<double> numerical(A, b, options);
            compare(numerical, A, b, options.beta, intercept);
            using Weighted = CardinalityNumericalProposal<
                double, BBReducedBound<double, BBFixedQCurvature<double>>>;
            Weighted weighted;
            weighted.worker.bound.curvature.q = Vector<double>::Zero(A.cols());
            CardinalityPath<double, CardinalitySequentialExecution, Weighted>
                wbcr(A, b, options, {}, weighted);
            compare(wbcr, A, b, options.beta, intercept);
            using Optimized =
                CardinalityNumericalProposal<double, BBOTRBound<double>>;
            Optimized otr;
            otr.worker.bound.options.maximumIterations = 3;
            CardinalityPath<double, CardinalitySequentialExecution, Optimized>
                envelope(A, b, options, {}, otr);
            compare(envelope, A, b, options.beta, intercept);
        }
    }
}
struct AuditSink
{
    static constexpr bool enabled = true;
    struct Log
    {
        CardinalityReplay<double> direct, decoded;
        std::vector<std::string> lines;
    };
    std::shared_ptr<Log> log = std::make_shared<Log>();
    CardinalitySinkResult publish(const CardinalityEvent<double> &event)
    {
        log->direct.apply(event);
        auto text = cardinalityEncode(event);
        auto decoded = cardinalityDecode<double>(text);
        require(cardinalityEncode(decoded) == text,
                "event serialization did not round trip");
        log->decoded.apply(decoded);
        require(log->decoded.state().cardinalities ==
                    log->direct.state().cardinalities,
                "replay prefix changed primary state");
        require(log->decoded.state().supports.size() ==
                    log->direct.state().supports.size(),
                "future candidate appeared in replay prefix");
        log->lines.push_back(std::move(text));
        return CardinalitySinkResult::Success;
    }
    CardinalitySinkResult flush() const
    {
        return CardinalitySinkResult::Success;
    }
};
struct DisabledSink
{
    static constexpr bool enabled = false;
    CardinalitySinkResult publish(const CardinalityEvent<double> &)
    {
        throw std::runtime_error("disabled observer called");
    }
    CardinalitySinkResult flush()
    {
        throw std::runtime_error("disabled flush called");
    }
};
struct DisabledCompletion
{
    static constexpr bool enabled = false;
    std::vector<CardinalityCompletionTask>
    propose(const CardinalityCompletionContext &) const
    {
        throw std::runtime_error("disabled completion context constructed");
    }
};
struct FailingSink
{
    static constexpr bool enabled = true;
    CardinalitySinkResult publish(const CardinalityEvent<double> &) const
    {
        return CardinalitySinkResult::Failed;
    }
    CardinalitySinkResult flush() const
    {
        return CardinalitySinkResult::Failed;
    }
};
void observationAndBudgets()
{
    Matrix<double> A(3, 3);
    A << 1, 2, 0, 0, 1, 1, 1, 0, 2;
    Vector<double> b(3);
    b << 3, 2, -1;
    CardinalityPathOptions<double> options;
    options.nodeQuantum = 1;
    AuditSink audit;
    CardinalityPath<double, CardinalitySequentialExecution,
                    CardinalityNoProposal<double>, NoCardinalityCompletion,
                    AuditSink>
        observed(A, b, options, {}, {}, {}, audit);
    auto partial = observed.advance(0);
    require(!partial.pathComplete && !partial.pending.empty() &&
                partial.status == CardinalityPathStatus::Partial,
            "zero budget hid uncovered value work");
    std::stop_source stop;
    stop.request_stop();
    auto cancelled = observed.advance(100, 0, stop.get_token());
    require(cancelled.status == CardinalityPathStatus::Cancelled &&
                !cancelled.pathComplete,
            "cancellation lost unresolved intervals");
    auto result = observed.advance(100000);
    require(result.pathComplete && result.traceComplete &&
                audit.log->direct.finished(),
            "recorded run did not finish");
    bool proposed = false, refuted = false;
    for (const auto &line : audit.log->lines)
    {
        auto event = cardinalityDecode<double>(line);
        if (event.kind == CardinalityEventKind::HandshakeProposed)
            proposed = true;
        if (event.kind == CardinalityEventKind::HandshakeRefuted)
        {
            require(proposed, "refutation preceded proposal");
            refuted = true;
        }
    }
    require(refuted,
            "improving middle line did not refute the initial handshake");
    require(result.cardinalities == audit.log->decoded.state().cardinalities,
            "final replay differs from coordinator");
    auto resumedPrefix = audit.log->decoded;
    for (auto it = audit.log->lines.rbegin(); it != audit.log->lines.rend();
         ++it)
    {
        auto event = cardinalityDecode<double>(*it);
        if (event.kind == CardinalityEventKind::RunState)
        {
            event.sequence = audit.log->lines.size();
            resumedPrefix.apply(event);
            break;
        }
    }
    require(!resumedPrefix.finished(),
            "an earlier final marker hid an incomplete resumed phase");
    CardinalityPath<double, CardinalitySequentialExecution,
                    CardinalityNoProposal<double>, DisabledCompletion,
                    DisabledSink>
        disabled(A, b, options);
    auto baseline = disabled.advance(100000, 100000);
    require(result.cardinalities == baseline.cardinalities &&
                result.processedValueNodes == baseline.processedValueNodes,
            "observation changed deterministic search");
    auto bad = cardinalityDecode<double>(audit.log->lines.back());
    bad.sequence += 2;
    bool rejected = false;
    try
    {
        audit.log->decoded.apply(bad);
    }
    catch (const std::invalid_argument &)
    {
        rejected = true;
    }
    require(rejected, "out of order replay accepted");
    CardinalityEvent<double> escaped;
    escaped.payload =
        std::string("backslash \\ quote \" newline\n nul") + char(0);
    const auto encoded = cardinalityEncode(escaped);
    require(encoded.find('\n') == std::string::npos &&
                std::get<0>(cardinalityDecode<double>(encoded).payload) ==
                    std::get<0>(escaped.payload),
            "control characters broke the one-line event format");
    CardinalityRecordingSink<double> bounded("cardinality-bounded.txt", 1, 1);
    require(bounded.publish(escaped) == CardinalitySinkResult::Failed &&
                bounded.flush() == CardinalitySinkResult::Failed,
            "oversized record failure was hidden");
    std::ofstream file("cardinality-events.txt", std::ios::binary);
    for (const auto &line : audit.log->lines)
        file << line << '\n';
    file.close();
    CardinalityReplay<double> fromDisk;
    require(fromDisk.read("cardinality-events.txt"),
            "durable event replay failed");
    std::ofstream truncated("cardinality-truncated.txt", std::ios::binary);
    truncated << audit.log->lines.front() << '\n'
              << audit.log->lines[1].substr(0, 10);
    truncated.close();
    CardinalityReplay<double> fromPrefix;
    require(!fromPrefix.read("cardinality-truncated.txt") &&
                !fromPrefix.state().traceComplete,
            "truncated trace claimed completeness");
    options.strictRecording = true;
    CardinalityPath<double, CardinalitySequentialExecution,
                    CardinalityNoProposal<double>, NoCardinalityCompletion,
                    FailingSink>
        failure(A, b, options);
    auto failed = failure.advance();
    require(failed.status == CardinalityPathStatus::RecordingFailure &&
                !failed.traceComplete,
            "recording failure was hidden");
}
void persistenceAndSeeding()
{
    Matrix<double> A(3, 3);
    A << 1, 2, 0, 0, 1, 1, 1, 0, 2;
    Vector<double> b(3);
    b << 3, 2, -1;
    using Engine = CardinalityPath<double, CardinalitySequentialExecution,
                                   CardinalityNoProposal<double>,
                                   CompleteUnknownCardinalities>;
    CardinalityPathOptions<double> options;
    options.nodeQuantum = 1;
    Engine original(A, b, options);
    original.advance(1);
    CardinalityCheckpoint::save(original, "cardinality-checkpoint.txt");
    Engine restored(A, b, options);
    CardinalityCheckpoint::restore(restored, "cardinality-checkpoint.txt");
    auto actual = restored.advance(100000, 100000),
         expected = original.advance(100000, 100000);
    require(actual.pathComplete &&
                actual.cardinalities == expected.cardinalities &&
                actual.processedValueNodes == expected.processedValueNodes,
            "checkpoint did not preserve search frontier");
    Vector<double> other = b;
    other[0] += 1;
    Engine mismatch(A, other, options);
    bool rejected = false;
    try
    {
        CardinalityCheckpoint::restore(mismatch, "cardinality-checkpoint.txt");
    }
    catch (const std::invalid_argument &)
    {
        rejected = true;
    }
    require(rejected, "checkpoint accepted a different target");
    BCRNEW<double>::Param parameters;
    parameters.beta = 1;
    parameters.delta = -1;
    parameters.workers = 1;
    parameters.strategy = Strategy::SequentialFromL2Solution;
    CardinalityPath<double, CardinalitySequentialExecution,
                    CardinalityNoProposal<double>>
        seeded(A, b);
    auto continuation = seeded.seedContinuation(BCRNEW<double>(parameters));
    auto result = seeded.advance();
    require(result.pathComplete,
            "continuation candidates prevented exact certification");
    require(!continuation.segments.empty(),
            "continuation seeding fixture produced no segments");
    compare(seeded, A, b, 1., false);
}
bool cardinalityOtherTranslationUnit();
struct OneFailure
{
    std::shared_ptr<bool> first = std::make_shared<bool>(true);
    std::optional<Vector<double>> propose(const CardinalityModel<double> &,
                                          const CoordinateStates &,
                                          const CardinalityRational &,
                                          std::uint64_t, std::size_t)
    {
        if (*first)
        {
            *first = false;
            throw std::runtime_error("injected worker failure");
        }
        return std::nullopt;
    }
};
void exceptionalResume()
{
    Matrix<double> A(2, 2);
    A << 4, 4, 1, -1;
    Vector<double> b(2);
    b << 0, 2;
    CardinalityPath<double, CardinalitySequentialExecution, OneFailure> engine(
        A, b);
    auto interrupted = engine.advance(1);
    require(interrupted.status == CardinalityPathStatus::Failure &&
                !interrupted.pathComplete &&
                interrupted.processedValueNodes == 1 &&
                !interrupted.pending.empty(),
            "exception lost active work or failed-node accounting");
    compare(engine, A, b, 1., false);
}
int main()
{
    try
    {
        kernel<float>();
        kernel<double>();
        vectorStates();
        exhaustive();
        observationAndBudgets();
        persistenceAndSeeding();
        exceptionalResume();
        require(cardinalityOtherTranslationUnit(),
                "multi-translation-unit exact arithmetic failed");
        CardinalityThreadPoolExecution pool(2);
        std::latch ready(2);
        auto a = pool.submit([&] {
            ready.count_down();
            ready.wait();
            return 7;
        });
        auto b = pool.submit([&] {
            ready.count_down();
            ready.wait();
            return 9;
        });
        require(a.get() + b.get() == 16, "pool execution failed");
        std::cout << "Exact cardinality kernels passed\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
