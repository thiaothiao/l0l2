#include <cmath>
#include <iostream>
#include <l0l2/leastsquares/linear/partitioncontinuation.hpp>
#include <set>
#include <stdexcept>
#include <type_traits>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;

static_assert(std::same_as<RegimeCode, std::uint8_t>);
static_assert(sizeof(RegimeLabels::value_type) == 1);
static_assert(
    std::same_as<decltype(PathCellResult<double>{}.key), RegimeLabels>);
static_assert(
    std::same_as<decltype(PartitionContinuation<double>::Result{}.regimes),
                 std::vector<RegimeLabels>>);

void require(bool value, const char *message)
{
    if (!value)
        throw std::runtime_error(message);
}

void compactBoundaryKeys()
{
    using detail::BoundaryKeyLayout;
    // Fixed labels (including unrestricted 8) never enter the anchor-local key.
    std::vector<RegimeLabels> choices{
        {8}, {4, 5}, {0, 1, 2}, {0, 1, 2, 3, 4}, {1, 2}, {7}};
    const BoundaryKeyLayout layout(choices);
    require(layout.bitCount() == 7, "mixed-radix boundary bit count changed");
    std::set<detail::BoundaryKey> unique;
    RegimeLabels labels{8, 4, 0, 0, 1, 7};
    for (RegimeCode a : choices[1])
        for (RegimeCode b : choices[2])
            for (RegimeCode c : choices[3])
                for (RegimeCode d : choices[4])
                {
                    labels[1] = a;
                    labels[2] = b;
                    labels[3] = c;
                    labels[4] = d;
                    const auto packed = layout.encode(labels);
                    require(packed.overflow.empty(),
                            "small key allocated overflow");
                    require(unique.insert(packed).second,
                            "distinct boundary assignments collided");
                    auto restored = RegimeLabels{8, 4, 0, 0, 1, 7};
                    layout.decode(packed, restored);
                    require(restored == labels,
                            "boundary round trip changed labels");
                    auto changed = packed;
                    layout.replace(changed, 2, 2);
                    restored = labels;
                    restored[2] = 2;
                    require(changed == layout.encode(restored),
                            "packed label replacement changed another field");
                }
    require(unique.size() == 60, "mixed boundary assignment count changed");
    const BoundaryKeyLayout fixed(std::vector<RegimeLabels>{{8}, {0}});
    require(fixed.bitCount() == 0 && fixed.encode({8, 0}).overflow.empty(),
            "zero-boundary key allocated storage");

    // The three-bit field straddles bit 63; later binary fields cross bit 128.
    choices.assign(140, RegimeLabels{4, 5});
    choices[63] = {0, 1, 2, 3, 4};
    const BoundaryKeyLayout wide(choices);
    labels.assign(140, 5);
    labels[63] = 4;
    const auto packed = wide.encode(labels);
    require(wide.bitCount() == 142 && packed.overflow.size() == 2,
            "wide boundary storage truncated at a word boundary");
    auto restored = RegimeLabels(140, 4);
    wide.decode(packed, restored);
    require(restored == labels, "multiword boundary round trip failed");
    for (std::size_t i : {0u, 62u, 63u, 64u, 126u, 127u, 128u, 139u})
    {
        auto changed = packed;
        wide.replace(changed, i, i == 63 ? 2 : 4);
        auto expected = labels;
        expected[i] = i == 63 ? 2 : 4;
        require(changed == wide.encode(expected) && changed != packed,
                "multiword boundary replacement collided");
    }

    labels.assign(10000, 8);
    labels[1] = 1;
    labels[9998] = 5;
    const BoundaryKeyLayout sparse(
        labels, std::vector<Index>{1, 9998},
        [](RegimeCode label) -> RegimeCode { return label == 1 ? 2 : 4; });
    require(sparse.bitCount() == 2 && sparse.encode(labels).overflow.empty(),
            "fixed coordinates inflated the binary boundary key");

    // Full search still enumerates each mixed assignment once, including
    // blockers on fixed coordinates and nonbinary degenerate choices.
    choices = {{8}, {0, 1, 2}, {3, 4}};
    RegimeLabels key{8, 1, 4};
    std::set<RegimeLabels> tested;
    const auto status = detail::searchVirtualAssignments(
        choices, key, 100, {},
        [&](const RegimeLabels &trial) {
            require(tested.insert(trial).second,
                    "packed search repeated an assignment");
            return false;
        },
        [] { return std::vector<Index>{0, 2, 1}; });
    require(status == detail::VirtualSearchStatus::Unresolved &&
                tested.size() == 6,
            "mixed-choice packed search skipped an assignment");
}

void invalidByteLabel()
{
    const Matrix<double> data = Matrix<double>::Identity(1, 1);
    const Vector<double> targets = Vector<double>::Ones(1);
    const auto coefficients =
        BCRKSIModel<double>{}.coefficients(data, targets, 1.);
    bool rejected = false;
    try
    {
        PartitionRegimeBuilder<double>{}.build(data, targets, coefficients, 1.,
                                               {RegimeCode(255)});
    }
    catch (const std::invalid_argument &)
    {
        rejected = true;
    }
    require(rejected, "out-of-domain byte label was accepted");
}

template <class S, bool Eager> void exchanges()
{
    const S tol = std::same_as<S, float> ? S(2e-6) : S(1e-11);
    VirtualDirectionQR<S, Eager> backend;
    typename VirtualDirectionQR<S, Eager>::Workspace workspace;
    Matrix<S> m(3, 3);
    m << S(.01), 2, 1, 3, 1, S(.3), 1, S(.2), 4;
    Vector<S> rhs(3);
    rhs << 1, -2, 3;
    PartitionAdvanceResult<S> out;
    Vector<S> x;
    const Matrix<S> original = m;
    for (int step = 0; step < 15; ++step)
    {
        if (step % 3 == 1)
        {
            m.row(1) << 0, 1, 0;
            rhs[1] = 0;
        }
        if (step % 3 == 2)
        {
            m.row(1) = original.row(1);
            rhs[1] = -2;
        }
        require(backend.solve(m, rhs, tol, tol, 4, workspace, out, x),
                "QR exchange failed");
        const Vector<S> reference = m.fullPivLu().solve(rhs);
        require((x - reference).norm() < tol * S(100) * (1 + reference.norm()),
                "updated direction differs from independent fresh LU");
        require((workspace.orthogonal * workspace.triangular -
                 m * workspace.permutation)
                        .norm() < tol * S(100),
                "row exchange corrupted the QR dictionary");
        if (workspace.singleAlternative &&
            workspace.singleAlternative->generation == workspace.generation)
            require((m.transpose() * workspace.singleAlternative->transformed -
                     workspace.singleAlternative->raw)
                            .norm() < tol * S(100),
                    "inline virtual multipliers disagree with raw equation");
        for (const auto &alternative : workspace.alternatives)
            if (alternative.generation == workspace.generation &&
                alternative.row >= 0)
                require(
                    (m.transpose() * alternative.transformed - alternative.raw)
                            .norm() < tol * S(100),
                    "virtual multipliers disagree with raw equation");
    }
    require(out.updates > 0 && out.factorizations > 1 && out.reuses > 0,
            "exchange/rebuild/reuse routes were not exercised");
    require(out.virtualRefreshes > 0,
            "virtual transforms were never refreshed");
    // A singular intermediate assignment must not poison subsequent rebuilds.
    m.row(0) = m.row(2);
    require(!backend.solve(m, rhs, tol, tol, 4, workspace, out, x),
            "singular dictionary accepted");
    m = original;
    require(backend.solve(m, rhs, tol, tol, 4, workspace, out, x),
            "singular trial disconnected later assignment");
}

void searchContracts()
{
    using detail::VirtualSearchStatus;
    for (int boundaries : {0, 1, 3})
    {
        std::vector<RegimeLabels> choices(std::size_t(boundaries), {0, 1});
        RegimeLabels key(std::size_t(boundaries), 1);
        std::size_t count = 0;
        auto status = detail::searchVirtualAssignments(
            choices, key, 100, {},
            [&](const auto &) {
                ++count;
                return true;
            },
            [] { return std::vector<Index>{}; });
        require(status == VirtualSearchStatus::Success && count == 1,
                "inherited assignment was not first");
        count = 0;
        status = detail::searchVirtualAssignments(
            choices, key, 100, {},
            [&](const auto &) {
                ++count;
                return false;
            },
            [] { return std::vector<Index>{}; });
        require(status == VirtualSearchStatus::Unresolved &&
                    count == (std::size_t(1) << boundaries),
                "exhaustive fallback skipped non-blocker assignments or "
                "certified numerical exhaustion");
    }
    std::vector<RegimeLabels> choices{{0, 1}, {0, 1}};
    RegimeLabels key{0, 0};
    std::vector<RegimeLabels> trials;
    auto status = detail::searchVirtualAssignments(
        choices, key, 4, {},
        [&](const auto &assignment) {
            trials.push_back(assignment);
            return assignment == RegimeLabels{1, 0};
        },
        [] { return std::vector<Index>{1, 0}; });
    require(status == VirtualSearchStatus::Success && trials.size() == 2 &&
                trials[1] == RegimeLabels{1, 0},
            "blocker selection did not choose the lowest original index");
    key = {0, 0};
    status = detail::searchVirtualAssignments(
        choices, key, 1, {}, [](const auto &) { return false; },
        [] { return std::vector<Index>{}; });
    require(status == VirtualSearchStatus::WorkLimit,
            "budget was reported as exhaustion");
    std::stop_source stop;
    stop.request_stop();
    status = detail::searchVirtualAssignments(
        choices, key, 10, stop.get_token(),
        [](const auto &) {
            throw std::runtime_error("cancelled trial dispatched");
            return false;
        },
        [] { return std::vector<Index>{}; });
    require(status == VirtualSearchStatus::Cancelled, "cancellation lost");
}

template <class S> void commonCoordinates()
{
    const S tol = std::same_as<S, float> ? S(2e-6) : S(1e-11);
    Matrix<S> a(2, 2);
    a << 1, 2, 0, 1 / std::sqrt(S(10));
    Vector<S> b(2);
    b << 4, -9 / std::sqrt(S(10));
    const auto coefficients = BCRKSIModel<S>{}.coefficients(a, b, S(1));
    const Vector<S> c = a.transpose() * b;
    const Matrix<S> gram = a.transpose() * a;
    PartitionRegimeBuilder<S> builder;
    typename PartitionRegimeBuilder<S>::Workspace assembly;
    PartitionRegimeAdvance<S> advance;
    typename PartitionRegimeAdvance<S>::Workspace workspace;
    std::vector<Index> ambient{0, 1};
    PartitionAdvanceRequest<S> request;
    request.anchor = Vector<S>::Ones(2);
    request.delta = 1;
    request.bound = 1;
    request.tolerance = request.rankTolerance = request.eventTolerance = tol;
    request.directionFirst = request.virtualAlternatives = true;
    for (const auto &key : std::vector<RegimeLabels>{
             {3, 3}, {1, 3}, {1, 1}, {3, 1}, {3, 3}, {1, 3}})
    {
        const auto system =
            builder.build(a, c, coefficients, S(1), key, assembly, &ambient);
        Matrix<S> reference = gram;
        for (Index i = 0; i < 2; ++i)
            reference(i, i) += key[i] == 3 ? 1 : 0;
        require((system.matrix - reference).norm() < tol * 10,
                "common-coordinate matrix differs from direct assembly");
        const auto trial = advance.advance(system, request, workspace);
        if (key == RegimeLabels{1, 3})
        {
            require(std::abs(trial.step - S(11) / 51) < tol * 100,
                    "counterexample maximal step changed");
            Vector<S> v(2);
            v << -S(51) / 11, S(20) / 11;
            require((trial.endpoint - request.anchor - trial.step * v).norm() <
                        tol * 100,
                    "counterexample direction changed");
        }
        else
            require(trial.step == 0, "infeasible boundary direction advanced");
    }
    // Saturated zero alternatives keep common columns and replace only a row.
    request.anchor.setZero();
    request.delta = 4;
    request.direction = -1;
    const auto zero =
        builder.build(a, c, coefficients, S(1), {0, 0}, assembly, &ambient);
    const auto released =
        builder.build(a, c, coefficients, S(1), {1, 0}, assembly, &ambient);
    require(zero.matrix.isIdentity(tol) &&
                (released.matrix.row(1) - zero.matrix.row(1)).norm() == 0,
            "zero-to-small exchange changed unaffected rows");
    // Singular normalized feasibility is compared to the known sum direction.
    a = Matrix<S>::Ones(1, 2);
    b = Vector<S>::Constant(1, 2);
    const auto singular = BCRKSIModel<S>{}.coefficients(a, b, S(1));
    assembly = {};
    workspace = {};
    request.delta = 2;
    const auto result =
        advance.advance(builder.build(a, Vector<S>(a.transpose() * b), singular,
                                      S(1), {1, 1}, assembly, &ambient),
                        request, workspace);
    require(result.singular && result.step > 0 &&
                std::abs(result.endpoint.sum() - 1) < tol * 100,
            "singular fallback lost nullspace feasibility");
}

template <class S> void integration()
{
    using Native = BCRNEW<S>;
    const S tol = std::same_as<S, float> ? S(2e-6) : S(1e-10);
    Matrix<S> a = Matrix<S>::Identity(4, 4);
    Vector<S> b(4);
    b << 2, 2, 1, 3;
    for (auto direction : {Strategy::SequentialFromZeroSolution,
                           Strategy::SequentialFromL2Solution})
    {
        typename Native::Param p;
        p.stopping = Native::StoppingMode::FirstPositive;
        p.directionFirst = p.virtualAlternatives = true;
        p.strategy = direction;
        p.tolerance = tol;
        const auto path = Native(p).fit(a, b);
        require(path.status == Native::Status::Complete && path.fullPath,
                "native virtual path incomplete");
        for (S delta : {S(0), S(.6), S(1.2), S(3), S(8)})
        {
            const auto point = path.solutionAt(delta);
            require(bool(point), "native query missing");
            for (Index i = 0; i < 4; ++i)
            {
                const S expected = delta >= b[i]       ? S(0)
                                   : delta <= b[i] / 2 ? b[i] / 2
                                                       : b[i] - delta;
                require(
                    std::abs(point->x[i] - expected) < tol * 100,
                    "native query differs from independent scalar solution");
            }
        }
        CoordinateStates states(4);
        states << CoordinateState::Unknown, CoordinateState::Unknown,
            CoordinateState::Nonzero, CoordinateState::Zero;
        for (auto execution : {PartitionExecution::ExplicitStates,
                               PartitionExecution::EliminateSelected})
        {
            typename PartitionContinuation<S>::Options options;
            options.path = p;
            options.execution = execution;
            const auto node =
                PartitionContinuation<S>(options).fit(a, b, states);
            require(node.status == PartitionPathStatus::Complete,
                    "partition virtual path incomplete");
            const auto point = node.path.solutionAt(S(1.5));
            require(point && std::abs(point->x[0] - S(.5)) < tol * 100 &&
                        std::abs(point->x[2] - S(.5)) < tol * 100 &&
                        point->x[3] == 0,
                    "partition paid/excluded semantics changed");
        }
    }
}

int main()
{
    try
    {
        compactBoundaryKeys();
        invalidByteLabel();
        searchContracts();
        exchanges<float, false>();
        exchanges<double, false>();
        exchanges<float, true>();
        exchanges<double, true>();
        commonCoordinates<float>();
        commonCoordinates<double>();
        integration<float>();
        integration<double>();
        std::cout << "virtual alternatives passed\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
