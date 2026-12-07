/** @file
 * @brief Partition-aware affine regime assembly and rank-aware advancement.
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <l0l2/leastsquares/gramfree.hpp>
#include <l0l2/leastsquares/linear/pathlp.hpp>
#include <stdexcept>
#include <stop_token>
#include <utility>
#include <vector>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Owned regime on active allowed coordinates; branch states are
     * represented by the caller's maps, never by these local labels.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct PartitionRegimeSystem
    {
        std::vector<Index> active; ///< Active local indices; O is omitted.
        Matrix<Scalar> matrix; ///< Stationarity matrix on active coordinates.
        Vector<Scalar> correlation; ///< Stationarity right-hand intercept.
        Vector<Scalar> linear;      ///< Stationarity right-hand negative slope.
        Matrix<Scalar> inequalities; ///< B*y+parameter*delta <= upper.
        Vector<Scalar> parameter;    ///< Delta coefficient of each inequality.
        Vector<Scalar> upper;        ///< Inequality upper bounds.
        std::vector<Index> owners;   ///< Local coordinate for each constraint.
        Index columns = 0;           ///< Complete local dimension, including O.
    };

    /** @brief Assemble five threshold regimes and unrestricted stationarity.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct PartitionRegimeBuilder
    {
        /** @brief Worker-local products for one fixed transformed design.
         * @details Reset before changing the design. Only the latest active
         * set is retained; overlapping columns survive active-set changes.
         */
        using Workspace = detail::GramColumns<Scalar>;
        /** @brief Build a closed regime without a complete feature Hessian.
         * @param data Fixed transformed or allowed design.
         * @param c Fixed design-response correlation.
         * @param coefficients Fixed canonical coefficients.
         * @param beta Original ridge coefficient.
         * @param key Local labels: 0 zero, 1/2 small +/-, 3/4 large +/-,
         * 5 unrestricted (selected or zero-curvature undecided).
         * @return Stationarity system and every regime inequality.
         */
        PartitionRegimeSystem<Scalar>
        build(const Matrix<Scalar> &data, const Vector<Scalar> &c,
              const PathCoefficients<Scalar> &coefficients, Scalar beta,
              const std::vector<int> &key) const
        {
            Workspace workspace;
            return build(data, c, coefficients, beta, key, workspace);
        }

        /** @brief Assemble a regime reusing products of a fixed design.
         * @param data Fixed transformed or allowed design.
         * @param c Fixed design-response correlation.
         * @param coefficients Fixed canonical coefficients.
         * @param beta Original ridge coefficient.
         * @param key Local five-regime labels and unrestricted coordinates.
         * @param workspace Worker-local cache; reset when data changes.
         * @return Closed stationarity system and regime inequalities.
         */
        PartitionRegimeSystem<Scalar>
        build(const Matrix<Scalar> &data, const Vector<Scalar> &c,
              const PathCoefficients<Scalar> &coefficients, Scalar beta,
              const std::vector<int> &key, Workspace &workspace) const
        {
            const Index n = data.cols();
            detail::validateRidgeBeta(beta);
            if (Index(key.size()) != n || c.size() != n ||
                coefficients.kappa.size() != n || coefficients.a.size() != n ||
                coefficients.h.size() != n || !data.rows() ||
                !data.allFinite() || !c.allFinite() ||
                !coefficients.kappa.allFinite() ||
                !coefficients.a.allFinite() || !coefficients.h.allFinite() ||
                (coefficients.kappa.array() < 0).any())
                throw std::invalid_argument(
                    "invalid partition regime dimensions");
            PartitionRegimeSystem<Scalar> out;
            out.columns = n;
            for (Index i = 0; i < n; ++i)
            {
                if (key[i] < 0 || key[i] > 5 ||
                    ((key[i] == 5) != (coefficients.kappa[i] == 0)))
                    throw std::invalid_argument(
                        "invalid partition regime label");
                if (key[i])
                    out.active.push_back(i);
            }
            const Index k = Index(out.active.size());
            std::vector<Index> reverse(std::size_t(n), -1);
            out.correlation.resize(k);
            out.linear = Vector<Scalar>::Zero(k);
            for (Index j = 0; j < k; ++j)
            {
                const Index i = out.active[std::size_t(j)];
                reverse[std::size_t(i)] = j;
                out.correlation[j] = c[i];
            }
            const auto &products = workspace.update(data, out.active);
            out.matrix.resize(k, k);
            for (Index j = 0; j < k; ++j)
                for (Index i = 0; i < k; ++i)
                    out.matrix(i, j) = products(out.active[std::size_t(i)], j);
            out.matrix.diagonal().array() += beta;
            std::vector<Vector<Scalar>> rows;
            std::vector<Scalar> delta, upper;
            auto add = [&](Vector<Scalar> row, Scalar parameter, Scalar bound,
                           Index owner) {
                rows.push_back(std::move(row));
                delta.push_back(parameter);
                upper.push_back(bound);
                out.owners.push_back(owner);
            };
            for (Index i = 0; i < n; ++i)
            {
                if (key[i] == 5)
                    continue;
                const Scalar a = coefficients.a[i], h = coefficients.h[i];
                if (!(a > 0) || !(h > 0) || !std::isfinite(h))
                    throw std::invalid_argument(
                        "unrepresentable positive threshold");
                if (!key[i])
                {
                    Vector<Scalar> row = products.row(i).transpose();
                    add(row, -a, c[i], i);
                    add(-row, -a, -c[i], i);
                }
                else
                {
                    const Index j = reverse[std::size_t(i)];
                    const Scalar sign = key[i] == 2 || key[i] == 4 ? -1 : 1;
                    Vector<Scalar> row = Vector<Scalar>::Zero(k);
                    row[j] = -sign;
                    if (key[i] <= 2)
                    {
                        out.matrix(j, j) -= coefficients.kappa[i];
                        out.linear[j] = a * sign;
                        add(row, 0, 0, i);
                        add(-row, -h, 0, i);
                    }
                    else
                        add(row, h, 0, i);
                }
            }
            out.inequalities.resize(Index(rows.size()), k);
            out.parameter.resize(Index(rows.size()));
            out.upper.resize(Index(rows.size()));
            for (Index j = 0; j < Index(rows.size()); ++j)
            {
                out.inequalities.row(j) = rows[std::size_t(j)].transpose();
                out.parameter[j] = delta[std::size_t(j)];
                out.upper[j] = upper[std::size_t(j)];
            }
            if (!out.matrix.allFinite() || !out.inequalities.allFinite() ||
                !out.parameter.allFinite() || !out.linear.allFinite())
                throw std::overflow_error(
                    "nonfinite partition regime assembly");
            return out;
        }
    };

    /** @brief One fixed-anchor advancement request.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct PartitionAdvanceRequest
    {
        Vector<Scalar> anchor; ///< Full local anchor; never relocated.
        Scalar delta = 0;      ///< Anchor threshold.
        int direction = 1;     ///< delta=delta0+direction*gamma.
        Scalar bound = 0; ///< Finite remaining nonnegative parameter distance.
        Scalar tolerance = Scalar(1e-8);      ///< Scaled feasibility tolerance.
        Scalar rankTolerance = Scalar(1e-8);  ///< Relative rank threshold.
        Scalar eventTolerance = Scalar(1e-8); ///< Tied event tolerance.
        Scalar progressTolerance = 0; ///< Zero inherits feasibility tolerance.
        std::size_t maximumPivots = 100000; ///< Auxiliary LP budget.
        bool firstPositive = false;         ///< LP early positive stopping.
        bool reuse = true; ///< Reuse factors and guarded diagonal updates.
        std::stop_token cancellation; ///< Cooperative cancellation.
        bool directionFirst =
            false; ///< Normalize direction before the ratio test.
    };

    /** @brief Regime outcome, distinct from node feasibility.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct PartitionAdvanceResult
    {
        PathLPStatus status = PathLPStatus::Optimal; ///< Regime solve outcome.
        Vector<Scalar> endpoint; ///< Full local positive endpoint, if any.
        Scalar step = 0; ///< Feasible gamma; zero does not establish escape.
        std::vector<Index> blockers; ///< Frozen pre-switch coordinate blockers.
        bool singular = false;       ///< Rank-aware LP fallback was required.
        std::size_t pivots = 0;      ///< Auxiliary simplex work.
        std::size_t factorizations = 0; ///< Fresh factorizations.
        std::size_t updates = 0;        ///< Checked diagonal factor updates.
        std::size_t reuses = 0;         ///< Unchanged factor reuse count.
    };

    namespace detail
    {
        /** @brief Check a public regime/request before Eigen operations.
         * @param system Closed regime with ascending active indices.
         * @param request Finite anchor and advance controls.
         * @return False for nonfinite system arithmetic; malformed dimensions
         * and controls throw invalid_argument.
         * @tparam Scalar Floating-point type.
         */
        template <std::floating_point Scalar>
        bool
        validPartitionAdvance(const PartitionRegimeSystem<Scalar> &system,
                              const PartitionAdvanceRequest<Scalar> &request)
        {
            const Index k = Index(system.active.size());
            if (system.columns < 0 || system.matrix.rows() != k ||
                system.matrix.cols() != k || system.correlation.size() != k ||
                system.linear.size() != k || system.inequalities.cols() != k ||
                system.parameter.size() != system.inequalities.rows() ||
                system.upper.size() != system.inequalities.rows() ||
                Index(system.owners.size()) != system.inequalities.rows() ||
                request.anchor.size() != system.columns ||
                !request.anchor.allFinite() || !std::isfinite(request.delta) ||
                request.delta < 0 || !std::isfinite(request.bound) ||
                request.bound < 0 ||
                (request.direction != 1 && request.direction != -1) ||
                !std::isfinite(request.tolerance) || request.tolerance <= 0 ||
                !std::isfinite(request.rankTolerance) ||
                request.rankTolerance <= 0 ||
                !std::isfinite(request.eventTolerance) ||
                request.eventTolerance < 0 ||
                !std::isfinite(request.progressTolerance) ||
                request.progressTolerance < 0)
                throw std::invalid_argument(
                    "invalid partition regime/request dimensions or controls");
            Index previous = -1;
            for (Index i : system.active)
            {
                if (i <= previous || i >= system.columns)
                    throw std::invalid_argument(
                        "partition active map must be ascending and unique");
                previous = i;
            }
            for (Index i : system.owners)
                if (i < 0 || i >= system.columns)
                    throw std::invalid_argument(
                        "invalid partition constraint owner");
            return system.matrix.allFinite() &&
                   system.correlation.allFinite() &&
                   system.linear.allFinite() &&
                   system.inequalities.allFinite() &&
                   system.parameter.allFinite() && system.upper.allFinite();
        }
    } // namespace detail

    /** @brief Closed-system construction contract.
     * @tparam Builder Concrete regime assembler.
     * @tparam Scalar Floating-point type.
     */
    template <class Builder, class Scalar>
    concept PartitionRegimeConstruction =
        requires(const Builder &builder, const Matrix<Scalar> &data,
                 const Vector<Scalar> &c,
                 const PathCoefficients<Scalar> &coefficients, Scalar beta,
                 const std::vector<int> &key) {
            {
                builder.build(data, c, coefficients, beta, key)
            } -> std::same_as<PartitionRegimeSystem<Scalar>>;
        };

    /** @brief Fixed-anchor advancement with worker-owned mutable state.
     * @tparam Advance Concrete affine/LP advance policy.
     * @tparam Scalar Floating-point type.
     */
    template <class Advance, class Scalar>
    concept PartitionRegimeAdvancement =
        requires(const Advance &advance,
                 const PartitionRegimeSystem<Scalar> &system,
                 const PartitionAdvanceRequest<Scalar> &request,
                 typename Advance::Workspace &workspace) {
            {
                advance.advance(system, request, workspace)
            } -> std::same_as<PartitionAdvanceResult<Scalar>>;
        };

    /** @brief Affine solves with checked LDLT updates and singular regime LPs.
     * @tparam Scalar Floating-point type.
     * @tparam Strategies Existing factorization/LP/executor policy bundle.
     */
    template <std::floating_point Scalar,
              class Strategies = PathStrategies<Scalar>>
        requires PathStrategyBundle<Strategies, Scalar>
    struct PartitionRegimeAdvance
    {
        Strategies strategies; ///< Existing numerical backend composition.
        /** @brief Mutable state owned by one continuation worker. */
        struct Workspace
        {
            std::vector<Index> active; ///< Cached variable map.
            Matrix<Scalar> matrix;     ///< Last successfully checked system.
            Eigen::LDLT<Matrix<Scalar>> factor; ///< Cached positive factor.
            bool ready = false; ///< Factor has passed the last solve checks.
        };
        /** @brief Advance in a regime while preserving the supplied anchor.
         * @param system Complete closed regime.
         * @param request Anchor, direction and numerical controls.
         * @param workspace Worker-local factor cache.
         * @return Feasible endpoint or explicit blocked/inconclusive outcome.
         */
        PartitionAdvanceResult<Scalar>
        advance(const PartitionRegimeSystem<Scalar> &system,
                const PartitionAdvanceRequest<Scalar> &request,
                Workspace &workspace) const
        {
            PartitionAdvanceResult<Scalar> out;
            const auto &s = system;
            const auto &r = request;
            if (!detail::validPartitionAdvance(s, r))
            {
                out.status = PathLPStatus::NumericalFailure;
                return out;
            }
            const Index k = s.matrix.rows();
            Vector<Scalar> anchor(k);
            for (Index j = 0; j < k; ++j)
                anchor[j] = r.anchor[s.active[std::size_t(j)]];
            const Scalar scale = 1 + s.correlation.norm() +
                                 s.matrix.norm() * anchor.norm() +
                                 r.delta * s.linear.norm();
            if (!std::isfinite(scale))
            {
                out.status = PathLPStatus::NumericalFailure;
                return out;
            }
            if ((s.matrix * anchor + r.delta * s.linear - s.correlation)
                    .norm() > r.tolerance * scale * Scalar(10))
            {
                out.status = r.directionFirst ? PathLPStatus::NumericalFailure
                                              : PathLPStatus::Infeasible;
                return out;
            }
            if (r.directionFirst)
            {
                Vector<Scalar> inactive = r.anchor;
                for (Index i : s.active)
                    inactive[i] = 0;
                if (inactive.norm() > r.tolerance * (1 + r.anchor.norm()))
                {
                    out.status = PathLPStatus::NumericalFailure;
                    return out;
                }
            }
            const Vector<Scalar> slack =
                s.upper - s.inequalities * anchor - s.parameter * r.delta;
            if (!slack.allFinite())
            {
                out.status = PathLPStatus::NumericalFailure;
                return out;
            }
            for (Index i = 0; i < slack.size(); ++i)
                if (slack[i] <
                    -r.tolerance * Scalar(10) *
                        (1 + std::abs(s.upper[i]) +
                         std::abs(s.parameter[i] * r.delta) +
                         s.inequalities.row(i).norm() * anchor.norm()))
                {
                    out.status = PathLPStatus::Infeasible;
                    return out;
                }
            Vector<Scalar> slope = Vector<Scalar>::Zero(k);
            bool fullRank = true;
            if (k)
            {
                bool cached =
                    r.reuse && workspace.ready && workspace.active == s.active;
                if (cached)
                {
                    Matrix<Scalar> change = s.matrix - workspace.matrix;
                    const Vector<Scalar> diagonal = change.diagonal();
                    change.diagonal().setZero();
                    cached = change.isZero(Scalar(0));
                    if (cached)
                    {
                        for (Index j = 0; j < k; ++j)
                            if (diagonal[j] != 0)
                            {
                                const Vector<Scalar> unit =
                                    Vector<Scalar>::Unit(k, j);
                                workspace.factor.rankUpdate(unit, diagonal[j]);
                                ++out.updates;
                            }
                        if (!out.updates)
                            ++out.reuses;
                    }
                }
                workspace.ready = false;
                if (!cached)
                {
                    workspace.factor.compute(s.matrix);
                    ++out.factorizations;
                }
                const auto positive = [&] {
                    return workspace.factor.info() == Eigen::Success &&
                           workspace.factor.isPositive() &&
                           workspace.factor.vectorD().allFinite() &&
                           workspace.factor.vectorD().minCoeff() >
                               r.rankTolerance * workspace.factor.vectorD()
                                                     .cwiseAbs()
                                                     .maxCoeff();
                };
                if (positive())
                    slope = workspace.factor.solve(-s.linear);
                if (!positive() || !slope.allFinite() ||
                    (s.matrix * slope + s.linear).norm() >
                        r.tolerance * Scalar(10) *
                            (1 + s.linear.norm() +
                             s.matrix.norm() * slope.norm()))
                {
                    auto rank = strategies.linearAlgebra.factor(
                        s.matrix, r.rankTolerance);
                    ++out.factorizations;
                    fullRank = rank.rank() == k;
                    if (fullRank)
                        slope = rank.solve(-s.linear);
                }
                else
                {
                    workspace.matrix = s.matrix;
                    workspace.active = s.active;
                    workspace.ready = true;
                }
            }
            if (r.directionFirst)
            {
                if (r.cancellation.stop_requested())
                {
                    out.status = PathLPStatus::Cancelled;
                    return out;
                }
                if (r.bound == 0)
                {
                    out.endpoint = r.anchor;
                    return out;
                }
                // Normalize only delta's derivative. A zero coefficient slope
                // is a valid plateau. No point at the anchor is relocated.
                Vector<Scalar> v = Scalar(r.direction) * slope;
                std::vector<Index> boundary;
                for (Index i = 0; i < slack.size(); ++i)
                    if (slack[i] <=
                        r.eventTolerance *
                            (1 + std::abs(s.upper[i]) +
                             std::abs(s.parameter[i] * r.delta) +
                             s.inequalities.row(i).norm() * anchor.norm()))
                        boundary.push_back(i);
                if (!fullRank)
                {
                    out.singular = true;
                    // General direction-feasibility LP: unrestricted v is
                    // split, equalities are paired inequalities. The objective
                    // is zero; strict-at-anchor margins do not constrain v.
                    const Index rows = 2 * k + Index(boundary.size());
                    Matrix<Scalar> A = Matrix<Scalar>::Zero(rows, 2 * k);
                    Vector<Scalar> b = Vector<Scalar>::Zero(rows);
                    A.block(0, 0, k, k) = s.matrix;
                    A.block(0, k, k, k) = -s.matrix;
                    b.head(k) = -Scalar(r.direction) * s.linear;
                    A.middleRows(k, k) = -A.topRows(k);
                    b.segment(k, k) = -b.head(k);
                    for (Index j = 0; j < Index(boundary.size()); ++j)
                    {
                        const Index i = boundary[std::size_t(j)];
                        A.block(2 * k + j, 0, 1, k) = s.inequalities.row(i);
                        A.block(2 * k + j, k, 1, k) = -s.inequalities.row(i);
                        b[2 * k + j] = -Scalar(r.direction) * s.parameter[i];
                    }
                    const Vector<Scalar> objective =
                        Vector<Scalar>::Zero(2 * k);
                    auto lp = strategies.regimeSolver.solve(
                        A, b, objective, r.tolerance, r.maximumPivots,
                        r.cancellation, false);
                    out.status = lp.status;
                    out.pivots = lp.pivots;
                    if (lp.status != PathLPStatus::Optimal)
                        return out;
                    if (lp.x.size() != 2 * k || !lp.x.allFinite())
                    {
                        out.status = PathLPStatus::NumericalFailure;
                        return out;
                    }
                    v = lp.x.head(k) - lp.x.tail(k);
                }
                const Vector<Scalar> equalityResidual =
                    s.matrix * v + Scalar(r.direction) * s.linear;
                const Scalar directionScale =
                    1 + s.linear.norm() + s.matrix.norm() * v.norm();
                if (!v.allFinite() || !equalityResidual.allFinite() ||
                    !std::isfinite(directionScale) ||
                    equalityResidual.norm() >
                        r.tolerance * Scalar(10) * directionScale)
                {
                    out.status = PathLPStatus::NumericalFailure;
                    return out;
                }
                const Vector<Scalar> rates =
                    s.inequalities * v + Scalar(r.direction) * s.parameter;
                if (!rates.allFinite())
                {
                    out.status = PathLPStatus::NumericalFailure;
                    return out;
                }
                for (Index i : boundary)
                    if (rates[i] > 0)
                    {
                        if (rates[i] >
                            r.tolerance * Scalar(10) *
                                (1 + std::abs(s.parameter[i]) +
                                 s.inequalities.row(i).norm() * v.norm()))
                            out.blockers.push_back(s.owners[std::size_t(i)]);
                        else
                            out.status = PathLPStatus::NumericalFailure;
                    }
                std::sort(out.blockers.begin(), out.blockers.end());
                out.blockers.erase(
                    std::unique(out.blockers.begin(), out.blockers.end()),
                    out.blockers.end());
                if (!out.blockers.empty() ||
                    out.status != PathLPStatus::Optimal)
                    return out;
                out.step =
                    r.direction < 0 ? std::min(r.bound, r.delta) : r.bound;
                for (Index i = 0; i < rates.size(); ++i)
                    if (rates[i] > 0)
                        out.step = std::min(
                            out.step, std::max(Scalar(0), slack[i]) / rates[i]);
                for (Index i = 0; i < rates.size(); ++i)
                    if (rates[i] > 0 &&
                        std::abs(std::max(Scalar(0), slack[i]) -
                                 rates[i] * out.step) <=
                            r.eventTolerance * (1 + std::abs(slack[i]) +
                                                std::abs(rates[i] * out.step)))
                        out.blockers.push_back(s.owners[std::size_t(i)]);
                std::sort(out.blockers.begin(), out.blockers.end());
                out.blockers.erase(
                    std::unique(out.blockers.begin(), out.blockers.end()),
                    out.blockers.end());
                // Check the physical endpoint without correcting its ray.
                const Vector<Scalar> endpoint = anchor + out.step * v;
                const Scalar delta = r.delta + Scalar(r.direction) * out.step;
                const Vector<Scalar> violation =
                    s.inequalities * endpoint + s.parameter * delta - s.upper;
                const Vector<Scalar> endpointResidual =
                    s.matrix * endpoint + s.linear * delta - s.correlation;
                const Scalar endpointScale = 1 + s.correlation.norm() +
                                             s.matrix.norm() * endpoint.norm() +
                                             s.linear.norm() * std::abs(delta);
                bool valid = endpoint.allFinite() && violation.allFinite() &&
                             endpointResidual.allFinite() &&
                             std::isfinite(out.step) &&
                             std::isfinite(endpointScale) &&
                             endpointResidual.norm() <=
                                 r.tolerance * Scalar(10) * endpointScale;
                for (Index i = 0; i < violation.size(); ++i)
                    valid = valid && violation[i] <=
                                         r.tolerance * Scalar(10) *
                                             (1 + std::abs(s.upper[i]) +
                                              std::abs(s.parameter[i] * delta) +
                                              s.inequalities.row(i).norm() *
                                                  endpoint.norm());
                if (!valid)
                {
                    out.step = 0;
                    out.status = PathLPStatus::NumericalFailure;
                    return out;
                }
                out.endpoint = Vector<Scalar>::Zero(s.columns);
                for (Index j = 0; j < k; ++j)
                    out.endpoint[s.active[std::size_t(j)]] = endpoint[j];
                return out;
            }
            if (fullRank)
            {
                if (!slope.allFinite() ||
                    (s.matrix * slope + s.linear).norm() >
                        r.tolerance * Scalar(10) *
                            (1 + s.linear.norm() +
                             s.matrix.norm() * slope.norm()))
                {
                    out.status = PathLPStatus::NumericalFailure;
                    return out;
                }
                const Vector<Scalar> rates =
                    Scalar(r.direction) *
                    (s.inequalities * slope + s.parameter);
                out.step = r.bound;
                for (Index i = 0; i < rates.size(); ++i)
                    if (rates[i] > 0)
                        out.step = std::min(
                            out.step, std::max(Scalar(0), slack[i]) / rates[i]);
                for (Index i = 0; i < rates.size(); ++i)
                    if (rates[i] > 0 &&
                        std::abs(std::max(Scalar(0), slack[i]) -
                                 rates[i] * out.step) <=
                            r.eventTolerance * (1 + std::abs(slack[i]) +
                                                std::abs(rates[i] * out.step)))
                        out.blockers.push_back(s.owners[std::size_t(i)]);
                Vector<Scalar> endpoint =
                    anchor + Scalar(r.direction) * out.step * slope;
                if (k && out.step > 0)
                {
                    // Remove accumulated stationarity roundoff at the new
                    // endpoint. The supplied anchor stays fixed; the segment
                    // joins that anchor to this checked endpoint.
                    const Vector<Scalar> rhs =
                        s.correlation -
                        s.linear * (r.delta + Scalar(r.direction) * out.step);
                    const Vector<Scalar> residual = rhs - s.matrix * endpoint;
                    if (workspace.ready)
                        endpoint += workspace.factor.solve(residual);
                    else
                    {
                        auto rank = strategies.linearAlgebra.factor(
                            s.matrix, r.rankTolerance);
                        ++out.factorizations;
                        endpoint += rank.solve(residual);
                    }
                    if (!endpoint.allFinite() ||
                        (s.matrix * endpoint - rhs).norm() >
                            r.tolerance * Scalar(10) *
                                (1 + rhs.norm() +
                                 s.matrix.norm() * endpoint.norm()))
                    {
                        out.status = PathLPStatus::NumericalFailure;
                        return out;
                    }
                    const Scalar delta =
                        r.delta + Scalar(r.direction) * out.step;
                    const Vector<Scalar> violation = s.inequalities * endpoint +
                                                     s.parameter * delta -
                                                     s.upper;
                    for (Index i = 0; i < violation.size(); ++i)
                        if (violation[i] >
                            r.tolerance * Scalar(10) *
                                (1 + std::abs(s.upper[i]) +
                                 std::abs(s.parameter[i] * delta) +
                                 s.inequalities.row(i).norm() *
                                     endpoint.norm()))
                        {
                            out.status = PathLPStatus::NumericalFailure;
                            return out;
                        }
                }
                out.endpoint = Vector<Scalar>::Zero(s.columns);
                for (Index j = 0; j < k; ++j)
                    out.endpoint[s.active[std::size_t(j)]] = endpoint[j];
                return out;
            }
            out.singular = true;
            // Split unrestricted displacements, not the frozen anchor. Both
            // endpoints then lie in the same convex regime polyhedron.
            const Index variables = 2 * k + 1;
            const Index rows = 2 * k + s.upper.size() + 1;
            Matrix<Scalar> A = Matrix<Scalar>::Zero(rows, variables);
            Vector<Scalar> b(rows);
            const Vector<Scalar> rhs =
                s.correlation - s.matrix * anchor - s.linear * r.delta;
            A.block(0, 0, k, k) = s.matrix;
            A.block(0, k, k, k) = -s.matrix;
            A.block(0, 2 * k, k, 1) = Scalar(r.direction) * s.linear;
            b.head(k) = rhs;
            A.middleRows(k, k) = -A.topRows(k);
            b.segment(k, k) = -rhs;
            A.block(2 * k, 0, s.upper.size(), k) = s.inequalities;
            A.block(2 * k, k, s.upper.size(), k) = -s.inequalities;
            A.block(2 * k, 2 * k, s.upper.size(), 1) =
                Scalar(r.direction) * s.parameter;
            b.segment(2 * k, s.upper.size()) = slack;
            A(rows - 1, variables - 1) = 1;
            b[rows - 1] = r.bound;
            Vector<Scalar> objective = Vector<Scalar>::Zero(variables);
            objective[variables - 1] = 1;
            auto lp = strategies.regimeSolver.solve(
                A, b, objective, r.tolerance, r.maximumPivots, r.cancellation,
                r.firstPositive);
            if ((lp.status == PathLPStatus::Optimal ||
                 lp.status == PathLPStatus::Positive) &&
                (lp.x.size() != variables || !lp.x.allFinite()))
            {
                out.status = PathLPStatus::NumericalFailure;
                return out;
            }
            const Scalar progress =
                r.progressTolerance > 0 ? r.progressTolerance : r.tolerance;
            if (lp.status == PathLPStatus::Positive &&
                lp.x[variables - 1] <= progress * (1 + r.delta) &&
                lp.x[variables - 1] < r.bound * Scalar(.5))
            {
                const auto used = lp.pivots;
                lp = strategies.regimeSolver.solve(A, b, objective, r.tolerance,
                                                   r.maximumPivots - used,
                                                   r.cancellation, false);
                lp.pivots += used;
            }
            out.status = lp.status;
            out.pivots = lp.pivots;
            if (lp.status == PathLPStatus::Optimal ||
                lp.status == PathLPStatus::Positive)
            {
                if (lp.x.size() != variables || !lp.x.allFinite())
                {
                    out.status = PathLPStatus::NumericalFailure;
                    return out;
                }
                out.step = lp.x[variables - 1];
                if (out.step <= progress * (1 + r.delta) &&
                    out.step < r.bound * Scalar(.5))
                    out.step = 0;
                out.endpoint = Vector<Scalar>::Zero(s.columns);
                for (Index j = 0; j < k; ++j)
                    out.endpoint[s.active[std::size_t(j)]] =
                        anchor[j] + lp.x[j] - lp.x[k + j];
            }
            return out;
        }
    };
} // namespace l0l2::linearmodel::leastsquares
