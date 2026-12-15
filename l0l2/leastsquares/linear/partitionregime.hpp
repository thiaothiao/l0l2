/** @file
 * @brief Partition-aware affine regime assembly and rank-aware advancement.
 */
#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <l0l2/leastsquares/gramfree.hpp>
#include <l0l2/leastsquares/linear/pathlp.hpp>
#include <optional>
#include <set>
#include <span>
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
         * @param sgn Optional coordinate signs multiplying c; empty uses c
         * unchanged.
         * @return Stationarity system and every regime inequality.
         */
        PartitionRegimeSystem<Scalar>
        build(const Matrix<Scalar> &data, const Vector<Scalar> &c,
              const PathCoefficients<Scalar> &coefficients, Scalar beta,
              const RegimeLabels &key, const Vector<Scalar> &sgn = {}) const
        {
            Workspace workspace;
            return build(data, c, coefficients, beta, key, workspace, nullptr,
                         sgn);
        }

        /** @brief Assemble a regime reusing products of a fixed design.
         * @param data Fixed transformed or allowed design.
         * @param c Fixed design-response correlation.
         * @param coefficients Fixed canonical coefficients.
         * @param beta Original ridge coefficient.
         * @param key Local five-regime labels and unrestricted coordinates.
         * @param workspace Worker-local cache; reset when data changes.
         * @param ambient Optional fixed support across boundary exchanges. Zero
         * coordinates in this support retain explicit unit-row equalities.
         * @param sgn Optional coordinate signs multiplying c; empty uses c
         * unchanged.
         * @return Closed stationarity system and regime inequalities.
         */
        PartitionRegimeSystem<Scalar>
        build(const Matrix<Scalar> &data, const Vector<Scalar> &c,
              const PathCoefficients<Scalar> &coefficients, Scalar beta,
              const RegimeLabels &key, Workspace &workspace,
              const std::vector<Index> *ambient = nullptr,
              const Vector<Scalar> &sgn = {}) const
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
            if (ambient)
            {
                Index previous = -1;
                for (Index i : *ambient)
                {
                    if (i <= previous || i >= n)
                        throw std::invalid_argument(
                            "ambient coordinates must be ascending and unique");
                    previous = i;
                }
            }
            PartitionRegimeSystem<Scalar> out;
            out.columns = n;
            Index k = 0;
            for (Index i = 0; i < n; ++i)
            {
                if (key[i] > 5 ||
                    ((key[i] == 5) != (coefficients.kappa[i] == 0)))
                    throw std::invalid_argument(
                        "invalid partition regime label");
                if (key[i] ||
                    (ambient &&
                     std::binary_search(ambient->begin(), ambient->end(), i)))
                    ++k;
            }
            out.active.reserve(k);
            // TODO how to avoid double binary search
            for (Index i = 0; i < n; ++i)
            {
                if (key[i] ||
                    (ambient &&
                     std::binary_search(ambient->begin(), ambient->end(), i)))
                    out.active.push_back(i);
            }
            // const Index k = Index(out.active.size());
            std::vector<Index> reverse(std::size_t(n), -1);
            out.correlation.resize(k);
            out.linear = Vector<Scalar>::Zero(k);
            for (Index j = 0; j < k; ++j)
            {
                const Index i = out.active[std::size_t(j)];
                reverse[std::size_t(i)] = j;
                out.correlation[j] =
                    (sgn.size() == 0) ? c[i] : (sgn[i] * c[i]); // c[i];
            }
            const auto &products = workspace.update(data, out.active);
            out.matrix.resize(k, k);
            // TODO try using subset of indices
            for (Index j = 0; j < k; ++j)
                for (Index i = 0; i < k; ++i)
                    out.matrix(i, j) = products(out.active[std::size_t(i)], j);
            out.matrix.diagonal().array() += beta;
            // std::vector<Vector<Scalar>> rows;
            /*std::vector<Scalar> delta, upper;
            auto add = [&](Vector<Scalar> row, Scalar parameter, Scalar bound,
                           Index owner) {
                rows.push_back(std::move(row));
                delta.push_back(parameter);
                upper.push_back(bound);
                out.owners.push_back(owner);
            };*/
            /*********************/
            Index size = 0;
            for (Index i = 0; i < n; ++i)
            {
                if (key[i] == 5)
                    continue;
                if (!key[i])
                {
                    size += 2;
                }
                else
                {
                    if (key[i] <= 2)
                    {
                        size += 2;
                    }
                    else
                    {
                        ++size;
                    }
                }
            }
            // std::vector<Vector<Scalar>> rows;
            // rows.reserve(size);
            //  delta.reserve(size);
            //  upper.reserve(size);
            // out.owners.reserve(size);
            // out.inequalities.resize(size, k);
            out.inequalities = Matrix<Scalar>::Zero(size, k);
            out.parameter.resize(size);
            out.upper.resize(size);
            out.owners.resize(size);
            /**************************/
            Index idx = 0;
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
                    if (reverse[std::size_t(i)] >= 0)
                    {
                        const Index j = reverse[std::size_t(i)];
                        out.matrix.row(j).setZero();
                        out.matrix(j, j) = 1;
                        out.correlation[j] = 0;
                    }
                    // const Vector<Scalar> row = products.row(i).transpose();
                    //  add(row, -a, c[i], i);
                    const auto ci = (sgn.size() == 0) ? c[i] : (sgn[i] * c[i]);
                    {
                        // rows.push_back(products.row(i).transpose());
                        out.inequalities.row(idx) = products.row(i);
                        // for (Index j = 0; j < k; ++j)
                        //     out.inequalities.coeffRef(idx, j) =
                        //         products.coeff(i, j);
                        //  delta.push_back(-a);
                        //  upper.push_back(c[i]);
                        out.parameter[idx] = -a;
                        out.upper[idx] = ci;
                        out.owners[idx] = i;
                        ++idx;
                    }
                    // add(-row, -a, -c[i], i);
                    {
                        // rows.push_back(-products.row(i).transpose());
                        out.inequalities.row(idx) = -products.row(i);
                        // for (Index j = 0; j < k; ++j)
                        //     out.inequalities.coeffRef(idx, j) =
                        //         -products.coeff(i, j);
                        //  delta.push_back(-a);
                        //  upper.push_back(-c[i]);
                        out.parameter[idx] = -a;
                        out.upper[idx] = -ci;
                        out.owners[idx] = i;
                        ++idx;
                    }
                }
                else
                {
                    const Index j = reverse[std::size_t(i)];
                    const Scalar sign = key[i] == 2 || key[i] == 4 ? -1 : 1;
                    // Vector<Scalar> row = Vector<Scalar>::Zero(k);
                    // row[j] = -sign;
                    if (key[i] <= 2)
                    {
                        // Vector<Scalar> row = Vector<Scalar>::Zero(k);
                        // row[j] = -sign;
                        out.matrix(j, j) -= coefficients.kappa[i];
                        out.linear[j] = a * sign;
                        // add(row, 0, 0, i);
                        {
                            // rows.push_back(Vector<Scalar>::Zero(k));
                            // rows.back()[j] = -sign;
                            out.inequalities.coeffRef(idx, j) = -sign;
                            // delta.push_back(0);
                            // upper.push_back(0);
                            out.parameter[idx] = 0;
                            out.upper[idx] = 0;
                            out.owners[idx] = i;
                            ++idx;
                        }
                        // add(-row, -h, 0, i);
                        {
                            // rows.push_back(-Vector<Scalar>::Zero(k));
                            // rows.back()[j] = sign;
                            out.inequalities.coeffRef(idx, j) = sign;
                            // delta.push_back(-h);
                            // upper.push_back(0);
                            out.parameter[idx] = -h;
                            out.upper[idx] = 0;
                            out.owners[idx] = i;
                            ++idx;
                        }
                    }
                    else
                    // add(row, h, 0, i);
                    {
                        // Vector<Scalar> row = Vector<Scalar>::Zero(k);
                        // row[j] = -sign;
                        // rows.push_back(std::move(row));
                        // rows.push_back(Vector<Scalar>::Zero(k));
                        // rows.back()[j] = -sign;
                        out.inequalities.coeffRef(idx, j) = -sign;
                        // delta.push_back(h);
                        // upper.push_back(0);
                        out.parameter[idx] = h;
                        out.upper[idx] = 0;
                        out.owners[idx] = i;
                        ++idx;
                    }
                }
            }

            // out.inequalities.resize(size, k);
            //  out.parameter.resize(Index(rows.size()));
            //  out.upper.resize(Index(rows.size()));
            /*for (Index j = 0; j < size; ++j)
            {
                out.inequalities.row(j) = rows[std::size_t(j)].transpose();
                // out.parameter[j] = delta[std::size_t(j)];
                // out.upper[j] = upper[std::size_t(j)];
            }*/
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
        bool virtualAlternatives =
            false; ///< Use common-coordinate QR exchanges.
        unsigned maximumDirectionUpdates =
            32; ///< Rebuild after this many exchanges.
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
        std::size_t virtualRefreshes =
            0; ///< Refreshed inactive equation transforms.
        std::size_t directionRetries =
            0; ///< Failed updates retried by fresh assembly.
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
                 const RegimeLabels &key) {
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

    /** @brief Checked common-coordinate QR dictionary with inactive row caches.
     * @details Stores orthogonal/triangular factors, never an inverse. Row
     * replacements are transactional; failed updates rebuild with pivoted QR.
     * Singular assignments remain available to the rank-aware LP fallback.
     * @tparam Scalar Floating-point type.
     * @tparam Eager Refresh every stored alternative after an exchange.
     */
    template <std::floating_point Scalar, bool Eager = false>
    struct VirtualDirectionQR
    {
        /** @brief One inactive equality, including its original row identity.
         */
        struct Alternative
        {
            Index row = -1;     ///< Common-coordinate row identity.
            Vector<Scalar> raw; ///< Untransformed equation coefficients.
            Scalar rhs = 0;     ///< Untransformed right-hand side.
            Vector<Scalar> transformed;   ///< Raw row times the inverse active
                                          ///< equation, stored transposed.
            std::uint64_t generation = 0; ///< Generation of transformed data.
        };
        /** @brief Dictionary storage private to one worker and anchor. */
        struct Workspace
        {
            Matrix<Scalar>
                matrix; ///< Active common-coordinate equality matrix.
            Matrix<Scalar> orthogonal; ///< Orthogonal dictionary factor.
            Matrix<Scalar> triangular; ///< Upper-triangular dictionary factor.
            Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic>
                permutation;    ///< Rank-revealing column permutation.
            Vector<Scalar> rhs; ///< Last active right-hand side.
            std::optional<Alternative>
                singleAlternative; ///< Inline first alternative; absent for
                                   ///< m=0.
            std::vector<Alternative>
                alternatives; ///< Additional alternatives, allocated only when
                              ///< needed.
            std::uint64_t generation =
                0; ///< Incremented after every factor change.
            unsigned chain =
                0; ///< Committed updates since a fresh factorization.
            bool ready = false; ///< Nonsingular checked dictionary available.
        };
        /** @brief Invalidate anchor-scoped alternatives while preserving usable
         * factors.
         * @param workspace Worker-local dictionary at an accepted new anchor.
         */
        void beginAnchor(Workspace &workspace) const
        {
            workspace.singleAlternative.reset();
            workspace.alternatives.clear();
            ++workspace.generation;
        }
        /** @brief Solve a direction with checked row replacements or fresh QR.
         * @param matrix Common-coordinate direction equalities.
         * @param rhs Direction right-hand side.
         * @param rankTolerance Relative rank/pivot tolerance.
         * @param tolerance Scaled residual tolerance.
         * @param maximumUpdates Maximum update chain; zero forces rebuilds.
         * @param workspace Worker-local dictionary and virtual equations.
         * @param out Work counters for this trial.
         * @param solution Solved direction on successful return.
         * @return True only for a finite validated full-rank direction.
         */
        bool solve(const Matrix<Scalar> &matrix, const Vector<Scalar> &rhs,
                   Scalar rankTolerance, Scalar tolerance,
                   unsigned maximumUpdates, Workspace &workspace,
                   PartitionAdvanceResult<Scalar> &out,
                   Vector<Scalar> &solution) const
        {
            const Index n = matrix.rows();
            if (matrix.cols() != n || rhs.size() != n ||
                !std::isfinite(rankTolerance) || rankTolerance <= 0 ||
                !std::isfinite(tolerance) || tolerance <= 0)
                throw std::invalid_argument(
                    "invalid direction dictionary dimensions or tolerances");
            // if (!matrix.allFinite() || !rhs.allFinite())
            //     return false;
            if (!n)
            {
                solution.resize(0);
                return true;
            }
            auto &w = workspace;
            const auto checkedSolve = [&](const Matrix<Scalar> &q,
                                          const Matrix<Scalar> &r,
                                          const auto &permutation) {
                const Scalar maximum = r.diagonal().cwiseAbs().maxCoeff();
                if (!r.allFinite() || !(maximum > 0) ||
                    r.diagonal().cwiseAbs().minCoeff() <=
                        rankTolerance * maximum)
                    return false;
                const Vector<Scalar> transformed = q.transpose() * rhs;
                solution = permutation *
                           r.template triangularView<Eigen::Upper>().solve(
                               transformed);
                const Scalar scale =
                    1 + rhs.norm() + matrix.norm() * solution.norm();
                const Vector<Scalar> residual = matrix * solution - rhs;
                return solution.allFinite() && residual.allFinite() &&
                       std::isfinite(scale) &&
                       residual.norm() <= tolerance * Scalar(10) * scale;
            };
            bool compatible = w.ready && w.matrix.rows() == n;
            Index changed = -1;
            if (compatible)
            {
                for (Index i = 0; i < n; ++i)
                {
                    if (!(matrix.row(i).array() == w.matrix.row(i).array())
                             .all())
                    {
                        if (changed >= 0)
                        {
                            compatible = false;
                            break;
                        }
                        changed = i;
                    }
                }
            }
            if (compatible && changed < 0 &&
                checkedSolve(w.orthogonal, w.triangular, w.permutation))
            {
                w.rhs = rhs;
                ++out.reuses;
                return true;
            }

            if (compatible && changed >= 0 && w.chain < maximumUpdates)
            {
                Alternative *stored = nullptr;
                if (!w.singleAlternative)
                    w.singleAlternative.emplace();
                if (w.singleAlternative->row < 0 ||
                    w.singleAlternative->row == changed)
                    stored = &*w.singleAlternative;
                else
                {
                    const auto found = std::find_if(
                        w.alternatives.begin(), w.alternatives.end(),
                        [&](const auto &a) { return a.row == changed; });
                    if (found != w.alternatives.end())
                        stored = &*found;
                    else
                    {
                        w.alternatives.emplace_back();
                        stored = &w.alternatives.back();
                    }
                }
                auto &alternative = *stored;
                const Vector<Scalar> newRow = matrix.row(changed).transpose();
                if (alternative.row != changed || alternative.raw.size() != n ||
                    !(alternative.raw.array() == newRow.array()).all())
                {
                    alternative.row = changed;
                    alternative.raw = newRow;
                    alternative.rhs = rhs[changed];
                    alternative.generation = 0;
                }
                alternative.rhs = rhs[changed];
                if (alternative.generation != w.generation)
                {
                    const Vector<Scalar> permuted =
                        w.permutation.transpose() * alternative.raw;
                    alternative.transformed =
                        w.orthogonal *
                        w.triangular.transpose()
                            .template triangularView<Eigen::Lower>()
                            .solve(permuted);
                    alternative.generation = w.generation;
                    ++out.virtualRefreshes;
                }
                // The replacement determinant ratio is exactly this multiplier.
                // A doubtful value requests a fresh rank-revealing solve; it
                // never declares the assignment infeasible.
                const bool safeTransform =
                    alternative.transformed.allFinite() &&
                    std::abs(alternative.transformed[changed]) >
                        rankTolerance * (1 + alternative.transformed.norm()) &&
                    (w.matrix.transpose() * alternative.transformed -
                     alternative.raw)
                            .norm() <=
                        tolerance * Scalar(10) * (1 + alternative.raw.norm());
                if (safeTransform)
                {
                    Matrix<Scalar> q = w.orthogonal, r = w.triangular;
                    Vector<Scalar> u = q.row(changed).transpose();
                    auto rotate = [&](Index first, Scalar c, Scalar s) {
                        const auto row = r.row(first).eval();
                        r.row(first) = c * row + s * r.row(first + 1);
                        r.row(first + 1) = -s * row + c * r.row(first + 1);
                        const auto column = q.col(first).eval();
                        q.col(first) = c * column + s * q.col(first + 1);
                        q.col(first + 1) = -s * column + c * q.col(first + 1);
                    };
                    for (Index j = n - 1; j > 0; --j)
                    {
                        const Scalar norm = std::hypot(u[j - 1], u[j]);
                        if (norm > 0)
                        {
                            rotate(j - 1, u[j - 1] / norm, u[j] / norm);
                            u[j - 1] = norm;
                            u[j] = 0;
                        }
                    }
                    r.row(0) +=
                        u[0] * ((newRow.transpose() - w.matrix.row(changed)) *
                                w.permutation);
                    for (Index j = 0; j + 1 < n; ++j)
                    {
                        const Scalar norm = std::hypot(r(j, j), r(j + 1, j));
                        if (norm > 0)
                        {
                            rotate(j, r(j, j) / norm, r(j + 1, j) / norm);
                            r(j + 1, j) = 0;
                        }
                    }
                    if (checkedSolve(q, r, w.permutation))
                    {
                        alternative.row = changed;
                        alternative.raw = w.matrix.row(changed).transpose();
                        alternative.rhs = w.rhs[changed];
                        alternative.generation = 0;
                        w.matrix = matrix;
                        w.rhs = rhs;
                        w.orthogonal.swap(q);
                        w.triangular.swap(r);
                        ++w.generation;
                        ++w.chain;
                        ++out.updates;
                        if constexpr (Eager)
                        {
                            auto refresh = [&](Alternative &a) {
                                const Vector<Scalar> permuted =
                                    w.permutation.transpose() * a.raw;
                                a.transformed =
                                    w.orthogonal *
                                    w.triangular.transpose()
                                        .template triangularView<Eigen::Lower>()
                                        .solve(permuted);
                                a.generation = w.generation;
                                ++out.virtualRefreshes;
                            };
                            if (w.singleAlternative &&
                                w.singleAlternative->row >= 0)
                            {
                                refresh(*w.singleAlternative);
                            }
                            for (auto &a : w.alternatives)
                            {
                                if (a.row >= 0)
                                {
                                    refresh(a);
                                }
                            }
                        }

                        /*const auto stop =
                            std::chrono::high_resolution_clock::now();

                        const auto durationUs = std::chrono::duration_cast<
                            std::chrono::microseconds>(stop - start);
                        std::cout << "\n" << durationUs.count() << " Us!\n";*/

                        return true;
                    }
                }
                ++out.directionRetries;
            }

            // const auto start = std::chrono::high_resolution_clock::now();

            Eigen::ColPivHouseholderQR<Matrix<Scalar>> qr(matrix);
            qr.setThreshold(rankTolerance);
            ++out.factorizations;
            w.ready = false;
            if (qr.rank() != n)
            {
                return false;
            }
            Matrix<Scalar> q =
                qr.householderQ() * Matrix<Scalar>::Identity(n, n);
            Matrix<Scalar> r =
                qr.matrixR().template triangularView<Eigen::Upper>();
            if (!checkedSolve(q, r, qr.colsPermutation()))
            {
                return false;
            }
            w.matrix = matrix;
            w.rhs = rhs;
            w.orthogonal.swap(q);
            w.triangular.swap(r);
            w.permutation = qr.colsPermutation();

            // const auto stop = std::chrono::high_resolution_clock::now();

            // const auto durationUs =
            //     std::chrono::duration_cast<std::chrono::microseconds>(stop -
            //                                                           start);
            // std::cout << "\n" << durationUs.count() << " Us\n";

            // A changed layout invalidates every cached raw alternative.
            if (w.singleAlternative && w.singleAlternative->raw.size() != n)
            {
                w.singleAlternative.reset();
                w.alternatives.clear();
            }
            // A rebuild can change the column permutation of every virtual row.
            if (w.singleAlternative)
            {
                w.singleAlternative->generation = 0;
            }
            for (auto &a : w.alternatives)
            {
                a.generation = 0;
            }
            ++w.generation;
            w.chain = 0;
            w.ready = true;

            return true;
        }
    };

    /** @brief Static direction dictionary contract.
     * @tparam Backend Checked common-coordinate factor backend.
     * @tparam Scalar Floating-point type.
     */
    template <class Backend, class Scalar>
    concept DirectionBasisBackend =
        requires(const Backend &backend, const Matrix<Scalar> &matrix,
                 const Vector<Scalar> &rhs, Scalar tolerance,
                 typename Backend::Workspace &workspace,
                 PartitionAdvanceResult<Scalar> &out,
                 Vector<Scalar> &solution) {
            {
                backend.solve(matrix, rhs, tolerance, tolerance, 32u, workspace,
                              out, solution)
            } -> std::same_as<bool>;
            { backend.beginAnchor(workspace) } -> std::same_as<void>;
        };

    /** @brief Read-only eligible exchanges in original feature coordinates. */
    struct VirtualSelectionView
    {
        std::span<const Index>
            eligible; ///< Exchanges leading to untested assignments.
        std::span<const Index> blockers; ///< Frozen trial blockers.
    };
    /** @brief Deterministically choose the lowest original eligible index. */
    struct LowestIndexVirtualBlocker
    {
        /** @brief Select one exchange or request exhaustive fallback.
         * @param view Immutable eligible indices and trial blockers.
         * @return Lowest eligible original index, or no selection.
         */
        std::optional<Index> select(const VirtualSelectionView &view) const
        {
            if (view.eligible.empty())
                return std::nullopt;
            return *std::min_element(view.eligible.begin(),
                                     view.eligible.end());
        }
    };
    /** @brief Static blocker-selection contract.
     * @tparam Policy Read-only exchange-selection strategy.
     */
    template <class Policy>
    concept VirtualBlockerSelection =
        requires(const Policy &policy, const VirtualSelectionView &view) {
            { policy.select(view) } -> std::same_as<std::optional<Index>>;
        };

    namespace detail
    {
        // Keys are local to one frozen anchor/layout. Fixed coordinates are
        // omitted; choice indices use ceil(log2(number of choices)) bits.
        /** @brief Packed assignment identity local to one frozen anchor. */
        struct BoundaryKey
        {
            std::uint64_t first = 0;             ///< Inline low 64 bits.
            std::vector<std::uint64_t> overflow; ///< Remaining words, if any.

            /** @brief Compare packed identities within the same layout.
             * @param other Another key from this frozen layout.
             * @return Total ordering used for registry membership only.
             */
            auto operator<=>(const BoundaryKey &other) const = default;
        };

        /** @brief Map ambiguous continuation coordinates to packed fields. */
        class BoundaryKeyLayout
        {
            /** @brief One ambiguous coordinate and its packed field. */
            struct Field
            {
                std::size_t coordinate;              ///< Full-assignment index.
                std::array<RegimeCode, 9> choices{}; ///< Admissible labels.
                std::size_t offset;                  ///< Low bit position.
                unsigned width; ///< Bits required by this coordinate.
                unsigned count; ///< Number of admissible labels.
            };
            std::vector<Field> fields_; ///< Ambiguous coordinates only.
            std::size_t bits_ = 0;      ///< Significant bits in this layout.

            /** @brief Append an ambiguous field to this layout.
             * @param coordinate Full-assignment index.
             * @param choices Distinct admissible labels, at most nine.
             */
            void add(std::size_t coordinate,
                     std::span<const RegimeCode> choices)
            {
                if (choices.size() <= 1)
                    return;
                unsigned width = 0;
                for (auto count = choices.size() - 1; count; count >>= 1)
                    ++width;
                assert(choices.size() <= 9 &&
                       "continuation boundary has at most nine row forms");
                Field field{
                    coordinate, {}, bits_, width, unsigned(choices.size())};
                std::copy(choices.begin(), choices.end(),
                          field.choices.begin());
                fields_.push_back(field);
                bits_ += width;
            }

            /** @brief Access a packed word for mutation.
             * @param key Packed assignment with allocated overflow.
             * @param index Word index, starting at zero.
             * @return Reference to the requested word.
             */
            static std::uint64_t &word(BoundaryKey &key, std::size_t index)
            {
                return index == 0 ? key.first : key.overflow[index - 1];
            }

            /** @brief Read one packed word.
             * @param key Packed assignment with allocated overflow.
             * @param index Word index, starting at zero.
             * @return Value of the requested word.
             */
            static std::uint64_t word(const BoundaryKey &key, std::size_t index)
            {
                return index == 0 ? key.first : key.overflow[index - 1];
            }

            /** @brief Replace a field while preserving neighboring bits.
             * @param key Packed assignment to update.
             * @param field Field position and width.
             * @param digit Choice index to encode.
             */
            static void write(BoundaryKey &key, const Field &field,
                              std::size_t digit)
            {
                for (unsigned j = 0; j < field.width; ++j)
                {
                    const auto bit = field.offset + j;
                    auto &value = word(key, bit / 64);
                    const auto mask = std::uint64_t(1) << (bit % 64);
                    value = (value & ~mask) | (((digit >> j) & 1) ? mask : 0);
                }
            }

            /** @brief Locate a label within a field's alternatives.
             * @param field Frozen alternatives.
             * @param label Admissible label to locate.
             * @return Choice index in the field.
             */
            static std::size_t digit(const Field &field, RegimeCode label)
            {
                const auto found =
                    std::find(field.choices.begin(),
                              field.choices.begin() + field.count, label);
                assert(found != field.choices.begin() + field.count &&
                       "boundary label must belong to the frozen choices");
                return std::size_t(found - field.choices.begin());
            }

          public:
            /** @brief Define packed fields for ambiguous coordinates.
             * @param choices Frozen per-coordinate alternatives.
             */
            explicit BoundaryKeyLayout(std::span<const RegimeLabels> choices)
            {
                fields_.reserve(std::count_if(
                    choices.begin(), choices.end(),
                    [](const auto &labels) { return labels.size() > 1; }));
                for (std::size_t i = 0; i < choices.size(); ++i)
                    if (choices[i].size() > 1)
                        add(i, choices[i]);
            }

            /** @brief Define binary native BCRNEW boundary fields.
             * @tparam Alternate Opposite-label callback.
             * @param base Inherited complete assignment.
             * @param boundary Ambiguous coordinate indices.
             * @param alternate Compute the opposite boundary label.
             */
            template <class Alternate>
            BoundaryKeyLayout(const RegimeLabels &base,
                              std::span<const Index> boundary,
                              Alternate alternate)
            {
                fields_.reserve(boundary.size());
                for (Index i : boundary)
                {
                    const std::array<RegimeCode, 2> pair{base[i],
                                                         alternate(base[i])};
                    add(std::size_t(i), pair);
                }
            }

            /** @brief Return the number of significant packed bits.
             * @return Sum of the ambiguous-coordinate field widths.
             */
            std::size_t bitCount() const { return bits_; }

            /** @brief Encode ambiguous labels; fixed labels are omitted.
             * @param labels Complete assignment in this layout.
             * @return Collision-free key local to this frozen anchor.
             */
            BoundaryKey encode(const RegimeLabels &labels) const
            {
                BoundaryKey key;
                if (bits_ > 64)
                    key.overflow.resize((bits_ - 1) / 64);
                for (const auto &field : fields_)
                {
                    assert(field.coordinate < labels.size() &&
                           "boundary coordinate must index the assignment");
                    write(key, field, digit(field, labels[field.coordinate]));
                }
                return key;
            }

            /** @brief Replace one ambiguous label without copying an
             * assignment.
             * @param key Packed key in this layout, updated in place.
             * @param coordinate Original coordinate to change.
             * @param label Replacement from the frozen alternatives.
             */
            void replace(BoundaryKey &key, std::size_t coordinate,
                         RegimeCode label) const
            {
                const auto field = std::find_if(
                    fields_.begin(), fields_.end(),
                    [&](const Field &f) { return f.coordinate == coordinate; });
                assert(field != fields_.end() &&
                       "only ambiguous boundary coordinates can change");
                write(key, *field, digit(*field, label));
            }

            /** @brief Restore boundary labels into a complete assignment.
             * @param key Packed key produced with this layout.
             * @param labels Complete assignment with unchanged fixed labels.
             */
            void decode(const BoundaryKey &key, RegimeLabels &labels) const
            {
                for (const auto &field : fields_)
                {
                    std::size_t value = 0;
                    for (unsigned j = 0; j < field.width; ++j)
                    {
                        const auto bit = field.offset + j;
                        value |=
                            std::size_t((word(key, bit / 64) >> (bit % 64)) & 1)
                            << j;
                    }
                    assert(value < field.count &&
                           field.coordinate < labels.size() &&
                           "packed key must belong to this boundary layout");
                    labels[field.coordinate] = field.choices[value];
                }
            }
        };

        /** @brief Fixed-anchor search result; exhaustion remains numerical. */
        enum class VirtualSearchStatus
        {
            Success,
            Unresolved,
            WorkLimit,
            Cancelled
        };
        /** @brief Default search control with no additional interruption. */
        struct ContinueVirtualSearch
        {
            /** @brief Inspect additional stop conditions.
             * @return No additional stop request.
             */
            std::optional<VirtualSearchStatus> operator()() const
            {
                return std::nullopt;
            }
        };

        /** @brief Search inherited choices with one-coordinate blocker
         * exchanges.
         * @details Zero/one-boundary routes use inline status entries. Larger
         * searches track complete keys and enumerate beyond blocker neighbors.
         * An exhausted floating-point search is unresolved, never certified.
         * @param choices Compatible labels in original coordinate order.
         * @param key Inherited assignment; updated to the successful
         * assignment.
         * @param budget Per-anchor distinct-assignment budget.
         * @param cancellation Cooperative cancellation.
         * @param trial Complete assignment test, returning success.
         * @param blockers Frozen original-coordinate blockers of the last test.
         * @return Success, incomplete work, cancellation, or unresolved search.
         * @tparam Trial Complete feasibility/step callback.
         * @tparam Blockers Read-only blocker callback.
         * @tparam Selection Static eligible-blocker selection policy.
         * @tparam Stop Additional trial termination control.
         * @param selection Read-only exchange ordering; empty selects
         * enumeration.
         * @param stop Inspect numerical work-limit/cancellation after a trial.
         */
        template <class Trial, class Blockers,
                  class Selection = LowestIndexVirtualBlocker,
                  class Stop = ContinueVirtualSearch>
            requires VirtualBlockerSelection<Selection>
        VirtualSearchStatus searchVirtualAssignments(
            const std::vector<RegimeLabels> &choices, RegimeLabels &key,
            std::size_t budget, std::stop_token cancellation, Trial trial,
            Blockers blockers, const Selection &selection = {}, Stop stop = {})
        {
            std::size_t m = 0;
            Index sole = -1;
            for (Index i = 0; i < Index(choices.size()); ++i)
                if (choices[std::size_t(i)].size() > 1)
                {
                    m += choices[std::size_t(i)].size() - 1;
                    sole = i;
                }
            std::size_t tested = 0;
            auto test = [&]() -> std::optional<VirtualSearchStatus> {
                if (cancellation.stop_requested())
                    return VirtualSearchStatus::Cancelled;
                if (tested == budget)
                    return VirtualSearchStatus::WorkLimit;
                ++tested;
                if (trial(key))
                    return VirtualSearchStatus::Success;
                return stop();
            };
            if (m <= 1)
            {
                // No registry, enumeration tree, or executor on these routes.
                if (const auto status = test())
                    return *status;
                if (m == 1)
                {
                    const auto &pair = choices[std::size_t(sole)];
                    key[std::size_t(sole)] =
                        pair[0] == key[std::size_t(sole)] ? pair[1] : pair[0];
                    if (const auto status = test())
                        return *status;
                }
                return VirtualSearchStatus::Unresolved;
            }
            const BoundaryKeyLayout layout(choices);
            std::set<BoundaryKey> visited;
            std::vector<std::size_t> digits(choices.size(), 0);
            bool more = true;
            while (true)
            {
                const auto packed = layout.encode(key);
                visited.insert(packed);
                if (const auto status = test())
                    return *status;
                bool selected = false;
                // Selection is deterministic by original index, independently
                // of the ordering returned by a numerical backend.
                const auto frozen = blockers();
                std::vector<Index> eligible;
                for (Index i = 0; i < Index(choices.size()); ++i)
                    if (choices[std::size_t(i)].size() > 1 &&
                        std::find(frozen.begin(), frozen.end(), i) !=
                            frozen.end())
                        for (RegimeCode label : choices[std::size_t(i)])
                        {
                            auto child = packed;
                            layout.replace(child, std::size_t(i), label);
                            if (!visited.contains(child))
                            {
                                eligible.push_back(i);
                                break;
                            }
                        }
                const auto exchange =
                    selection.select(VirtualSelectionView{eligible, frozen});
                if (exchange && std::find(eligible.begin(), eligible.end(),
                                          *exchange) != eligible.end())
                    for (RegimeCode label : choices[std::size_t(*exchange)])
                    {
                        auto child = packed;
                        layout.replace(child, std::size_t(*exchange), label);
                        if (!visited.contains(child))
                        {
                            key[std::size_t(*exchange)] = label;
                            selected = true;
                            break;
                        }
                    }
                if (selected)
                    continue;
                while (more && !selected)
                {
                    auto candidate = key;
                    for (std::size_t i = 0; i < choices.size(); ++i)
                        candidate[i] = choices[i][digits[i]];
                    std::size_t i = 0;
                    for (; i < digits.size(); ++i)
                        if (++digits[i] < choices[i].size())
                            break;
                        else
                            digits[i] = 0;
                    more = i < digits.size();
                    if (!visited.contains(layout.encode(candidate)))
                    {
                        key = std::move(candidate);
                        selected = true;
                    }
                }
                if (!selected)
                    return VirtualSearchStatus::Unresolved;
            }
        }
    } // namespace detail

    /** @brief Affine solves with checked LDLT updates and singular regime LPs.
     * @tparam Scalar Floating-point type.
     * @tparam Strategies Existing factorization/LP/executor policy bundle.
     */
    template <std::floating_point Scalar,
              class Strategies = PathStrategies<Scalar>,
              class DirectionBackend = VirtualDirectionQR<Scalar>>
        requires PathStrategyBundle<Strategies, Scalar> &&
                 DirectionBasisBackend<DirectionBackend, Scalar>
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
            typename DirectionBackend::Workspace
                direction; ///< Common-coordinate virtual dictionary.
            Vector<Scalar>
                directionAnchor; ///< Exact anchor identity for virtual caches.
            Scalar directionDelta = -1;   ///< Last anchor threshold.
            int directionOrientation = 0; ///< Last parameter orientation.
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
            const auto matrixNorm = s.matrix.norm();
            const auto linearNorm = s.linear.norm();
            const auto correlationNorm = s.correlation.norm();
            // Vector<Scalar> anchor(k);
            // for (Index j = 0; j < k; ++j)
            //     anchor[j] = r.anchor[s.active[std::size_t(j)]];
            const auto anchor = r.anchor(s.active);
            const Scalar scale = 1 + correlationNorm +
                                 matrixNorm * anchor.norm() +
                                 r.delta * linearNorm;
            const auto tolerance10 = r.tolerance * Scalar(10);
            // if (!std::isfinite(scale))
            //{
            //     out.status = PathLPStatus::NumericalFailure;
            //     return out;
            // }
            {
                Scalar aNorm = 0;
                for (Index i = 0; i < s.matrix.rows(); ++i)
                {
                    const auto value = s.matrix.row(i).dot(anchor) +
                                       r.delta * s.linear[i] - s.correlation[i];
                    aNorm += value * value;
                }

                if (std::sqrt(aNorm) > tolerance10 * scale)
                {
                    out.status = r.directionFirst
                                     ? PathLPStatus::NumericalFailure
                                     : PathLPStatus::Infeasible;
                    return out;
                }
            }
            const auto anchorSquaredNorm = r.anchor.squaredNorm();
            const auto anchorNorm = std::sqrt(anchorSquaredNorm);
            if (r.directionFirst)
            {
                // Vector<Scalar> inactive = r.anchor;
                auto inactiveSquaredNorm = anchorSquaredNorm;
                for (Index i : s.active)
                {
                    inactiveSquaredNorm -=
                        r.anchor[i] * r.anchor[i]; // std::pow(r.anchor[i],
                                                   // 2);// inactive[i] = 0;
                }
                if (std::sqrt(std::max(inactiveSquaredNorm, Scalar(0))) >
                    r.tolerance * (1 + anchorNorm))
                {
                    out.status = PathLPStatus::NumericalFailure;
                    return out;
                }
            }

            const auto inequalitiesRowwiseNorm =
                s.inequalities.rowwise().norm();
            Vector<Scalar> slack(s.upper.size()); // =
            //    s.upper - s.inequalities * anchor - s.parameter * r.delta;
            for (Index i = 0; i < s.upper.size(); ++i)
            {
                slack[i] = s.upper[i] - s.inequalities.row(i).dot(anchor) -
                           s.parameter[i] * r.delta;

                if (slack[i] <
                    -tolerance10 * (1 + std::abs(s.upper[i]) +
                                    std::abs(s.parameter[i] * r.delta) +
                                    inequalitiesRowwiseNorm[i] * anchorNorm))
                {
                    out.status = PathLPStatus::Infeasible;
                    return out;
                }
            }
            // const auto inequalitiesRowwiseNorm =
            //     s.inequalities.rowwise().norm();
            //  for (Index i = 0; i < slack.size(); ++i)
            //{
            //      s.inequalities.row(i).norm();
            //  }
            //  if (!slack.allFinite())
            //{
            //     out.status = PathLPStatus::NumericalFailure;
            //     return out;
            // }

            /*for (Index i = 0; i < slack.size(); ++i)
            {
                if (slack[i] <
                    -tolerance10 * (1 + std::abs(s.upper[i]) +
                                    std::abs(s.parameter[i] * r.delta) +
                                    inequalitiesRowwiseNorm[i] * anchorNorm))
                {
                    out.status = PathLPStatus::Infeasible;
                    return out;
                }
            }*/

            Vector<Scalar> slope = Vector<Scalar>::Zero(k);

            bool fullRank = true;
            if (k && r.directionFirst && r.virtualAlternatives)
            {
                if (workspace.directionAnchor.size() != r.anchor.size() ||
                    !(workspace.directionAnchor.array() == r.anchor.array())
                         .all() ||
                    workspace.directionDelta != r.delta ||
                    workspace.directionOrientation != r.direction)
                {
                    DirectionBackend{}.beginAnchor(workspace.direction);
                    workspace.directionAnchor = r.anchor;
                    workspace.directionDelta = r.delta;
                    workspace.directionOrientation = r.direction;
                }
                if (!r.reuse)
                {
                    workspace.direction = {};
                }

                fullRank = DirectionBackend{}.solve(
                    s.matrix, Vector<Scalar>(-s.linear), r.rankTolerance,
                    r.tolerance, r.reuse ? r.maximumDirectionUpdates : 0,
                    workspace.direction, out, slope);
            }
            else if (k)
            {
                std::cout << "\n .... else if (k)....\n";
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
                        tolerance10 *
                            (1 + linearNorm + matrixNorm * slope.norm()))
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
                boundary.reserve(slack.size());
                for (Index i = 0; i < slack.size(); ++i)
                {
                    if (slack[i] <=
                        r.eventTolerance *
                            (1 + std::abs(s.upper[i]) +
                             std::abs(s.parameter[i] * r.delta) +
                             inequalitiesRowwiseNorm[i] * anchorNorm))
                    {
                        boundary.push_back(i);
                    }
                }
                if (!fullRank)
                {
                    std::cout << "\n MOT FULL RANK\n";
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
                    {
                        return out;
                    }
                    if (lp.x.size() != 2 * k || !lp.x.allFinite())
                    {
                        out.status = PathLPStatus::NumericalFailure;
                        return out;
                    }
                    v = lp.x.head(k) - lp.x.tail(k);
                }

                // const Vector<Scalar> equalityResidual =
                //     s.matrix * v + Scalar(r.direction) * s.linear;
                const auto vNorm = v.norm();
                const Scalar directionScale =
                    1 + linearNorm + matrixNorm * vNorm;

                Scalar tmp = 0;
                for (Index i = 0; i < s.matrix.rows(); ++i)
                {
                    const auto val = s.matrix.row(i).dot(v) +
                                     Scalar(r.direction) * s.linear[i];
                    tmp += val * val;
                }

                if (std::sqrt(tmp) > tolerance10 * directionScale)
                {
                    out.status = PathLPStatus::NumericalFailure;
                    return out;
                }
                Vector<Scalar> rates(s.inequalities.rows());
                // s.inequalities * v + Scalar(r.direction) * s.parameter;
                for (Index i = 0; i < s.inequalities.rows(); ++i)
                {
                    rates.coeffRef(i) = s.inequalities.row(i).dot(v) +
                                        Scalar(r.direction) * s.parameter[i];
                }

                for (Index i : boundary)
                {
                    if (rates[i] > 0)
                    {
                        if (rates[i] >
                            tolerance10 * (1 + std::abs(s.parameter[i]) +
                                           inequalitiesRowwiseNorm[i] * vNorm))
                        {
                            out.blockers.push_back(s.owners[std::size_t(i)]);
                        }
                        else
                        {
                            out.status = PathLPStatus::NumericalFailure;
                        }
                    }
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
                {
                    if (rates[i] > 0)
                    {
                        out.step = std::min(
                            out.step, std::max(Scalar(0), slack[i]) / rates[i]);
                    }
                }
                for (Index i = 0; i < rates.size(); ++i)
                {
                    if (rates[i] > 0 &&
                        std::abs(std::max(Scalar(0), slack[i]) -
                                 rates[i] * out.step) <=
                            r.eventTolerance * (1 + std::abs(slack[i]) +
                                                std::abs(rates[i] * out.step)))
                    {
                        out.blockers.push_back(s.owners[std::size_t(i)]);
                    }
                }
                std::sort(out.blockers.begin(), out.blockers.end());
                out.blockers.erase(
                    std::unique(out.blockers.begin(), out.blockers.end()),
                    out.blockers.end());
                // Check the physical endpoint without correcting its ray.
                out.endpoint = Vector<Scalar>::Zero(s.columns);
                auto endpoint = out.endpoint(s.active);
                // for (Index j = 0; j < k; ++j)
                //     out.endpoint[s.active[std::size_t(j)]] =
                //         anchor[j] + out.step * v[j];

                endpoint = anchor + out.step * v;
                const auto endpointNorm = endpoint.norm();

                const Scalar delta = r.delta + Scalar(r.direction) * out.step;

                // const Vector<Scalar> violation =
                //     s.inequalities * endpoint + s.parameter * delta -
                //     s.upper;
                //  const Vector<Scalar> endpointResidual =
                //  s.matrix * endpoint + s.linear * delta - s.correlation;
                const Scalar endpointScale = 1 + correlationNorm +
                                             matrixNorm * endpointNorm +
                                             linearNorm * std::abs(delta);

                // bool valid =
                //  endpoint.allFinite() && violation.allFinite() &&
                //   endpointResidual.allFinite() &&
                //  std::isfinite(out.step) && std::isfinite(endpointScale)
                //  &&
                //    (s.matrix * endpoint + delta * s.linear - s.correlation)
                //        .norm() <= tolerance10 * endpointScale;
                Scalar aNorm = 0;
                for (Index i = 0; i < s.matrix.rows(); ++i)
                {
                    const auto val = s.matrix.row(i).dot(endpoint) +
                                     delta * s.linear[i] - s.correlation[i];
                    aNorm += val * val;
                }

                bool valid = std::sqrt(aNorm) <= tolerance10 * endpointScale;

                // const Vector<Scalar> violation =
                //     s.inequalities * endpoint + delta * s.parameter -
                //     s.upper;

                for (Index i = 0; i < s.inequalities.rows(); ++i)
                {
                    if (!valid)
                    {
                        out.step = 0;
                        out.status = PathLPStatus::NumericalFailure;
                        return out;
                    }
                    valid = // violation[i] <=
                        s.inequalities.row(i).dot(endpoint) +
                            delta * s.parameter[i] - s.upper[i] <=
                        tolerance10 *
                            (1 + std::abs(s.upper[i]) +
                             std::abs(s.parameter[i] * delta) +
                             inequalitiesRowwiseNorm[i] * endpointNorm);
                }

                /*if (!valid)
                {
                    out.step = 0;
                    out.status = PathLPStatus::NumericalFailure;
                    return out;
                }*/
                // out.endpoint = Vector<Scalar>::Zero(s.columns);
                // for (Index j = 0; j < k; ++j)
                //     out.endpoint[s.active[std::size_t(j)]] = endpoint[j];

                return out;
            }

            if (fullRank)
            {
                if (!slope.allFinite() ||
                    (s.matrix * slope + s.linear).norm() >
                        tolerance10 *
                            (1 + linearNorm + matrixNorm * slope.norm()))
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
                // Vector<Scalar> endpoint =
                //     anchor + Scalar(r.direction) * out.step * slope;
                out.endpoint = Vector<Scalar>::Zero(s.columns);
                auto endpoint = out.endpoint(s.active);
                // for (Index j = 0; j < k; ++j)
                //     out.endpoint[s.active[std::size_t(j)]] = endpoint[j];
                endpoint = anchor + (Scalar(r.direction) * out.step) * slope;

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
                    const auto endpointNorm = endpoint.norm();
                    if (!endpoint.allFinite() ||
                        (s.matrix * endpoint - rhs).norm() >
                            tolerance10 *
                                (1 + rhs.norm() + matrixNorm * endpointNorm))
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
                            tolerance10 *
                                (1 + std::abs(s.upper[i]) +
                                 std::abs(s.parameter[i] * delta) +
                                 inequalitiesRowwiseNorm[i] * endpointNorm))
                        {
                            out.status = PathLPStatus::NumericalFailure;
                            return out;
                        }
                }
                // out.endpoint = Vector<Scalar>::Zero(s.columns);
                // for (Index j = 0; j < k; ++j)
                //     out.endpoint[s.active[std::size_t(j)]] = endpoint[j];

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
