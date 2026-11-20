/** @file
 * @brief Independent section/outgoing LPs for partition-path relocation.
 */
#pragma once
#include <l0l2/leastsquares/linear/partitionregime.hpp>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Two representatives in a common closed regime polyhedron.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct PartitionCellResult
    {
        PathLPStatus status = PathLPStatus::Infeasible; ///< Auxiliary result.
        Vector<Scalar> destination; ///< Section minimizer at the fixed delta.
        Vector<Scalar> endpoint;    ///< Positive outgoing endpoint.
        Scalar step = 0;            ///< Parameter advance.
        std::size_t pivots = 0;     ///< Section plus outgoing LP work.
    };

    /** @brief Relocation oracle reusing the actual partition regime assembly.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct PartitionCellSearch
    {
        /** @brief Solve independent section and outgoing LPs in one regime.
         * @param system Actual closed stationarity/inequality system.
         * @param request Anchor parameter, direction, distance and controls.
         * The supplied anchor coefficients do not constrain relocation.
         * @param backend Worker-owned LP policy.
         * @return Fixed-delta representative and outgoing point when verified
         * feasible.
         * @tparam Backend Existing static LP policy.
         */
        template <class Backend>
            requires PathLPBackend<Backend, Scalar>
        PartitionCellResult<Scalar>
        cell(const PartitionRegimeSystem<Scalar> &system,
             const PartitionAdvanceRequest<Scalar> &request,
             Backend backend) const
        {
            const auto &s = system;
            const auto &r = request;
            PartitionCellResult<Scalar> out;
            if (!detail::validPartitionAdvance(s, r))
            {
                out.status = PathLPStatus::NumericalFailure;
                return out;
            }
            const Index k = s.matrix.rows(), variables = 2 * k + 1;
            const Index rows = 2 * k + s.upper.size() + 1;
            Matrix<Scalar> A = Matrix<Scalar>::Zero(rows, variables);
            Vector<Scalar> b(rows);
            A.block(0, 0, k, k) = s.matrix;
            A.block(0, k, k, k) = -s.matrix;
            A.block(0, 2 * k, k, 1) = Scalar(r.direction) * s.linear;
            b.head(k) = s.correlation - s.linear * r.delta;
            A.middleRows(k, k) = -A.topRows(k);
            b.segment(k, k) = -b.head(k);
            A.block(2 * k, 0, s.upper.size(), k) = s.inequalities;
            A.block(2 * k, k, s.upper.size(), k) = -s.inequalities;
            A.block(2 * k, 2 * k, s.upper.size(), 1) =
                Scalar(r.direction) * s.parameter;
            b.segment(2 * k, s.upper.size()) = s.upper - s.parameter * r.delta;
            A(rows - 1, variables - 1) = 1;
            b[rows - 1] = r.bound;
            Vector<Scalar> objective = Vector<Scalar>::Zero(variables);
            objective[variables - 1] = 1;
            auto outgoing =
                backend.solve(A, b, objective, r.tolerance, r.maximumPivots,
                              r.cancellation, r.firstPositive);
            if ((outgoing.status == PathLPStatus::Optimal ||
                 outgoing.status == PathLPStatus::Positive) &&
                (outgoing.x.size() != variables || !outgoing.x.allFinite()))
            {
                out.status = PathLPStatus::NumericalFailure;
                return out;
            }
            const Scalar progress =
                r.progressTolerance > 0 ? r.progressTolerance : r.tolerance;
            if (outgoing.status == PathLPStatus::Positive &&
                outgoing.x[variables - 1] <= progress * (1 + r.delta) &&
                outgoing.x[variables - 1] < r.bound * Scalar(.5))
            {
                const auto used = outgoing.pivots;
                outgoing = backend.solve(A, b, objective, r.tolerance,
                                         r.maximumPivots - used, r.cancellation,
                                         false);
                outgoing.pivots += used;
            }
            out.status = outgoing.status;
            out.pivots = outgoing.pivots;
            if ((outgoing.status != PathLPStatus::Optimal &&
                 outgoing.status != PathLPStatus::Positive) ||
                outgoing.x.size() != variables || !outgoing.x.allFinite() ||
                !(outgoing.x[variables - 1] > 0) ||
                (outgoing.x[variables - 1] <= progress * (1 + r.delta) &&
                 outgoing.x[variables - 1] < r.bound * Scalar(.5)))
                return out;
            b[rows - 1] = 0;
            objective.setZero();
            const auto section =
                backend.solve(A, b, objective, r.tolerance, r.maximumPivots,
                              r.cancellation, false);
            out.status = section.status;
            out.pivots += section.pivots;
            if (section.status != PathLPStatus::Optimal)
                return out;
            if (section.x.size() != variables || !section.x.allFinite())
            {
                out.status = PathLPStatus::NumericalFailure;
                return out;
            }
            out.destination = Vector<Scalar>::Zero(s.columns);
            out.endpoint = Vector<Scalar>::Zero(s.columns);
            for (Index j = 0; j < k; ++j)
            {
                const Index i = s.active[std::size_t(j)];
                out.destination[i] = section.x[j] - section.x[k + j];
                out.endpoint[i] = outgoing.x[j] - outgoing.x[k + j];
            }
            out.step = outgoing.x[variables - 1];
            return out;
        }
    };
    /** @brief Independent section/outgoing relocation policy contract.
     * @tparam Search Concrete relocation oracle.
     * @tparam Scalar Floating-point type.
     * @tparam Backend Existing auxiliary LP backend.
     */
    template <class Search, class Scalar, class Backend>
    concept PartitionCellOracle = requires(
        const Search &search, const PartitionRegimeSystem<Scalar> &system,
        const PartitionAdvanceRequest<Scalar> &request, Backend backend) {
        {
            search.cell(system, request, backend)
        } -> std::same_as<PartitionCellResult<Scalar>>;
    };
} // namespace l0l2::linearmodel::leastsquares
