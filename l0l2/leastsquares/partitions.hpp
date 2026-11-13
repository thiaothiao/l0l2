/** @file
 * @brief Original-index coordinate partitions and paid-support objective
 * semantics.
 */
#pragma once
#include <cassert>
#include <cstdint>
#include <l0l2/leastsquares/utils.hpp>
#include <vector>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Explicit paid-support capability; a generic surrogate is not a
     * sparse node bound. */
    enum class PartitionCapability
    {
        Unsupported, ///< Nonempty paid-support partitions are rejected.
        PaidSupport  ///< Selected coordinates pay rho even when zero.
    };
    /** @brief Gap divisor carried separately from the absolute gap. */
    enum class GapNormalization
    {
        RelativePrimal, ///< Divide by positive primal, or one at zero.
        MaxOnePrimal    ///< Divide by max(1,abs(primal)).
    };
    /** @brief Borrow immutable original-index states; empty means all Unknown.
     */
    class PartitionView
    {
      public:
        /** @brief Validate a borrowed partition.
         * @param states Empty or exactly one valid state per original feature.
         * @param columns Number of original features.
         */
        PartitionView(const CoordinateStates &states, Index columns)
            : m_States(states.data()), m_Size(columns),
              m_Empty(states.size() == 0)
        {
            if (columns < 0)
                throw std::invalid_argument("negative partition dimension");
            detail::validateStates(states, columns);
        }
        /** @brief Reject a view that would retain a temporary array.
         * @param states Temporary states whose storage would expire.
         * @param columns Original feature count.
         */
        PartitionView(CoordinateStates &&states, Index columns) = delete;
        /** @brief Inspect one validated original coordinate.
         * @param index Original coordinate index.
         * @return Unknown, paid Nonzero, or fixed Zero.
         */
        CoordinateState operator[](Index index) const
        {
            assert(index >= 0 && index < m_Size &&
                   "partition index must be an original feature index");
            return m_Empty ? CoordinateState::Unknown : m_States[index];
        }
        /** @brief Inspect the original dimension.
         * @return Number of original coordinates.
         */
        Index size() const { return m_Size; }

      private:
        const CoordinateState *m_States; ///< Borrowed original-index storage.
        Index m_Size;                    ///< Original number of columns.
        bool m_Empty; ///< Empty storage represents all Unknown coordinates.
    };
    /** @brief Owned immutable-at-solve partition with explicit forward/reverse
     * maps. */
    struct CoordinatePartition
    {
        CoordinateStates states;      ///< Explicit original-index states.
        std::vector<Index> allowed;   ///< Local allowed to original index map.
        std::vector<Index> undecided; ///< Local undecided to original map.
        std::vector<Index>
            selected; ///< Original paid coordinates, including zeros.
        std::vector<Index> excluded; ///< Original fixed-zero coordinates.
        std::vector<Index> originalToAllowed; ///< -1 for excluded coordinates.
        std::vector<Index>
            originalToUndecided;    ///< -1 outside undecided coordinates.
        std::uint64_t identity = 0; ///< Zero for the root; noncryptographic
                                    ///< normalized state identity otherwise.
        /** @brief Copy and map a validated original-coordinate partition.
         * @param input Empty means all Unknown.
         * @param columns Original feature count.
         */
        CoordinatePartition(const CoordinateStates &input, Index columns)
        {
            const PartitionView view(input, columns);
            originalToAllowed.assign(std::size_t(columns), -1);
            originalToUndecided.assign(std::size_t(columns), -1);
            states.resize(columns);
            std::uint64_t hash = 1469598103934665603ULL;
            for (Index j = 0; j < columns; ++j)
            {
                states[j] = view[j];
                hash = (hash ^ (std::uint64_t(view[j]) + 1)) * 1099511628211ULL;
                if (view[j] == CoordinateState::Zero)
                    excluded.push_back(j);
                else
                {
                    originalToAllowed[std::size_t(j)] = Index(allowed.size());
                    allowed.push_back(j);
                    if (view[j] == CoordinateState::Nonzero)
                        selected.push_back(j);
                    else
                    {
                        originalToUndecided[std::size_t(j)] =
                            Index(undecided.size());
                        undecided.push_back(j);
                    }
                }
            }
            if (!selected.empty() || !excluded.empty())
                identity = hash;
        }
    };
    /** @brief Check a monotone branch transition; only Unknown coordinates may
     * become paid or zero.
     * @param parent Parent original-index partition, empty at the root.
     * @param child Child original-index partition.
     * @param columns Original dimension.
     * @return True for an identical or descendant partition.
     */
    inline bool partitionDescendsFrom(const CoordinateStates &parent,
                                      const CoordinateStates &child,
                                      Index columns)
    {
        const PartitionView before(parent, columns), after(child, columns);
        for (Index j = 0; j < columns; ++j)
            if (before[j] != CoordinateState::Unknown && before[j] != after[j])
                return false;
        return true;
    }
    /** @brief Separate feasible-candidate and closed paid-support original
     * values.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct PartitionObjectiveValues
    {
        Scalar originalCandidate = 0; ///< Counts actual nonzeros only.
        Scalar paidNodeOriginal = 0;  ///< Pays for every selected coordinate,
                                      ///< plus actual undecided support.
        Scalar selectedOffset = 0;    ///< rho times selected coordinate count.
    };
    /** @brief Evaluate an actual feasible point without thresholding away small
     * nonzeros.
     * @param data Original finite design.
     * @param targets Original finite targets.
     * @param point Full primal point with its actual intercept.
     * @param beta Nonnegative original ridge.
     * @param rho Nonnegative original support cost.
     * @param states Original-coordinate partition, empty at the root.
     * @return Distinct original-candidate, closed-node and paid-offset values.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    PartitionObjectiveValues<Scalar>
    evaluatePartitionOriginal(const Matrix<Scalar> &data,
                              const Vector<Scalar> &targets,
                              const Solution<Scalar> &point, Scalar beta,
                              Scalar rho, const CoordinateStates &states = {})
    {
        detail::validateData(data, targets);
        if (point.x.size() != data.cols() || !point.x.allFinite() ||
            !std::isfinite(point.intercept) || !std::isfinite(beta) ||
            beta < 0 || !std::isfinite(rho) || rho < 0)
            throw std::invalid_argument("invalid paid-support candidate");
        const PartitionView partition(states, data.cols());
        Vector<Scalar> residual = data * point.x - targets;
        residual.array() += point.intercept;
        PartitionObjectiveValues<Scalar> out;
        out.originalCandidate = out.paidNodeOriginal =
            residual.squaredNorm() + beta * point.x.squaredNorm();
        for (Index j = 0; j < point.x.size(); ++j)
        {
            if (partition[j] == CoordinateState::Zero && point.x[j] != 0)
                throw std::invalid_argument(
                    "candidate violates a fixed-zero coordinate");
            if (point.x[j] != 0)
                out.originalCandidate += rho;
            if (partition[j] == CoordinateState::Nonzero)
            {
                out.paidNodeOriginal += rho;
                out.selectedOffset += rho;
            }
            else if (point.x[j] != 0)
                out.paidNodeOriginal += rho;
        }
        if (!std::isfinite(out.originalCandidate) ||
            !std::isfinite(out.paidNodeOriginal))
            throw std::runtime_error("nonfinite paid-support objective");
        return out;
    }
} // namespace l0l2::linearmodel::leastsquares
