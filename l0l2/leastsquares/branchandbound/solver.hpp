/**
 * @file
 * @brief Experimental BCR-relaxation branch-and-bound solver.
 */
#pragma once

#include <cmath>
#include <concepts>
#include <iostream>
#include <set>
#include <utility>

#include <l0l2/leastsquares/cycliccoordinatedescent/details.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/bcr.hpp>
#include <l0l2/leastsquares/utils.hpp>

namespace l0l2
{
    namespace linearmodel
    {
        namespace leastsquares
        {
            // BCR convex biconjugate relaxation based branch and bound
            // implementation
            /** @brief Experimental sparse-regression branch-and-bound using BCR relaxations.
             * @tparam ScalarType Floating-point coefficient and data type.
             */
            template <std::floating_point ScalarType>
            class SimpleBranchAndBound final
                : public CyclicCoordinateDescentDetails<
                      BCRImplementation<ScalarType>>
            {
              public:
                /** @brief Underlying base implementation type. */
                using Base = CyclicCoordinateDescentDetails<
                    BCRImplementation<ScalarType>>;
                /** @brief Floating-point scalar type. */
                using Scalar = Base::Scalar;
                /** @brief Coordinate descent engine used for node relaxations. */
                using Regressor = Base;
                /** @brief Parameters of the node-relaxation regressor. */
                using RegressorParam = Regressor::Param;

                /** @brief Owned branch-and-bound controls and relaxation parameters. */
                struct BBParam final
                {
                    /** @brief Store branching tolerances, the iteration limit, and relaxation parameters.
                     * @param regressorParamInput BCR parameters used for the convex node relaxation.
                     * @param globalEpsilonInput Stopping tolerance for the global relative bound gap.
                     * @param localEpsilonInput Relative node gap above which branching is attempted.
                     * @param maximumNumberOfIterationsInput Nonzero limit on solver iterations.
                     */
                    BBParam(
                        const RegressorParam &regressorParamInput,
                        Scalar globalEpsilonInput = static_cast<Scalar>(1e-8),
                        Scalar localEpsilonInput = static_cast<Scalar>(1e-8),
                        unsigned int maximumNumberOfIterationsInput = 1000000U)
                        : regressorParam{regressorParamInput},
                          globalEpsilon{globalEpsilonInput},
                          localEpsilon{localEpsilonInput},
                          maximumNumberOfIterations{
                              maximumNumberOfIterationsInput}
                    {
                    }

                    /** @brief Copy construction preserves owned configuration or result values. */
                    BBParam(const BBParam &) = default;
                    /** @brief Declare default copy/move assignment; immutable parameter members can make it unavailable.
                     * @return Reference to this object when assignment is available.
                     */
                    BBParam &operator=(const BBParam &) = default;

                    /** @brief Move construction transfers movable state; const parameter members retain their values. */
                    BBParam(BBParam &&) = default;
                    /** @brief Declare default copy/move assignment; immutable parameter members can make it unavailable.
                     * @return Reference to this object when assignment is available.
                     */
                    BBParam &operator=(BBParam &&) = default;

                    /** @brief BCR configuration for convex node relaxations. */
                    const RegressorParam regressorParam;
                    /** @brief Relative global bound-gap stopping tolerance. */
                    const Scalar globalEpsilon;
                    /** @brief Relative local gap used to decide whether to branch. */
                    const Scalar localEpsilon;
                    /** @brief Maximum permitted outer solver iterations. */
                    const unsigned int maximumNumberOfIterations;
                };

                /** @brief Own search controls and configure the BCR relaxation engine.
                 * @param param Solver parameters copied into the constructed object.
                 */
                SimpleBranchAndBound(const BBParam &param)
                    : Base{param.regressorParam}, m_Param{param}
                {
                }

                /*! \brief Fit model.
                   \param matData finite design matrix with one row per sample
                   and one column per feature.
                   \param vectData vector containing the targets.
                   \return a result containing computed solution informations.
                 */
                Solution<Scalar> fit(const Matrix<Scalar> &matData,
                                     const Vector<Scalar> &vectData);

                /** @brief Evaluate squared loss plus the original L0/L2 penalty.
                 * @param matData Finite design matrix with one row per sample and one column per feature.
                 * @param vectData Finite target vector with one entry per sample.
                 * @param solution Coefficient vector, intercept, and available diagnostics to inspect.
                 * @return Sparse objective value, counting coefficients above the numerical zero tolerance.
                 */
                Scalar objectiveValue(const Matrix<Scalar> &matData,
                                      const Vector<Scalar> &vectData,
                                      const Solution<Scalar> &solution) const;

              private:
                /** @brief Move-only node with owned coordinate restrictions and a lower bound. */
                class Branch
                {
                  public:
                    /** @brief Own node restrictions and initialize the lower objective bound.
                     * @param coordinateStatesInput Coordinate restrictions owned by the new branch.
                     * @param lbInput Lower objective bound associated with the new branch.
                     */
                    Branch(const CoordinateStates &coordinateStatesInput = {},
                           Scalar lbInput = static_cast<Scalar>(0))
                        : coordinateStates{coordinateStatesInput}, lb{lbInput}
                    {
                    }

                    /** @brief Copy construction is disabled for this move-only branch. */
                    Branch(const Branch &) = delete;
                    /** @brief Declare default copy/move assignment; immutable parameter members can make it unavailable.
                     * @return Reference to this object when assignment is available.
                     */
                    Branch &operator=(const Branch &) = delete;

                    /** @brief Move construction transfers movable state; const parameter members retain their values. */
                    Branch(Branch &&) = default;
                    /** @brief Declare default copy/move assignment; immutable parameter members can make it unavailable.
                     * @return Reference to this object when assignment is available.
                     */
                    Branch &operator=(Branch &&) = default;

                    /** @brief Owned per-feature restrictions for this branch. */
                    CoordinateStates coordinateStates;
                    /** @brief Lower objective bound of this branch. */
                    Scalar lb;
                };

                /** @brief Ordering by node lower bound; equal bounds are equivalent. */
                struct BranchCompare
                {
                    /** @brief Compare branch nodes by lower objective bound only.
                     * @param lhs Left operand of the comparison or matrix-free product.
                     * @param rhs Right operand of the comparison or matrix-free product.
                     * @return True when lhs.lb is strictly smaller than rhs.lb; ties compare equivalent.
                     */
                    bool operator()(const Branch &lhs, const Branch &rhs) const
                    {
                        return lhs.lb < rhs.lb;
                    }
                };

                /** @brief Evaluate a node-specific convex BCR relaxation.
                 * @param matData Finite design matrix with one row per sample and one column per feature.
                 * @param vectData Finite target vector with one entry per sample.
                 * @param coordinateStates Empty array for unrestricted coordinates, or one state per feature.
                 * @param solution Coefficient vector, intercept, and available diagnostics to inspect.
                 * @return Relaxation objective under the supplied coordinate states.
                 */
                Scalar relaxationValue(const Matrix<Scalar> &matData,
                                       const Vector<Scalar> &vectData,
                                       const CoordinateStates &coordinateStates,
                                       const Solution<Scalar> &solution) const;

                /** @brief Owned solver configuration. */
                const BBParam m_Param;
            };

            template <std::floating_point ScalarType>
            inline typename SimpleBranchAndBound<ScalarType>::Scalar
            SimpleBranchAndBound<ScalarType>::objectiveValue(
                const Matrix<Scalar> &matData, const Vector<Scalar> &vectData,
                const Solution<Scalar> &solution) const
            {
                return ((vectData - matData * solution.x).array() -
                        solution.intercept)
                           .matrix()
                           .squaredNorm() +
                       m_Param.regressorParam.beta * solution.x.squaredNorm() +
                       m_Param.regressorParam.beta *
                           m_Param.regressorParam.delta *
                           m_Param.regressorParam.delta *
                           (solution.x.cwiseAbs().array() >
                            Utils<Scalar>::epsilon)
                               .count();
            }

            template <std::floating_point ScalarType>
            typename SimpleBranchAndBound<ScalarType>::Scalar
            SimpleBranchAndBound<ScalarType>::relaxationValue(
                const Matrix<Scalar> &matData, const Vector<Scalar> &vectData,
                const CoordinateStates &coordinateStates,
                const Solution<Scalar> &solution) const
            {
                const auto n = static_cast<Index>(matData.cols());
                const auto delta = m_Param.regressorParam.delta;
                const auto beta = m_Param.regressorParam.beta;

                const auto &x = solution.x;
                const auto intercept = solution.intercept;

                const auto twoDeltaBeta = static_cast<Scalar>(2) * delta * beta;
                const auto betaSquaredDelta = beta * delta * delta;

                auto objVal = ((vectData - matData * x).array() - intercept)
                                  .matrix()
                                  .squaredNorm();

                for (Index j = 0; j < n; ++j)
                {
                    if (coordinateStates[j] == CoordinateState::Unknown)
                    {
                        if (std::abs(x[j]) >= delta)
                        {
                            objVal += beta * x[j] * x[j] + betaSquaredDelta;
                        }
                        else
                        {
                            objVal += twoDeltaBeta * std::abs(x[j]);
                        }
                    }
                    else if (std::abs(x[j]) > Utils<Scalar>::epsilon)
                    {
                        objVal += beta * x[j] * x[j] + betaSquaredDelta;
                    }
                }

                return objVal;
            }

            template <std::floating_point ScalarType>
            Solution<typename SimpleBranchAndBound<ScalarType>::Scalar>
            SimpleBranchAndBound<ScalarType>::fit(
                const Matrix<Scalar> &matData, const Vector<Scalar> &vectData)
            {
                using Solution = Solution<Scalar>;
                using Utils = Utils<Scalar>;

                const auto n = static_cast<Index>(matData.cols());
                const auto delta = m_Param.regressorParam.delta;

                std::set<Branch, BranchCompare> allBranches;

                allBranches.emplace(
                    CoordinateStates::Constant(n, CoordinateState::Unknown),
                    static_cast<Scalar>(0));

                auto solution = Solution(n);
                auto lowerBound = static_cast<Scalar>(0);
                auto upperBound = vectData.squaredNorm();

                unsigned int numberOfIterations = 0;
                while (!allBranches.empty())
                {
                    Branch branch = std::move(
                        allBranches.extract(allBranches.begin()).value());

                    lowerBound = branch.lb;

                    const auto globalGap =
                        (upperBound - lowerBound) / upperBound;
                    if (globalGap <= m_Param.globalEpsilon)
                    {
                        break;
                    }

                    auto relaxationSolution =
                        Base::fit(matData, vectData, branch.coordinateStates);

                    const auto ub =
                        objectiveValue(matData, vectData, relaxationSolution);

                    const auto primal = relaxationValue(matData, vectData,
                                                        branch.coordinateStates,
                                                        relaxationSolution);

                    const auto lb = primal * (static_cast<Scalar>(1) -
                                              relaxationSolution.dualityGap);

                    const auto localGap = (ub - lb) / ub;
                    if (localGap > m_Param.localEpsilon)
                    { // Branching. Taking the smallest non compliant coordinate
                        auto splitIndex = static_cast<Index>(-1);
                        auto minAbsXj = delta;
                        for (Index j = 0; j < n; ++j)
                        {
                            if (branch.coordinateStates[j] ==
                                CoordinateState::Unknown)
                            {
                                const auto absXj =
                                    std::abs(relaxationSolution.x[j]);
                                if (Utils::epsilon < absXj && absXj < minAbsXj)
                                {
                                    minAbsXj = absXj;
                                    splitIndex = j;
                                }
                            }
                        }

                        if (splitIndex >= static_cast<Index>(0))
                        {
                            branch.lb = std::max(lowerBound, lb);

                            branch.coordinateStates[splitIndex] =
                                CoordinateState::Zero;
                            allBranches.emplace(branch.coordinateStates,
                                                branch.lb);

                            branch.coordinateStates[splitIndex] =
                                CoordinateState::Nonzero;
                            allBranches.insert(std::move(branch));
                        }
                    }

                    if (ub < upperBound)
                    {
                        upperBound = ub;
                        solution = std::move(relaxationSolution);
                    }

                    ++numberOfIterations;
                    if (numberOfIterations > m_Param.maximumNumberOfIterations)
                    { // leave too many branches
                        break;
                    }
                }

                std::cout << "\nNumber of iterates: " << numberOfIterations
                          << "\n";
                return solution;
            }
        } // namespace leastsquares
    } // namespace linearmodel
} // namespace l0l2
