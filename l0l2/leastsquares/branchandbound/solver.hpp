/** @file
 * @brief Compatible BCR entry point backed by the composed paid-support search.
 */
#pragma once
#include <l0l2/leastsquares/branchandbound/engine.hpp>
namespace l0l2::linearmodel::leastsquares
{
    /** @brief Compatibility BCR solver with complete support-tree bookkeeping.
     * @tparam ScalarType Floating-point type.
     */
    template <std::floating_point ScalarType> class SimpleBranchAndBound final
    {
      public:
        using Scalar = ScalarType; ///< Floating-point type.
        using Base = CyclicCoordinateDescentDetails<
            BCRImplementation<Scalar>>; ///< Existing state-aware BCR engine.
        using Regressor = Base; ///< Compatibility relaxation engine alias.
        using RegressorParam =
            typename BCRImplementation<Scalar>::Param; ///< Existing BCR
                                                       ///< parameters.
        /** @brief Owned legacy controls; localEpsilon never discards unresolved
         * nodes. */
        struct BBParam final
        {
            /** @brief Store compatible search controls.
             * @param regressorParamInput Original BCR target and inner
             * controls.
             * @param globalEpsilonInput Mixed absolute/relative global
             * tolerance.
             * @param localEpsilonInput Compatibility-only tolerance, unused for
             * pruning.
             * @param maximumNumberOfIterationsInput Exact processed-node
             * budget, including zero.
             */
            BBParam(const RegressorParam &regressorParamInput,
                    Scalar globalEpsilonInput = Scalar(1e-8),
                    Scalar localEpsilonInput = Scalar(1e-8),
                    unsigned maximumNumberOfIterationsInput = 1000000)
                : regressorParam(regressorParamInput),
                  globalEpsilon(globalEpsilonInput),
                  localEpsilon(localEpsilonInput),
                  maximumNumberOfIterations(maximumNumberOfIterationsInput)
            {
                if (!std::isfinite(globalEpsilon) || globalEpsilon < 0 ||
                    !std::isfinite(localEpsilon) || localEpsilon < 0)
                    throw std::invalid_argument(
                        "invalid BB compatibility tolerances");
            }
            const RegressorParam
                regressorParam; ///< Original target and inner controls.
            const Scalar
                globalEpsilon; ///< Mixed absolute/relative global tolerance.
            const Scalar localEpsilon; ///< Compatibility-only local tolerance.
            const unsigned
                maximumNumberOfIterations; ///< Exact processed-node budget.
        };
        /** @brief Store compatible BCR controls.
         * @param param Original target and search controls.
         */
        explicit SimpleBranchAndBound(const BBParam &param) : m_Param(param) {}
        /** @brief Fit the sparse target using the corrected shared engine.
         * @param matData Original design.
         * @param vectData Original response.
         * @return Actual incumbent; fitDetailed also returns global
         * diagnostics.
         */
        Solution<Scalar> fit(const Matrix<Scalar> &matData,
                             const Vector<Scalar> &vectData)
        {
            return fitDetailed(matData, vectData).solution;
        }
        /** @brief Solve with numerical reliability and frontier diagnostics.
         * @param matData Original design.
         * @param vectData Original response.
         * @return Detailed numerical search result; budget exhaustion never
         * implies optimality.
         */
        BBResult<Scalar> fitDetailed(const Matrix<Scalar> &matData,
                                     const Vector<Scalar> &vectData) const
        {
            BBOptions<Scalar> controls;
            controls.beta = m_Param.regressorParam.beta;
            controls.delta = m_Param.regressorParam.delta;
            controls.withIntercept = m_Param.regressorParam.hasIntercept;
            controls.absoluteTolerance = controls.relativeTolerance =
                m_Param.globalEpsilon;
            controls.innerTolerance = m_Param.regressorParam.tolerance;
            controls.maximumInnerWork =
                m_Param.regressorParam.maximumNumberOfIterations;
            controls.maximumNodes = m_Param.maximumNumberOfIterations;
            return BranchAndBound<Scalar, BBStateBCRBound<Scalar>>{}.solve(
                matData, vectData, controls);
        }
        /** @brief Evaluate the supplied actual vector and intercept.
         * @param matData Original design.
         * @param vectData Original response.
         * @param solution Actual candidate; every exact nonzero is counted.
         * @return Squared loss plus original ridge and exact support cost.
         */
        Scalar objectiveValue(const Matrix<Scalar> &matData,
                              const Vector<Scalar> &vectData,
                              const Solution<Scalar> &solution) const
        {
            detail::validateData(matData, vectData);
            if (solution.x.size() != matData.cols() ||
                !solution.x.allFinite() || !std::isfinite(solution.intercept))
                throw std::invalid_argument("invalid BB candidate");
            const Scalar rho = m_Param.regressorParam.beta *
                               m_Param.regressorParam.delta *
                               m_Param.regressorParam.delta;
            const Scalar value =
                (matData * solution.x +
                 Vector<Scalar>::Constant(vectData.size(), solution.intercept) -
                 vectData)
                    .squaredNorm() +
                m_Param.regressorParam.beta * solution.x.squaredNorm() +
                rho * Scalar((solution.x.array() != 0).count());
            if (!std::isfinite(value))
                throw std::runtime_error("nonfinite BB objective");
            return value;
        }

      private:
        const BBParam m_Param; ///< Owned original-target controls.
    };
} // namespace l0l2::linearmodel::leastsquares
