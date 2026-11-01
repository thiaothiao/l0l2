/** @file
 * @brief Uniform detailed coordinate-descent implementation contract and start
 * orchestration.
 */
#pragma once

#include <concepts>
#include <future>
#include <l0l2/leastsquares/cycliccoordinatedescent/worker.hpp>
#include <utility>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Immutable prepared-worker contract shared by every CCD family.
     * @tparam ImplementationType Concrete model and static numerical policies.
     */
    template <class ImplementationType>
    concept CyclicCoordinateDescentImplementationLike =
        requires(const ImplementationType &impl,
                 const Matrix<typename ImplementationType::Scalar> &data,
                 const Vector<typename ImplementationType::Scalar> &targets,
                 const CoordinateStates &states,
                 const typename ImplementationType::Prepared &prepared,
                 const typename ImplementationType::Result *warm,
                 const Vector<typename ImplementationType::Scalar> *initial) {
            typename ImplementationType::Param;
            typename ImplementationType::Status;
            {
                impl.prepare(data, targets, states)
            } -> std::same_as<typename ImplementationType::Prepared>;
            { impl.initializationStrategy() } -> std::same_as<Strategy>;
            { impl.requiresRidge(prepared) } -> std::same_as<bool>;
            {
                impl.run(prepared, data, targets, false, warm, initial)
            } -> std::same_as<typename ImplementationType::Result>;
            { impl.prefer(*warm, *warm) } -> std::same_as<bool>;
        };

    /** @brief Compatibility name for the sole supported CCD implementation
     * contract.
     * @tparam ImplementationType Concrete model and static numerical policies.
     */
    template <class ImplementationType>
    concept DetailedCyclicCoordinateDescentImplementationLike =
        CyclicCoordinateDescentImplementationLike<ImplementationType>;

    /** @brief Prepare once and run independent worker-local zero/ridge starts.
     * @details Inputs are borrowed until all workers finish. Configuration and
     * policy prototypes are immutable during a solve; custom const policies
     * must permit concurrent invocation when the parallel strategy is selected.
     * @tparam ImplementationType Concrete detailed model implementation.
     */
    template <CyclicCoordinateDescentImplementationLike ImplementationType>
    class CyclicCoordinateDescentDetails
    {
      public:
        using Status =
            typename ImplementationType::Status; ///< Model-specific stopping
                                                 ///< status.
        /** @brief Solve a state-restricted model through the same detailed
         * engine.
         * @param param Owned model configuration.
         * @param data Original finite design.
         * @param targets Original finite targets.
         * @param states Model-supported coordinate restrictions.
         * @return Last evaluated finite solution; numerical failure throws.
         */
        static Solution<typename ImplementationType::Scalar>
        fitStates(const typename ImplementationType::Param &param,
                  const Matrix<typename ImplementationType::Scalar> &data,
                  const Vector<typename ImplementationType::Scalar> &targets,
                  const CoordinateStates &states)
        {
            return CyclicCoordinateDescentDetails(param).fit(data, targets,
                                                             states);
        }

      protected:
        using Implementation =
            ImplementationType; ///< Concrete immutable model.
        using Param =
            typename Implementation::Param; ///< Owned configuration type.
        using Scalar =
            typename Implementation::Scalar; ///< Floating-point type.
        using Result =
            typename Implementation::Result; ///< Detailed worker result.
        /** @brief Own the fixed model and static numerical policies.
         * @param param Model configuration.
         * @param policies Concrete static policy objects.
         * @tparam Policies Numerical policy argument types.
         */
        template <class... Policies>
        explicit CyclicCoordinateDescentDetails(Param param,
                                                Policies &&...policies)
            : m_Implementation(std::move(param),
                               std::forward<Policies>(policies)...)
        {
        }
        /** @brief Validate and prepare once, then select independent worker
         * results.
         * @param data Original finite design.
         * @param targets Original finite targets.
         * @param warm Optional previous detailed result with native identity
         * checks.
         * @param initial Optional explicit primal seed.
         * @param states Model-supported coordinate restrictions.
         * @return Selected worker result with its actual status.
         */
        Result solve(const Matrix<Scalar> &data, const Vector<Scalar> &targets,
                     const Result *warm, const Vector<Scalar> *initial,
                     const CoordinateStates &states = {}) const
        {
            detail::validateData(data, targets);
            detail::validateStates(states, data.cols());
            if (initial &&
                (initial->size() != data.cols() || !initial->allFinite()))
                throw std::invalid_argument(
                    "invalid coordinate descent initial point");
            const auto prepared =
                m_Implementation.prepare(data, targets, states);
            auto run = [&](bool ridge) {
                return m_Implementation.run(prepared, data, targets, ridge,
                                            warm, initial);
            };
            if (m_Implementation.requiresRidge(prepared))
                return run(true);
            const auto strategy = m_Implementation.initializationStrategy();
            if (strategy != Strategy::Parallel)
                return run(strategy == Strategy::SequentialFromL2Solution);
            auto other = std::async(std::launch::async, run, false);
            auto ridge = run(true);
            auto zero = other.get();
            return m_Implementation.prefer(zero, ridge) ? std::move(zero)
                                                        : std::move(ridge);
        }
        /** @brief Return a compatibility solution while preserving numerical
         * failures.
         * @param data Original finite design.
         * @param targets Original finite targets.
         * @param states Model-supported coordinate restrictions.
         * @return Finite last evaluated point, including at a documented work
         * cap.
         */
        Solution<Scalar> fit(const Matrix<Scalar> &data,
                             const Vector<Scalar> &targets,
                             const CoordinateStates &states) const
        {
            auto result = solve(data, targets, nullptr, nullptr, states);
            if (result.status == Status::NumericalFailure)
                throw std::runtime_error(
                    "numerical coordinate descent failure");
            return std::move(result.solution);
        }

      private:
        Implementation m_Implementation; ///< Owned configuration and immutable
                                         ///< policy prototypes.
    };
} // namespace l0l2::linearmodel::leastsquares