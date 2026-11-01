/**
 * @file
 * @brief Public generic coordinate descent regressor wrapper.
 */
#pragma once

#include <concepts>
#include <l0l2/leastsquares/cycliccoordinatedescent/details.hpp>
#include <l0l2/leastsquares/utils.hpp>
#include <utility>

namespace l0l2
{
    namespace linearmodel
    {
        namespace leastsquares
        {
            /*! \brief Generic Cyclical Coordinate Descent class.
             *
             * It produces solutions using cyclical coordinate descent
             * algorithm.
             */
            template <
                CyclicCoordinateDescentImplementationLike ImplementationType>
            class GenericCyclicCoordinateDescent final
                : public CyclicCoordinateDescentDetails<ImplementationType>
            {
              public:
                /** @brief Underlying base implementation type. */
                using Base = CyclicCoordinateDescentDetails<ImplementationType>;
                /** @brief Concrete numerical implementation type. */
                using Implementation =
                    typename Base::Implementation;    /*!< Alias for the
                                                         implementation type*/
                using Param = typename Base::Param;   /*!< Alias for the used
                                                         parameter type */
                using Scalar = typename Base::Scalar; /*!< Alias for the used
                                                         scalar type */
                /** @brief Compatibility solution or model-specific detailed
                 * result. */
                using Result = typename Base::Result;

                /*! \brief A cyclic coordinate descent solver object
                  constructor.
                  \param param underlying implementation parameters.
                */
                GenericCyclicCoordinateDescent(const Param &param)
                    requires(!DetailedCyclicCoordinateDescentImplementationLike<
                             Implementation>)
                    : Base{param}
                {
                }

                /** @brief Explicit construction of a detailed-model regressor.
                 * @param param Owned implementation configuration.
                 */
                explicit GenericCyclicCoordinateDescent(const Param &param)
                    requires DetailedCyclicCoordinateDescentImplementationLike<
                        Implementation>
                    : Base{param}
                {
                }

                /** @brief Move owned configuration into a detailed
                 * implementation.
                 * @param param Implementation configuration to own.
                 */
                explicit GenericCyclicCoordinateDescent(Param &&param)
                    requires DetailedCyclicCoordinateDescentImplementationLike<
                        Implementation>
                    : Base(std::move(param))
                {
                }

                /** @brief Configure concrete detailed-model numerical policies.
                 * @param param Owned model configuration.
                 * @param tie Flat-interval selection policy.
                 * @param solver Scalar minimization policy.
                 * @param cache Worker-cache prototype.
                 * @param stop Global optimality stopping policy.
                 * @param validator Model-domain validation policy.
                 * @param canonicalValidator Canonical coefficient validation.
                 * @tparam Model Implementation supplying concrete policy types.
                 */
                template <class Model = Implementation>
                    requires std::same_as<Model, Implementation> &&
                             DetailedCyclicCoordinateDescentImplementationLike<
                                 Implementation>
                explicit GenericCyclicCoordinateDescent(
                    Param param, typename Model::TiePolicy tie,
                    typename Model::ScalarSolverPolicy solver = {},
                    typename Model::CachePolicy cache = {},
                    typename Model::StoppingPolicy stop = {},
                    typename Model::ValidationPolicy validator = {},
                    typename Model::CanonicalValidationPolicy
                        canonicalValidator = {})
                    : Base(std::move(param), std::move(tie), std::move(solver),
                           std::move(cache), std::move(stop),
                           std::move(validator), std::move(canonicalValidator))
                {
                }

                /** @brief Solve a detailed model with explicit warm/primal
                 * seeds.
                 * @param data Original finite design.
                 * @param targets Original finite targets.
                 * @param warm Optional prior detailed result, checked by the
                 * implementation.
                 * @param initial Optional primal-only seed.
                 * @return Model-specific result, including work and numerical
                 * failure statuses.
                 */
                Result solve(const Matrix<Scalar> &data,
                             const Vector<Scalar> &targets,
                             const Result *warm = nullptr,
                             const Vector<Scalar> *initial = nullptr) const
                    requires DetailedCyclicCoordinateDescentImplementationLike<
                        Implementation>
                {
                    return Base::solve(data, targets, warm, initial);
                }

                /*! \brief Fit model.
                   \param matData feature matrix with one column per feature
                   and one row per sample.
                   \param vectData vector containing the targets.
                   \return Coefficients, intercept, duality gap, and the loss
                   gradient A.transpose()*(A*x + intercept - b), without
                   regularization. delta is the configured threshold when
                   available, otherwise zero. \note Inputs are borrowed until
                   this call returns. Do not mutate them concurrently.
                   Concurrent fits require separate solver instances. Parallel
                   strategy runs two initializations; each coordinate sweep
                   remains sequential. \throws std::invalid_argument For empty,
                   mismatched, or nonfinite data. \throws std::overflow_error
                   For unrepresentable column norms. \throws std::runtime_error
                   For nonfinite iterates or certificates.
                 */
                Solution<Scalar> fit(const Matrix<Scalar> &matData,
                                     const Vector<Scalar> &vectData)
                    requires(!DetailedCyclicCoordinateDescentImplementationLike<
                             Implementation>)
                {
                    return Base::fit(matData, vectData, {});
                }

                /** @brief Const compatibility fitting for immutable detailed
                 * implementations.
                 * @param data Original finite design.
                 * @param targets Original finite targets.
                 * @return Actual finite solution; numerical failure throws.
                 */
                Solution<Scalar> fit(const Matrix<Scalar> &data,
                                     const Vector<Scalar> &targets) const
                    requires DetailedCyclicCoordinateDescentImplementationLike<
                        Implementation>
                {
                    return Base::fit(data, targets, {});
                }
            };
        } // namespace leastsquares
    } // namespace linearmodel
} // namespace l0l2
