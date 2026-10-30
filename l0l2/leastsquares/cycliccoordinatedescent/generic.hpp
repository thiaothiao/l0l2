/**
 * @file
 * @brief Public generic coordinate descent regressor wrapper.
 */
#pragma once

#include <l0l2/leastsquares/cycliccoordinatedescent/details.hpp>
#include <l0l2/leastsquares/utils.hpp>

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

                /*! \brief A cyclic coordinate descent solver object
                  constructor.
                  \param param underlying implementation parameters.
                */
                GenericCyclicCoordinateDescent(const Param &param) : Base{param}
                {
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
                {
                    return Base::fit(matData, vectData, {});
                }
            };
        } // namespace leastsquares
    } // namespace linearmodel
} // namespace l0l2
