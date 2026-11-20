/**
 * @file
 * @brief Direct and matrix-free ridge regression implementations and Eigen
 * adapters.
 */
#pragma once

#include <concepts>
#include <functional>
#include <utility>

#include <Eigen/Dense>
#include <Eigen/IterativeLinearSolvers>

#include <l0l2/leastsquares/utils.hpp>

namespace l0l2
{
    namespace linearmodel
    {
        namespace leastsquares
        {
            /** @brief Require a const, uncentered direct ridge solve returning
             * a Solution.
             * @tparam ImplementationType Concrete implementation providing
             * Scalar and fitNoIntercept.
             */
            template <class ImplementationType>
            concept NoInterceptDirectL2RegressorLike =
                requires(ImplementationType impl) {
                    {
                        std::as_const(impl).fitNoIntercept(
                            Matrix<typename ImplementationType::Scalar>{},
                            Vector<typename ImplementationType::Scalar>{},
                            CoordinateStates{})
                    } -> std::convertible_to<
                          Solution<typename ImplementationType::Scalar>>;
                };

            /** @brief Require a const iterative ridge solve accepting tolerance
             * and iteration controls.
             * @tparam ImplementationType Concrete implementation providing
             * Scalar and fitNoIntercept.
             */
            template <class ImplementationType>
            concept NoInterceptIterativeL2RegressorLike =
                requires(ImplementationType impl) {
                    {
                        std::as_const(impl).fitNoIntercept(
                            Matrix<typename ImplementationType::Scalar>{},
                            Vector<typename ImplementationType::Scalar>{},
                            typename ImplementationType::Scalar{}, 0U,
                            Solution<typename ImplementationType::Scalar>{},
                            CoordinateStates{})
                    } -> std::convertible_to<
                          Solution<typename ImplementationType::Scalar>>;
                };

            namespace detail
            {
                /** @brief Solve ridge equations in feature or sample space.
                 * @param data Borrowed uncentered design.
                 * @param targets Borrowed response.
                 * @param beta Validated positive ridge coefficient.
                 * @param avoidGram Factor AA^T+beta*I and recover A^T*y instead
                 * of forming A^T*A; intended for wide designs.
                 * @return Owned uncentered ridge coefficients.
                 * @tparam Scalar Floating-point data type.
                 * @tparam UseLDLT Select LDLT rather than Householder QR.
                 * @pre Inputs have been validated by the public ridge wrapper.
                 */
                template <std::floating_point Scalar, bool UseLDLT>
                Solution<Scalar> fitDirectRidge(const Matrix<Scalar> &data,
                                                const Vector<Scalar> &targets,
                                                Scalar beta, bool avoidGram)
                {
                    Matrix<Scalar> system;
                    // TODO find more efficient matrix products?
                    if (avoidGram)
                        system.noalias() = data * data.transpose();
                    else
                        system.noalias() = data.transpose() * data;
                    system.diagonal().array() += beta;
                    Vector<Scalar> featureRhs;
                    if (!avoidGram)
                        featureRhs.noalias() = data.transpose() * targets;
                    const Vector<Scalar> &rhs =
                        avoidGram ? targets : featureRhs;
                    if (!system.allFinite() || !rhs.allFinite())
                        throw std::overflow_error(
                            "nonfinite ridge normal equations");
                    Vector<Scalar> solved;
                    if constexpr (UseLDLT)
                    {
                        Eigen::LDLT<Matrix<Scalar>> factor(system);
                        if (factor.info() != Eigen::Success ||
                            !factor.isPositive() ||
                            (factor.vectorD().array() <= Scalar(0)).any())
                            throw std::runtime_error(
                                "ridge LDLT factorization failed");
                        solved = factor.solve(rhs);
                        if (factor.info() != Eigen::Success ||
                            !solved.allFinite())
                            throw std::runtime_error("ridge LDLT solve failed");
                    }
                    else
                    {
                        Eigen::HouseholderQR<Matrix<Scalar>> factor(system);
                        if (!factor.matrixQR().allFinite() ||
                            (factor.matrixQR().diagonal().array() == Scalar(0))
                                .any())
                            throw std::runtime_error(
                                "ridge QR factorization failed");
                        solved = factor.solve(rhs);
                        if (!solved.allFinite())
                            throw std::runtime_error("ridge QR solve failed");
                    }
                    if (!avoidGram)
                        return Solution<Scalar>(std::move(solved));
                    Vector<Scalar> x = data.transpose() * solved;
                    if (!x.allFinite())
                        throw std::runtime_error(
                            "nonfinite sample-space ridge coefficients");
                    return Solution<Scalar>(std::move(x));
                }
            } // namespace detail

            /** @brief Ridge regression using a direct matrix factorization.
             * @details fit is const and owns its workspace. An unpenalized
             * intercept is recovered from cached feature and target means.
             * beta must be finite and positive. Public fit validates nonempty,
             * finite, dimensionally consistent data before constructing Eigen
             * expressions. Optional avoidGram uses a dense sample-space system
             * instead of a feature Gram; it is intended for wide designs.
             * @throws std::invalid_argument For invalid beta, data, or state
             * dimensions.
             * @throws std::overflow_error For nonfinite normal equations.
             * @throws std::runtime_error For failed factorizations or nonfinite
             * solutions.
             * @tparam ImplementationType Concrete implementation satisfying the
             * associated solver concept.
             */
            template <NoInterceptDirectL2RegressorLike ImplementationType>
            class L2RegressorDirect final
            {
              public:
                /** @brief Concrete numerical implementation type. */
                using Implementation = ImplementationType;
                /** @brief Floating-point scalar type. */
                using Scalar = typename Implementation::Scalar;

                /** @brief Configure ridge regularization and optional intercept
                 * centering.
                 * @param beta Positive squared L2 regularization coefficient.
                 * @param hasIntercept Whether to fit an unpenalized constant
                 * intercept.
                 * @param avoidGram Use AA^T+beta*I instead of A^T*A+beta*I.
                 * Requires a policy accepting the extra fitNoIntercept boolean;
                 * unsupported custom policies throw from fit when enabled.
                 */
                L2RegressorDirect(Scalar beta, bool hasIntercept,
                                  bool avoidGram = false)
                    : m_Beta{beta}, m_HasIntercept{hasIntercept},
                      m_AvoidGram{avoidGram}
                {
                    detail::validateRidgeBeta(beta);
                }

                /** @brief Fit the configured regression model.
                 * @param matData Finite design matrix with one row per sample
                 * and one column per feature.
                 * @param vectData Finite target vector with one entry per
                 * sample.
                 * @param coordinateStates Empty array for unrestricted
                 * coordinates, or one state per feature. Validated by wrappers
                 * but not enforced by the current ridge implementations.
                 * @return Owned coefficients, intercept, and diagnostics
                 * supported by this solver.
                 */
                Solution<Scalar>
                fit(const Matrix<Scalar> &matData,
                    const Vector<Scalar> &vectData,
                    const CoordinateStates &coordinateStates = {}) const;

              private:
                /** @brief Squared L2 regularization coefficient. */
                const Scalar m_Beta;
                /** @brief Whether to center data and recover an intercept. */
                const bool m_HasIntercept;
                /** @brief Whether to request a sample-space direct solve. */
                const bool m_AvoidGram;
            };

            template <NoInterceptDirectL2RegressorLike ImplementationType>
            Solution<typename L2RegressorDirect<ImplementationType>::Scalar>
            L2RegressorDirect<ImplementationType>::fit(
                const Matrix<Scalar> &matData, const Vector<Scalar> &vectData,
                const CoordinateStates &coordinateStates) const
            {
                detail::validateData(matData, vectData);
                detail::validateStates(coordinateStates, matData.cols());
                const Implementation implementation{m_Beta};
                const auto fitModel =
                    [&](const Matrix<Scalar> &data,
                        const Vector<Scalar> &targets) -> Solution<Scalar> {
                    if (m_AvoidGram)
                    {
                        if constexpr (requires {
                                          {
                                              implementation.fitNoIntercept(
                                                  data, targets,
                                                  coordinateStates, true)
                                          } -> std::convertible_to<
                                                Solution<Scalar>>;
                                      })
                            return implementation.fitNoIntercept(
                                data, targets, coordinateStates, true);
                        else
                            throw std::invalid_argument(
                                "avoidGram unsupported by this ridge policy");
                    }
                    return implementation.fitNoIntercept(data, targets,
                                                         coordinateStates);
                };

                if (m_HasIntercept)
                {
                    const Vector<Scalar> featureMeans =
                        matData.colwise().mean().transpose();
                    const Scalar targetMean = vectData.mean();
                    auto solution =
                        fitModel(matData.rowwise() - featureMeans.transpose(),
                                 vectData.array() - targetMean);

                    solution.intercept =
                        targetMean - featureMeans.dot(solution.x);
                    if (!std::isfinite(solution.intercept))
                        throw std::runtime_error("nonfinite ridge intercept");

                    return solution;
                }

                return fitModel(matData, vectData);
            }

            /** @brief Ridge regression using an iterative matrix-free solve.
             * @details Inputs are borrowed for the duration of fit. Centered
             * data and solver workspaces are local to each call.
             * beta and epsilon must be finite and positive; the iteration limit
             * must be nonzero. Exhausting that limit returns a finite
             * approximation, useful as a coordinate descent seed, without a
             * convergence guarantee.
             * @throws std::invalid_argument For invalid parameters, data,
             * states, or guesses.
             * @throws std::overflow_error For unrepresentable preconditioners
             * or right-hand sides.
             * @throws std::runtime_error For numerical breakdown or nonfinite
             * results.
             * @tparam ImplementationType Concrete implementation satisfying the
             * associated solver concept.
             */
            template <NoInterceptIterativeL2RegressorLike ImplementationType>
            class L2RegressorIterative final
            {
              public:
                /** @brief Concrete numerical implementation type. */
                using Implementation = ImplementationType;
                /** @brief Floating-point scalar type. */
                using Scalar = typename Implementation::Scalar;

                /** @brief Configure iterative ridge regularization and optional
                 * intercept centering.
                 * @param beta Positive squared L2 regularization coefficient.
                 * @param hasIntercept Whether to fit an unpenalized constant
                 * intercept.
                 */
                L2RegressorIterative(Scalar beta, bool hasIntercept)
                    : m_Beta{beta}, m_HasIntercept{hasIntercept}
                {
                    detail::validateRidgeBeta(beta);
                }

                /** @brief Fit the configured regression model.
                 * @param matData Finite design matrix with one row per sample
                 * and one column per feature.
                 * @param vectData Finite target vector with one entry per
                 * sample.
                 * @param epsilon Finite, positive relative residual tolerance
                 * for conjugate gradients.
                 * @param maxNumberOfIterations Nonzero conjugate-gradient
                 * iteration limit.
                 * @param guess Optional initial guess, validated by the wrapper
                 * but currently ignored by PCGImplementation.
                 * @param coordinateStates Empty array for unrestricted
                 * coordinates, or one state per feature. Validated by wrappers
                 * but not enforced by the current ridge implementations.
                 * @return Owned coefficients, intercept, and diagnostics
                 * supported by this solver.
                 */
                Solution<Scalar>
                fit(const Matrix<Scalar> &matData,
                    const Vector<Scalar> &vectData, Scalar epsilon,
                    unsigned int maxNumberOfIterations,
                    const Solution<Scalar> &guess = {},
                    const CoordinateStates &coordinateStates = {}) const;

              private:
                /** @brief Squared L2 regularization coefficient. */
                const Scalar m_Beta;
                /** @brief Whether to center data and recover an intercept. */
                const bool m_HasIntercept;
            };

            template <NoInterceptIterativeL2RegressorLike ImplementationType>
            Solution<typename L2RegressorIterative<ImplementationType>::Scalar>
            L2RegressorIterative<ImplementationType>::fit(
                const Matrix<Scalar> &matData, const Vector<Scalar> &vectData,
                Scalar epsilon, unsigned int maxNumberOfIterations,
                const Solution<Scalar> &guess,
                const CoordinateStates &coordinateStates) const
            {
                detail::validateData(matData, vectData);
                detail::validateStates(coordinateStates, matData.cols());
                if (!std::isfinite(epsilon) || epsilon <= Scalar(0) ||
                    !maxNumberOfIterations)
                    throw std::invalid_argument(
                        "invalid iterative ridge controls");
                if ((guess.x.size() && guess.x.size() != matData.cols()) ||
                    !guess.x.allFinite() || !std::isfinite(guess.intercept))
                    throw std::invalid_argument("invalid ridge initial guess");
                const Implementation implementation{m_Beta};

                if (m_HasIntercept)
                {
                    const Vector<Scalar> featureMeans =
                        matData.colwise().mean().transpose();
                    const Scalar targetMean = vectData.mean();
                    auto solution = implementation.fitNoIntercept(
                        matData.rowwise() - featureMeans.transpose(),
                        vectData.array() - targetMean, epsilon,
                        maxNumberOfIterations, guess, coordinateStates);

                    solution.intercept =
                        targetMean - featureMeans.dot(solution.x);
                    if (!std::isfinite(solution.intercept))
                        throw std::runtime_error("nonfinite ridge intercept");

                    return solution;
                }

                return implementation.fitNoIntercept(matData, vectData, epsilon,
                                                     maxNumberOfIterations,
                                                     guess, coordinateStates);
            }

            /** @brief Uncentered ridge solve using LDLT on the normal
             * equations.
             * @tparam ScalarType Floating-point coefficient and data type.
             */
            template <std::floating_point ScalarType>
            class LDLTImplementation final
            {
              public:
                /** @brief Floating-point scalar type. */
                using Scalar = ScalarType;

                /** @brief Configure an uncentered ridge LDLT solve.
                 * @param beta Positive squared L2 regularization coefficient.
                 */
                LDLTImplementation(Scalar beta) : m_Beta{beta}
                {
                    detail::validateRidgeBeta(beta);
                }

                /** @brief Fit the model without an intercept.
                 * @param matData Finite design matrix with one row per sample
                 * and one column per feature.
                 * @param vectData Finite target vector with one entry per
                 * sample.
                 * @param coordinateStates Empty array for unrestricted
                 * coordinates, or one state per feature. Validated by wrappers
                 * but not enforced by the current ridge implementations.
                 * @param avoidGram Factor AA^T+beta*I and recover A^T*y;
                 * otherwise factor the feature normal equations.
                 * @return Owned uncentered regression result.
                 * @pre Inputs have been dimension-checked and validated by the
                 * public ridge wrapper.
                 */
                Solution<Scalar>
                fitNoIntercept(const Matrix<Scalar> &matData,
                               const Vector<Scalar> &vectData,
                               const CoordinateStates &coordinateStates,
                               bool avoidGram = false) const;

              private:
                /** @brief Squared L2 regularization coefficient. */
                const Scalar m_Beta;
            };

            template <std::floating_point ScalarType>
            Solution<typename LDLTImplementation<ScalarType>::Scalar>
            LDLTImplementation<ScalarType>::fitNoIntercept(
                const Matrix<Scalar> &matData, const Vector<Scalar> &vectData,
                [[maybe_unused]] const CoordinateStates &coordinateStates,
                bool avoidGram) const
            {
                return detail::fitDirectRidge<Scalar, true>(matData, vectData,
                                                            m_Beta, avoidGram);
            }

            /** @brief Uncentered ridge solve using QR on the normal equations.
             * @tparam ScalarType Floating-point coefficient and data type.
             */
            template <std::floating_point ScalarType>
            class QRImplementation final
            {
              public:
                /** @brief Floating-point scalar type. */
                using Scalar = ScalarType;

                /** @brief Configure an uncentered normal-equation QR solve.
                 * @param beta Positive squared L2 regularization coefficient.
                 */
                QRImplementation(Scalar beta) : m_Beta{beta}
                {
                    detail::validateRidgeBeta(beta);
                }

                /** @brief Fit the model without an intercept.
                 * @param matData Finite design matrix with one row per sample
                 * and one column per feature.
                 * @param vectData Finite target vector with one entry per
                 * sample.
                 * @param coordinateStates Empty array for unrestricted
                 * coordinates, or one state per feature. Validated by wrappers
                 * but not enforced by the current ridge implementations.
                 * @param avoidGram Factor AA^T+beta*I and recover A^T*y;
                 * otherwise factor the feature normal equations.
                 * @return Owned uncentered regression result.
                 * @pre Inputs have been dimension-checked and validated by the
                 * public ridge wrapper.
                 */
                Solution<Scalar>
                fitNoIntercept(const Matrix<Scalar> &matData,
                               const Vector<Scalar> &vectData,
                               const CoordinateStates &coordinateStates,
                               bool avoidGram = false) const;

              private:
                /** @brief Squared L2 regularization coefficient. */
                const Scalar m_Beta;
            };

            template <std::floating_point ScalarType>
            Solution<typename QRImplementation<ScalarType>::Scalar>
            QRImplementation<ScalarType>::fitNoIntercept(
                const Matrix<Scalar> &matData, const Vector<Scalar> &vectData,
                [[maybe_unused]] const CoordinateStates &coordinateStates,
                bool avoidGram) const
            {
                return detail::fitDirectRidge<Scalar, false>(matData, vectData,
                                                             m_Beta, avoidGram);
            }

            /** @brief Direct ridge regressor using LDLT on normal equations.
             * @tparam ScalarType Floating-point coefficient and data type.
             */
            template <std::floating_point ScalarType>
            using LDLTL2Regressor =
                L2RegressorDirect<LDLTImplementation<ScalarType>>;

            /** @brief Direct ridge regressor using QR on normal equations.
             * @tparam ScalarType Floating-point coefficient and data type.
             */
            template <std::floating_point ScalarType>
            using QRL2Regressor =
                L2RegressorDirect<QRImplementation<ScalarType>>;
        } // namespace leastsquares
    } // namespace linearmodel
} // namespace l0l2

namespace l0l2
{
    namespace linearmodel
    {
        namespace leastsquares
        {
            template <class MatrixType> class ATAPlusBetaIMatrix;
        }
    } // namespace linearmodel
} // namespace l0l2

namespace Eigen
{
    namespace internal
    {
        /** @brief Eigen sparse-expression traits for the matrix-free ridge
         * operator. */
        template <class MatrixType>
        struct traits<
            l0l2::linearmodel::leastsquares::ATAPlusBetaIMatrix<MatrixType>>
            : public traits<SparseMatrix<typename MatrixType::Scalar>>
        {
        };
    } // namespace internal
} // namespace Eigen

namespace l0l2
{
    namespace linearmodel
    {
        namespace leastsquares
        {
            /** @brief Borrowed matrix-free representation of A.transpose()*A +
             * beta*I. */
            template <class MatrixType_>
            struct ATAPlusBetaIMatrix final
                : public Eigen::EigenBase<ATAPlusBetaIMatrix<MatrixType_>>
            {
              public:
                /** @brief Underlying Eigen design matrix type. */
                using MatrixType = MatrixType_;
                /** @brief Floating-point scalar type. */
                using Scalar = MatrixType::Scalar;
                /** @brief Real-valued Eigen scalar type. */
                using RealScalar = MatrixType::RealScalar;
                /** @brief Eigen storage index type. */
                using StorageIndex = MatrixType::StorageIndex;

                /** @brief Compile-time dimensions and layout flags required by
                 * Eigen. */
                enum
                {
                    /** @brief Dynamic operator dimension. */
                    ColsAtCompileTime = Eigen::Dynamic,
                    /** @brief No fixed compile-time maximum dimension. */
                    MaxColsAtCompileTime = Eigen::Dynamic,
                    /** @brief False: the matrix-free operator is not row-major.
                     */
                    IsRowMajor = false
                };

                /** @brief Return the dimension of the square normal-equation
                 * operator.
                 * @return Number of feature columns in the borrowed design.
                 */
                auto rows() const { return m_A.get().cols(); }
                /** @brief Return the dimension of the square normal-equation
                 * operator.
                 * @return The same dimension as rows().
                 */
                auto cols() const { return rows(); }

                /** @brief Create a lazy Eigen matrix-free product expression.
                 * @param x Right-hand-side Eigen expression with one entry per
                 * feature.
                 * @return Expression referring to this operator and the
                 * right-hand side.
                 */
                template <typename Rhs_>
                auto operator*(const Eigen::MatrixBase<Rhs_> &x) const
                {
                    return Eigen::Product<ATAPlusBetaIMatrix, Rhs_,
                                          Eigen::AliasFreeProduct>(*this,
                                                                   x.derived());
                }

                /** @brief Borrow the design matrix and store the ridge
                 * coefficient.
                 * @param A Borrowed design matrix, which must outlive the
                 * matrix-free operator and its expressions.
                 * @param beta Positive squared L2 regularization coefficient.
                 */
                explicit ATAPlusBetaIMatrix(const MatrixType &A, Scalar beta)
                    : m_A{A}, m_beta{beta}
                {
                }

                /** @brief Borrowed design reference; the source must outlive
                 * the operator. */
                const std::reference_wrapper<const MatrixType> m_A;
                /** @brief Regularization coefficient of the matrix-free ridge
                 * operator. */
                const Scalar m_beta;
            };
        } // namespace leastsquares
    } // namespace linearmodel
} // namespace l0l2

// Implementation of ATAPlusBetaIMatrix * Eigen::DenseVector
// through a specialization of generic_product_impl
namespace Eigen
{
    namespace internal
    {
        /** @brief Eigen product customization for the matrix-free ridge
         * operator. */
        template <class MatrixType_, class Rhs_>
        struct generic_product_impl<
            l0l2::linearmodel::leastsquares::ATAPlusBetaIMatrix<MatrixType_>,
            Rhs_, SparseShape, DenseShape,
            GemvProduct> // GEMV stands for matrix-vector
            : generic_product_impl_base<
                  l0l2::linearmodel::leastsquares::ATAPlusBetaIMatrix<
                      MatrixType_>,
                  Rhs_,
                  generic_product_impl<l0l2::linearmodel::leastsquares::
                                           ATAPlusBetaIMatrix<MatrixType_>,
                                       Rhs_>>
        {
            /** @brief Floating-point scalar type. */
            using Scalar = typename Product<l0l2::linearmodel::leastsquares::
                                                ATAPlusBetaIMatrix<MatrixType_>,
                                            Rhs_, AliasFreeProduct>::Scalar;

            /** @brief Evaluate the matrix-free product used by the current CG
             * implementation.
             * @param dst Destination vector overwritten by the current CG
             * product specialization.
             * @param lhs Left operand of the comparison or matrix-free product.
             * @param rhs Right operand of the comparison or matrix-free
             * product.
             * @param alpha Scaling argument; this specialization currently
             * requires alpha == 1.
             * @pre alpha == 1.
             * @warning This implementation overwrites dst; general scaled
             * accumulation is not implemented.
             */
            template <class Dest_>
            static void scaleAndAddTo(Dest_ &dst,
                                      const l0l2::linearmodel::leastsquares::
                                          ATAPlusBetaIMatrix<MatrixType_> &lhs,
                                      const Rhs_ &rhs, const Scalar &alpha)
            {
                // This method should implement "dst += alpha * lhs * rhs"
                // inplace, however, for iterative solvers, alpha is always
                // equal to 1, so let's not bother about it.
                eigen_assert(alpha == static_cast<Scalar>(1) &&
                             "scaling is not implemented");
                EIGEN_ONLY_USED_FOR_DEBUG(alpha);

                const auto &A = lhs.m_A.get();

                dst = A.transpose() * (A * rhs) + lhs.m_beta * rhs;
            }
        };
    } // namespace internal
} // namespace Eigen

namespace l0l2
{
    namespace linearmodel
    {
        namespace leastsquares
        {
            /** @brief Inverse-diagonal preconditioner for the matrix-free ridge
             * operator. */
            template <class MatType_>
            class ATAPlusBetaIDiagonalPreconditioner final
                : public Eigen::DiagonalPreconditioner<
                      typename MatType_::Scalar>
            {
              public:
                /** @brief Matrix-free ridge operator type. */
                using MatType = MatType_;
                /** @brief Floating-point scalar type. */
                using Scalar = MatType::Scalar;
                /** @brief Real-valued Eigen scalar type. */
                using RealScalar =
                    MatType::RealScalar; // Eigen::NumTraits<Scalar>::Real;
                /** @brief Underlying base implementation type. */
                using Base = Eigen::DiagonalPreconditioner<Scalar>;
                using Base::m_invdiag;
                using Base::m_isInitialized;

                /** @brief Dynamic column vector type. */
                using Vector = decltype(m_invdiag);

                /** @brief Construct a preconditioner, optionally initializing
                 * it from an operator. */
                ATAPlusBetaIDiagonalPreconditioner() : Base() {}

                /** @brief Construct a preconditioner, optionally initializing
                 * it from an operator.
                 * @param mat Matrix-free ridge operator whose diagonal is to be
                 * preconditioned.
                 */
                explicit ATAPlusBetaIDiagonalPreconditioner(const MatType &mat)
                    : Base()
                {
                    compute(mat);
                }

                /** @brief Provide the no-op symbolic phase required by Eigen.
                 * @return Reference to this preconditioner.
                 */
                auto &analyzePattern(const MatType &) { return *this; }

                /** @brief Compute the inverse diagonal of A.transpose()*A +
                 * beta*I.
                 * @param mat Matrix-free ridge operator whose diagonal is to be
                 * preconditioned.
                 * @return Reference to the initialized preconditioner.
                 * @throws std::overflow_error If an inverse diagonal is
                 * nonfinite or nonpositive.
                 */
                auto &factorize(const MatType &mat)
                {
                    const auto &A = mat.m_A.get();

                    m_invdiag = (A.colwise().squaredNorm().transpose().array() +
                                 mat.m_beta)
                                    .matrix()
                                    .cwiseInverse();
                    if (!m_invdiag.allFinite() ||
                        (m_invdiag.array() <= Scalar(0)).any())
                        throw std::overflow_error(
                            "invalid ridge diagonal preconditioner");

                    m_isInitialized = true;

                    return *this;
                }

                /** @brief Initialize the ridge diagonal preconditioner.
                 * @param mat Matrix-free ridge operator whose diagonal is to be
                 * preconditioned.
                 * @return Reference to the initialized preconditioner.
                 */
                auto &compute(const MatType &mat) { return factorize(mat); }

                /** @brief Report the Eigen computation status after
                 * exception-based validation.
                 * @return Eigen::Success; initialization failures are raised as
                 * exceptions.
                 */
                Eigen::ComputationInfo info() const noexcept
                {
                    return Eigen::Success;
                }
            };

            /** @brief Uncentered matrix-free ridge solve using preconditioned
             * conjugate gradients.
             * @tparam ScalarType Floating-point coefficient and data type.
             */
            template <std::floating_point ScalarType>
            class PCGImplementation final
            {
              public:
                /** @brief Floating-point scalar type. */
                using Scalar = ScalarType;

                /** @brief Configure an uncentered matrix-free ridge solve.
                 * @param beta Positive squared L2 regularization coefficient.
                 */
                PCGImplementation(Scalar beta) : m_Beta{beta}
                {
                    detail::validateRidgeBeta(beta);
                }

                /** @brief Fit the model without an intercept.
                 * @param matData Finite design matrix with one row per sample
                 * and one column per feature.
                 * @param vectData Finite target vector with one entry per
                 * sample.
                 * @param epsilon Finite, positive relative residual tolerance
                 * for conjugate gradients.
                 * @param maxNumberOfIterations Nonzero conjugate-gradient
                 * iteration limit.
                 * @param guess Optional initial guess, validated by the wrapper
                 * but currently ignored by PCGImplementation.
                 * @param coordinateStates Empty array for unrestricted
                 * coordinates, or one state per feature. Validated by wrappers
                 * but not enforced by the current ridge implementations.
                 * @return Owned uncentered regression result.
                 * @pre Inputs have been dimension-checked and validated by the
                 * public ridge wrapper.
                 */
                Solution<Scalar>
                fitNoIntercept(const Matrix<Scalar> &matData,
                               const Vector<Scalar> &vectData, Scalar epsilon,
                               unsigned int maxNumberOfIterations,
                               const Solution<Scalar> &guess,
                               const CoordinateStates &coordinateStates) const;

              private:
                /** @brief Squared L2 regularization coefficient. */
                const Scalar m_Beta;
            };

            template <std::floating_point ScalarType>
            Solution<typename PCGImplementation<ScalarType>::Scalar>
            PCGImplementation<ScalarType>::fitNoIntercept(
                const Matrix<Scalar> &matData, const Vector<Scalar> &vectData,
                Scalar epsilon, unsigned int maxNumberOfIterations,
                [[maybe_unused]] const Solution<Scalar> &guess,
                [[maybe_unused]] const CoordinateStates &coordinateStates) const
            {
                using Matrix = Matrix<Scalar>;
                using Vector = Vector<Scalar>;

                using ATAPlusBetaIMatrix = ATAPlusBetaIMatrix<Matrix>;

                const ATAPlusBetaIMatrix aTAPlusBetaI{matData, m_Beta};

                Eigen::ConjugateGradient<
                    ATAPlusBetaIMatrix, Eigen::Lower | Eigen::Upper,
                    ATAPlusBetaIDiagonalPreconditioner<ATAPlusBetaIMatrix>>
                    solver;

                solver.setTolerance(epsilon);
                solver.setMaxIterations(maxNumberOfIterations);

                solver.compute(aTAPlusBetaI);

                if (solver.info() != Eigen::Success)
                    throw std::runtime_error("ridge PCG initialization failed");
                const Vector rhs = matData.transpose() * vectData;
                if (!rhs.allFinite())
                    throw std::overflow_error(
                        "nonfinite ridge right-hand side");
                Vector x = solver.solve(rhs);
                // A finite approximation is a valid coordinate descent seed.
                // Match coordinate descent's iteration-limit policy.
                if (solver.info() == Eigen::NumericalIssue ||
                    solver.info() == Eigen::InvalidInput || !x.allFinite() ||
                    !std::isfinite(solver.error()))
                    throw std::runtime_error("ridge PCG numerical failure");
                return Solution<Scalar>(std::move(x));
            }

            /** @brief Matrix-free ridge regressor using preconditioned
             * conjugate gradients.
             * @tparam ScalarType Floating-point coefficient and data type.
             */
            template <std::floating_point ScalarType>
            using PCGL2Regressor =
                L2RegressorIterative<PCGImplementation<ScalarType>>;
        } // namespace leastsquares
    } // namespace linearmodel
} // namespace l0l2
