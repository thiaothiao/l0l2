/**
 * @file
 * @brief Fixed-weight BCR projection geometry and coordinate descent regressor.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <stdexcept>
#include <utility>

#include <l0l2/leastsquares/cycliccoordinatedescent/directq.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/generic.hpp>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Fixed-weight biconjugate relaxation coordinate updates.
     * @details Uses q_j=w_j*d_j and kappa_j=beta+q_j, with d_j computed
     * by rank-revealing projection onto the other feature columns. The penalty
     * is 2*delta*sqrt(beta*kappa_j)*abs(t)-q_j*t*t inside
     * tau_j=delta*sqrt(beta/kappa_j), and beta*(t*t+delta*delta) outside.
     * @see technicalreports/weighted_biconjugate_relaxation_results.pdf
     * @tparam ScalarType Floating-point coefficient and data type.
     */
    template <std::floating_point ScalarType>
    class WeightedBCRGeometry final : public ImplementationBase<ScalarType>
    {
      public:
        /** @brief Underlying base implementation type. */
        using Base = ImplementationBase<ScalarType>;
        /** @brief Floating-point scalar type. */
        using typename Base::Scalar;

        /** @brief Owned, immutable parameters; weights lie on the simplex.
         * @details Construction copies lvalue weights and moves rvalue weights.
         * beta must be positive; delta must be nonnegative.
         * @throws std::invalid_argument On invalid weights or scalar
         * parameters.
         */
        struct Param final
        {
            /** @brief Construct validated weighted BCR parameters with owned
             * simplex weights.
             * @param weightsInput Owned nonempty vector of finite, nonnegative
             * weights summing to one.
             * @param deltaInput Finite, nonnegative BCR threshold.
             * @param betaInput Finite, strictly positive squared L2 penalty
             * coefficient.
             * @param hasInterceptInput Whether the model includes an
             * unpenalized intercept.
             * @param strategyInput Initialization or path traversal strategy.
             * @param toleranceInput Finite, positive stopping tolerance for
             * coordinate changes.
             * @param maximumNumberOfIterationsInput Nonzero limit on solver
             * iterations.
             * @param innerEpsilonInput Finite, positive tolerance for ridge
             * initialization.
             * @param innerMaximumNumberOfIterationsInput Nonzero iteration
             * limit for ridge initialization.
             * @param recordHistoryInput Retain initial and completed-sweep
             * objectives.
             * @param allowChangedModelWarmStartInput Reuse a same-data primal
             * seed after a penalty change.
             */
            Param(Vector<Scalar> weightsInput, Scalar deltaInput = Scalar(0),
                  Scalar betaInput = Scalar(1), bool hasInterceptInput = false,
                  Strategy strategyInput = Strategy::SequentialFromZeroSolution,
                  Scalar toleranceInput = Scalar(1e-4),
                  unsigned int maximumNumberOfIterationsInput = 10000U,
                  Scalar innerEpsilonInput = Scalar(1e-6),
                  unsigned int innerMaximumNumberOfIterationsInput = 100000U,
                  bool recordHistoryInput = false,
                  bool allowChangedModelWarmStartInput = false)
                : weights{std::move(weightsInput)}, delta{deltaInput},
                  beta{betaInput}, hasIntercept{hasInterceptInput},
                  strategy{strategyInput}, tolerance{toleranceInput},
                  maximumNumberOfIterations{maximumNumberOfIterationsInput},
                  innerEpsilon{innerEpsilonInput},
                  innerMaximumNumberOfIterations{
                      innerMaximumNumberOfIterationsInput},
                  recordHistory{recordHistoryInput},
                  allowChangedModelWarmStart{allowChangedModelWarmStartInput}
            {
                detail::validateControls(
                    tolerance, maximumNumberOfIterations, innerEpsilon,
                    innerMaximumNumberOfIterations, strategy);
                if (!weights.size() || !weights.allFinite() ||
                    (weights.array() < Scalar(0)).any() ||
                    std::abs(weights.sum() - Scalar(1)) >
                        Scalar(100) * std::numeric_limits<Scalar>::epsilon() ||
                    !std::isfinite(delta) || delta < Scalar(0) ||
                    !std::isfinite(beta) || beta <= Scalar(0) ||
                    !std::isfinite(tolerance) || tolerance <= Scalar(0) ||
                    !std::isfinite(innerEpsilon) || innerEpsilon <= Scalar(0) ||
                    !maximumNumberOfIterations ||
                    !innerMaximumNumberOfIterations)
                    throw std::invalid_argument(
                        "invalid fixed-weight BCR parameters");
            }

            /** @brief Owned, validated simplex weights, one per feature. */
            const Vector<Scalar> weights;
            /** @brief Configured BCR threshold, or solver-specific path
             * threshold. */
            const Scalar delta;
            /** @brief Positive squared L2 regularization coefficient. */
            const Scalar beta;
            /** @brief Whether an unpenalized intercept is fitted. */
            const bool hasIntercept;
            /** @brief Selected initialization or path traversal strategy. */
            const Strategy strategy;
            /** @brief Absolute/normalized global KKT stopping tolerance. */
            const Scalar tolerance;
            /** @brief Maximum permitted outer solver iterations. */
            const unsigned int maximumNumberOfIterations;
            /** @brief Tolerance for iterative ridge initialization. */
            const Scalar innerEpsilon;
            /** @brief Iteration limit for ridge initialization. */
            const unsigned int innerMaximumNumberOfIterations;
            const bool recordHistory; ///< Record completed-iterate objectives.
            const bool
                allowChangedModelWarmStart; ///< Permit a same-data primal seed
                                            ///< after penalty changes.
        };

        /** @brief Store validated weights and penalty controls for preparation.
         * @param paramInput Validated parameters copied into this
         * implementation.
         */
        explicit WeightedBCRGeometry(const Param &paramInput)
            : param{paramInput}
        {
        }
        using Base::stepIntercept;

        /** @brief Prepare per-coordinate curvature and threshold buffers.
         * @details Borrows the design unless intercept centering is needed.
         * Projection workspaces are reused across columns; zero-weight columns
         * need no projection. Rank-deficient and wide designs are supported.
         * @param matData Design matrix, samples by features.
         * @param vectData Target vector, unused by this preparation.
         */
        void prepare(const Matrix<Scalar> &matData,
                     const Vector<Scalar> &vectData)
        {
            if (matData.cols() != param.weights.size() || !matData.rows() ||
                !matData.allFinite())
                throw std::invalid_argument("invalid weighted BCR design");
            Matrix<Scalar> centered;
            if (param.hasIntercept)
                centered = matData.rowwise() - matData.colwise().mean();
            const Matrix<Scalar> &a = param.hasIntercept ? centered : matData;
            const Index n = a.cols();
            q.resize(n);
            const Scalar rankTolerance =
                Scalar(10) * std::numeric_limits<Scalar>::epsilon() *
                Scalar(std::max(a.rows(), a.cols()));
            Matrix<Scalar> others(a.rows(), n - 1);
            Vector<Scalar> residual(a.rows()), projectionCoefficients(n - 1);
            Eigen::ColPivHouseholderQR<Matrix<Scalar>> qr;
            for (Index j = 0; j < n; ++j)
            {
                residual = a.col(j);
                if (n > 1 && param.weights[j] > Scalar(0))
                {
                    if (j)
                        others.leftCols(j) = a.leftCols(j);
                    if (j + 1 < n)
                        others.rightCols(n - j - 1) = a.rightCols(n - j - 1);
                    qr.compute(others);
                    qr.setThreshold(rankTolerance);
                    // The rank-zero span is {0}; Eigen's zero-pivot solve can
                    // produce nonfinite coefficients instead of a zero
                    // projection.
                    if (qr.rank() > 0)
                    {
                        projectionCoefficients = qr.solve(a.col(j));
                        residual.noalias() -= others * projectionCoefficients;
                    }
                }
                const Scalar z = a.col(j).squaredNorm();
                Scalar d = residual.squaredNorm();
                if (std::sqrt(d) <= rankTolerance * std::sqrt(z))
                    d = Scalar(0);
                d = std::clamp(d, Scalar(0), z);
                q[j] = param.weights[j] * d;
            }
            Vector<Scalar> geometryTargets =
                vectData.size()
                    ? vectData
                    : Vector<Scalar>(Vector<Scalar>::Zero(a.rows()));
            if (param.hasIntercept)
                geometryTargets.array() -= geometryTargets.mean();
            coefficients =
                makeCurvatureCoefficients(a, geometryTargets, q, param.beta);
            kappa = coefficients.kappa;
            threshold = param.delta * coefficients.a;
            tau = param.delta * coefficients.h;
            if (!q.allFinite() || !kappa.allFinite() ||
                !threshold.allFinite() || !tau.allFinite())
                throw std::overflow_error("nonfinite weighted BCR curvatures");
        }

        /** @brief Minimize the penalized scalar coordinate subproblem.
         * @param zJ Squared norm of feature column j; must be positive for
         * scalar updates.
         * @param uJ Partial-residual correlation a_j.transpose()*R + zJ*x_j.
         * @param j Zero-based feature index; unused by implementations with
         * uniform penalties.
         * @return Updated coefficient for feature j.
         */
        Scalar stepJ(Scalar zJ, Scalar uJ, Index j) const
        {
            ExactCurvatureScalarSolver<Scalar> solver;
            const CurvatureCoordinate<Scalar> coordinate{
                zJ,         uJ,   Scalar(0),         param.beta,
                Scalar(0),  q[j], coefficients.a[j], coefficients.h[j],
                param.delta};
            const auto update = solver.solve(coordinate, ZeroCurvatureTie{});
            if (!update.valid)
                throw std::runtime_error(
                    "invalid weighted BCR scalar curvature");
            return update.value;
        }

        /** @brief Compute the alternate update for a coordinate on the nonzero
         * branch.
         * @param zJ Squared norm of feature column j; must be positive for
         * scalar updates.
         * @param uJ Partial-residual correlation a_j.transpose()*R + zJ*x_j.
         * @param j Zero-based feature index; unused by implementations with
         * uniform penalties.
         * @return Ridge coordinate update for BCR; zero for the unsupported
         * Lasso/Elastic Net constrained branch.
         */
        Scalar otherJ(Scalar zJ, Scalar uJ, [[maybe_unused]] Index j) const
        {
            return uJ / (zJ + param.beta);
        }

        /** @brief Compute the model-specific normalized optimality certificate.
         * @param a Finite sample-by-feature design matrix.
         * @param b Finite target vector with one entry per sample.
         * @param states Must be empty; weighted BCR does not support coordinate
         * constraints.
         * @param solution Coefficient vector, intercept, and available
         * diagnostics to inspect.
         * @return Nonnegative normalized certificate; see the implementation
         * for its normalization.
         * @throws std::runtime_error If an objective, result, or certificate is
         * nonfinite.
         */
        Scalar computeDualityGap(const Matrix<Scalar> &a,
                                 const Vector<Scalar> &b,
                                 const CoordinateStates &states,
                                 const Solution<Scalar> &solution) const
        {
            const auto evaluation = evaluateCurvature(
                a, b, coefficients, solution, param.beta, Scalar(0),
                param.hasIntercept,
                Scalar(64) * std::numeric_limits<Scalar>::epsilon(), states);
            return evaluation.fenchelGap /
                   std::max(Scalar(1), std::abs(evaluation.relaxationPrimal));
        }

        /** @brief Owned immutable implementation parameters. */
        const Param param;
        /** @brief Shared direct-q coefficients and matrix-domain evidence. */
        PathCoefficients<Scalar> coefficients;
        /** @brief Per-feature projected curvature w_j*d_j. */
        Vector<Scalar> q;
        /** @brief Per-feature curvature beta+q_j. */
        Vector<Scalar> kappa;
        /** @brief Per-feature soft threshold delta*sqrt(beta*kappa_j). */
        Vector<Scalar> threshold;
        /** @brief Per-feature penalty transition delta*sqrt(beta/kappa_j). */
        Vector<Scalar> tau;
    };

    /** @brief Detailed fixed-weight model using the existing direct-q worker.
     * @tparam ScalarType Floating-point type.
     */
    template <std::floating_point ScalarType>
    class WeightedBCRImplementation final
        : public ImplementationBase<ScalarType>
    {
      public:
        using Scalar = ScalarType; ///< Floating-point type.
        static constexpr PartitionCapability partitionCapability =
            PartitionCapability::PaidSupport; ///< Paid-support partitions are
                                              ///< supported.
        using Geometry =
            WeightedBCRGeometry<Scalar>; ///< Explicit projected-curvature
                                         ///< workspace.
        using Param =
            typename Geometry::Param; ///< Existing immutable weighted controls.
        using Direct = DirectQWeightedBCRImplementation<
            Scalar, ZeroCurvatureTie>; ///< Shared point worker.
        using Result =
            typename Direct::Result; ///< Detailed curvature diagnostics.
        using Status = typename Direct::Status; ///< Detailed stopping status.
        /** @brief Fixed projected model and immutable worker geometry. */
        struct Prepared
        {
            Direct model; ///< Immutable direct-q model.
            typename Direct::Prepared
                geometry; ///< Centered data and coefficient identities.
        };
        /** @brief Own the validated weighted configuration.
         * @param options Existing weighted controls.
         */
        explicit WeightedBCRImplementation(const Param &options)
            : param(options)
        {
        }
        /** @brief Compute projected curvature once, then prepare the direct-q
         * model.
         * @param data Original finite design.
         * @param targets Original finite targets.
         * @param states Original-index paid-support partition, empty at the
         * root.
         * @return Fixed coefficients/geometry shared by independent start
         * workers.
         */
        Prepared prepare(const Matrix<Scalar> &data,
                         const Vector<Scalar> &targets,
                         const CoordinateStates &states = {}) const
        {
            const CoordinatePartition partition(states, data.cols());
            if (param.weights.size() != data.cols())
                throw std::invalid_argument(
                    "weighted partition dimension mismatch");
            typename Direct::Param options;
            if (!partition.undecided.empty())
            {
                Geometry projection(param);
                projection.prepare(data, targets);
                options.q = projection.q;
            }
            options.delta = param.delta;
            options.beta = param.beta;
            options.withIntercept = param.hasIntercept;
            options.strategy = param.strategy;
            options.absoluteTolerance = options.relativeTolerance =
                param.tolerance;
            options.maximumSweeps = param.maximumNumberOfIterations;
            options.recordHistory = param.recordHistory;
            options.allowChangedModelWarmStart =
                param.allowChangedModelWarmStart;
            Direct model(std::move(options));
            auto geometry = model.prepare(data, targets, states);
            return {std::move(model), std::move(geometry)};
        }
        /** @brief Report the configured independent-start strategy.
         * @return Zero, ridge or parallel initialization.
         */
        Strategy initializationStrategy() const { return param.strategy; }
        /** @brief Delegate analytic endpoint detection to the fixed model.
         * @param prepared Fixed projected model.
         * @return True at an analytic ridge-only endpoint.
         */
        bool requiresRidge(const Prepared &prepared) const
        {
            return prepared.model.requiresRidge(prepared.geometry);
        }
        /** @brief Delegate worker-local residual solving to direct-q CCD.
         * @param prepared Fixed projected model and geometry.
         * @param data Original finite design.
         * @param targets Original finite targets.
         * @param ridge Select ridge initialization.
         * @param warm Optional previous detailed result.
         * @param initial Optional explicit primal seed.
         * @return Detailed actual worker result.
         */
        Result run(const Prepared &prepared, const Matrix<Scalar> &data,
                   const Vector<Scalar> &targets, bool ridge,
                   const Result *warm, const Vector<Scalar> *initial) const
        {
            return prepared.model.run(prepared.geometry, data, targets, ridge,
                                      warm, initial);
        }
        /** @brief Select usable/converged results before comparing residuals.
         * @param candidate Candidate worker result.
         * @param current Current worker result.
         * @return True if candidate should replace current.
         */
        bool prefer(const Result &candidate, const Result &current) const
        {
            return detail::preferCoordinateResult(candidate, current);
        }
        const Param param; ///< Owned immutable configuration.
    };

    /** @brief Cyclic coordinate descent for the fixed-weight BCR problem.
     * @details Uses the Param/fit/Solution interface of the other regressors.
     * Inputs are borrowed during fit and must not be modified concurrently.
     * Parallel strategy compares two initializations, with independent
     * workspaces. Concurrent fits require separate regressor instances.
     * @tparam ScalarType Floating-point coefficient and data type.
     */
    template <std::floating_point ScalarType>
    class WeightedBCRRegressor final
        : public CyclicCoordinateDescentDetails<
              WeightedBCRImplementation<ScalarType>>
    {
      public:
        /** @brief Concrete numerical implementation type. */
        using Implementation = WeightedBCRImplementation<ScalarType>;
        static constexpr PartitionCapability partitionCapability =
            Implementation::partitionCapability; ///< Paid-support capability.
        /** @brief Underlying base implementation type. */
        using Base = CyclicCoordinateDescentDetails<Implementation>;
        /** @brief Floating-point scalar type. */
        using Scalar = ScalarType;
        /** @brief Configuration type accepted by this solver. */
        using Param = typename Implementation::Param;
        using Result = typename Implementation::Result; ///< Detailed curvature
                                                        ///< point result.
        using Status =
            typename Implementation::Status; ///< Detailed stopping status.
        /** @brief Canonical direct-q CCD type, with closest-to-current flat
         * ties. */
        using DirectQ = DirectQWeightedBCRRegressor<Scalar>;
        /** @brief Construct the direct-q solver through the existing weighted
         * CCD family.
         * @param options Direct curvature and point-solve controls.
         * @return Independent fixed-q solver with detailed KKT/certificate
         * results.
         */
        static DirectQ fromCurvature(typename DirectQ::Param options)
        {
            return DirectQ(std::move(options));
        }
        /** @brief Construct WeightedBCRRegressor with owned configuration or
         * result storage.
         * @param param Solver parameters copied into the constructed object.
         */
        explicit WeightedBCRRegressor(const Param &param) : Base{param} {}

        /** @brief Fit coefficients and an optional unpenalized intercept.
         * @param a Finite, nonempty design matrix with one column per weight.
         * @param b Finite target vector with one entry per row of a.
         * @return Coefficients, intercept, delta, loss gradient, and normalized
         * Fenchel gap. The gap is divided by max(1, abs(primal objective)).
         * @throws std::invalid_argument On invalid dimensions or nonfinite
         * data.
         */
        Solution<Scalar> fit(const Matrix<Scalar> &a,
                             const Vector<Scalar> &b) const
        {
            return Base::fit(a, b, {});
        }
        /** @brief Solve with explicit KKT, objective, work and warm-start
         * diagnostics.
         * @param data Original finite design.
         * @param targets Original finite targets.
         * @param warm Optional previous weighted point result.
         * @param initial Optional explicit primal seed.
         * @param states Original-index paid-support partition, empty at the
         * root.
         * @return Selected detailed worker result, including failure/work
         * statuses.
         */
        Result solve(const Matrix<Scalar> &data, const Vector<Scalar> &targets,
                     const Result *warm = nullptr,
                     const Vector<Scalar> *initial = nullptr,
                     const CoordinateStates &states = {}) const
        {
            return Base::solve(data, targets, warm, initial, states);
        }
    };
} // namespace l0l2::linearmodel::leastsquares
