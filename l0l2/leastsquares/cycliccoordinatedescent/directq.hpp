/** @file
 * @brief Direct-q weighted BCR coordinate descent with static
 * scalar/tie/cache/stopping policies.
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <l0l2/leastsquares/curvature.hpp>
#include <l0l2/leastsquares/curvaturepartitions.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/generic.hpp>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Flat scalar interval: preserve the closest feasible current
     * value. */
    struct ClosestCurvatureTie
    {
        static constexpr const char *name =
            "closest-to-current"; ///< Reported policy identifier.
        /** @brief Select an aligned magnitude on a flat interval.
         * @param sign Correlation sign.
         * @param current Current signed coordinate.
         * @param threshold Maximum aligned magnitude.
         * @return Closest aligned signed minimizer.
         * @tparam Scalar Floating-point data type.
         */
        template <std::floating_point Scalar>
        Scalar select(Scalar sign, Scalar current, Scalar threshold) const
        {
            return sign * std::clamp(sign * current, Scalar(0), threshold);
        }
    };
    /** @brief Flat scalar interval: prefer zero. */
    struct ZeroCurvatureTie
    {
        static constexpr const char *name =
            "zero"; ///< Reported policy identifier.
        /** @brief Select the zero minimizer.
         * @param sign Correlation sign, unused.
         * @param current Current coordinate, unused.
         * @param threshold Flat interval endpoint, unused.
         * @return Zero.
         * @tparam Scalar Floating-point data type.
         */
        template <std::floating_point Scalar>
        Scalar select([[maybe_unused]] Scalar sign,
                      [[maybe_unused]] Scalar current,
                      [[maybe_unused]] Scalar threshold) const
        {
            return 0;
        }
    };
    /** @brief Flat scalar interval: prefer its threshold endpoint. */
    struct ThresholdCurvatureTie
    {
        static constexpr const char *name =
            "threshold"; ///< Reported policy identifier.
        /** @brief Select the aligned threshold endpoint.
         * @param sign Correlation sign.
         * @param current Current coordinate, unused.
         * @param threshold Flat interval endpoint.
         * @return Signed threshold.
         * @tparam Scalar Floating-point data type.
         */
        template <std::floating_point Scalar>
        Scalar select(Scalar sign, [[maybe_unused]] Scalar current,
                      Scalar threshold) const
        {
            return sign * threshold;
        }
    };
    /** @brief Flat scalar interval: prefer its midpoint. */
    struct MidpointCurvatureTie
    {
        static constexpr const char *name =
            "midpoint"; ///< Reported policy identifier.
        /** @brief Select the aligned interval midpoint.
         * @param sign Correlation sign.
         * @param current Current coordinate, unused.
         * @param threshold Flat interval endpoint.
         * @return Half the signed threshold.
         * @tparam Scalar Floating-point data type.
         */
        template <std::floating_point Scalar>
        Scalar select(Scalar sign, [[maybe_unused]] Scalar current,
                      Scalar threshold) const
        {
            return sign * threshold / Scalar(2);
        }
    };
    /** @brief Static scalar tie-policy contract.
     * @tparam Tie Flat-interval selection implementation.
     * @tparam Scalar Floating-point data type.
     */
    template <class Tie, class Scalar>
    concept CurvatureTie = requires(const Tie &tie, Scalar value) {
        { tie.select(value, value, value) } -> std::convertible_to<Scalar>;
        { Tie::name } -> std::convertible_to<const char *>;
    };

    /** @brief One scalar coordinate subproblem.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct CurvatureCoordinate
    {
        Scalar diagonal = 0;    ///< Squared feature norm.
        Scalar correlation = 0; ///< Current partial residual correlation.
        Scalar current = 0;     ///< Old coordinate, retained as a candidate.
        Scalar beta = 1;        ///< Construction ridge.
        Scalar extraRidge = 0;  ///< Fixed additional ridge.
        Scalar q = 0;           ///< Fixed inner curvature.
        Scalar a = 1;           ///< Linear coefficient.
        Scalar h = 1;           ///< Threshold scale.
        Scalar delta = 0;       ///< Requested threshold.
        Scalar kappa = std::numeric_limits<
            Scalar>::quiet_NaN(); ///< Explicit canonical curvature; NaN retains
                                  ///< the legacy beta+q adapter.
    };
    /** @brief Scalar update and numerical diagnostics.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct CurvatureScalarUpdate
    {
        Scalar value = 0; ///< Selected coordinate minimizer.
        bool valid =
            true; ///< False for an inadmissible or nonfinite scalar problem.
        bool approximationUsed = false; ///< Extended-precision fallback or
                                        ///< numerical objective safeguard used.
    };
    /** @brief Exact branch formulas with extended-precision candidate
     * safeguards.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct ExactCurvatureScalarSolver
    {
        /** @brief Minimize the scalar piecewise objective, honoring exact flat
         * intervals.
         * @param in Scalar problem data.
         * @param tie Static flat-interval selection policy.
         * @return Coordinate update or an invalid-curvature diagnostic.
         * @tparam Tie Static tie policy.
         */
        template <class Tie>
            requires CurvatureTie<Tie, Scalar>
        CurvatureScalarUpdate<Scalar>
        solve(const CurvatureCoordinate<Scalar> &in, const Tie &tie) const
        {
            const Scalar k = std::isnan(in.kappa) ? in.beta + in.q : in.kappa;
            const Scalar K = in.diagonal + in.beta + in.extraRidge;
            CurvatureScalarUpdate<Scalar> out;
            if (k < 0 || !std::isfinite(k) || !std::isfinite(K) || K <= 0)
            {
                out.valid = false;
                return out;
            }
            if (k == 0 || in.delta == 0)
            {
                out.value = in.correlation / K;
                out.valid = std::isfinite(out.value);
                return out;
            }
            const Scalar D = in.diagonal + in.extraRidge + (in.beta - k);
            const Scalar rootRho = std::sqrt(in.beta) * in.delta,
                         rootK = std::sqrt(k);
            const bool unboundedThreshold =
                rootRho > std::numeric_limits<Scalar>::max() * rootK;
            const Scalar T = unboundedThreshold ? Scalar(0) : rootRho / rootK,
                         lambda = rootRho * rootK, r = std::abs(in.correlation),
                         sign = Utils<Scalar>::sign(in.correlation);
            const Scalar tol = Scalar(64) *
                               std::numeric_limits<Scalar>::epsilon() *
                               (in.diagonal + in.extraRidge + std::abs(in.q));
            if (!std::isfinite(D) || !std::isfinite(K) || !std::isfinite(r) ||
                !std::isfinite(T) || !std::isfinite(lambda) ||
                !std::isfinite(in.current) || K <= 0 || D < -tol || T < 0)
            {
                out.valid = false;
                return out;
            }
            if (T == 0 && !unboundedThreshold)
            {
                out.value = in.correlation / K;
                return out;
            }
            if (D == 0 && r == lambda)
            {
                out.value = tie.select(sign, in.current, T);
                return out;
            }
            if (r <= lambda)
                out.value = 0;
            else if (D > 0 && (unboundedThreshold || r < K * T))
                out.value = sign * (r - lambda) / D;
            else
                out.value = in.correlation / K;
            auto objective = [&](Scalar value) {
                const long double x = value, u = std::abs(x),
                                  z = in.correlation;
                if (unboundedThreshold || u <= static_cast<long double>(T))
                    return static_cast<long double>(D) * x * x - 2 * z * x +
                           2 * static_cast<long double>(lambda) * u;
                return static_cast<long double>(K) * x * x - 2 * z * x +
                       static_cast<long double>(in.beta) * in.delta * in.delta;
            };
            auto difference = [&](Scalar value, Scalar baseline) {
                const long double v = value, b = baseline;
                const bool innerV = unboundedThreshold || std::abs(v) <= T,
                           innerB = unboundedThreshold || std::abs(b) <= T;
                const bool sameSign = (v >= 0 && b >= 0) || (v <= 0 && b <= 0);
                if (innerV == innerB && sameSign)
                {
                    long double linear = in.correlation;
                    if (innerV)
                        linear -= static_cast<long double>(lambda) *
                                  ((v < 0 || b < 0) ? -1 : 1);
                    return (v - b) * ((innerV ? static_cast<long double>(D)
                                              : static_cast<long double>(K)) *
                                          (v + b) -
                                      2 * linear);
                }
                return objective(value) - objective(baseline);
            };
            if (D < tol || !std::isfinite(out.value) ||
                difference(out.value, in.current) > 0)
            {
                out.approximationUsed = true;
                out.value = in.current;
                auto consider = [&](Scalar value) {
                    if (!std::isfinite(value))
                        return;
                    if (difference(value, out.value) < 0)
                    {
                        out.value = value;
                    }
                };
                consider(0);
                if (!unboundedThreshold)
                {
                    consider(T);
                    consider(-T);
                }
                const Scalar large = in.correlation / K;
                if (!unboundedThreshold && std::abs(large) >= T)
                    consider(large);
                if (D > 0 && r >= lambda)
                {
                    const Scalar small =
                        sign *
                        Scalar((static_cast<long double>(r) - lambda) / D);
                    if (unboundedThreshold || std::abs(small) <= T)
                        consider(small);
                }
            }
            out.valid = std::isfinite(out.value);
            return out;
        }
    };
    /** @brief Static scalar-solver contract.
     * @tparam Solver Scalar minimizer implementation.
     * @tparam Tie Flat-interval policy.
     * @tparam Scalar Floating-point data type.
     */
    template <class Solver, class Tie, class Scalar>
    concept CurvatureScalarSolver =
        CurvatureTie<Tie, Scalar> &&
        requires(const Solver &solver, const CurvatureCoordinate<Scalar> &in,
                 const Tie &tie) {
            {
                solver.solve(in, tie)
            } -> std::same_as<CurvatureScalarUpdate<Scalar>>;
        };

    /** @brief Worker-owned Gauss-Seidel residual cache.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct CurvatureResidualCache
    {
        Vector<Scalar> residual; ///< Maintained Ax-b residual.
        Vector<Scalar> diagonal; ///< Cached feature squared norms.
        /** @brief Initialize a fresh model residual.
         * @param A Design.
         * @param b Targets.
         * @param x Current coefficients.
         */
        void reset(const Matrix<Scalar> &A, const Vector<Scalar> &b,
                   const Vector<Scalar> &x)
        {
            residual = A * x - b;
            diagonal = A.colwise().squaredNorm().transpose();
        }
        /** @brief Compute a partial correlation from latest cyclic values.
         * @param A Design.
         * @param i Coordinate index.
         * @param current Old coefficient.
         * @return Current scalar partial correlation.
         */
        Scalar partial(const Matrix<Scalar> &A, Index i, Scalar current) const
        {
            return diagonal[i] * current - A.col(i).dot(residual);
        }
        /** @brief Apply one sequential coordinate change.
         * @param A Design.
         * @param i Changed coordinate.
         * @param change New minus old coefficient.
         */
        void apply(const Matrix<Scalar> &A, Index i, Scalar change)
        {
            residual.noalias() += A.col(i) * change;
        }
        /** @brief Check accumulated residual drift against a fresh product.
         * @param A Design.
         * @param b Targets.
         * @param x Current coefficients.
         * @return True when material drift required refreshing the cache.
         */
        bool refresh(const Matrix<Scalar> &A, const Vector<Scalar> &b,
                     const Vector<Scalar> &x)
        {
            Vector<Scalar> fresh = A * x - b;
            if ((fresh - residual).stableNorm() >
                Scalar(64) * std::numeric_limits<Scalar>::epsilon() *
                    (1 + fresh.stableNorm()))
            {
                residual = std::move(fresh);
                return true;
            }
            return false;
        }
    };
    /** @brief Static residual-cache contract.
     * @tparam Cache Worker-local cache implementation.
     * @tparam Scalar Floating-point data type.
     */
    template <class Cache, class Scalar>
    concept CurvatureCache =
        requires(Cache &cache, const Cache &immutable, const Matrix<Scalar> &A,
                 const Vector<Scalar> &b, const Vector<Scalar> &x, Index i,
                 Scalar value) {
            cache.reset(A, b, x);
            { immutable.partial(A, i, value) } -> std::convertible_to<Scalar>;
            cache.apply(A, i, value);
            { cache.refresh(A, b, x) } -> std::same_as<bool>;
            { immutable.diagonal[i] } -> std::convertible_to<Scalar>;
        };
    /** @brief Global stationarity stopping rule; objective decrease alone is
     * insufficient. */
    struct CurvatureKKTStopping
    {
        /** @brief Test absolute or normalized global KKT accuracy.
         * @param evaluation Shared model residuals.
         * @param absolute Absolute stationarity tolerance.
         * @param relative Relative stationarity tolerance.
         * @return True only when the global KKT test passes.
         * @tparam Scalar Floating-point data type.
         */
        template <std::floating_point Scalar>
        bool converged(const CurvatureEvaluation<Scalar> &evaluation,
                       Scalar absolute, Scalar relative) const
        {
            const bool kkt = evaluation.kktResidual <= absolute ||
                             evaluation.normalizedKkt <= relative;
            return kkt &&
                   evaluation.nearZeroFenchelGap <=
                       absolute +
                           relative *
                               std::max(Scalar(1),
                                        std::abs(evaluation.relaxationPrimal));
        }
    };
    /** @brief Static stopping-policy contract.
     * @tparam Stop Global stopping implementation.
     * @tparam Scalar Floating-point data type.
     */
    template <class Stop, class Scalar>
    concept CurvatureStopping =
        requires(const Stop &stop,
                 const CurvatureEvaluation<Scalar> &evaluation, Scalar value) {
            { stop.converged(evaluation, value, value) } -> std::same_as<bool>;
        };

    /** @brief Direct-q coordinate model and detailed CCD worker; legacy
     * weights adapt into the same fixed coefficients.
     * @tparam ScalarType Floating-point data type.
     * @tparam Tie Static flat-interval policy.
     * @tparam Solver Static scalar minimization policy.
     * @tparam Cache Worker-owned residual policy.
     * @tparam Stop Global KKT stopping policy.
     * @tparam Validator Static matrix-domain validation policy.
     * @tparam KappaValidation Canonical curvature-domain validation policy.
     */
    template <std::floating_point ScalarType, class Tie = ClosestCurvatureTie,
              class Solver = ExactCurvatureScalarSolver<ScalarType>,
              class Cache = CurvatureResidualCache<ScalarType>,
              class Stop = CurvatureKKTStopping,
              class Validator = DenseCurvatureValidator<ScalarType>,
              class KappaValidation = DenseKappaValidator<ScalarType>>
        requires CurvatureScalarSolver<Solver, Tie, ScalarType> &&
                 CurvatureCache<Cache, ScalarType> &&
                 CurvatureStopping<Stop, ScalarType> &&
                 CurvatureValidator<Validator, ScalarType> &&
                 KappaValidator<KappaValidation, ScalarType>
    class DirectQWeightedBCRImplementation final
        : public ImplementationBase<ScalarType>
    {
      public:
        /** @brief Shared implementation base. */
        using Base = ImplementationBase<ScalarType>;
        /** @brief Floating-point coefficient type. */
        using typename Base::Scalar;
        static constexpr PartitionCapability partitionCapability =
            PartitionCapability::PaidSupport; ///< Paid-support states are
                                              ///< supported.
        /** @brief Flat-interval minimizer policy type. */
        using TiePolicy = Tie;
        /** @brief Coordinate minimization policy type. */
        using ScalarSolverPolicy = Solver;
        /** @brief Worker-local residual cache policy type. */
        using CachePolicy = Cache;
        /** @brief Global optimality stopping policy type. */
        using StoppingPolicy = Stop;
        /** @brief Direct-q domain validation policy type. */
        using ValidationPolicy = Validator;
        /** @brief Canonical coefficient validation policy type. */
        using CanonicalValidationPolicy = KappaValidation;
        /** @brief Converged, bounded-work and numerical point-solve outcomes.
         */
        enum class Status
        {
            Converged,  ///< Absolute/relative global KKT criterion passed.
            SweepLimit, ///< Cyclic sweep cap reached before convergence.
            Stagnated, ///< Repeated negligible coordinate motion without global
                       ///< KKT convergence.
            NumericalFailure ///< Nonfinite arithmetic or invalid scalar
                             ///< curvature.
        };
        /** @brief Owned fixed-model controls, checked before a solve. */
        struct Param
        {
            Vector<Scalar> q;      ///< Actual direct curvature vector.
            Scalar delta = 0;      ///< Nonnegative coefficient threshold.
            Scalar beta = 1;       ///< Positive construction ridge.
            Scalar extraRidge = 0; ///< Additional fixed ridge.
            bool withIntercept =
                false; ///< Center data and reconstruct intercept.
            Strategy strategy =
                Strategy::SequentialFromZeroSolution; ///< Zero, ridge, or
                                                      ///< independent parallel
                                                      ///< starts.
            Scalar absoluteTolerance =
                Scalar(1e-10); ///< Absolute global KKT tolerance.
            Scalar relativeTolerance =
                Scalar(1e-10); ///< Normalized global KKT tolerance.
            std::size_t maximumSweeps =
                100000; ///< Work limit, independent of convergence.
            bool recordHistory = false; ///< Retain initial and post-sweep
                                        ///< objective values for diagnostics.
            Vector<Scalar>
                kappa; ///< Canonical OTR input; when nonempty q must be empty.
            bool allowChangedModelWarmStart =
                false; ///< Reuse only a previous primal vector, after
                       ///< discarding/refreshed numerical state.
            bool avoidGram = false; ///< Use sample-space curvature validation;
                                    ///< retain one owned prepared design.
        };
        /** @brief Detailed solve state; primal values are not lower bounds. */
        struct Result
        {
            Solution<Scalar>
                solution; ///< Owned point and numerical gap diagnostics.
            Status status =
                Status::SweepLimit; ///< Global KKT termination status.
            CurvatureEvaluation<Scalar>
                evaluation; ///< Separate objectives and certificate estimates.
            PathCoefficients<Scalar>
                coefficients; ///< Actual fixed model and PSD evidence.
            std::uint64_t modelVersion =
                0;                   ///< Model identity including extra ridge.
            CoordinateStates states; ///< Normalized original-index partition,
                                     ///< empty at the root.
            std::uint64_t partitionIdentity =
                0; ///< Paid/excluded state identity.
            std::uint64_t nodeIdentity =
                0; ///< Actual query, model, partition and centering identity.
            std::size_t sweeps = 0;    ///< Executed cyclic sweeps.
            std::size_t refreshes = 0; ///< Residual drift refresh count.
            std::size_t safeguards =
                0; ///< Scalar extended-precision safeguards used.
            bool warmStartAccepted =
                false; ///< Previous model/data identities matched.
            std::string tiePolicy =
                Tie::name; ///< Explicit flat-interval convention.
            std::vector<Scalar> objectiveHistory; ///< Recorded objective
                                                  ///< sequence when requested.
        };
        /** @brief Store a fixed model and static numerical policies.
         * @param param Fixed q and solve controls.
         * @param tie Flat-interval minimizer policy.
         * @param solver Scalar minimization policy.
         * @param cache Fresh worker-cache prototype.
         * @param stop Global KKT stopping policy.
         * @param validator Static matrix-domain validation policy.
         * @param kappaValidator Canonical curvature-domain validation policy.
         */
        explicit DirectQWeightedBCRImplementation(
            Param param, Tie tie = {}, Solver solver = {}, Cache cache = {},
            Stop stop = {}, Validator validator = {},
            KappaValidation kappaValidator = {})
            : m_Param(std::move(param)), m_Tie(std::move(tie)),
              m_Solver(std::move(solver)), m_Cache(std::move(cache)),
              m_Stop(std::move(stop)), m_Validator(std::move(validator)),
              m_KappaValidator(std::move(kappaValidator))
        {
            detail::validateRidgeBeta(m_Param.beta);
            if (!std::isfinite(m_Param.delta) || m_Param.delta < 0 ||
                !std::isfinite(m_Param.extraRidge) || m_Param.extraRidge < 0 ||
                !std::isfinite(m_Param.absoluteTolerance) ||
                m_Param.absoluteTolerance <= 0 ||
                !std::isfinite(m_Param.relativeTolerance) ||
                m_Param.relativeTolerance <= 0 || !m_Param.maximumSweeps ||
                (m_Param.strategy != Strategy::SequentialFromZeroSolution &&
                 m_Param.strategy != Strategy::SequentialFromL2Solution &&
                 m_Param.strategy != Strategy::Parallel))
                throw std::invalid_argument("invalid direct-q CCD parameters");
        }
        /** @brief Owned immutable geometry shared by independent start workers.
         */
        struct Prepared
        {
            Matrix<Scalar> data;    ///< Centered or original design.
            Vector<Scalar> targets; ///< Corresponding centered targets.
            PathCoefficients<Scalar>
                coefficients;          ///< Fixed validated model coefficients.
            std::uint64_t version = 0; ///< Identity including extra ridge.
            bool forceRidge = false;   ///< Analytic ridge-only endpoint.
            CoordinateStates states;   ///< Immutable original-index partition.
            std::uint64_t partitionIdentity =
                0; ///< Zero for all-undecided root.
        };
        /** @brief Prepare geometry once for the shared CCD start orchestration.
         * @param data Original validated finite design.
         * @param targets Original validated finite targets.
         * @param states Original-index paid-support partition; empty is the
         * root.
         * @return Owned geometry and fixed model identities.
         */
        Prepared prepare(const Matrix<Scalar> &data,
                         const Vector<Scalar> &targets,
                         const CoordinateStates &states = {}) const
        {
            const CoordinatePartition partition(states, data.cols());
            Prepared prepared;
            if (partition.identity != 0)
                prepared.states = partition.states;
            prepared.partitionIdentity = partition.identity;
            auto &A = prepared.data;
            auto &b = prepared.targets;
            A = data;
            b = targets;
            if (m_Param.withIntercept)
            {
                A.rowwise() -= data.colwise().mean();
                b.array() -= targets.mean();
            }
            if (m_Param.kappa.size() && m_Param.q.size())
                throw std::invalid_argument(
                    "choose canonical kappa or direct q, not both");
            auto &coefficients = prepared.coefficients;
            if (m_Param.avoidGram)
                coefficients = makePartitionCurvatureCoefficients(
                    A, b, m_Param.kappa.size() ? m_Param.kappa : m_Param.q,
                    m_Param.kappa.size() != 0, m_Param.beta, m_Param.delta,
                    prepared.states, ProductCurvatureValidator<Scalar>{},
                    ProductKappaValidator<Scalar>{});
            else
                coefficients = makePartitionCurvatureCoefficients(
                    A, b, m_Param.kappa.size() ? m_Param.kappa : m_Param.q,
                    m_Param.kappa.size() != 0, m_Param.beta, m_Param.delta,
                    prepared.states, m_Validator, m_KappaValidator);
            // Solver caches may skip excluded columns, while identities and
            // returned loss gradients still refer to the original design.
            for (Index j : partition.excluded)
                A.col(j).setZero();
            prepared.version = curvatureIdentity(coefficients.modelVersion,
                                                 m_Param.extraRidge);
            prepared.forceRidge =
                m_Param.delta == 0 || coefficients.kappa.isZero(Scalar(0));
            return prepared;
        }
        /** @brief Report the configured independent-start strategy.
         * @return Zero, ridge or parallel initialization.
         */
        Strategy initializationStrategy() const { return m_Param.strategy; }
        /** @brief Identify an analytic ridge-only endpoint.
         * @param prepared Fixed geometry and model.
         * @return True when delta or all canonical curvatures are zero.
         */
        bool requiresRidge(const Prepared &prepared) const
        {
            return prepared.forceRidge;
        }
        /** @brief Select a start using convergence status and normalized KKT
         * residual.
         * @param candidate Candidate zero-start result.
         * @param current Current ridge-start result.
         * @return True when the candidate should replace the current result.
         */
        bool prefer(const Result &candidate, const Result &current) const
        {
            return detail::preferCoordinateResult(candidate, current);
        }
        /** @brief Run a worker with local residual/cache state and fixed
         * prepared geometry.
         * @param prepared Immutable centered geometry and coefficients.
         * @param data Original finite design for returned diagnostics.
         * @param targets Original finite targets for returned diagnostics.
         * @param ridge Select ridge rather than zero initialization.
         * @param warm Optional previous result, subject to model/data identity
         * checks.
         * @param initial Optional explicit primal-only seed.
         * @return Actual worker result, including convergence and failure
         * metadata.
         */
        Result run(const Prepared &prepared, const Matrix<Scalar> &data,
                   const Vector<Scalar> &targets, bool ridge,
                   const Result *warm, const Vector<Scalar> *initial) const
        {
            const auto &A = prepared.data;
            const auto &b = prepared.targets;
            const auto &coefficients = prepared.coefficients;
            const auto version = prepared.version;
            const bool forceRidge = prepared.forceRidge;
            Result result;
            result.coefficients = coefficients;
            result.modelVersion = version;
            result.states = prepared.states;
            result.partitionIdentity = prepared.partitionIdentity;
            const auto compatibleParent = [&] {
                if (!warm || warm->coefficients.kappa.size() != A.cols() ||
                    warm->evaluation.beta != m_Param.beta ||
                    warm->evaluation.extraRidge != m_Param.extraRidge ||
                    warm->evaluation.withIntercept != m_Param.withIntercept ||
                    prepared.partitionIdentity == 0)
                    return false;
                try
                {
                    if (!partitionDescendsFrom(warm->states, prepared.states,
                                               A.cols()))
                        return false;
                }
                catch (const std::invalid_argument &)
                {
                    return false;
                }
                const PartitionView partition(prepared.states, A.cols());
                for (Index j = 0; j < A.cols(); ++j)
                    if (partition[j] == CoordinateState::Unknown &&
                        coefficients.kappa[j] != warm->coefficients.kappa[j])
                        return false;
                return true;
            };
            Vector<Scalar> x = Vector<Scalar>::Zero(A.cols());
            if (initial && !forceRidge)
                x = *initial;
            else if (warm && !forceRidge &&
                     ((warm->modelVersion == version &&
                       warm->partitionIdentity == prepared.partitionIdentity) ||
                      compatibleParent() ||
                      m_Param.allowChangedModelWarmStart) &&
                     warm->evaluation.withIntercept == m_Param.withIntercept &&
                     warm->coefficients.dataIdentity ==
                         coefficients.dataIdentity &&
                     warm->solution.x.size() == A.cols() &&
                     warm->solution.x.allFinite())
            {
                x = warm->solution.x;
                result.warmStartAccepted = true;
            }
            else if (ridge || forceRidge)
            {
                try
                {
                    const Scalar ridgeBeta = m_Param.beta + m_Param.extraRidge;
                    if (!std::isfinite(ridgeBeta))
                        throw std::overflow_error(
                            "nonfinite initialization ridge");
                    x = PCGL2Regressor<Scalar>(ridgeBeta, false)
                            .fit(A, b,
                                 std::max(
                                     Scalar(8) *
                                         std::numeric_limits<Scalar>::epsilon(),
                                     std::min(m_Param.absoluteTolerance,
                                              m_Param.relativeTolerance)),
                                 100000U, {}, prepared.states)
                            .x;
                }
                catch (const std::runtime_error &)
                {
                    result.status = Status::NumericalFailure;
                    return result;
                }
            }
            const PartitionView partition(prepared.states, A.cols());
            for (Index j = 0; j < x.size(); ++j)
                if (partition[j] == CoordinateState::Zero)
                    x[j] = 0;
            auto cache = m_Cache;
            cache.reset(A, b, x);
            auto update = [&]() {
                if (!x.allFinite())
                {
                    result.status = Status::NumericalFailure;
                    return false;
                }
                result.solution = Solution<Scalar>(m_Param.delta, x);
                if (m_Param.withIntercept)
                    result.solution.intercept = (targets - data * x).mean();
                Vector<Scalar> residual = data * x - targets;
                residual.array() += result.solution.intercept;
                result.solution.grad = data.transpose() * residual;
                try
                {
                    result.evaluation = evaluateCurvature(
                        data, targets, coefficients, result.solution,
                        m_Param.beta, m_Param.extraRidge, m_Param.withIntercept,
                        Scalar(64) * std::numeric_limits<Scalar>::epsilon(),
                        prepared.states);
                    result.nodeIdentity = result.evaluation.nodeIdentity;
                }
                catch (const std::runtime_error &)
                {
                    result.status = Status::NumericalFailure;
                    return false;
                }
                result.solution.dualityGap =
                    result.evaluation.fenchelGap /
                    std::max(Scalar(1),
                             std::abs(result.evaluation.relaxationPrimal));
                if (m_Param.recordHistory)
                    result.objectiveHistory.push_back(
                        result.evaluation.relaxationPrimal);
                return true;
            };
            if (!update())
                return result;
            if (m_Stop.converged(result.evaluation, m_Param.absoluteTolerance,
                                 m_Param.relativeTolerance))
            {
                result.status = Status::Converged;
                return result;
            }
            unsigned stagnant = 0;
            for (std::size_t sweep = 0; sweep < m_Param.maximumSweeps; ++sweep)
            {
                const auto sweepResult = detail::cyclicCoordinateSweep(
                    x,
                    [&](Index i, Scalar current) -> std::optional<Scalar> {
                        if (partition[i] == CoordinateState::Zero)
                            return Scalar(0);
                        if (partition[i] == CoordinateState::Nonzero)
                        {
                            const Scalar next =
                                cache.partial(A, i, current) /
                                (cache.diagonal[i] + m_Param.beta +
                                 m_Param.extraRidge);
                            return std::isfinite(next)
                                       ? std::optional<Scalar>(next)
                                       : std::nullopt;
                        }
                        const CurvatureCoordinate<Scalar> in{
                            cache.diagonal[i],
                            cache.partial(A, i, current),
                            current,
                            m_Param.beta,
                            m_Param.extraRidge,
                            coefficients.q[i],
                            coefficients.a[i],
                            coefficients.h[i],
                            m_Param.delta,
                            coefficients.kappa[i]};
                        const auto scalar = m_Solver.solve(in, m_Tie);
                        if (!scalar.valid)
                            return std::nullopt;
                        result.safeguards += scalar.approximationUsed;
                        return scalar.value;
                    },
                    [&](Index i, Scalar difference) {
                        if (partition[i] != CoordinateState::Zero)
                            cache.apply(A, i, difference);
                    });
                if (!sweepResult.valid)
                {
                    result.status = Status::NumericalFailure;
                    return result;
                }
                const Scalar change = sweepResult.maximumChange;
                ++result.sweeps;
                if (result.sweeps % 32 == 0)
                    result.refreshes += cache.refresh(A, b, x);
                if (!update())
                    return result;
                if (m_Stop.converged(result.evaluation,
                                     m_Param.absoluteTolerance,
                                     m_Param.relativeTolerance))
                {
                    result.status = Status::Converged;
                    return result;
                }
                if (change <= Scalar(8) *
                                  std::numeric_limits<Scalar>::epsilon() *
                                  (1 + x.stableNorm()))
                    ++stagnant;
                else
                    stagnant = 0;
                if (stagnant >= 8)
                {
                    result.status = Status::Stagnated;
                    return result;
                }
            }
            return result;
        }

      private:
        Param m_Param;         ///< Fixed owned model and controls.
        Tie m_Tie;             ///< Static flat-interval policy.
        Solver m_Solver;       ///< Scalar minimization implementation.
        Cache m_Cache;         ///< Fresh worker-cache prototype.
        Stop m_Stop;           ///< Global KKT rule.
        Validator m_Validator; ///< Matrix-domain validation policy.
        KappaValidation
            m_KappaValidator; ///< Canonical-domain validation policy.
    };
    /** @brief Generic CCD regressor for direct-q and canonical weighted BCR
     * models.
     * @tparam Scalar Floating-point data type.
     * @tparam Tie Static flat-interval policy.
     * @tparam Solver Static scalar minimization policy.
     * @tparam Cache Worker-local residual policy.
     * @tparam Stop Global KKT stopping policy.
     * @tparam Validator Direct curvature validation policy.
     * @tparam KappaValidation Canonical curvature validation policy.
     */
    template <std::floating_point Scalar, class Tie = ClosestCurvatureTie,
              class Solver = ExactCurvatureScalarSolver<Scalar>,
              class Cache = CurvatureResidualCache<Scalar>,
              class Stop = CurvatureKKTStopping,
              class Validator = DenseCurvatureValidator<Scalar>,
              class KappaValidation = DenseKappaValidator<Scalar>>
        requires CurvatureScalarSolver<Solver, Tie, Scalar> &&
                     CurvatureCache<Cache, Scalar> &&
                     CurvatureStopping<Stop, Scalar> &&
                     CurvatureValidator<Validator, Scalar> &&
                     KappaValidator<KappaValidation, Scalar>
    using DirectQWeightedBCRRegressor =
        GenericCyclicCoordinateDescent<DirectQWeightedBCRImplementation<
            Scalar, Tie, Solver, Cache, Stop, Validator, KappaValidation>>;
} // namespace l0l2::linearmodel::leastsquares
