/** @file
 * @brief Fixed-curvature continuation over paid coordinate partitions.
 */
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <l0l2/leastsquares/linear/bcrnew.hpp>
#include <l0l2/leastsquares/linear/partitioncells.hpp>
#include <l0l2/leastsquares/linear/partitionregime.hpp>
#include <l0l2/leastsquares/partitioned.hpp>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Requested coverage and failure states; none implies node
     * infeasibility. */
    enum class PartitionPathStatus
    {
        Complete, ///< Requested connected coverage was validated numerically.
        PartialCoverage,  ///< An arbitrary start leaves an uncomputed interval.
        SegmentLimit,     ///< Stored-segment budget exhausted.
        WorkLimit,        ///< Assignment, cell or LP budget exhausted.
        Cancelled,        ///< Cooperative cancellation.
        ExhaustedSearch,  ///< All anchor-compatible assignments were blocked.
        DegenerateStall,  ///< No verified representative with positive escape.
        InvalidCurvature, ///< Node curvature failed the domain check.
        CorrectionFailed, ///< Initial point correction did not pass validation.
        NumericalFailure  ///< Arithmetic or accepted-segment validation failed.
    };

    /** @brief Compile-time disabled observation; no auxiliary payload is built.
     */
    struct NoPartitionPathObservation
    {
    };

    /** @brief Explicitly disable representative changes, even if requested. */
    struct NoPartitionPathRelocation
    {
        /** @brief Reject relocation for every configured mode.
         * @param mode Requested relocation mode.
         * @return Always false.
         */
        bool enabled([[maybe_unused]] PathRelocation mode) const
        {
            return false;
        }
    };
    /** @brief Honor the existing optional exhaustive relocation control. */
    struct ConfiguredPartitionPathRelocation
    {
        /** @brief Inspect the requested representative-change capability.
         * @param mode Existing path relocation mode.
         * @return True only for exhaustive outgoing-cell search.
         */
        bool enabled(PathRelocation mode) const
        {
            return mode == PathRelocation::Exhaustive;
        }
    };

    /** @brief Point correction through the existing partition-aware CCD solver.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct PartitionPathCCDCorrection
    {
        /** @brief Project and correct a primal seed on the actual node.
         * @param data Original design.
         * @param targets Original targets.
         * @param states Original paid partition.
         * @param kappa Fixed original-index total curvature.
         * @param beta Original positive ridge.
         * @param intercept Fit a free intercept.
         * @param avoidGram Use sample-space domain validation.
         * @param tolerance Numerical KKT/gap tolerance.
         * @param maximumSweeps Correction work budget.
         * @param seed Supplied point and starting delta.
         * @return Corrected point; the controller independently checks KKT.
         */
        Solution<Scalar>
        correct(const Matrix<Scalar> &data, const Vector<Scalar> &targets,
                const CoordinateStates &states, const Vector<Scalar> &kappa,
                Scalar beta, bool intercept, bool avoidGram, Scalar tolerance,
                std::size_t maximumSweeps, const Solution<Scalar> &seed) const
        {
            using CCD = DirectQWeightedBCRRegressor<Scalar>;
            typename CCD::Param p;
            p.beta = beta;
            p.delta = seed.delta;
            p.kappa = kappa;
            p.withIntercept = intercept;
            p.avoidGram = avoidGram;
            p.absoluteTolerance = p.relativeTolerance = tolerance;
            p.maximumSweeps = maximumSweeps;
            Vector<Scalar> initial = seed.x;
            for (Index i = 0; i < initial.size(); ++i)
                if (states[i] == CoordinateState::Zero)
                    initial[i] = 0;
            return CCD(p)
                .solve(data, targets, nullptr, &initial, states)
                .solution;
        }
    };

    /** @brief Numerical acceptance policy; never a rigorous certificate.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct PartitionPathValidation
    {
        /** @brief Check independent full-model KKT and Fenchel residuals.
         * @param evidence Full node-scoped evaluation.
         * @param tolerance Requested normalized numerical tolerance.
         * @return True for finite residuals within scaled acceptance limits.
         */
        bool valid(const CurvatureEvaluation<Scalar> &evidence,
                   Scalar tolerance) const
        {
            return std::isfinite(evidence.normalizedKkt) &&
                   std::isfinite(evidence.fenchelGap) &&
                   evidence.normalizedKkt <= Scalar(100) * tolerance &&
                   evidence.fenchelGap <=
                       Scalar(100) * tolerance *
                           (1 + std::abs(evidence.relaxationPrimal));
        }
    };

    /** @brief Common partition-aware path controller. Only delta varies.
     * @details Numerical residual/gap checks are not rigorous certificates.
     * The default numerical kernels retain dense active regime systems but
     * avoid a complete feature Gram. Mutable factors are worker-local.
     * @tparam Scalar Floating-point type.
     * @tparam Model Existing BCR, fixed-weight, direct-q or canonical adapter.
     * @tparam Strategies Existing factorization, LP and execution policies.
     * @tparam Builder Closed regime assembly policy.
     * @tparam Advance Fixed-anchor regime advancement policy.
     * @tparam Correction Arbitrary-start point correction policy.
     * @tparam Relocation Optional representative-change capability.
     * @tparam Validation Full-model numerical segment acceptance policy.
     * @tparam Search Independent section/outgoing relocation oracle.
     * @tparam BlockerSelection Read-only virtual exchange ordering.
     */
    template <std::floating_point Scalar, class Model = BCRKSIModel<Scalar>,
              class Strategies = PathStrategies<Scalar>,
              class Builder = PartitionRegimeBuilder<Scalar>,
              class Advance = PartitionRegimeAdvance<Scalar, Strategies>,
              class Correction = PartitionPathCCDCorrection<Scalar>,
              class Relocation = ConfiguredPartitionPathRelocation,
              class Validation = PartitionPathValidation<Scalar>,
              class Search = PartitionCellSearch<Scalar>,
              class BlockerSelection = LowestIndexVirtualBlocker>
        requires VirtualBlockerSelection<BlockerSelection> &&
                 PathModel<Model, Scalar> &&
                 PathStrategyBundle<Strategies, Scalar> &&
                 PartitionRegimeConstruction<Builder, Scalar> &&
                 PartitionRegimeAdvancement<Advance, Scalar> &&
                 requires(const Relocation &relocation,
                          const Validation &validation,
                          const CurvatureEvaluation<Scalar> &evaluation,
                          Scalar tolerance) {
                     {
                         relocation.enabled(PathRelocation::Disabled)
                     } -> std::same_as<bool>;
                     {
                         validation.valid(evaluation, tolerance)
                     } -> std::same_as<bool>;
                 } &&
                 PartitionCellOracle<
                     Search, Scalar,
                     std::remove_cvref_t<
                         decltype(std::declval<Strategies>().regimeSolver)>>
    class PartitionContinuation
    {
      public:
        using Native =
            BCRNEW<Scalar, Model, Strategies>;    ///< Shared curve/query types.
        using Segment = typename Native::Segment; ///< Owned affine endpoints.
        /** @brief Existing continuation controls plus partition execution. */
        struct Options
        {
            typename Native::Param
                path; ///< Existing path search/stopping controls.
            PartitionExecution execution = PartitionExecution::ExplicitStates;
            ///< Explicit allowed system or selected elimination.
            bool avoidGram =
                true; ///< Sample-space seeds, validation and reduction.
            std::size_t maximumCorrectionSweeps =
                100000; ///< CCD correction budget.
            CCDNodeCurvatureRefinement<Scalar> refinement;
            ///< Optional reduced-node radial selection, fixed along the path.
        };
        /** @brief Optional worker-owned cache; never share across simultaneous
         * solves. */
        struct Workspace
        {
            typename BBDenseReducer<Scalar>::Workspace reduction;
            ///< Selected factor cache, reusable for excluded children.
            std::vector<typename Advance::Workspace> regimes;
            ///< One mutable factorization per exhaustive-search worker.
            std::uint64_t advanceIdentity = 0;
            ///< Actual transformed model, mapping and branch-state identity.
        };
        /** @brief A parameter interval whose interior has no stored path. */
        struct Interval
        {
            Scalar lower = 0; ///< Lower endpoint; endpoints can be covered.
            Scalar upper = 0; ///< Upper endpoint, possibly infinity.
        };
        /** @brief A local numerical quadratic value on one advancing segment.
         */
        struct ValuePolynomial
        {
            Scalar origin = 0;    ///< Reference delta.
            Scalar value = 0;     ///< Value at origin, including paid cost.
            Scalar linear = 0;    ///< Coefficient of delta-origin.
            Scalar quadratic = 0; ///< Coefficient of (delta-origin)^2.
            bool valid =
                false; ///< False for relocations or nonfinite coefficients.
        };
        /** @brief Owned path, provenance and explicit unresolved coverage. */
        struct Result
        {
            PartitionPathStatus status = PartitionPathStatus::Complete;
            ///< Requested-coverage outcome.
            typename Native::Result path; ///< Full original-coordinate curve.
            CoordinateStates states;      ///< Fixed branch partition.
            Vector<Scalar>
                sourceKappa; ///< Curvature before selected/excluded masking.
            CCDNodeCurvatureRefinement<Scalar> refinementPolicy;
            ///< Radial controls that identify this fixed node model.
            std::optional<CCDNodeCurvatureSelection<Scalar>> refinement;
            ///< Chosen geometry on original-order undecided coordinates.
            std::vector<Index> localToOriginal; ///< Numerical variable map.
            std::vector<RegimeLabels>
                regimes; ///< Initial traversal labels; 5 is unrestricted.
                         ///< Extended rays use general optimality and may
                         ///< leave these initial labels.
            std::vector<ValuePolynomial>
                values; ///< Traversal value polynomials.
            std::vector<Interval>
                unresolved; ///< Uncomputed interior intervals.
            std::vector<Index>
                lastBlockers; ///< Last frozen blockers in original indices.
            std::uint64_t identity =
                0; ///< Model/partition/arithmetic/request identity.
            std::uint64_t targetIdentity =
                0; ///< Original centered-target identity.
            Scalar requestedDelta =
                -1; ///< Negative means both endpoints requested.
            bool withIntercept = false; ///< Original preprocessing convention.
            bool curvatureFeasible =
                false; ///< Numerical or structural domain acceptance.
            bool rigorouslyCertified =
                false; ///< Built-in numerical solvers never set this.
            std::string
                message; ///< Numerical failure detail, separate from status.
            std::size_t factorReuses =
                0; ///< Compatible regime factor reuse count.
            std::size_t reductionFactorizations =
                0; ///< Selected-system factorizations.
            bool corrected =
                false; ///< A supplied seed was projected and corrected.
            PartitionExecution execution = PartitionExecution::ExplicitStates;
            ///< Actual numerical representation.
            int direction =
                1; ///< Positive from ridge, negative from the high seed.
            /** @brief Query stored coverage without performing a point solve.
             * @param delta Finite nonnegative parameter.
             * @return Stored/interpolated original point, or empty across gaps
             * and ambiguous relocations.
             */
            std::optional<Solution<Scalar>> solutionAt(Scalar delta) const
            {
                return path.solutionAt(delta);
            }
            /** @brief Extract accepted relocation thresholds from this node
             * path.
             * @return Sorted unique stored relocation delta values.
             */
            std::vector<Scalar> relocationDeltas() const
            {
                return path.relocationDeltas();
            }
            /** @brief Extract accepted relocation information from this node
             * path.
             * @return Owned source segments and xi provenance keyed by exact
             * delta. Separate segments and partial-coverage gaps are preserved.
             */
            std::map<Scalar, std::vector<typename Native::RelocationInfo>>
            relocationsByDelta() const
            {
                return path.relocationsByDelta();
            }
            /** @brief Query stored relocations on this node path.
             * @param delta Finite nonnegative exact stored threshold.
             * @return Owned relocation records, or an empty list if absent.
             */
            std::vector<typename Native::RelocationInfo>
            relocationsAt(Scalar delta) const
            {
                return path.relocationsAt(delta);
            }
            /** @brief Group actual coefficient cardinalities on this fixed node
             * path.
             * @param data Original or held-out evaluation design.
             * @param targets Evaluation response; stored intercepts are
             * retained.
             * @param zeroTolerance Absolute coefficient zero threshold, default
             * exact zero.
             * @return Owned slices and raw/regularized loss extrema by
             * cardinality, with explicit open-end attainment and no
             * interpolation across gaps. Paid selected coordinates count only
             * when their coefficient is nonzero.
             * Regularized records use path.beta on the full lifted coefficients
             * and leave the intercept unpenalized.
             */
            std::map<Index, PathCardinalityGroup<Scalar>>
            solutionsByCardinality(const Matrix<Scalar> &data,
                                   const Vector<Scalar> &targets,
                                   Scalar zeroTolerance = 0) const
            {
                return path.solutionsByCardinality(data, targets,
                                                   zeroTolerance);
            }
        };

        /** @brief Own fixed model, existing controls and static kernel
         * policies.
         * @param options Requested coverage and numerical controls.
         * @param model Fixed coefficient adapter; never optimized by this
         * solver.
         * @param strategies Existing factorization/LP/executor composition.
         * @param builder Regime assembly implementation.
         * @param correction Initial-point correction implementation.
         * @param relocation Representative-change capability.
         * @param validation Full-model residual acceptance implementation.
         * @param search Independent section/outgoing relocation implementation.
         */
        explicit PartitionContinuation(Options options = {}, Model model = {},
                                       Strategies strategies = {},
                                       Builder builder = {},
                                       Correction correction = {},
                                       Relocation relocation = {},
                                       Validation validation = {},
                                       Search search = {})
            : options_(std::move(options)), model_(std::move(model)),
              strategies_(std::move(strategies)), builder_(std::move(builder)),
              correction_(std::move(correction)),
              relocation_(std::move(relocation)),
              validation_(std::move(validation)), search_(std::move(search))
        {
            // Reuse the existing public control validation without solving.
            [[maybe_unused]] Native validate(options_.path, model_,
                                             strategies_);
            options_.refinement.validate();
            if (options_.refinement.enabled())
            {
                bool fixed = false;
                if constexpr (requires { model_.kappa; })
                    fixed |= model_.kappa.size() != 0;
                if constexpr (requires { model_.q; })
                    fixed |= model_.q.size() != 0;
                if constexpr (requires { model_.omega; })
                    fixed |= model_.omega.size() != 0;
                if constexpr (
                    !std::same_as<Model, BCRKSIModel<Scalar>> &&
                    !requires { model_.kappa; } && !requires { model_.q; } &&
                    !requires { model_.omega; })
                    fixed = true;
                if (fixed)
                    throw std::invalid_argument(
                        "partition path refinement requires no fixed "
                        "q/kappa/weights adapter");
            }
            if (options_.path.extraRidge != 0 ||
                !options_.maximumCorrectionSweeps ||
                (options_.path.progress == PathProgress::CertifiedFullCell &&
                 !relocation_.enabled(options_.path.relocation)) ||
                (options_.execution != PartitionExecution::ExplicitStates &&
                 options_.execution != PartitionExecution::EliminateSelected))
                throw std::invalid_argument(
                    "partition paths require original beta, valid execution "
                    "and a correction budget");
        }

        /** @brief Compute requested path coverage from an endpoint or corrected
         * start.
         * @param data Original design.
         * @param targets Original targets.
         * @param states Fixed original-index partition; empty means all
         * undecided.
         * @param initial Optional full-coordinate point and its starting delta.
         * @param workspace Optional worker-local reusable numerical state.
         * @return Numerically validated curve or truthful partial result.
         */
        Result fit(const Matrix<Scalar> &data, const Vector<Scalar> &targets,
                   const CoordinateStates &states = {},
                   const Solution<Scalar> *initial = nullptr,
                   Workspace *workspace = nullptr) const
        {
            return fitObserved(data, targets, states,
                               NoPartitionPathObservation{}, initial,
                               workspace);
        }

        /** @brief Continue only until a given delta is attained.
         * @param data Original design.
         * @param targets Original targets.
         * @param delta Finite nonnegative target.
         * @param states Fixed original-index partition.
         * @param initial Optional arbitrary starting point, corrected first.
         * @param workspace Optional worker-local reusable numerical state.
         * @return Target point and only the segments computed to reach it.
         */
        Result fitAt(const Matrix<Scalar> &data, const Vector<Scalar> &targets,
                     Scalar delta, const CoordinateStates &states = {},
                     const Solution<Scalar> *initial = nullptr,
                     Workspace *workspace = nullptr) const
        {
            if (!std::isfinite(delta) || delta < 0)
                throw std::invalid_argument(
                    "invalid partition path target delta");
            auto options = options_;
            options.path.delta = delta;
            return PartitionContinuation(options, model_, strategies_, builder_,
                                         correction_, relocation_, validation_,
                                         search_)
                .fit(data, targets, states, initial, workspace);
        }

        /** @brief Re-evaluate a stored point with node-scoped numerical dual
         * evidence.
         * @param data Original design used to compute the path.
         * @param targets Original targets.
         * @param result Immutable stored result.
         * @param delta Finite nonnegative query parameter.
         * @return Numerical primal/dual/KKT evidence, or empty in a coverage
         * gap.
         */
        std::optional<CurvatureEvaluation<Scalar>>
        evaluateAt(const Matrix<Scalar> &data, const Vector<Scalar> &targets,
                   const Result &result, Scalar delta) const
        {
            const BBProblem<Scalar> problem(data, targets, options_.path.beta,
                                            0, options_.path.withIntercept);
            if (problem.identity != result.targetIdentity ||
                result.withIntercept != options_.path.withIntercept ||
                !result.curvatureFeasible)
                throw std::invalid_argument(
                    "partition path target identity mismatch");
            if (!matches(result, problem.data, problem.targets))
                throw std::invalid_argument(
                    "partition path curvature identity mismatch");
            const auto point = result.solutionAt(delta);
            if (!point)
                return std::nullopt;
            return evaluateCurvature(
                data, targets, result.path.coefficients, *point,
                options_.path.beta, Scalar(0), result.withIntercept,
                Scalar(64) * std::numeric_limits<Scalar>::epsilon(),
                result.states);
        }

        /** @brief Initialize a child from a corrected parent primal, retaining
         * fixed curvature or selecting the requested child radial model.
         * @param data Unchanged original design.
         * @param targets Unchanged original targets.
         * @param parent Parent result, including fixed source curvature.
         * @param states Child partition descending from parent states.
         * @param delta Covered parent parameter used for initialization; a
         * relocation uses its documented ridge-side representative.
         * @param workspace Optional worker-local reusable numerical state.
         * @return Child path with new identity and freshly checked numerical
         * state.
         */
        Result fitChild(const Matrix<Scalar> &data,
                        const Vector<Scalar> &targets, const Result &parent,
                        const CoordinateStates &states, Scalar delta,
                        Workspace *workspace = nullptr) const
        {
            const BBProblem<Scalar> problem(data, targets, options_.path.beta,
                                            0, options_.path.withIntercept);
            if (problem.identity != parent.targetIdentity ||
                !partitionDescendsFrom(parent.states, states, data.cols()))
                throw std::invalid_argument(
                    "invalid partition path child provenance");
            if (!matches(parent, problem.data, problem.targets))
                throw std::invalid_argument(
                    "child adapter differs from the fixed parent model");
            const auto inverse = parent.path.evaluateDelta(
                delta, Native::Result::Representative::Left);
            std::optional<Solution<Scalar>> seed;
            if (inverse)
                seed = inverse->value;
            if (!seed)
                throw std::invalid_argument("parent parameter is not covered");
            return run(
                data, targets, states, NoPartitionPathObservation{}, &*seed,
                options_.refinement.enabled() ? nullptr : &parent, workspace);
        }

        /** @brief Resume a partial component after revalidating its provenance.
         * @param data Unchanged original design.
         * @param targets Unchanged original targets.
         * @param previous Partial result for this model and target domain.
         * @param workspace Optional worker-local reusable numerical state.
         * @return Merged accepted coverage; no unchecked basis is deserialized.
         */
        Result resume(const Matrix<Scalar> &data, const Vector<Scalar> &targets,
                      const Result &previous,
                      Workspace *workspace = nullptr) const
        {
            const BBProblem<Scalar> problem(data, targets, options_.path.beta,
                                            0, options_.path.withIntercept);
            if (!previous.curvatureFeasible ||
                previous.targetIdentity != problem.identity ||
                previous.requestedDelta != options_.path.delta ||
                previous.execution != options_.execution ||
                !matches(previous, problem.data, problem.targets) ||
                previous.direction !=
                    (options_.path.strategy ==
                             Strategy::SequentialFromL2Solution
                         ? 1
                         : -1))
                throw std::invalid_argument(
                    "partition path resume identity mismatch");
            const Scalar tolerance = options_.path.stationarityTolerance > 0
                                         ? options_.path.stationarityTolerance
                                         : options_.path.tolerance;
            for (const auto &segment : previous.path.segments)
                for (Scalar t : {Scalar(0), Scalar(.5), Scalar(1)})
                {
                    Solution<Scalar> point(
                        (1 - t) * segment.begin.delta + t * segment.end.delta,
                        Vector<Scalar>((1 - t) * segment.begin.x +
                                       t * segment.end.x));
                    point.intercept = (1 - t) * segment.begin.intercept +
                                      t * segment.end.intercept;
                    const auto e = evaluateCurvature(
                        data, targets, previous.path.coefficients, point,
                        options_.path.beta, Scalar(0),
                        options_.path.withIntercept,
                        Scalar(64) * std::numeric_limits<Scalar>::epsilon(),
                        previous.states);
                    if (!validation_.valid(e, tolerance))
                        throw std::invalid_argument(
                            "stored segment fails current numerical "
                            "validation");
                }
            if (!previous.path.solution.x.size() &&
                previous.path.segments.empty())
                return fit(data, targets, previous.states, nullptr, workspace);
            if (previous.path.solution.x.size() != data.cols())
                throw std::invalid_argument(
                    "invalid partition path resume point");
            if (previous.status == PartitionPathStatus::Complete)
                return previous;
            auto result = run(data, targets, previous.states,
                              NoPartitionPathObservation{},
                              &previous.path.solution, &previous, workspace);
            if (!result.curvatureFeasible ||
                result.status == PartitionPathStatus::CorrectionFailed ||
                result.path.solution.x.size() != data.cols())
                return result;
            const auto &start = result.path.segments.empty()
                                    ? result.path.solution
                                    : result.path.segments.front().begin;
            if (start.delta == previous.path.solution.delta &&
                (start.x - previous.path.solution.x).norm() >
                    Scalar(10) * tolerance * (1 + start.x.norm()))
            {
                // A correction must not silently replace a representative in
                // an already published component.
                Result stalled = previous;
                stalled.status = PartitionPathStatus::DegenerateStall;
                stalled.path.status = Native::Status::RelocationRequired;
                return stalled;
            }
            result.path.segments.insert(result.path.segments.begin(),
                                        previous.path.segments.begin(),
                                        previous.path.segments.end());
            result.regimes.insert(result.regimes.begin(),
                                  previous.regimes.begin(),
                                  previous.regimes.end());
            result.values.insert(result.values.begin(), previous.values.begin(),
                                 previous.values.end());
            result.path.assignments += previous.path.assignments;
            result.path.singularAssignments +=
                previous.path.singularAssignments;
            result.path.factorizations += previous.path.factorizations;
            result.path.directionReuses += previous.path.directionReuses;
            result.path.virtualRefreshes += previous.path.virtualRefreshes;
            result.path.directionRetries += previous.path.directionRetries;
            result.path.updates += previous.path.updates;
            result.path.pivots += previous.path.pivots;
            result.path.cells += previous.path.cells;
            result.path.relocations += previous.path.relocations;
            result.factorReuses += previous.factorReuses;
            result.reductionFactorizations += previous.reductionFactorizations;
            if (result.status == PartitionPathStatus::PartialCoverage)
                result.status = PartitionPathStatus::Complete;
            finalize(result, options_.path.strategy ==
                                     Strategy::SequentialFromL2Solution
                                 ? 1
                                 : -1);
            return result;
        }

        /** @brief Run with synchronous observation of accepted core segments.
         * @param data Original design.
         * @param targets Original targets.
         * @param states Fixed original-index partition.
         * @param accepted Callable accepting a const segment; exceptions
         * propagate.
         * @param initial Optional arbitrary starting point.
         * @param workspace Optional worker-local reusable numerical state.
         * @return Ordinary path result; no clock or viewer payload is
         * constructed.
         * @tparam Accepted Concrete observer or compile-time disabled marker.
         */
        template <class Accepted>
        Result fitObserved(const Matrix<Scalar> &data,
                           const Vector<Scalar> &targets,
                           const CoordinateStates &states, Accepted accepted,
                           const Solution<Scalar> *initial = nullptr,
                           Workspace *workspace = nullptr) const
        {
            return run(data, targets, states, std::move(accepted), initial,
                       nullptr, workspace);
        }

      private:
        Options options_; ///< Owned path and execution controls.
        Model model_;     ///< Immutable fixed coefficient adapter.
        Strategies
            strategies_;  ///< Existing factorization/LP/executor policies.
        Builder builder_; ///< Actual partition regime assembly.
        Correction correction_; ///< Arbitrary-start correction policy.
        Relocation relocation_; ///< Explicit representative-change capability.
        Validation validation_; ///< Independent full-model acceptance policy.
        Search search_;         ///< Independent outgoing representative oracle.

        /** @brief Rebuild canonical coordinates and expose every unknown
         * interval.
         * @param result Owned traversal segments and endpoint seeds.
         * @param direction Positive from ridge, negative from the high seed.
         */
        void finalize(Result &result, int direction) const
        {
            const auto &p = options_.path;
            auto &path = result.path;
            path.curve = path.segments;
            if (direction < 0)
            {
                std::reverse(path.curve.begin(), path.curve.end());
                for (auto &segment : path.curve)
                {
                    std::swap(segment.begin, segment.end);
                    std::swap(segment.beginEvaluation, segment.endEvaluation);
                }
            }
            result.unresolved.clear();
            const Scalar low = path.ridgePlateau->delta,
                         high = path.zeroPlateau->delta;
            Scalar covered = low;
            Vector<Scalar> endpoint = path.ridgePlateau->x;
            bool joined = true;
            for (const auto &segment : path.curve)
            {
                if (segment.begin.delta > covered)
                {
                    result.unresolved.push_back({covered, segment.begin.delta});
                    joined = false;
                }
                else if ((endpoint - segment.begin.x).norm() >
                         Scalar(100) * p.tolerance * (1 + endpoint.norm()))
                    joined = false;
                covered = std::max(covered, segment.end.delta);
                endpoint = segment.end.x;
            }
            if (covered < high)
                result.unresolved.push_back({covered, high});
            if (covered >= high &&
                (endpoint - path.zeroPlateau->x).norm() >
                    Scalar(100) * p.tolerance * (1 + endpoint.norm()))
                joined = false;
            if (p.delta < 0 && result.status == PartitionPathStatus::Complete &&
                (!result.unresolved.empty() || !joined))
                result.status = !result.unresolved.empty()
                                    ? PartitionPathStatus::PartialCoverage
                                    : PartitionPathStatus::DegenerateStall;
            path.fullPath = result.unresolved.empty() && joined &&
                            result.status == PartitionPathStatus::Complete;
            path.xiOriginKnown =
                joined &&
                (path.curve.empty() ? path.fullPath
                                    : path.curve.front().begin.delta <= low);
            Scalar xi = path.curve.empty() ? std::min(low, high)
                                           : path.curve.front().begin.delta;
            for (auto &segment : path.curve)
            {
                segment.xiBegin = xi;
                xi += segment.relocation
                          ? p.relocationDuration
                          : segment.end.delta - segment.begin.delta;
                segment.xiEnd = xi;
            }
            path.xiZero =
                high + Scalar(path.relocations) * p.relocationDuration;
            path.status =
                result.status == PartitionPathStatus::Complete
                    ? Native::Status::Complete
                : result.status == PartitionPathStatus::PartialCoverage
                    ? Native::Status::SearchInconclusive
                : result.status == PartitionPathStatus::SegmentLimit
                    ? Native::Status::SegmentLimit
                : result.status == PartitionPathStatus::WorkLimit
                    ? Native::Status::WorkLimit
                : result.status == PartitionPathStatus::Cancelled
                    ? Native::Status::Cancelled
                : result.status == PartitionPathStatus::ExhaustedSearch
                    ? Native::Status::ExhaustedSearch
                : result.status == PartitionPathStatus::DegenerateStall
                    ? Native::Status::RelocationRequired
                    : Native::Status::NumericalFailure;
        }

        /** @brief Normalize one fixed adapter at the documented q-to-kappa
         * boundary.
         * @param data Centered original design.
         * @param targets Centered response.
         * @return Original-index canonical curvature before branch masking.
         */
        Vector<Scalar> source(const Matrix<Scalar> &data,
                              const Vector<Scalar> &targets) const
        {
            if constexpr (requires { model_.kappa; })
                if (model_.kappa.size())
                    return model_.kappa;
            if constexpr (requires { model_.q; })
                if (model_.q.size())
                {
                    if ((model_.q.array() < 0).any())
                        throw std::invalid_argument(
                            "use canonical kappa for negative excess "
                            "curvature");
                    return model_.q.array() + options_.path.beta;
                }
            if constexpr (requires { model_.omega; })
                if (model_.omega.size())
                {
                    using Geometry = WeightedBCRGeometry<Scalar>;
                    const typename Geometry::Param validated(
                        model_.omega, Scalar(0), options_.path.beta);
                    if (validated.weights.size() != data.cols())
                        throw std::invalid_argument(
                            "fixed weights must match original columns");
                    // Reuse the exact legacy projection/snap convention while
                    // leaving domain validation to the actual node backend.
                    // Geometry::prepare would also run a dense root validator.
                    const Vector<Scalar> q = validated.weights.cwiseProduct(
                        detail::projectedCurvature(data, &validated.weights));
                    return q.array() + options_.path.beta;
                }
            return model_.coefficients(data, targets, options_.path.beta).kappa;
        }

        /** @brief Compare the fixed adapter with stored original-coordinate
         * data.
         * @param result Stored canonical curvature and optional simplex
         * weights.
         * @param data Centered original design.
         * @param targets Centered original targets.
         * @return True only for identical fixed curvature and weight metadata.
         */
        bool matches(const Result &result, const Matrix<Scalar> &data,
                     const Vector<Scalar> &targets) const
        {
            if (result.refinementPolicy.family != options_.refinement.family ||
                result.refinementPolicy.shrinkFraction !=
                    options_.refinement.shrinkFraction)
                return false;
            if (options_.refinement.enabled())
            {
                const CoordinatePartition partition(result.states, data.cols());
                if (!result.refinement ||
                    result.refinement->kappa.size() !=
                        Index(partition.undecided.size()) ||
                    result.sourceKappa.size() != data.cols() ||
                    result.path.coefficients.kappa.size() != data.cols() ||
                    !(result.sourceKappa.array() ==
                      result.path.coefficients.kappa.array())
                         .all())
                    return false;
                for (Index i = 0; i < data.cols(); ++i)
                    if (result.sourceKappa[i] !=
                        (result.states[i] == CoordinateState::Unknown
                             ? result.refinement
                                   ->kappa[partition.originalToUndecided[i]]
                             : Scalar(0)))
                        return false;
                return true;
            }
            if constexpr (requires { model_.omega; })
                if (model_.omega.size())
                {
                    // Callers have already checked the original target/beta
                    // identity. Identical fixed weights determine identical
                    // geometry; do not repeat projections for every query or
                    // child. Also reject inconsistent stored curvature.
                    return model_.omega.size() == result.path.omega.size() &&
                           (model_.omega.array() == result.path.omega.array())
                               .all() &&
                           result.sourceKappa.size() ==
                               result.path.coefficients.kappa.size() &&
                           (result.sourceKappa.array() ==
                            result.path.coefficients.kappa.array())
                               .all();
                }
            const Vector<Scalar> current = source(data, targets);
            if (current.size() != result.sourceKappa.size() ||
                !(current.array() == result.sourceKappa.array()).all())
                return false;
            if constexpr (requires { model_.omega; })
                return model_.omega.size() == result.path.omega.size() &&
                       (model_.omega.array() == result.path.omega.array())
                           .all();
            return true;
        }

        /** @brief Enumerate a Cartesian assignment space without an integer
         * product.
         * @param choices Permitted labels per local coordinate.
         * @param index Current mixed-radix digit vector, mutated in place.
         * @return False after the last assignment.
         */
        static bool next(const std::vector<RegimeLabels> &choices,
                         std::vector<std::size_t> &index)
        {
            for (std::size_t i = 0; i < index.size(); ++i)
            {
                if (++index[i] < choices[i].size())
                    return true;
                index[i] = 0;
            }
            return false;
        }

        /** @brief Execute one fixed-model continuation component.
         * @param data Original design.
         * @param targets Original targets.
         * @param states Original-coordinate branch partition.
         * @param accepted Synchronous const-segment consumer or disabled
         * marker.
         * @param initial Optional original-coordinate starting point.
         * @param inherited Optional fixed model/geometry to retain, already
         * checked for provenance.
         * @param reusable Optional worker-owned selected/regime caches.
         * @return Owned validated component and explicit partial-search status.
         * @tparam Accepted Concrete observation implementation.
         */
        template <class Accepted>
        Result run(const Matrix<Scalar> &data, const Vector<Scalar> &targets,
                   const CoordinateStates &states, Accepted accepted,
                   const Solution<Scalar> *initial, const Result *inherited,
                   Workspace *reusable) const
        {
            const auto &p = options_.path;
            const Scalar tol = p.feasibilityTolerance > 0
                                   ? p.feasibilityTolerance
                                   : p.tolerance;
            const Scalar eventTol =
                p.eventTolerance > 0 ? p.eventTolerance : p.tolerance;
            const Scalar kktTol = p.stationarityTolerance > 0
                                      ? p.stationarityTolerance
                                      : p.tolerance;
            const int direction =
                p.strategy == Strategy::SequentialFromL2Solution ? 1 : -1;
            const CoordinatePartition partition(states, data.cols());
            const BBProblem<Scalar> problem(data, targets, p.beta, 0,
                                            p.withIntercept, options_.avoidGram,
                                            true);
            Workspace ownedWorkspace;
            auto &cache = reusable ? *reusable : ownedWorkspace;
            Result out;
            out.states = partition.states;
            out.targetIdentity = problem.identity;
            out.requestedDelta = p.delta;
            out.withIntercept = p.withIntercept;
            out.execution = options_.execution;
            out.direction = direction;
            out.refinementPolicy = options_.refinement;
            out.path.beta = p.beta;
            [[maybe_unused]] bool observing = false;
            try
            {
                std::optional<BBReducedNode<Scalar>> nodeReduction;
                auto reduce = [&]() -> const BBReducedNode<Scalar> & {
                    if (!nodeReduction)
                    {
                        BBNode<Scalar> node;
                        node.states = out.states;
                        const auto before = cache.reduction.factorizations;
                        nodeReduction = BBDenseReducer<Scalar>{}.reduce(
                            problem, node, cache.reduction);
                        out.reductionFactorizations =
                            cache.reduction.factorizations - before;
                    }
                    return *nodeReduction;
                };
                if (inherited)
                {
                    out.sourceKappa = inherited->sourceKappa;
                    out.refinement = inherited->refinement;
                }
                else if (options_.refinement.enabled())
                {
                    out.refinement = options_.refinement.select(
                        reduce().data, p.beta, options_.avoidGram);
                    out.sourceKappa = Vector<Scalar>::Zero(data.cols());
                    for (Index j = 0; j < Index(partition.undecided.size());
                         ++j)
                        out.sourceKappa[partition.undecided[std::size_t(j)]] =
                            out.refinement->kappa[j];
                }
                else
                    out.sourceKappa = source(problem.data, problem.targets);
                if (out.sourceKappa.size() != data.cols() ||
                    !out.sourceKappa.allFinite() ||
                    (out.sourceKappa.array() < 0).any())
                    throw std::invalid_argument(
                        "invalid original-index partition curvature");
                Matrix<Scalar> allowed(data.rows(), partition.allowed.size());
                Vector<Scalar> allowedKappa(Index(partition.allowed.size()));
                for (Index j = 0; j < allowed.cols(); ++j)
                {
                    const Index i = partition.allowed[std::size_t(j)];
                    allowed.col(j) = problem.data.col(i);
                    allowedKappa[j] = out.states[i] == CoordinateState::Unknown
                                          ? out.sourceKappa[i]
                                          : Scalar(0);
                }
                CurvatureValidation<Scalar> validation;
                if (allowed.cols())
                    validation = options_.avoidGram
                                     ? ProductKappaValidator<Scalar>{}.validate(
                                           allowed, allowedKappa, p.beta)
                                     : DenseKappaValidator<Scalar>{}.validate(
                                           allowed, allowedKappa, p.beta);
                else
                {
                    validation.status =
                        CurvatureFeasibility::FeasibleWithinTolerance;
                    validation.mathematicallyCertified = true;
                }
                out.path.coefficients = assembleKappaCoefficients(
                    problem.data, problem.targets, out.sourceKappa, p.beta,
                    validation);
                out.path.dataIdentity = out.path.coefficients.dataIdentity;
                out.path.modelVersion = out.path.coefficients.modelVersion;
                if constexpr (requires { model_.omega; })
                {
                    out.path.omega = model_.omega;
                    for (Scalar value : model_.omega)
                        out.path.modelVersion =
                            curvatureIdentity(out.path.modelVersion, value);
                }
                out.identity = (out.path.modelVersion ^ problem.identity ^
                                partition.identity) *
                               1099511628211ULL;
                out.identity = curvatureIdentity(out.identity, p.delta);
                out.identity = curvatureIdentity(
                    out.identity, Scalar(std::numeric_limits<Scalar>::digits));
                out.identity =
                    curvatureIdentity(out.identity, Scalar(options_.execution));
                out.identity =
                    curvatureIdentity(out.identity, Scalar(direction));
                out.identity = curvatureIdentity(
                    out.identity, Scalar(options_.refinement.family));
                out.identity = curvatureIdentity(
                    out.identity, options_.refinement.shrinkFraction);
                if (validation.status !=
                    CurvatureFeasibility::FeasibleWithinTolerance)
                {
                    out.status =
                        validation.status == CurvatureFeasibility::Infeasible
                            ? PartitionPathStatus::InvalidCurvature
                            : PartitionPathStatus::NumericalFailure;
                    out.path.status = Native::Status::NumericalFailure;
                    return out;
                }
                out.curvatureFeasible = true;
                if (p.cancellation.stop_requested())
                {
                    out.status = PartitionPathStatus::Cancelled;
                    out.path.status = Native::Status::Cancelled;
                    return out;
                }

                const auto executionIsEliminatedSelection =
                    (options_.execution ==
                     PartitionExecution::EliminateSelected);
                const BBReducedNode<Scalar> *reduction =
                    executionIsEliminatedSelection ? &reduce() : nullptr;
                const Matrix<Scalar> &localData =
                    executionIsEliminatedSelection ? reduction->data : allowed;
                const Vector<Scalar> &localTargets =
                    executionIsEliminatedSelection ? reduction->targets
                                                   : problem.targets;
                out.localToOriginal = executionIsEliminatedSelection
                                          ? reduction->free
                                          : partition.allowed;
                Vector<Scalar> &kappa = allowedKappa;
                if (executionIsEliminatedSelection)
                {
                    kappa.resize(localData.cols());
                    for (Index j = 0; j < kappa.size(); ++j)
                        kappa[j] =
                            out.sourceKappa[out.localToOriginal[std::size_t(
                                j)]];
                }

                const auto coefficients = assembleKappaCoefficients(
                    localData, localTargets, kappa, p.beta, validation);
                const auto advanceIdentity =
                    (coefficients.dataIdentity ^ coefficients.modelVersion ^
                     partition.identity ^ std::uint64_t(options_.execution)) *
                    1099511628211ULL;
                if (cache.advanceIdentity != advanceIdentity)
                {
                    cache.regimes.clear();
                    cache.advanceIdentity = advanceIdentity;
                }
                cache.regimes.resize(p.workers);
                const Vector<Scalar> c = localData.transpose() * localTargets;
                const Index n = localData.cols();
                auto lift = [&](const Vector<Scalar> &value, Scalar delta,
                                bool computeGradient = true) {
                    Solution<Scalar> point;
                    if (reduction)
                        point = reduction->reconstruct(problem, value);
                    else
                    {
                        point.x = Vector<Scalar>::Zero(data.cols());
                        for (Index j = 0; j < n; ++j)
                            point.x[out.localToOriginal[std::size_t(j)]] =
                                value[j];
                        point.intercept = problem.intercept(point.x);
                    }
                    point.delta = delta;
                    if (computeGradient)
                        point.grad = problem.data.transpose() *
                                     (problem.data * point.x - problem.targets);
                    return point;
                };
                // Validation and segment storage visit the same endpoints and
                // midpoints. Keep a small exact-key cache inside this fit,
                // after worker joins: model, partition and target are fixed.
                // Never retain this evidence in a cross-node workspace.
                struct EvaluatedPoint
                {
                    Vector<Scalar> value;
                    Scalar delta;
                    CurvatureEvaluation<Scalar> evaluation;
                };
                std::vector<EvaluatedPoint> evaluations;
                evaluations.reserve(8);
                std::size_t nextEvaluation = 0;
                auto evidence = [&](const Vector<Scalar> &value, Scalar delta) {
                    for (const auto &entry : evaluations)
                        if (entry.delta == delta &&
                            (entry.value.array() == value.array()).all())
                            return entry.evaluation;
                    // evaluateCurvature independently computes its raw loss
                    // gradient; a gradient in the lifted point is unused.
                    auto evaluation = evaluateCurvature(
                        data, targets, out.path.coefficients,
                        lift(value, delta, false), p.beta, Scalar(0),
                        p.withIntercept,
                        Scalar(64) * std::numeric_limits<Scalar>::epsilon(),
                        out.states);
                    EvaluatedPoint entry{value, delta, evaluation};
                    if (evaluations.size() < 8)
                        evaluations.push_back(std::move(entry));
                    else
                    {
                        evaluations[nextEvaluation] = std::move(entry);
                        nextEvaluation = (nextEvaluation + 1) % 8;
                    }
                    return evaluation;
                };
                auto valid = [&](const Vector<Scalar> &value, Scalar delta) {
                    if (!value.allFinite() || !std::isfinite(delta) ||
                        delta < 0)
                        return false;
                    const auto e = evidence(value, delta);
                    return validation_.valid(e, kktTol);
                };
                auto ridge = [&](const Matrix<Scalar> &design) {
                    if (!design.cols())
                        return Vector<Scalar>{};
                    ++out.path.factorizations;
                    auto seed = LDLTL2Regressor<Scalar>(p.beta, false,
                                                        options_.avoidGram)
                                    .fit(design, localTargets);
                    const Vector<Scalar> rhs =
                        design.transpose() * localTargets;
                    const Vector<Scalar> residual =
                        design.transpose() * (design * seed.x - localTargets) +
                        p.beta * seed.x;
                    // Recovering A^T*y from a sample-space solve can lose
                    // accuracy for small beta. Refine before fixing the anchor.
                    if (residual.norm() > kktTol * (1 + rhs.norm()))
                    {
                        seed.delta = 0;
                        seed = correction_.correct(
                            design, localTargets,
                            CoordinateStates::Constant(
                                design.cols(), CoordinateState::Nonzero),
                            Vector<Scalar>::Zero(design.cols()), p.beta, false,
                            options_.avoidGram, kktTol,
                            options_.maximumCorrectionSweeps, seed);
                    }
                    return seed.x;
                };
                Vector<Scalar> low = ridge(localData);
                std::vector<Index> unrestricted;
                for (Index i = 0; i < n; ++i)
                    if (kappa[i] == 0)
                        unrestricted.push_back(i);
                Matrix<Scalar> highData(localData.rows(), unrestricted.size());
                for (Index j = 0; j < highData.cols(); ++j)
                    highData.col(j) =
                        localData.col(unrestricted[std::size_t(j)]);
                const Vector<Scalar> highRidge = ridge(highData);
                Vector<Scalar> high = Vector<Scalar>::Zero(n);
                for (Index j = 0; j < highRidge.size(); ++j)
                    high[unrestricted[std::size_t(j)]] = highRidge[j];
                Scalar lowDelta = std::numeric_limits<Scalar>::infinity(),
                       highDelta = 0;
                const Vector<Scalar> highGradient =
                    localData.transpose() * (localData * high - localTargets) +
                    p.beta * high;
                for (Index i = 0; i < n; ++i)
                    if (kappa[i] > 0)
                    {
                        if (!(coefficients.a[i] > 0) ||
                            !(coefficients.h[i] > 0))
                            throw std::overflow_error(
                                "unrepresentable partition threshold");
                        if (low[i] != 0)
                            lowDelta = std::min(
                                lowDelta, std::abs(low[i]) / coefficients.h[i]);
                        highDelta =
                            std::max(highDelta, std::abs(highGradient[i]) /
                                                    coefficients.a[i]);
                    }
                if (!std::isfinite(highDelta) || !valid(low, 0) ||
                    !valid(high, highDelta))
                {
                    out.status = PartitionPathStatus::NumericalFailure;
                    out.path.status = Native::Status::NumericalFailure;
                    out.message =
                        "analytic endpoint failed optimality validation";
                    return out;
                }
                out.path.ridgePlateau = lift(low, lowDelta);
                out.path.zeroPlateau = lift(high, highDelta);
                const Scalar target =
                    p.delta < 0 ? (direction > 0 ? highDelta : Scalar(0))
                                : p.delta;
                Vector<Scalar> x = direction > 0 ? low : high;
                Scalar delta = direction > 0 ? std::min(lowDelta, target)
                                             : std::max(highDelta, target);
                if (initial)
                {
                    if (initial->x.size() != data.cols() ||
                        !initial->x.allFinite() ||
                        !std::isfinite(initial->delta) || initial->delta < 0 ||
                        Scalar(direction) * (target - initial->delta) < 0)
                        throw std::invalid_argument(
                            "invalid partition path starting point/direction");
                    const auto corrected = correction_.correct(
                        data, targets, out.states, out.sourceKappa, p.beta,
                        p.withIntercept, options_.avoidGram, kktTol,
                        options_.maximumCorrectionSweeps, *initial);
                    delta = initial->delta;
                    for (Index j = 0; j < n; ++j)
                        x[j] = corrected.x[out.localToOriginal[std::size_t(j)]];
                    out.corrected = true;
                    if (!valid(x, delta))
                    {
                        out.status = PartitionPathStatus::CorrectionFailed;
                        out.path.status = Native::Status::NumericalFailure;
                        return out;
                    }
                }
                out.path.solution = lift(x, delta);
                out.path.evaluation = evidence(x, delta);
                Advance advance{strategies_};
                auto &workerStates = cache.regimes;
                auto &workspace = workerStates.front();
                // Fit-local caches cannot outlive the transformed node design.
                std::vector<typename PartitionRegimeBuilder<Scalar>::Workspace>
                    assembly(p.workers);
                std::vector<Index> directionCoordinates;
                auto build = [&](const Builder &builder,
                                 const RegimeLabels &key, std::size_t worker) {
                    if constexpr (requires {
                                      builder.build(localData, c, coefficients,
                                                    p.beta, key,
                                                    assembly[worker],
                                                    &directionCoordinates);
                                  })
                        return builder.build(
                            localData, c, coefficients, p.beta, key,
                            assembly[worker],
                            p.virtualAlternatives && p.directionFirst &&
                                    p.stopping ==
                                        Native::StoppingMode::FirstPositive &&
                                    p.progress !=
                                        PathProgress::CertifiedFullCell
                                ? &directionCoordinates
                                : nullptr);
                    else if constexpr (requires {
                                           builder.build(localData, c,
                                                         coefficients, p.beta,
                                                         key, assembly[worker]);
                                       })
                        return builder.build(localData, c, coefficients, p.beta,
                                             key, assembly[worker]);
                    else
                        return builder.build(localData, c, coefficients, p.beta,
                                             key);
                };
                auto append = [&](const Vector<Scalar> &begin, Scalar first,
                                  const Vector<Scalar> &end, Scalar last,
                                  const RegimeLabels &key, bool relocation) {
                    Segment segment;
                    segment.begin = lift(begin, first);
                    segment.end = lift(end, last);
                    segment.relocation = relocation;
                    segment.beginEvaluation = evidence(begin, first);
                    segment.endEvaluation = evidence(end, last);
                    const auto middle = evidence(
                        Vector<Scalar>((begin + end) / 2), (first + last) / 2);
                    segment.optimalityResidual =
                        std::max({segment.beginEvaluation->normalizedKkt,
                                  segment.endEvaluation->normalizedKkt,
                                  middle.normalizedKkt});
                    ValuePolynomial value;
                    value.origin = first;
                    value.value = segment.beginEvaluation->relaxationPrimal;
                    if (last != first)
                    {
                        const Scalar h = last - first;
                        const Scalar v1 =
                            segment.endEvaluation->relaxationPrimal;
                        value.quadratic =
                            Scalar(2) *
                            (v1 + value.value -
                             Scalar(2) * middle.relaxationPrimal) /
                            (h * h);
                        value.linear =
                            (v1 - value.value) / h - value.quadratic * h;
                        value.valid = std::isfinite(value.linear) &&
                                      std::isfinite(value.quadratic);
                    }
                    out.values.push_back(value);
                    out.regimes.push_back(key);
                    out.path.segments.push_back(std::move(segment));
                    out.path.solution = out.path.segments.back().end;
                    out.path.evaluation =
                        out.path.segments.back().endEvaluation;
                    if constexpr (!std::same_as<Accepted,
                                                NoPartitionPathObservation>)
                    {
                        observing = true;
                        accepted(std::as_const(out.path.segments.back()));
                        observing = false;
                    }
                };
                if (!initial && direction > 0 && p.delta < 0 && delta > 0)
                    append(low, 0, low, delta, {}, false);
                RegimeLabels previous(std::size_t(n), 0);
                while (Scalar(direction) * (target - delta) > 0)
                {
                    if (p.cancellation.stop_requested())
                    {
                        out.status = PartitionPathStatus::Cancelled;
                        break;
                    }
                    if (out.path.segments.size() >= p.maximumSegments)
                    {
                        out.status = PartitionPathStatus::SegmentLimit;
                        break;
                    }
                    const Vector<Scalar> g =
                        localData.transpose() * (localData * x - localTargets) +
                        p.beta * x;
                    std::vector<RegimeLabels> choices(std::size_t(n),
                                                      RegimeLabels{});
                    const Scalar eps =
                        eventTol * (1 + delta + x.norm() + g.norm() / p.beta);
                    for (Index i = 0; i < n; ++i)
                    {
                        auto &list = choices[std::size_t(i)];
                        if (kappa[i] == 0)
                            list.push_back(5);
                        else
                        {
                            if (std::abs(x[i]) <= eps &&
                                std::abs(g[i]) <=
                                    coefficients.a[i] * delta + eps)
                                list.push_back(0);
                            for (int sign : {1, -1})
                            {
                                const Scalar aligned = Scalar(sign) * x[i];
                                if (aligned >= -eps &&
                                    aligned <=
                                        coefficients.h[i] * delta + eps &&
                                    std::abs(g[i] - kappa[i] * x[i] +
                                             Scalar(sign) * coefficients.a[i] *
                                                 delta) <= eps)
                                    list.push_back(sign > 0 ? 1 : 2);
                                if (aligned >=
                                        coefficients.h[i] * delta - eps &&
                                    std::abs(g[i]) <= eps)
                                    list.push_back(sign > 0 ? 3 : 4);
                            }
                        }
                        if (list.empty())
                        {
                            out.status = PartitionPathStatus::NumericalFailure;
                            break;
                        }
                    }
                    if (out.status != PartitionPathStatus::Complete)
                        break;
                    PartitionAdvanceRequest<Scalar> request;
                    request.anchor = x;
                    request.delta = delta;
                    request.direction = direction;
                    request.bound = std::abs(target - delta);
                    request.tolerance = tol;
                    request.rankTolerance =
                        p.rankTolerance > 0 ? p.rankTolerance : p.tolerance;
                    request.eventTolerance = eventTol;
                    request.progressTolerance = p.progressTolerance;
                    request.maximumPivots = p.maximumPivots;
                    request.firstPositive =
                        p.stopping == Native::StoppingMode::FirstPositive &&
                        p.progress != PathProgress::CertifiedFullCell;
                    request.directionFirst =
                        p.directionFirst && request.firstPositive;
                    request.virtualAlternatives =
                        request.directionFirst && p.virtualAlternatives;
                    request.maximumDirectionUpdates = p.maximumDirectionUpdates;
                    if (request.virtualAlternatives)
                    {
                        directionCoordinates.clear();
                        for (Index i = 0; i < n; ++i)
                            if (std::any_of(
                                    choices[std::size_t(i)].begin(),
                                    choices[std::size_t(i)].end(),
                                    [](int label) { return label != 0; }))
                                directionCoordinates.push_back(i);
                    }
                    request.reuse = p.reuseDictionary;
                    request.cancellation = p.cancellation;
                    const detail::BoundaryKeyLayout boundaryLayout(
                        request.virtualAlternatives ||
                                p.progress == PathProgress::CertifiedFullCell
                            ? std::span<const RegimeLabels>{}
                            : std::span<const RegimeLabels>{choices});
                    std::set<detail::BoundaryKey> visited;
                    std::size_t tested = 0;
                    bool inconclusive = false;
                    PartitionAdvanceResult<Scalar> chosen;
                    RegimeLabels chosenKey;
                    auto positive =
                        [&](const PartitionAdvanceResult<Scalar> &result) {
                            return result.step > 0 &&
                                   delta + Scalar(direction) * result.step !=
                                       delta &&
                                   !(p.progressTolerance > 0 &&
                                     result.step <=
                                         p.progressTolerance * (1 + delta) &&
                                     result.step <
                                         request.bound * Scalar(.5)) &&
                                   result.step <= request.bound * (1 + tol) &&
                                   (result.status == PathLPStatus::Optimal ||
                                    result.status == PathLPStatus::Positive);
                        };
                    auto record =
                        [&](const PartitionAdvanceResult<Scalar> &result) {
                            ++tested;
                            ++out.path.assignments;
                            out.path.singularAssignments += result.singular;
                            out.path.pivots += result.pivots;
                            out.path.factorizations += result.factorizations;
                            out.path.updates += result.updates;
                            out.factorReuses += result.reuses;
                            out.path.directionReuses += result.reuses;
                            out.path.virtualRefreshes +=
                                result.virtualRefreshes;
                            out.path.directionRetries +=
                                result.directionRetries;
                            if (result.status == PathLPStatus::WorkLimit)
                                out.status = PartitionPathStatus::WorkLimit;
                            else if (result.status == PathLPStatus::Cancelled)
                                out.status = PartitionPathStatus::Cancelled;
                            else if (result.status ==
                                         PathLPStatus::NumericalFailure ||
                                     result.status == PathLPStatus::Unbounded)
                                inconclusive = true;
                        };
                    auto test = [&](const RegimeLabels &key) {
                        auto result = advance.advance(build(builder_, key, 0),
                                                      request, workspace);
                        record(result);
                        if (positive(result))
                        {
                            chosen = std::move(result);
                            chosenKey = key;
                            return true;
                        }
                        out.lastBlockers.clear();
                        for (Index j : result.blockers)
                            out.lastBlockers.push_back(
                                out.localToOriginal[std::size_t(j)]);
                        chosen.blockers = std::move(result.blockers);
                        return false;
                    };
                    RegimeLabels key(std::size_t(n), 0);
                    for (Index i = 0; i < n; ++i)
                    {
                        const auto &list = choices[std::size_t(i)];
                        key[std::size_t(i)] =
                            std::find(list.begin(), list.end(),
                                      previous[std::size_t(i)]) != list.end()
                                ? previous[std::size_t(i)]
                                : list.front();
                    }
                    if (request.virtualAlternatives)
                    {
                        const auto search = detail::searchVirtualAssignments(
                            choices, key, p.maximumAssignments, p.cancellation,
                            [&](const RegimeLabels &assignment) {
                                return out.status ==
                                           PartitionPathStatus::Complete &&
                                       test(assignment);
                            },
                            [&] { return chosen.blockers; }, BlockerSelection{},
                            [&]()
                                -> std::optional<detail::VirtualSearchStatus> {
                                if (out.status ==
                                    PartitionPathStatus::WorkLimit)
                                    return detail::VirtualSearchStatus::
                                        WorkLimit;
                                if (out.status ==
                                    PartitionPathStatus::Cancelled)
                                    return detail::VirtualSearchStatus::
                                        Cancelled;
                                return std::nullopt;
                            });
                        if (out.status == PartitionPathStatus::Complete &&
                            !(chosen.step > 0))
                        {
                            if (search ==
                                detail::VirtualSearchStatus::WorkLimit)
                                out.status = PartitionPathStatus::WorkLimit;
                            else if (search ==
                                     detail::VirtualSearchStatus::Cancelled)
                                out.status = PartitionPathStatus::Cancelled;
                            else
                                inconclusive = true;
                        }
                    }
                    if (!request.virtualAlternatives &&
                        p.blockingAcceleration &&
                        p.progress != PathProgress::CertifiedFullCell)
                        while (
                            tested < p.maximumAssignments &&
                            visited.insert(boundaryLayout.encode(key)).second)
                        {
                            if (test(key) ||
                                out.status != PartitionPathStatus::Complete)
                                break;
                            if (chosen.blockers.empty())
                                break;
                            const auto blockers =
                                chosen.blockers; // Freeze before simultaneous
                                                 // switches.
                            for (Index j : blockers)
                            {
                                const auto &list = choices[std::size_t(j)];
                                const auto found =
                                    std::find(list.begin(), list.end(),
                                              key[std::size_t(j)]);
                                if (list.size() > 1)
                                    key[std::size_t(j)] =
                                        list[(std::size_t(found -
                                                          list.begin()) +
                                              1) %
                                             list.size()];
                            }
                        }
                    std::vector<std::size_t> digits(std::size_t(n), 0);
                    bool more = true;
                    while (!request.virtualAlternatives && !(chosen.step > 0) &&
                           more &&
                           out.status == PartitionPathStatus::Complete &&
                           p.progress != PathProgress::CertifiedFullCell)
                    {
                        std::vector<RegimeLabels> batch;
                        while (more && batch.size() < p.workers)
                        {
                            for (Index i = 0; i < n; ++i)
                                key[std::size_t(i)] =
                                    choices[std::size_t(i)]
                                           [digits[std::size_t(i)]];
                            if (visited.insert(boundaryLayout.encode(key))
                                    .second)
                            {
                                if (tested + batch.size() >=
                                    p.maximumAssignments)
                                {
                                    out.status = PartitionPathStatus::WorkLimit;
                                    break;
                                }
                                batch.push_back(key);
                            }
                            more = next(choices, digits);
                        }
                        if (batch.empty())
                            break;
                        std::atomic<std::size_t> winner(batch.size());
                        auto results = strategies_.searchExecutor.execute(
                            batch.size(), p.workers, [&](std::size_t i) {
                                Advance workerAdvance{strategies_};
                                Builder workerBuilder = builder_;
                                auto result = workerAdvance.advance(
                                    build(workerBuilder, batch[i], i), request,
                                    workerStates[i]);
                                if (positive(result))
                                {
                                    std::size_t expected = batch.size();
                                    winner.compare_exchange_strong(expected, i);
                                }
                                return result;
                            });
                        for (const auto &result : results)
                            record(result);
                        std::size_t selected = batch.size();
                        if (p.selection == Native::Selection::Fast)
                            selected = winner.load();
                        else
                            for (std::size_t i = 0; i < results.size(); ++i)
                                if (positive(results[i]))
                                {
                                    selected = i;
                                    break;
                                }
                        if (selected < batch.size())
                        {
                            chosen = std::move(results[selected]);
                            chosenKey = batch[selected];
                            out.status = PartitionPathStatus::Complete;
                        }
                    }
                    Vector<Scalar> destination = x;
                    if (!(chosen.step > 0) &&
                        out.status == PartitionPathStatus::Complete &&
                        p.progress != PathProgress::Fast &&
                        relocation_.enabled(p.relocation))
                    {
                        std::vector<RegimeLabels> cells(std::size_t(n),
                                                        RegimeLabels{});
                        for (Index i = 0; i < n; ++i)
                            cells[std::size_t(i)] =
                                kappa[i] == 0 ? RegimeLabels{5}
                                              : RegimeLabels{0, 1, 2, 3, 4};
                        digits.assign(std::size_t(n), 0);
                        more = true;
                        std::size_t testedCells = 0;
                        while (more && !(chosen.step > 0) &&
                               out.status == PartitionPathStatus::Complete)
                        {
                            std::vector<RegimeLabels> batch;
                            while (more && batch.size() < p.workers)
                            {
                                if (testedCells + batch.size() >=
                                    p.maximumCells)
                                {
                                    out.status = PartitionPathStatus::WorkLimit;
                                    break;
                                }
                                for (Index i = 0; i < n; ++i)
                                    key[std::size_t(i)] =
                                        cells[std::size_t(i)]
                                             [digits[std::size_t(i)]];
                                batch.push_back(key);
                                more = next(cells, digits);
                            }
                            if (batch.empty())
                                break;
                            std::atomic<std::size_t> winner(batch.size());
                            auto results = strategies_.searchExecutor.execute(
                                batch.size(), p.workers, [&](std::size_t i) {
                                    Builder workerBuilder = builder_;
                                    Search workerSearch = search_;
                                    auto result = workerSearch.cell(
                                        build(workerBuilder, batch[i], i),
                                        request, strategies_.regimeSolver);
                                    if (result.step > 0 &&
                                        delta + Scalar(direction) *
                                                    result.step !=
                                            delta)
                                    {
                                        std::size_t expected = batch.size();
                                        winner.compare_exchange_strong(expected,
                                                                       i);
                                    }
                                    return result;
                                });
                            testedCells += results.size();
                            out.path.cells += results.size();
                            std::size_t selected =
                                p.selection == Native::Selection::Fast
                                    ? winner.load()
                                    : batch.size();
                            for (std::size_t i = 0; i < results.size(); ++i)
                            {
                                out.path.pivots += results[i].pivots;
                                if (results[i].status ==
                                    PathLPStatus::WorkLimit)
                                    out.status = PartitionPathStatus::WorkLimit;
                                else if (results[i].status ==
                                         PathLPStatus::Cancelled)
                                    out.status = PartitionPathStatus::Cancelled;
                                else if (results[i].status ==
                                             PathLPStatus::NumericalFailure ||
                                         results[i].status ==
                                             PathLPStatus::Unbounded)
                                    inconclusive = true;
                                if (p.selection ==
                                        Native::Selection::Deterministic &&
                                    selected == batch.size() &&
                                    results[i].step > 0 &&
                                    delta + Scalar(direction) *
                                                results[i].step !=
                                        delta)
                                    selected = i;
                            }
                            if (selected < batch.size())
                            {
                                destination =
                                    std::move(results[selected].destination);
                                chosen.endpoint =
                                    std::move(results[selected].endpoint);
                                chosen.step = results[selected].step;
                                chosenKey = batch[selected];
                                out.status = PartitionPathStatus::Complete;
                            }
                        }
                    }
                    if (!(chosen.step > 0))
                    {
                        if (out.status == PartitionPathStatus::Complete)
                            out.status =
                                inconclusive
                                    ? PartitionPathStatus::NumericalFailure
                                    : PartitionPathStatus::ExhaustedSearch;
                        break;
                    }
                    Scalar nextDelta = 0;
                    auto normalizeStep = [&]() {
                        if (std::abs(chosen.step - request.bound) <=
                            tol * (1 + request.bound))
                        {
                            chosen.endpoint =
                                destination +
                                (request.bound / chosen.step) *
                                    (chosen.endpoint - destination);
                            chosen.step = request.bound;
                        }
                        nextDelta =
                            chosen.step == request.bound
                                ? target
                                : delta + Scalar(direction) * chosen.step;
                        return chosen.step <= request.bound;
                    };
                    auto validSegment = [&]() {
                        return valid(destination, delta) &&
                               valid(chosen.endpoint, nextDelta) &&
                               valid(Vector<Scalar>((x + destination) / 2),
                                     delta) &&
                               valid(Vector<Scalar>(
                                         (destination + chosen.endpoint) / 2),
                                     (delta + nextDelta) / 2);
                    };
                    if (!normalizeStep())
                    {
                        out.status = PartitionPathStatus::NumericalFailure;
                        break;
                    }
                    bool segmentValid = validSegment();
                    if (!segmentValid && request.directionFirst)
                    {
                        // Long float rays can amplify the anchor's stationarity
                        // roundoff in the independent Fenchel gap. Retry this
                        // same fixed-anchor assignment with the legacy refined
                        // endpoint. It must pass the unchanged full-model
                        // checks.
                        auto reference = request;
                        reference.directionFirst = false;
                        reference.virtualAlternatives = false;
                        reference.firstPositive = false;
                        reference.maximumPivots -=
                            std::min(reference.maximumPivots, chosen.pivots);
                        auto retried = advance.advance(
                            builder_.build(localData, c, coefficients, p.beta,
                                           chosenKey),
                            reference, workspace);
                        out.path.pivots += retried.pivots;
                        out.path.factorizations += retried.factorizations;
                        out.path.updates += retried.updates;
                        out.factorReuses += retried.reuses;
                        out.path.singularAssignments +=
                            retried.singular && !chosen.singular;
                        if (retried.status == PathLPStatus::Cancelled ||
                            retried.status == PathLPStatus::WorkLimit)
                        {
                            out.status =
                                retried.status == PathLPStatus::Cancelled
                                    ? PartitionPathStatus::Cancelled
                                    : PartitionPathStatus::WorkLimit;
                            break;
                        }
                        if (positive(retried))
                        {
                            chosen = std::move(retried);
                            if (!normalizeStep())
                            {
                                out.status =
                                    PartitionPathStatus::NumericalFailure;
                                break;
                            }
                        }
                    }
                    if (request.directionFirst && !segmentValid)
                        segmentValid = validSegment();
                    if (!segmentValid)
                    {
                        out.status = PartitionPathStatus::NumericalFailure;
                        break;
                    }
                    if (p.extendFirstPositive && request.firstPositive)
                    {
                        const Scalar extended = detail::extendOptimalityRay(
                            localData, localTargets, coefficients, p.beta,
                            destination, chosen.endpoint, delta, direction,
                            chosen.step, request.bound, kktTol, p.cancellation);
                        if (p.cancellation.stop_requested())
                        {
                            out.status = PartitionPathStatus::Cancelled;
                            break;
                        }
                        if (extended > chosen.step)
                        {
                            const Vector<Scalar> endpoint =
                                destination +
                                extended * ((chosen.endpoint - destination) /
                                            chosen.step);
                            const Scalar threshold =
                                extended == request.bound
                                    ? target
                                    : delta + Scalar(direction) * extended;
                            if (valid(endpoint, threshold) &&
                                valid(Vector<Scalar>((destination + endpoint) /
                                                     2),
                                      (delta + threshold) / 2))
                            {
                                chosen.endpoint = endpoint;
                                chosen.step = extended;
                                nextDelta = threshold;
                            }
                        }
                    }
                    if ((destination - x).norm() >
                        tol * Scalar(10) * (1 + x.norm()))
                    {
                        if (out.path.segments.size() + 2 > p.maximumSegments)
                        {
                            out.status = PartitionPathStatus::SegmentLimit;
                            break;
                        }
                        append(x, delta, destination, delta, chosenKey, true);
                        ++out.path.relocations;
                    }
                    append(destination, delta, chosen.endpoint, nextDelta,
                           chosenKey, false);
                    x = std::move(chosen.endpoint);
                    delta = nextDelta;
                    previous = std::move(chosenKey);
                }
                if (p.delta < 0 && out.status == PartitionPathStatus::Complete)
                {
                    const Vector<Scalar> &terminal = direction > 0 ? high : low;
                    if ((x - terminal).norm() >
                        tol * Scalar(10) * (1 + terminal.norm()))
                    {
                        if (!relocation_.enabled(p.relocation))
                            out.status = PartitionPathStatus::DegenerateStall;
                        else if (out.path.segments.size() >= p.maximumSegments)
                            out.status = PartitionPathStatus::SegmentLimit;
                        else if (!valid(Vector<Scalar>((x + terminal) / 2),
                                        delta))
                            out.status = PartitionPathStatus::NumericalFailure;
                        else
                        {
                            append(x, delta, terminal, delta, {}, true);
                            x = terminal;
                            ++out.path.relocations;
                        }
                    }
                }
                out.path.solution = lift(x, delta);
                out.path.evaluation = evidence(x, delta);
                finalize(out, direction);
                return out;
            }
            catch (const std::runtime_error &error)
            {
                if constexpr (!std::same_as<Accepted,
                                            NoPartitionPathObservation>)
                    if (observing)
                        throw;
                out.status = PartitionPathStatus::NumericalFailure;
                out.path.status = Native::Status::NumericalFailure;
                out.message = error.what();
                if (out.path.ridgePlateau && out.path.zeroPlateau)
                    finalize(out, direction);
                return out;
            }
        }
    };

    /** @brief Baseline BCR continuation on a paid partition.
     * @tparam Scalar Floating-point type.
     * @tparam Strategies Existing static numerical composition.
     */
    template <std::floating_point Scalar,
              class Strategies = PathStrategies<Scalar>>
    using PartitionBCRKSI =
        PartitionContinuation<Scalar, BCRKSIModel<Scalar>, Strategies>;

    /** @brief Fixed-simplex-weight continuation on a paid partition.
     * @tparam Scalar Floating-point type.
     * @tparam Strategies Existing static numerical composition.
     */
    template <std::floating_point Scalar,
              class Strategies = PathStrategies<Scalar>>
    using PartitionWBCRKSI =
        PartitionContinuation<Scalar, WBCRKSIModel<Scalar>, Strategies>;

    /** @brief Canonical fixed-OTR continuation on a paid partition.
     * @tparam Scalar Floating-point type.
     * @tparam Strategies Existing static numerical composition.
     */
    template <std::floating_point Scalar,
              class Strategies = PathStrategies<Scalar>>
    using PartitionOTRKSI =
        PartitionContinuation<Scalar, OTRKappaModel<Scalar>, Strategies>;
} // namespace l0l2::linearmodel::leastsquares
