/** @file
 * @brief Optional selected-variable reduction composed with existing detailed
 * CCD and OTR solvers.
 */
#pragma once
#include <l0l2/leastsquares/branchandbound/node.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/directq.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/nodecurvature.hpp>
#include <l0l2/leastsquares/otrsaddle.hpp>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Explicit-state reference or optional dense Schur reduction. */
    enum class PartitionExecution
    {
        ExplicitStates,
        EliminateSelected
    };
    /** @brief Reduction capability/outcome, distinct from numerical point
     * convergence. */
    enum class PartitionReductionStatus
    {
        NotRequested, ///< Explicit-state solver used.
        Applied, ///< Selected elimination and full reconstruction performed.
        UnsupportedZeroRidge, ///< Existing curvature/reduction backends require
                              ///< beta>0.
        UnsupportedExtraRidge ///< Explicit-state fallback used to preserve
                              ///< original-domain semantics.
    };
    /** @brief Detailed point and original/reduced index provenance.
     * @tparam Native Concrete detailed CCD regressor type.
     */
    template <class Native> struct PartitionSolveResult
    {
        std::optional<CCDNodeCurvatureSelection<typename Native::Scalar>>
            refinement;
        ///< Selected node-local geometry, if radial refinement was requested.
        std::optional<typename Native::Result>
            point; ///< Empty for unsupported zero-ridge reduction.
        std::optional<typename Native::Status>
            termination; ///< Inner outcome, including failures with no
                         ///< evaluated full point.
        PartitionReductionStatus reduction =
            PartitionReductionStatus::NotRequested; ///< Actual backend outcome.
        std::uint64_t reductionIdentity =
            0; ///< Target, partition and reduction identity.
        std::vector<Index> localToOriginal; ///< Original indices of reduced
                                            ///< undecided variables.
        std::vector<Index>
            originalToLocal; ///< -1 for selected/excluded coordinates.
    };
    /** @brief Compose explicit-state CCD with the existing cached
     * selected-variable reducer.
     * @details Reduction is opt-in and dense. Explicit-state execution remains
     * available for wide problems. Workspaces must be worker-local.
     * @tparam Scalar Floating-point type.
     * @tparam Native Direct/canonical detailed solver and its static policies.
     * @tparam Reducer Existing selected-system reduction strategy.
     */
    template <std::floating_point Scalar,
              class Native = DirectQWeightedBCRRegressor<Scalar>,
              class Reducer = BBDenseReducer<Scalar>>
    struct PartitionedCurvatureSolver
    {
        using Param =
            typename Native::Param; ///< Existing fixed curvature controls.
        using Result =
            PartitionSolveResult<Native>; ///< Point plus reduction provenance.
        /** @brief Worker-local selected-system cache retained between nodes. */
        struct Workspace
        {
            typename Reducer::Workspace
                reduction; ///< Worker-local selected factorization cache.
        };
        Reducer reducer; ///< Concrete reduction strategy.
        CCDNodeCurvatureRefinement<Scalar> refinement;
        ///< Optional node-local radial geometry for CCD only.
        /** @brief Solve a paid-support node and recover original-coordinate
         * diagnostics.
         * @param data Original finite design.
         * @param targets Original finite targets.
         * @param options Fixed original-index q/kappa and numerical controls.
         * @param states Original-index partition, empty at the root.
         * @param workspace Worker-local selected-system cache.
         * @param execution Explicit reference or opt-in selected elimination.
         * @param warm Optional original-coordinate primal warm result.
         * @param initial Optional original-coordinate primal seed, overriding
         * warm.
         * @return Point/status and explicit reduction capability/provenance.
         */
        Result
        solve(const Matrix<Scalar> &data, const Vector<Scalar> &targets,
              Param options, const CoordinateStates &states,
              Workspace &workspace,
              PartitionExecution execution = PartitionExecution::ExplicitStates,
              const typename Native::Result *warm = nullptr,
              const Vector<Scalar> *initial = nullptr) const
        {
            detail::validateData(data, targets);
            if (!std::isfinite(options.beta) || options.beta < 0 ||
                !std::isfinite(options.delta) || options.delta < 0 ||
                !std::isfinite(options.extraRidge) || options.extraRidge < 0)
                throw std::invalid_argument(
                    "invalid partitioned curvature controls");
            const CoordinatePartition partition(states, data.cols());
            if (execution != PartitionExecution::ExplicitStates &&
                execution != PartitionExecution::EliminateSelected)
                throw std::invalid_argument("invalid partition execution mode");
            refinement.validate();
            if (refinement.enabled() &&
                (options.q.size() || options.kappa.size() ||
                 options.extraRidge != 0))
                throw std::invalid_argument("CCD node refinement requires no "
                                            "fixed q/kappa or extra ridge");
            Result out;
            out.localToOriginal = partition.undecided;
            out.originalToLocal = partition.originalToUndecided;
            if (options.beta == 0)
            {
                out.reduction = PartitionReductionStatus::UnsupportedZeroRidge;
                return out;
            }
            std::optional<BBProblem<Scalar>> problem;
            std::optional<BBReducedNode<Scalar>> nodeReduction;
            if (refinement.enabled() ||
                (execution == PartitionExecution::EliminateSelected &&
                 options.extraRidge == 0))
            {
                problem.emplace(data, targets, options.beta, options.delta,
                                options.withIntercept, options.avoidGram);
                BBNode<Scalar> node;
                node.states = partition.states;
                nodeReduction =
                    reducer.reduce(*problem, node, workspace.reduction);
                if (refinement.enabled())
                {
                    out.refinement = refinement.select(
                        nodeReduction->data, options.beta, options.avoidGram);
                    options.kappa = Vector<Scalar>::Zero(data.cols());
                    for (std::size_t j = 0; j < partition.undecided.size(); ++j)
                        options.kappa[partition.undecided[j]] =
                            out.refinement->kappa[Index(j)];
                    options.allowChangedModelWarmStart = true;
                    out.reductionIdentity = nodeReduction->identity;
                }
            }
            if (execution == PartitionExecution::ExplicitStates ||
                options.extraRidge != 0)
            {
                out.reduction =
                    options.extraRidge != 0 &&
                            execution == PartitionExecution::EliminateSelected
                        ? PartitionReductionStatus::UnsupportedExtraRidge
                        : PartitionReductionStatus::NotRequested;
                out.point =
                    Native(options).solve(data, targets, warm, initial, states);
                out.termination = out.point->status;
                return out;
            }
            if (initial &&
                (initial->size() != data.cols() || !initial->allFinite()))
                throw std::invalid_argument(
                    "invalid original-coordinate partition seed");
            typename Native::Implementation model(options);
            const auto prepared = model.prepare(data, targets, states);
            const auto &reduced = *nodeReduction;
            out.reduction = PartitionReductionStatus::Applied;
            out.reductionIdentity = reduced.identity;
            typename Native::Result point;
            bool warmAccepted = false;
            if (!partition.undecided.empty())
            {
                auto local = options;
                local.q.resize(0);
                local.kappa.resize(Index(partition.undecided.size()));
                local.withIntercept = false;
                for (std::size_t j = 0; j < partition.undecided.size(); ++j)
                    local.kappa[Index(j)] =
                        prepared.coefficients.kappa[partition.undecided[j]];
                std::optional<Vector<Scalar>> seed;
                const Vector<Scalar> *source = initial;
                if (!source && warm && warm->solution.x.size() == data.cols() &&
                    warm->solution.x.allFinite() &&
                    warm->coefficients.dataIdentity ==
                        prepared.coefficients.dataIdentity &&
                    warm->evaluation.beta == options.beta &&
                    warm->evaluation.extraRidge == options.extraRidge &&
                    warm->evaluation.withIntercept == options.withIntercept &&
                    (options.allowChangedModelWarmStart ||
                     partitionDescendsFrom(warm->states, states, data.cols())))
                {
                    bool compatible = options.allowChangedModelWarmStart;
                    if (!compatible &&
                        warm->coefficients.kappa.size() == data.cols())
                    {
                        compatible = true;
                        for (Index j : partition.undecided)
                            compatible &= prepared.coefficients.kappa[j] ==
                                          warm->coefficients.kappa[j];
                    }
                    if (compatible)
                    {
                        source = &warm->solution.x;
                        warmAccepted = true;
                    }
                }
                if (source)
                {
                    seed.emplace(Index(partition.undecided.size()));
                    for (std::size_t j = 0; j < partition.undecided.size(); ++j)
                        (*seed)[Index(j)] = (*source)[partition.undecided[j]];
                }
                point = Native(local).solve(reduced.data, reduced.targets,
                                            nullptr, seed ? &*seed : nullptr);
                if (point.status == Native::Status::NumericalFailure)
                {
                    out.termination = point.status;
                    return out;
                }
                point.solution =
                    reduced.reconstruct(*problem, point.solution.x);
                for (auto &value : point.objectiveHistory)
                    value += reduced.offset;
            }
            else
            {
                point.solution =
                    reduced.reconstruct(*problem, Vector<Scalar>{});
                point.status = Native::Status::Converged;
            }
            point.coefficients = prepared.coefficients;
            point.modelVersion = prepared.version;
            point.states = prepared.states;
            point.partitionIdentity = prepared.partitionIdentity;
            point.warmStartAccepted = warmAccepted;
            Vector<Scalar> residual = data * point.solution.x - targets;
            residual.array() += point.solution.intercept;
            point.solution.grad = data.transpose() * residual;
            point.evaluation = evaluateCurvature(
                data, targets, prepared.coefficients, point.solution,
                options.beta, options.extraRidge, options.withIntercept,
                Scalar(64) * std::numeric_limits<Scalar>::epsilon(), states);
            point.nodeIdentity = point.evaluation.nodeIdentity;
            point.solution.dualityGap =
                point.evaluation.fenchelGap / point.evaluation.gapDivisor;
            using Stop = typename Native::Implementation::StoppingPolicy;
            const bool converged =
                Stop{}.converged(point.evaluation, options.absoluteTolerance,
                                 options.relativeTolerance);
            if (!converged && point.status == Native::Status::Converged)
                point.status = Native::Status::SweepLimit;
            if (partition.undecided.empty() && options.recordHistory)
                point.objectiveHistory.push_back(
                    point.evaluation.relaxationPrimal);
            out.point = std::move(point);
            out.termination = out.point->status;
            return out;
        }
    };
    /** @brief Partition-aware OTR output separating inner lower, saddle upper
     * and actual original candidate.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct PartitionOTRResult
    {
        PartitionReductionStatus reduction =
            PartitionReductionStatus::NotRequested; ///< Actual reduction
                                                    ///< capability.
        std::optional<OTRResult<Scalar>>
            outer; ///< Reduced child-domain outer evidence, with its original
                   ///< scope tags.
        std::optional<Solution<Scalar>>
            solution; ///< Recovered original-coordinate candidate.
        std::optional<CurvatureEvaluation<Scalar>>
            evaluation; ///< Node primal and first-order evidence.
        std::optional<Scalar>
            numericalLower; ///< Achieved inner dual estimate plus paid offset.
        std::optional<Scalar>
            certifiedLowerBound; ///< Empty unless an independent original-node
                                 ///< bound is certified.
        std::optional<Scalar> saddleUpper; ///< Contracted child-domain saddle
                                           ///< upper plus paid offset.
        std::uint64_t reductionIdentity =
            0; ///< Original node and reduction provenance.
        std::vector<Index>
            localToOriginal; ///< Undecided local-to-original map.
        std::vector<Index>
            originalToLocal; ///< Original-to-undecided map, -1 elsewhere.
    };
    /** @brief Optimize curvature in the reduced child domain with the existing
     * outer solver.
     * @tparam Scalar Floating-point type.
     * @tparam Outer Existing scoped OTR outer algorithm.
     * @tparam Reducer Existing cached selected-variable reducer.
     */
    template <std::floating_point Scalar, class Outer = OTRVertexSolver<Scalar>,
              class Reducer = BBDenseReducer<Scalar>>
    struct PartitionedOTRSolver
    {
        Outer outer; ///< Concrete outer algorithm, including its typed inner
                     ///< oracle.
        Reducer reducer; ///< Concrete selected-variable reduction strategy.
        /** @brief Worker-local reduction cache; outer iterates remain
         * node-local. */
        struct Workspace
        {
            typename Reducer::Workspace reduction; ///< Cached selected solves.
        };
        /** @brief Solve a node using a child-domain curvature optimization.
         * @param data Original finite design.
         * @param targets Original finite targets.
         * @param beta Original positive ridge.
         * @param delta Original nonnegative threshold.
         * @param states Original-index paid-support partition.
         * @param options Existing outer controls; imported q must use reduced
         * undecided indices.
         * @param workspace Worker-local selected-system cache.
         * @param withIntercept Center once and recover the original intercept.
         * @return Separately scoped inner/outer/candidate evidence and
         * original-coordinate solution.
         */
        PartitionOTRResult<Scalar>
        solve(const Matrix<Scalar> &data, const Vector<Scalar> &targets,
              Scalar beta, Scalar delta, const CoordinateStates &states,
              const OTROptions<Scalar> &options, Workspace &workspace,
              bool withIntercept = false) const
        {
            detail::validateData(data, targets);
            if (!std::isfinite(beta) || beta < 0 || !std::isfinite(delta) ||
                delta < 0 || !std::isfinite(options.extraRidge) ||
                options.extraRidge < 0)
                throw std::invalid_argument("invalid partitioned OTR target");
            const CoordinatePartition partition(states, data.cols());
            PartitionOTRResult<Scalar> out;
            out.localToOriginal = partition.undecided;
            out.originalToLocal = partition.originalToUndecided;
            if (beta == 0)
            {
                out.reduction = PartitionReductionStatus::UnsupportedZeroRidge;
                return out;
            }
            if (options.extraRidge != 0)
            {
                out.reduction = PartitionReductionStatus::UnsupportedExtraRidge;
                return out;
            }
            BBProblem<Scalar> problem(data, targets, beta, delta,
                                      withIntercept);
            BBNode<Scalar> node;
            node.states = partition.states;
            const auto reduced =
                reducer.reduce(problem, node, workspace.reduction);
            out.reduction = PartitionReductionStatus::Applied;
            out.reductionIdentity = reduced.identity;
            typename DirectQWeightedBCRRegressor<Scalar>::Param full;
            full.beta = beta;
            full.delta = delta;
            full.withIntercept = withIntercept;
            full.kappa = Vector<Scalar>::Zero(data.cols());
            if (!partition.undecided.empty())
            {
                out.outer = outer.solve(reduced.data, reduced.targets, beta,
                                        delta, options);
                if (!out.outer->bestPoint || !out.outer->lower)
                    return out;
                const auto &best = *out.outer->bestPoint;
                out.solution = reduced.reconstruct(problem, best.inner.point.x);
                for (std::size_t j = 0; j < partition.undecided.size(); ++j)
                    full.kappa[partition.undecided[j]] = best.kappa[Index(j)];
                out.numericalLower =
                    best.inner.evaluation.numericalDualEstimate +
                    reduced.offset;
                if (best.inner.certifiedLowerBound)
                    out.certifiedLowerBound =
                        *best.inner.certifiedLowerBound + reduced.offset;
                if (out.outer->upperContracted)
                    out.saddleUpper =
                        out.outer->upperContracted->value + reduced.offset;
            }
            else
                out.solution = reduced.reconstruct(problem, Vector<Scalar>{});
            using Model =
                typename DirectQWeightedBCRRegressor<Scalar>::Implementation;
            const auto prepared = Model(full).prepare(data, targets, states);
            Vector<Scalar> residual = data * out.solution->x - targets;
            residual.array() += out.solution->intercept;
            out.solution->grad = data.transpose() * residual;
            out.evaluation = evaluateCurvature(
                data, targets, prepared.coefficients, *out.solution, beta,
                Scalar(0), withIntercept,
                Scalar(64) * std::numeric_limits<Scalar>::epsilon(), states);
            out.solution->dualityGap =
                out.evaluation->fenchelGap / out.evaluation->gapDivisor;
            if (partition.undecided.empty())
            {
                out.numericalLower = out.evaluation->numericalDualEstimate;
                out.saddleUpper = out.evaluation->relaxationPrimal;
            }
            return out;
        }
    };
} // namespace l0l2::linearmodel::leastsquares
