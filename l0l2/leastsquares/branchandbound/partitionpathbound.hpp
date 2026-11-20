/** @file
 * @brief Node-scoped fixed-curvature partition-path bound adapter.
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <l0l2/leastsquares/branchandbound/engine.hpp>
#include <l0l2/leastsquares/linear/partitioncontinuation.hpp>
#include <optional>
#include <type_traits>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Query partition paths without promoting primal values to bounds.
     * @details Only the numerical dual from a full evaluation at this node's
     * delta enters numericalLower. Strict pruning still requires independent
     * rigorous evidence. The existing candidate channel remains independent.
     * @tparam Scalar Floating-point type.
     * @tparam Model Fixed original-coordinate curvature/weight adapter.
     * @tparam Strategies Existing path numerical policy composition.
     */
    template <std::floating_point Scalar, class Model = BCRKSIModel<Scalar>,
              class Strategies = PathStrategies<Scalar>>
        requires PathModel<Model, Scalar> &&
                 PathStrategyBundle<Strategies, Scalar>
    struct BBPartitionPathBound
    {
        using Path = PartitionContinuation<Scalar, Model, Strategies>;
        ///< Partition-aware fixed-model solver.
        static constexpr bool supportsAvoidGram = true;
        ///< Product preprocessing; active regime systems remain dense.
        static constexpr bool supportsAvoidHessian = true;
        ///< Does not consume the reducer's optional Hessian.
        Model model; ///< Fixed original-index coefficients; no outer
                     ///< optimization.
        typename Path::Options options; ///< Path/correction controls.
        Strategies strategies;          ///< Worker-copied numerical kernels.
        /** @brief Worker-local previous path; no shared numerical state. */
        struct Workspace
        {
            std::optional<typename Path::Result>
                previous; ///< Last scoped path.
            std::uint64_t target =
                0; ///< Original BB target and query parameter.
            std::uint64_t parameter = 0; ///< Fixed adapter fingerprint.
            typename Path::Workspace
                path; ///< Worker-local factorization caches.
        };
        /** @brief Query or correct exactly at the node's requested delta.
         * @param context Original centered target, partition and outer
         * reduction.
         * @param request Numerical accuracy and inner work controls.
         * @param workspace Worker-local prior path.
         * @return Node-scoped numerical dual evidence and an independent primal
         * candidate.
         */
        BBNodeBoundResult<Scalar> solve(const BBNodeContext<Scalar> &context,
                                        const BBBoundRequest<Scalar> &request,
                                        Workspace &workspace) const
        {
            auto out = bbBoundResult(context);
            if (context.reduced.free.empty())
                return out;
            const auto &p = context.problem;
            auto controls = options;
            controls.path.beta = p.beta;
            controls.path.delta = p.delta;
            controls.path.withIntercept =
                false; // BBProblem already centered once.
            controls.path.tolerance = request.tolerance;
            controls.path.maximumAssignments =
                std::max(std::size_t(1), request.maximumWork);
            controls.path.maximumCells =
                std::max(std::size_t(1), request.maximumWork);
            controls.path.maximumPivots =
                std::max(std::size_t(1), request.maximumWork);
            controls.maximumCorrectionSweeps =
                std::max(std::size_t(1), request.maximumWork);
            controls.avoidGram = p.avoidGram || options.avoidGram;
            // The support-tree engine owns the concurrency budget. A chain
            // remains sequential inside each support-tree worker.
            controls.path.workers = 1;
            Path solver(controls, model, strategies);
            typename Path::Result result;
            std::uint64_t parameter = 1469598103934665603ULL;
            parameter =
                curvatureIdentity(parameter, Scalar(options.refinement.family));
            parameter =
                curvatureIdentity(parameter, options.refinement.shrinkFraction);
            if constexpr (requires { model.kappa; })
                for (Scalar value : model.kappa)
                    parameter = curvatureIdentity(parameter, value);
            if constexpr (requires { model.q; })
            {
                parameter = curvatureIdentity(parameter, Scalar(1));
                for (Scalar value : model.q)
                    parameter = curvatureIdentity(parameter, value);
            }
            if constexpr (requires { model.omega; })
            {
                parameter = curvatureIdentity(parameter, Scalar(2));
                for (Scalar value : model.omega)
                    parameter = curvatureIdentity(parameter, value);
            }
            constexpr bool reusable = std::is_empty_v<Model> || requires {
                model.kappa;
            } || requires { model.q; } || requires { model.omega; };
            if (!reusable || workspace.target != p.identity ||
                workspace.parameter != parameter)
                workspace.previous.reset();
            workspace.target = p.identity;
            workspace.parameter = parameter;
            if (workspace.previous && workspace.previous->curvatureFeasible &&
                partitionDescendsFrom(workspace.previous->states,
                                      context.node.states, p.data.cols()) &&
                workspace.previous->path.evaluateDelta(
                    p.delta, Path::Native::Result::Representative::Left))
                result = solver.fitChild(p.data, p.targets, *workspace.previous,
                                         context.node.states, p.delta,
                                         &workspace.path);
            else
                result = solver.fit(p.data, p.targets, context.node.states,
                                    nullptr, &workspace.path);
            if (!result.curvatureFeasible)
                return out;
            auto point = result.solutionAt(p.delta);
            if (!point && result.path.solution.x.size() == p.data.cols())
            {
                auto seed = result.path.solution;
                seed.delta = p.delta;
                point = PartitionPathCCDCorrection<Scalar>{}.correct(
                    p.data, p.targets, context.node.states, result.sourceKappa,
                    p.beta, false, controls.avoidGram, request.tolerance,
                    controls.maximumCorrectionSweeps, seed);
            }
            if (!point)
                return out;
            const auto evaluation = evaluateCurvature(
                p.data, p.targets, result.path.coefficients, *point, p.beta,
                Scalar(0), false,
                Scalar(64) * std::numeric_limits<Scalar>::epsilon(),
                context.node.states);
            if (!std::isfinite(evaluation.relaxationPrimal) ||
                !std::isfinite(evaluation.numericalDualEstimate) ||
                !std::isfinite(evaluation.fenchelGap))
                return out;
            Vector<Scalar> y(context.reduced.free.size());
            for (Index j = 0; j < y.size(); ++j)
                y[j] = point->x[context.reduced.free[std::size_t(j)]];
            out.point = std::move(y);
            out.primal = evaluation.relaxationPrimal;
            out.absoluteGap = evaluation.fenchelGap;
            out.numericalLower = evaluation.numericalDualEstimate;
            out.parameterIdentity = evaluation.modelVersion;
            out.status = evaluation.fenchelGap <=
                                 request.tolerance *
                                     (1 + std::abs(evaluation.relaxationPrimal))
                             ? BBBoundStatus::Converged
                             : BBBoundStatus::Inconclusive;
            workspace.previous = std::move(result);
            return out;
        }
    };
} // namespace l0l2::linearmodel::leastsquares
