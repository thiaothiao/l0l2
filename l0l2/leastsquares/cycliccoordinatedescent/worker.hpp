/** @file
 * @brief Prepared residual workers and detailed diagnostics for coordinate
 * descent.
 */
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <l0l2/leastsquares/l2regressor/solver.hpp>
#include <l0l2/leastsquares/partitions.hpp>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief First-order stopping or bounded-work outcome, never an exact
     * certificate. */
    enum class CoordinateDescentStatus
    {
        Converged,       ///< Global normalized first-order residual passed.
        SweepLimit,      ///< Exact permitted sweep count exhausted.
        Stagnated,       ///< Repeated negligible movement without optimality.
        NumericalFailure ///< Invalid/nonfinite update, objective or
                         ///< certificate.
    };

    /** @brief Numerical objective and optimality evidence for a point.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct CoordinateDescentEvaluation
    {
        Scalar primal = 0;      ///< Actual configured convex objective.
        Scalar absoluteGap = 0; ///< Nonnegative numerical primal-dual gap.
        Scalar numericalDualEstimate =
            0; ///< Primal minus gap; not rigorous rounding.
        Scalar kktInfinity =
            0; ///< Largest active coordinate/intercept stationarity residual.
        Scalar normalizedKkt =
            0; ///< Residual divided by max(1, active gradient infinity norm).
    };

    /** @brief Detailed BCR, Lasso and Elastic Net point result.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct CoordinateDescentResult
    {
        Solution<Scalar>
            solution; ///< Last completely evaluated finite iterate.
        CoordinateDescentStatus status =
            CoordinateDescentStatus::SweepLimit; ///< Termination reason.
        CoordinateDescentEvaluation<Scalar>
            evaluation; ///< Numerical objective and optimality evidence.
        std::uint64_t modelVersion =
            0; ///< Noncryptographic penalty/intercept identity.
        std::uint64_t dataIdentity =
            0; ///< Noncryptographic original design/target identity.
        std::uint64_t stateIdentity = 0; ///< Coordinate restriction identity.
        std::uint64_t nodeIdentity =
            0; ///< Data/model/partition query identity; distinct from primal
               ///< warm validity.
        CoordinateStates states; ///< Original-index partition retained for safe
                                 ///< child primal starts.
        std::optional<PartitionObjectiveValues<Scalar>>
            partitionObjectives; ///< Original sparse values only for a
                                 ///< paid-support model.
        std::optional<Scalar> certifiedLowerBound; ///< Empty for built-in
                                                   ///< floating-point evidence.
        GapNormalization gapNormalization =
            GapNormalization::RelativePrimal; ///< Actual normalized-gap
                                              ///< convention.
        Scalar gapDivisor = 1;     ///< Positive primal, or one at zero.
        std::size_t sweeps = 0;    ///< Fully completed cyclic sweeps.
        std::size_t refreshes = 0; ///< Periodic residual recomputations.
        bool warmStartAccepted =
            false; ///< Matching model/data/restrictions supplied a primal seed.
        std::vector<Scalar> objectiveHistory; ///< Initial and completed-sweep
                                              ///< primal values when requested.
    };

    /** @brief Immutable per-solve geometry; original data are borrowed until
     * workers finish.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct CoordinateDescentPrepared
    {
        Vector<Scalar>
            diagonal; ///< Squared original feature norms, computed once.
        CoordinateStates
            states; ///< Owned restrictions shared read-only by workers.
        std::uint64_t modelVersion = 0; ///< Fixed model fingerprint.
        std::uint64_t dataIdentity = 0; ///< Original design/target fingerprint.
        std::uint64_t stateIdentity = 0; ///< Fixed restriction fingerprint.
    };

    namespace detail
    {
        /** @brief Extend a noncryptographic numerical identity.
         * @param seed Current identity.
         * @param value Scalar to include.
         * @return Extended identity.
         * @tparam Scalar Floating-point type.
         */
        template <std::floating_point Scalar>
        std::uint64_t coordinateIdentity(std::uint64_t seed, Scalar value)
        {
            return (seed ^ std::uint64_t(std::hash<Scalar>{}(value))) *
                   1099511628211ULL;
        }

        /** @brief Validate and prepare column norms and warm-start identities
         * without a Gram matrix.
         * @param data Validated original design.
         * @param targets Validated original targets.
         * @param param Immutable numerical/model controls.
         * @param family Distinguishes penalty families with equal numerical
         * parameters.
         * @param states Validated coordinate restrictions.
         * @return Owned norms and identities shared by independent workers.
         * @tparam Scalar Floating-point type.
         * @tparam Param Model parameter type.
         */
        template <std::floating_point Scalar, class Param>
        CoordinateDescentPrepared<Scalar> prepareCoordinateDescent(
            const Matrix<Scalar> &data, const Vector<Scalar> &targets,
            const Param &param, Scalar family, const CoordinateStates &states)
        {
            CoordinateDescentPrepared<Scalar> prepared;
            prepared.diagonal = data.colwise().squaredNorm().transpose();
            if (!prepared.diagonal.allFinite())
                throw std::overflow_error(
                    "nonfinite coordinate descent column norms");
            auto version = coordinateIdentity(1469598103934665603ULL, family);
            version = coordinateIdentity(version, Scalar(param.hasIntercept));
            if constexpr (requires { param.beta; })
                version = coordinateIdentity(version, param.beta);
            if constexpr (requires { param.delta; })
                version = coordinateIdentity(version, param.delta);
            if constexpr (requires { param.gamma; })
                version = coordinateIdentity(version, param.gamma);
            prepared.modelVersion = version;
            auto identity =
                coordinateIdentity(1469598103934665603ULL, Scalar(data.rows()));
            identity = coordinateIdentity(identity, Scalar(data.cols()));
            for (Scalar value : data.reshaped())
                identity = coordinateIdentity(identity, value);
            for (Scalar value : targets)
                identity = coordinateIdentity(identity, value);
            prepared.dataIdentity = identity;
            prepared.states = states;
            prepared.stateIdentity =
                CoordinatePartition(states, data.cols()).identity;
            return prepared;
        }

        /** @brief Prefer a usable worker, then convergence, then lower
         * first-order residual.
         * @param candidate Candidate result.
         * @param current Current result.
         * @return True if the candidate should replace the current result; ties
         * retain current.
         * @tparam Result Detailed worker result type.
         */
        template <class Result>
        bool preferCoordinateResult(const Result &candidate,
                                    const Result &current)
        {
            using Status = decltype(candidate.status);
            if ((candidate.status == Status::NumericalFailure) !=
                (current.status == Status::NumericalFailure))
                return candidate.status != Status::NumericalFailure;
            if ((candidate.status == Status::Converged) !=
                (current.status == Status::Converged))
                return candidate.status == Status::Converged;
            return candidate.evaluation.normalizedKkt <
                   current.evaluation.normalizedKkt;
        }

        /** @brief Outcome of one sequential coordinate traversal.
         * @tparam Scalar Floating-point type.
         */
        template <std::floating_point Scalar> struct CoordinateSweepResult
        {
            Scalar maximumChange = 0; ///< Largest accepted coordinate movement.
            bool valid =
                true; ///< False when the scalar policy rejects an update.
        };

        /** @brief Apply sequential scalar/cache operations without allocation.
         * @param x Current coefficients, modified in place.
         * @param step Return an optional validated coordinate value.
         * @param apply Update the worker cache for every accepted coordinate,
         * including zero movement.
         * @return Maximum movement and whether all updates were accepted.
         * @tparam Scalar Floating-point type.
         * @tparam Step Static scalar-update callable.
         * @tparam Apply Static cache-update callable.
         */
        template <std::floating_point Scalar, class Step, class Apply>
        CoordinateSweepResult<Scalar>
        cyclicCoordinateSweep(Vector<Scalar> &x, Step &&step, Apply &&apply)
        {
            CoordinateSweepResult<Scalar> result;
            for (Index j = 0; j < x.size(); ++j)
            {
                const auto next = step(j, x[j]);
                if (!next)
                {
                    result.valid = false;
                    return result;
                }
                const Scalar difference = *next - x[j];
                x[j] = *next;
                apply(j, difference);
                if (difference != Scalar(0))
                    result.maximumChange =
                        std::max(result.maximumChange, std::abs(difference));
            }
            return result;
        }

        /** @brief Run a worker with local residuals, explicit statuses and
         * global optimality checks.
         * @param model Immutable scalar model and certificate routines.
         * @param prepared Fixed norms, identities and restrictions.
         * @param data Borrowed original design.
         * @param targets Borrowed original targets.
         * @param ridge Use the existing PCG ridge initialization.
         * @param warm Optional identity-checked previous result.
         * @param initial Optional explicit primal seed, overriding warm and
         * strategy.
         * @return Last evaluated point and actual stopping status.
         * @tparam Model Static model implementation.
         */
        template <class Model>
        typename Model::Result
        runCoordinateDescent(const Model &model,
                             const typename Model::Prepared &prepared,
                             const Matrix<typename Model::Scalar> &data,
                             const Vector<typename Model::Scalar> &targets,
                             bool ridge, const typename Model::Result *warm,
                             const Vector<typename Model::Scalar> *initial)
        {
            using Scalar = typename Model::Scalar;
            using Status = typename Model::Status;
            const auto &param = model.param;
            const auto &states = prepared.states;
            assert(
                prepared.diagonal.size() == data.cols() &&
                (states.size() == 0 || states.size() == data.cols()) &&
                "CCD workers require complete prepared norms and restrictions");
            typename Model::Result result;
            result.modelVersion = prepared.modelVersion;
            result.dataIdentity = prepared.dataIdentity;
            result.stateIdentity = prepared.stateIdentity;
            result.nodeIdentity =
                (prepared.dataIdentity ^ prepared.modelVersion ^
                 prepared.stateIdentity) *
                1099511628211ULL;
            result.states = states;
            Vector<Scalar> x = Vector<Scalar>::Zero(data.cols());
            Scalar intercept = 0;
            try
            {
                if (initial)
                    x = *initial;
                else if (warm && warm->dataIdentity == prepared.dataIdentity &&
                         (warm->stateIdentity == prepared.stateIdentity ||
                          (warm->modelVersion == prepared.modelVersion &&
                           partitionDescendsFrom(warm->states, states,
                                                 data.cols()))) &&
                         (warm->modelVersion == prepared.modelVersion ||
                          param.allowChangedModelWarmStart) &&
                         warm->solution.x.size() == data.cols() &&
                         warm->solution.x.allFinite())
                {
                    x = warm->solution.x;
                    result.warmStartAccepted = true;
                }
                else if (ridge)
                {
                    const Scalar beta = [&] {
                        if constexpr (requires { param.beta; })
                            return param.beta > Scalar(0) ? param.beta
                                                          : Scalar(1);
                        else
                            return Scalar(1);
                    }();
                    auto seed = PCGL2Regressor<Scalar>(beta, param.hasIntercept)
                                    .fit(data, targets, param.innerEpsilon,
                                         param.innerMaximumNumberOfIterations,
                                         {}, states);
                    x = std::move(seed.x);
                    intercept = seed.intercept;
                }
                for (Index j = 0; j < x.size(); ++j)
                    if (states.size() && states[j] == CoordinateState::Zero)
                        x[j] = 0;
                if (param.hasIntercept && (initial || result.warmStartAccepted))
                    intercept = (targets - data * x).mean();
                Vector<Scalar> residual = targets - data * x;
                if (param.hasIntercept)
                    residual.array() -= intercept;
                auto update = [&] {
                    if (!x.allFinite() || !std::isfinite(intercept) ||
                        !residual.allFinite())
                        throw std::runtime_error(
                            "nonfinite coordinate descent iterate");
                    Solution<Scalar> solution(Scalar(0), x);
                    solution.intercept = intercept;
                    if constexpr (requires { param.delta; })
                        solution.delta = param.delta;
                    else
                        solution.delta = 0;
                    Vector<Scalar> lossResidual = data * x - targets;
                    if (param.hasIntercept)
                        lossResidual.array() += intercept;
                    solution.grad = data.transpose() * lossResidual;
                    if (!solution.grad.allFinite() || !lossResidual.allFinite())
                        throw std::runtime_error(
                            "nonfinite coordinate descent loss gradient");
                    const auto certificate = model.computeCertificate(
                        data, targets, states, solution);
                    solution.dualityGap = relativeGap(certificate.primal,
                                                      certificate.absoluteGap);
                    CoordinateDescentEvaluation<Scalar> evaluation;
                    evaluation.primal = certificate.primal;
                    evaluation.absoluteGap = certificate.absoluteGap;
                    evaluation.numericalDualEstimate =
                        certificate.primal - certificate.absoluteGap;
                    evaluation.kktInfinity = param.hasIntercept
                                                 ? std::abs(lossResidual.mean())
                                                 : Scalar(0);
                    Scalar scale = 1;
                    for (Index j = 0; j < x.size(); ++j)
                    {
                        const auto state = states.size()
                                               ? states[j]
                                               : CoordinateState::Unknown;
                        if (state == CoordinateState::Zero)
                            continue;
                        scale = std::max(scale, std::abs(solution.grad[j]));
                        evaluation.kktInfinity =
                            std::max(evaluation.kktInfinity,
                                     model.optimalityResidual(solution.grad[j],
                                                              x[j], state));
                    }
                    evaluation.normalizedKkt = evaluation.kktInfinity / scale;
                    if (!std::isfinite(evaluation.normalizedKkt) ||
                        !std::isfinite(evaluation.numericalDualEstimate))
                        throw std::runtime_error(
                            "nonfinite coordinate descent optimality evidence");
                    result.solution = std::move(solution);
                    result.evaluation = evaluation;
                    result.gapDivisor =
                        certificate.primal > 0 ? certificate.primal : Scalar(1);
                    if constexpr (Model::partitionCapability ==
                                  PartitionCapability::PaidSupport)
                        result.partitionObjectives = evaluatePartitionOriginal(
                            data, targets, result.solution, param.beta,
                            param.beta * param.delta * param.delta, states);
                    if (param.recordHistory)
                        result.objectiveHistory.push_back(evaluation.primal);
                };
                update();
                if (result.evaluation.normalizedKkt <= param.tolerance)
                {
                    result.status = Status::Converged;
                    return result;
                }
                unsigned stagnant = 0;
                for (unsigned sweep = 0;
                     sweep < param.maximumNumberOfIterations; ++sweep)
                {
                    Scalar change = 0;
                    if (param.hasIntercept)
                    {
                        const Scalar next = model.stepIntercept(
                            Scalar(data.rows()),
                            residual.sum() + Scalar(data.rows()) * intercept);
                        const Scalar difference = next - intercept;
                        intercept = next;
                        residual.array() -= difference;
                        change = std::abs(difference);
                    }
                    const auto traversal = cyclicCoordinateSweep(
                        x,
                        [&](Index j, Scalar current) -> std::optional<Scalar> {
                            if (states.size() &&
                                states[j] == CoordinateState::Zero)
                                return current;
                            if (prepared.diagonal[j] == Scalar(0))
                                return Scalar(0);
                            const Scalar correlation =
                                data.col(j).dot(residual) +
                                prepared.diagonal[j] * current;
                            const Scalar value =
                                states.size() &&
                                        states[j] == CoordinateState::Nonzero
                                    ? model.otherJ(prepared.diagonal[j],
                                                   correlation, j)
                                    : model.stepJ(prepared.diagonal[j],
                                                  correlation, j);
                            return std::isfinite(value)
                                       ? std::optional<Scalar>(value)
                                       : std::nullopt;
                        },
                        [&](Index j, Scalar difference) {
                            if (difference != Scalar(0))
                                residual -= difference * data.col(j);
                        });
                    if (!traversal.valid)
                        throw std::runtime_error(
                            "invalid coordinate descent scalar update");
                    ++result.sweeps;
                    change = std::max(change, traversal.maximumChange);
                    if (result.sweeps % 32 == 0)
                    {
                        residual = targets - data * x;
                        if (param.hasIntercept)
                            residual.array() -= intercept;
                        ++result.refreshes;
                    }
                    update();
                    if (result.evaluation.normalizedKkt <= param.tolerance)
                    {
                        result.status = Status::Converged;
                        return result;
                    }
                    stagnant =
                        change <= Scalar(8) *
                                      std::numeric_limits<Scalar>::epsilon() *
                                      (1 + x.stableNorm() + std::abs(intercept))
                            ? stagnant + 1
                            : 0;
                    if (stagnant >= 8)
                    {
                        result.status = Status::Stagnated;
                        return result;
                    }
                }
            }
            catch (const std::runtime_error &)
            {
                result.status = Status::NumericalFailure;
            }
            return result;
        }
    } // namespace detail

    /** @brief Common types and stateless policies for detailed scalar models.
     * @tparam ScalarType Floating-point type.
     */
    template <std::floating_point ScalarType> class ImplementationBase
    {
      public:
        static constexpr PartitionCapability partitionCapability =
            PartitionCapability::Unsupported; ///< No sparse-node bound without
                                              ///< a model-specific derivation.
        using Scalar = ScalarType;            ///< Floating-point type.
        using Status =
            CoordinateDescentStatus; ///< Detailed termination reason.
        using Result =
            CoordinateDescentResult<Scalar>; ///< Detailed worker result.
        using Prepared = CoordinateDescentPrepared<Scalar>; ///< Fixed geometry
                                                            ///< and identities.
        /** @brief Numerical primal-dual evidence for an actual point. */
        struct Certificate
        {
            Scalar primal = 0;      ///< Actual convex objective.
                                    ///< Convex node objective, including
                                    ///< every selected-coordinate cost.
            Scalar absoluteGap = 0; ///< Numerical absolute gap.
                                    ///< Unnormalized numerical Fenchel gap.
            Scalar numericalDualEstimate = 0; ///< Primal minus gap; not a
                                              ///< rigorous rounded certificate.
        };
        /** @brief Minimize the unpenalized intercept coordinate.
         * @param diagonal Number of samples.
         * @param correlation Partial residual sum.
         * @return Updated intercept.
         */
        Scalar stepIntercept(Scalar diagonal, Scalar correlation) const
        {
            return correlation / diagonal;
        }
        /** @brief Ordinary scalar models have no forced analytic ridge
         * endpoint.
         * @param prepared Fixed geometry, unused.
         * @return False; the selected initialization still applies.
         */
        bool requiresRidge([[maybe_unused]] const Prepared &prepared) const
        {
            return false;
        }
        /** @brief Select a usable/converged result before comparing residuals.
         * @param candidate Candidate worker result.
         * @param current Current worker result.
         * @return True if candidate should replace current.
         */
        bool prefer(const Result &candidate, const Result &current) const
        {
            return detail::preferCoordinateResult(candidate, current);
        }
    };
} // namespace l0l2::linearmodel::leastsquares
