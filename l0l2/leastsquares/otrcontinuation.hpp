/** @file
 * @brief Serial continuation of the optimized OTR saddle over total curvature.
 */
#pragma once
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <l0l2/leastsquares/otrsaddle.hpp>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Numerical termination of shrunken full-domain OTR continuation.
     */
    enum class OTRContinuationStatus
    {
        Converged,      ///< Requested numerical saddle gap achieved.
        WorkLimit,      ///< Corrector or path-point budget exhausted.
        InnerWorkLimit, ///< Inner oracle did not meet its accuracy request.
        StepLimit,      ///< Failed correction could not be retried at a smaller
                        ///< step.
        LineSearchFailed, ///< No admissible improving corrector step was found.
        NumericalFailure  ///< Nonfinite arithmetic or a decomposition failed.
    };

    /** @brief Controls for serial full-domain saddle continuation.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRContinuationOptions
    {
        Scalar beta = 1; ///< Original ridge, fixed throughout continuation.
        Scalar epsilon = Scalar(.01); ///< Total-curvature shrink in (0,1).
        Scalar tolerance =
            std::is_same_v<Scalar, float>
                ? Scalar(2e-4)
                : Scalar(
                      1e-7); ///< Absolute-plus-relative numerical saddle gap.
        Scalar innerTolerance =
            std::is_same_v<Scalar, float>
                ? Scalar(2e-6)
                : Scalar(1e-11); ///< Requested inner KKT accuracy.
        Scalar initialStep =
            0; ///< Initial delta step; zero selects one eighth of the distance.
        Scalar minimumStep =
            Scalar(64) *
            std::numeric_limits<Scalar>::epsilon(); ///< Smallest retry step in
                                                    ///< delta.
        std::size_t maximumCorrections =
            150; ///< Barrier/Newton iterations per point.
        std::size_t maximumLineSearch =
            40; ///< Backtracking trials per Newton iteration.
        std::size_t maximumInnerWork =
            100000; ///< Inner sweeps per oracle call.
        std::size_t maximumPoints =
            1000; ///< Maximum accepted path points, including initialization.
        Strategy strategy =
            Strategy::SequentialFromL2Solution; ///< Start at ridge or from a
                                                ///< safe zero endpoint.
    };

    /** @brief One numerically validated saddle sample; not an affine segment.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRContinuationPoint
    {
        Scalar delta = 0; ///< Actual queried threshold.
        OTRContinuationStatus status =
            OTRContinuationStatus::NumericalFailure; ///< Corrector outcome.
        OTRMinimizationResult<Scalar>
            inner; ///< Primal, actual kappa and possibly negative q.
        Scalar lower =
            0; ///< Numerical inner dual estimate; not a rigorous certificate.
        Scalar upper = 0; ///< Numerical saddle upper estimate over the full
                          ///< shrunken domain.
        Scalar gap = std::numeric_limits<Scalar>::
            infinity();     ///< Upper minus lower, including inner inaccuracy.
        Scalar barrier = 0; ///< Final log-barrier coefficient; zero for a flat
                            ///< outer objective.
        Scalar outerResidual =
            0; ///< Box-weighted barrier stationarity residual.
        std::size_t corrections = 0; ///< Completed corrector iterations.
        std::size_t innerWork =
            0; ///< Accumulated inner sweeps, including trial points.
    };

    /** @brief Accepted saddle samples and explicit incomplete-search evidence.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRContinuationResult
    {
        OTRContinuationStatus status =
            OTRContinuationStatus::NumericalFailure; ///< Whether the requested
                                                     ///< delta was reached.
        std::vector<OTRContinuationPoint<Scalar>>
            points; ///< Accepted samples in continuation order; no exact
                    ///< interpolation is implied.
        std::optional<OTRContinuationPoint<Scalar>>
            lastAttempt; ///< Failed corrector, never substituted for an
                         ///< accepted point.
        std::size_t rejectedSteps =
            0; ///< Corrections retried with a smaller delta step.
        bool mathematicallyCertified =
            false; ///< Built-in estimates use ordinary floating-point
                   ///< arithmetic.
    };

    /** @brief Warm-started continuation over K_epsilon, allowing kappa-beta<0.
     *
     * The corrector optimizes the entire shrunken spectrahedron, not a vertex
     * hull. A decreasing log barrier handles the PSD and nonnegative-curvature
     * constraints; its complementarity gap and stationarity residual contribute
     * to the reported numerical saddle gap. Finite budgets can return an
     * incomplete path. This dense implementation assembles its outer A^T*A
     * once and retains the inner workspace between corrections and delta steps.
     * @tparam Scalar Floating-point data type.
     * @tparam Inner Existing canonical inner oracle with worker-local state.
     */
    template <std::floating_point Scalar, class Inner = OTRCCDMinimizer<Scalar>>
        requires MinimizationSolver<Inner, Scalar>
    class OTRContinuation
    {
      public:
        using Param =
            OTRContinuationOptions<Scalar>; ///< Continuation controls.
        using Point =
            OTRContinuationPoint<Scalar>; ///< One corrected saddle sample.
        using Result =
            OTRContinuationResult<Scalar>; ///< Accepted path and termination.

        /** @brief Configure a serial continuation solver.
         * @param param Fixed ridge, shrink, accuracy and work controls.
         * @param inner Canonical point oracle; receives total curvature.
         */
        explicit OTRContinuation(Param param = {}, Inner inner = {})
            : m_Param(std::move(param)), m_Inner(std::move(inner))
        {
            validateOptions();
        }

        /** @brief Continue to exactly the requested delta from ridge, zero or a
         * supplied sample.
         * @param data Finite nonempty design, already centered if desired.
         * @param targets Corresponding finite targets.
         * @param delta Nonnegative target threshold; computation stops there.
         * @param start Optional previous sample. Its delta and kappa are
         * revalidated against this problem and its starting saddle is
         * recomputed.
         * @return Accepted samples and explicit convergence/work/failure
         * status.
         */
        Result fit(const Matrix<Scalar> &data, const Vector<Scalar> &targets,
                   Scalar delta, const Point *start = nullptr) const
        {
            detail::validateData(data, targets);
            validateDelta(delta);
            Matrix<Scalar> H = data.transpose() * data;
            H.diagonal().array() += m_Param.beta;
            if (!H.allFinite())
                throw std::invalid_argument("nonfinite OTR Gram matrix");
            const Scalar retained = Scalar(1) - m_Param.epsilon;
            const Vector<Scalar> box = retained * H.diagonal();
            const Vector<Scalar> baseline = Vector<Scalar>::Constant(
                data.cols(), retained * m_Param.beta / Scalar(2));
            if (!box.allFinite() || !baseline.allFinite() ||
                baseline.minCoeff() <= 0)
                throw std::invalid_argument(
                    "OTR shrink/ridge is not representable");
            Vector<Scalar> kappa = baseline;
            Scalar currentDelta = 0;
            if (start)
            {
                validateDelta(start->delta);
                kappa = start->inner.coefficients.kappa;
                if (kappa.size() != data.cols() || !kappa.allFinite() ||
                    (kappa.array() < 0).any())
                    throw std::invalid_argument(
                        "invalid OTR continuation start curvature");
                Matrix<Scalar> slack = retained * H;
                slack.diagonal() -= kappa;
                Eigen::SelfAdjointEigenSolver<Matrix<Scalar>> eigen(slack);
                if (eigen.info() != Eigen::Success)
                    throw std::runtime_error("OTR start eigensolve failed");
                const Scalar tolerance =
                    Scalar(64) * std::numeric_limits<Scalar>::epsilon() *
                    Scalar(data.cols()) * std::max(Scalar(1), H.norm());
                if (eigen.eigenvalues().minCoeff() < -tolerance)
                    throw std::invalid_argument(
                        "OTR start is outside the shrunken domain");
                if (kappa.minCoeff() <= 0 ||
                    eigen.eigenvalues().minCoeff() <= tolerance)
                    kappa = Scalar(.99) * kappa + Scalar(.01) * baseline;
                currentDelta = start->delta;
            }
            else if (m_Param.strategy == Strategy::SequentialFromZeroSolution)
            {
                const Vector<Scalar> c = data.transpose() * targets;
                currentDelta = std::max(delta, c.cwiseAbs().maxCoeff() /
                                                   (std::sqrt(m_Param.beta) *
                                                    std::sqrt(baseline[0])));
                validateDelta(currentDelta);
            }
            typename Inner::Workspace workspace;
            Result result;
            auto first = correct(data, targets, H, box, currentDelta, kappa,
                                 workspace, Scalar(0));
            if (first.status != OTRContinuationStatus::Converged)
            {
                result.status = first.status;
                result.lastAttempt = std::move(first);
                return result;
            }
            result.points.push_back(std::move(first));
            Scalar step = m_Param.initialStep > 0
                              ? m_Param.initialStep
                              : std::abs(delta - currentDelta) / Scalar(8);
            while (currentDelta != delta)
            {
                if (result.points.size() >= m_Param.maximumPoints)
                {
                    result.status = OTRContinuationStatus::WorkLimit;
                    return result;
                }
                const Scalar distance = std::abs(delta - currentDelta);
                const Scalar advance = std::min(step, distance);
                const Scalar next =
                    advance == distance
                        ? delta
                        : currentDelta +
                              std::copysign(advance, delta - currentDelta);
                if (next == currentDelta)
                {
                    result.status = OTRContinuationStatus::StepLimit;
                    return result;
                }
                const auto &previous = result.points.back();
                auto attempted = correct(data, targets, H, box, next,
                                         previous.inner.coefficients.kappa,
                                         workspace, previous.barrier);
                if (attempted.status == OTRContinuationStatus::Converged)
                {
                    result.points.push_back(std::move(attempted));
                    currentDelta = next;
                    step = std::min(distance, advance * Scalar(1.5));
                    result.lastAttempt.reset();
                }
                else
                {
                    result.lastAttempt = std::move(attempted);
                    ++result.rejectedSteps;
                    step = advance / Scalar(2);
                    if (step < m_Param.minimumStep)
                    {
                        result.status = OTRContinuationStatus::StepLimit;
                        return result;
                    }
                }
            }
            result.status = OTRContinuationStatus::Converged;
            return result;
        }

      private:
        Param m_Param; ///< Validated immutable continuation configuration.
        Inner m_Inner; ///< Static canonical oracle; mutable work stays local to
                       ///< fit.

        /** @brief Reject invalid shrink, accuracy, strategy and work controls.
         */
        void validateOptions() const
        {
            if (!std::isfinite(m_Param.beta) || m_Param.beta <= 0 ||
                !std::isfinite(m_Param.epsilon) || m_Param.epsilon <= 0 ||
                m_Param.epsilon >= 1 ||
                Scalar(1) - m_Param.epsilon == Scalar(1) ||
                !std::isfinite(m_Param.tolerance) || m_Param.tolerance <= 0 ||
                !std::isfinite(m_Param.innerTolerance) ||
                m_Param.innerTolerance <= 0 ||
                !std::isfinite(m_Param.initialStep) ||
                m_Param.initialStep < 0 ||
                !std::isfinite(m_Param.minimumStep) ||
                m_Param.minimumStep <= 0 || !m_Param.maximumCorrections ||
                !m_Param.maximumLineSearch || !m_Param.maximumInnerWork ||
                !m_Param.maximumPoints ||
                (m_Param.strategy != Strategy::SequentialFromZeroSolution &&
                 m_Param.strategy != Strategy::SequentialFromL2Solution))
                throw std::invalid_argument(
                    "invalid OTR continuation controls");
        }

        /** @brief Validate a threshold and its representable original rho.
         * @param delta Requested nonnegative finite threshold.
         */
        void validateDelta(Scalar delta) const
        {
            if (!std::isfinite(delta) || delta < 0 ||
                !std::isfinite(m_Param.beta * delta * delta))
                throw std::invalid_argument(
                    "invalid OTR continuation delta or rho");
        }

        /** @brief Evaluate the strict curvature/PSD interior log barrier.
         * @param kappa Strictly positive total curvature.
         * @param factor Successful LLT of the shrunken PSD slack.
         * @return Sum of log curvature and log determinant of the slack.
         */
        static Scalar logBarrier(const Vector<Scalar> &kappa,
                                 const Eigen::LLT<Matrix<Scalar>> &factor)
        {
            const Matrix<Scalar> L = factor.matrixL();
            return kappa.array().log().sum() +
                   Scalar(2) * L.diagonal().array().log().sum();
        }

        /** @brief Correct one full-domain saddle using a decreasing barrier.
         * @param data Fixed design.
         * @param targets Fixed matching targets.
         * @param H Prepared outer Gram matrix including original beta.
         * @param box Safe componentwise upper bounds over the shrunken domain.
         * @param delta Requested threshold for this sample.
         * @param kappa Strictly feasible warm-start curvature.
         * @param workspace Fit-local inner oracle state shared across samples.
         * @param previousBarrier Previous successful barrier, or zero to
         * initialize.
         * @return Inspected numerical saddle sample with actual termination
         * status.
         */
        Point correct(const Matrix<Scalar> &data, const Vector<Scalar> &targets,
                      const Matrix<Scalar> &H, const Vector<Scalar> &box,
                      Scalar delta, Vector<Scalar> kappa,
                      typename Inner::Workspace &workspace,
                      Scalar previousBarrier) const
        {
            const Index n = H.rows();
            const Scalar retained = Scalar(1) - m_Param.epsilon;
            const OTRInnerProblem<Scalar> problem{data, targets, m_Param.beta,
                                                  delta};
            OTRMinimizationRequest<Scalar> request;
            request.absoluteTolerance = request.relativeTolerance =
                m_Param.innerTolerance;
            request.maximumWork = m_Param.maximumInnerWork;
            Point point;
            point.delta = delta;
            Scalar tau = previousBarrier;
            std::optional<OTRMinimizationResult<Scalar>> current;
            for (std::size_t iteration = 0;
                 iteration < m_Param.maximumCorrections; ++iteration)
            {
                point.corrections = iteration + 1;
                if (!current)
                {
                    request.kappa = kappa;
                    current = m_Inner.solve(problem, request, workspace);
                    point.innerWork += current->work;
                }
                point.inner = *current;
                if (current->status != OTRInnerStatus::Converged)
                {
                    point.status =
                        current->status == OTRInnerStatus::WorkLimit
                            ? OTRContinuationStatus::InnerWorkLimit
                            : OTRContinuationStatus::NumericalFailure;
                    return point;
                }
                const Scalar value = current->evaluation.relaxationPrimal;
                const Scalar scale = Scalar(1) + std::abs(value);
                const Scalar target = m_Param.tolerance * scale;
                const Vector<Scalar> G = curvatureSupergradient(
                    current->coefficients, current->point.x, m_Param.beta,
                    delta);
                point.lower = current->evaluation.numericalDualEstimate;
                if (G.isZero(Scalar(0)))
                {
                    point.upper = value;
                    point.gap = current->evaluation.fenchelGap;
                    point.barrier = 0;
                    point.status = point.gap <= target
                                       ? OTRContinuationStatus::Converged
                                       : OTRContinuationStatus::InnerWorkLimit;
                    return point;
                }
                Matrix<Scalar> slack = retained * H;
                slack.diagonal() -= kappa;
                Eigen::LLT<Matrix<Scalar>> factor(slack);
                if (factor.info() != Eigen::Success || !G.allFinite())
                    return point;
                const Matrix<Scalar> inverse =
                    factor.solve(Matrix<Scalar>::Identity(n, n));
                if (!inverse.allFinite())
                    return point;
                // Recenter after changing delta. Reusing only the final tiny
                // barrier can trap Newton steps beside a curved PSD boundary.
                if (iteration == 0)
                    tau = std::max(tau, scale / (Scalar(10) * Scalar(n)));
                const Vector<Scalar> residual =
                    G + tau * kappa.cwiseInverse() - tau * inverse.diagonal();
                point.outerResidual = box.dot(residual.cwiseAbs());
                const Scalar outerGap =
                    Scalar(2) * Scalar(n) * tau + point.outerResidual;
                point.barrier = tau;
                point.upper = value + outerGap;
                point.gap = current->evaluation.fenchelGap + outerGap;
                if (!std::isfinite(point.gap))
                    return point;
                if (point.gap <= target)
                {
                    point.status = OTRContinuationStatus::Converged;
                    return point;
                }
                if (point.outerResidual <= Scalar(n) * tau &&
                    Scalar(2) * Scalar(n) * tau > target / Scalar(4))
                {
                    tau *= Scalar(.2);
                    continue;
                }

                Matrix<Scalar> M = H;
                Vector<Scalar> cross = Vector<Scalar>::Zero(n);
                Vector<Scalar> curvature = Vector<Scalar>::Zero(n);
                const Scalar rootRho = std::sqrt(m_Param.beta) * delta;
                for (Index i = 0; i < n; ++i)
                {
                    const Scalar x = current->point.x[i], u = std::abs(x),
                                 rootK = std::sqrt(kappa[i]);
                    if (u > 0 && rootK * u < rootRho)
                    {
                        M(i, i) -= kappa[i];
                        cross[i] = rootRho * std::copysign(Scalar(1), x) /
                                       (Scalar(2) * rootK) -
                                   x;
                        curvature[i] =
                            rootRho * u / (Scalar(2) * kappa[i] * rootK);
                    }
                }
                Eigen::LLT<Matrix<Scalar>> innerFactor(M);
                if (innerFactor.info() != Eigen::Success)
                    return point;
                Matrix<Scalar> negativeHessian =
                    tau * inverse.cwiseProduct(inverse);
                negativeHessian.diagonal().array() +=
                    tau / kappa.array().square() + curvature.array();
                const Matrix<Scalar> diagonalCross = cross.asDiagonal();
                negativeHessian += Scalar(2) * diagonalCross *
                                   innerFactor.solve(diagonalCross);
                Eigen::LLT<Matrix<Scalar>> newton(negativeHessian);
                if (newton.info() != Eigen::Success)
                    return point;
                const Vector<Scalar> direction = newton.solve(residual);
                const Scalar gain = residual.dot(direction);
                if (!direction.allFinite() || !std::isfinite(gain) || gain <= 0)
                    return point;
                const Scalar merit = value + tau * logBarrier(kappa, factor);
                Scalar step = 1;
                for (Index i = 0; i < n; ++i)
                    if (direction[i] < 0)
                        step = std::min(step,
                                        -Scalar(.99) * kappa[i] / direction[i]);
                bool accepted = false;
                for (std::size_t trial = 0; trial < m_Param.maximumLineSearch;
                     ++trial, step *= Scalar(.5))
                {
                    const Vector<Scalar> proposed = kappa + step * direction;
                    if ((proposed.array() <= 0).any() || !proposed.allFinite())
                        continue;
                    Matrix<Scalar> trialSlack = retained * H;
                    trialSlack.diagonal() -= proposed;
                    Eigen::LLT<Matrix<Scalar>> trialFactor(trialSlack);
                    if (trialFactor.info() != Eigen::Success)
                        continue;
                    request.kappa = proposed;
                    auto solved = m_Inner.solve(problem, request, workspace);
                    point.innerWork += solved.work;
                    if (solved.status != OTRInnerStatus::Converged)
                    {
                        point.status =
                            solved.status == OTRInnerStatus::WorkLimit
                                ? OTRContinuationStatus::InnerWorkLimit
                                : OTRContinuationStatus::NumericalFailure;
                        return point;
                    }
                    const Scalar trialMerit =
                        solved.evaluation.relaxationPrimal +
                        tau * logBarrier(proposed, trialFactor);
                    const Scalar rounding =
                        Scalar(8) * std::numeric_limits<Scalar>::epsilon() *
                        scale;
                    if (std::isfinite(trialMerit) &&
                        trialMerit + rounding >=
                            merit + Scalar(1e-4) * step * gain)
                    {
                        kappa = proposed;
                        current = std::move(solved);
                        accepted = true;
                        break;
                    }
                }
                if (!accepted)
                {
                    point.status = OTRContinuationStatus::LineSearchFailed;
                    return point;
                }
            }
            point.status = OTRContinuationStatus::WorkLimit;
            return point;
        }
    };
} // namespace l0l2::linearmodel::leastsquares
