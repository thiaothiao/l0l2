/** @file
 * @brief Original-objective support refits and certificate-aware lower-sample
 * curves.
 */
#pragma once
#include <l0l2/leastsquares/curvature.hpp>
#include <string>
#include <vector>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Strength of an explicitly supplied lower-bound source. */
    enum class CurvatureCertificateStatus
    {
        NumericalEstimate,  ///< Uncertified floating-point estimate; not an
                            ///< original lower-bound claim.
        ExternallyCertified ///< Caller/backend supplies domain, inner-bound and
                            ///< rounding evidence.
    };
    /** @brief Restricted ridge refit, always using the original beta.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct CurvatureSupportRefit
    {
        Scalar beta = 0; ///< Original ridge used by this support fit.
        Scalar rho = 0;  ///< L0 coefficient used for originalUpperEstimate.
        Solution<Scalar> solution; ///< Feasible original-model point with exact
                                   ///< floating-point support.
        Scalar constant =
            0; ///< Squared residual plus original beta times squared norm.
        Index cardinality = 0; ///< Actual exact nonzero count of the refit.
        Scalar originalUpperEstimate =
            0; ///< constant+rho*cardinality, numerically evaluated.
        bool rigorouslyRounded =
            false; ///< False for the built-in floating-point objective
                   ///< evaluation.
    };
    /** @brief Refit a discovered support and form its affine original upper
     * candidate.
     * @param data Original design.
     * @param targets Original targets.
     * @param discovered Coefficients defining the discovered support.
     * @param beta Original ridge, never beta plus extra ridge.
     * @param rho Nonnegative original L0 coefficient.
     * @param withIntercept Fit an unpenalized intercept.
     * @param supportTolerance Explicit support-selection tolerance; default
     * zero uses exact nonzeros.
     * @return Restricted ridge point and its affine upper candidate, with
     * numerical rounding status.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar>
    CurvatureSupportRefit<Scalar> refitCurvatureSupport(
        const Matrix<Scalar> &data, const Vector<Scalar> &targets,
        const Vector<Scalar> &discovered, Scalar beta, Scalar rho,
        bool withIntercept = false, Scalar supportTolerance = 0)
    {
        detail::validateData(data, targets);
        detail::validateRidgeBeta(beta);
        if (discovered.size() != data.cols() || !discovered.allFinite() ||
            !std::isfinite(rho) || rho < 0 ||
            !std::isfinite(supportTolerance) || supportTolerance < 0)
            throw std::invalid_argument("invalid support refit");
        std::vector<Index> support;
        for (Index i = 0; i < discovered.size(); ++i)
            if (std::abs(discovered[i]) > supportTolerance)
                support.push_back(i);
        Matrix<Scalar> A(data.rows(), support.size());
        Vector<Scalar> b = targets;
        for (std::size_t i = 0; i < support.size(); ++i)
            A.col(i) = data.col(support[i]);
        if (withIntercept && !support.empty())
            A.rowwise() -= A.colwise().mean().eval();
        if (withIntercept)
            b.array() -= b.mean();
        CurvatureSupportRefit<Scalar> result;
        result.beta = beta;
        result.rho = rho;
        result.solution.x = Vector<Scalar>::Zero(data.cols());
        if (!support.empty())
        {
            // TODO find more efficient matrix products
            Matrix<Scalar> Q = A.transpose() * A;
            Q.diagonal().array() += beta;
            const Vector<Scalar> restricted = Q.ldlt().solve(A.transpose() * b);
            for (std::size_t i = 0; i < support.size(); ++i)
                result.solution.x[support[i]] = restricted[i];
        }
        if (withIntercept)
            result.solution.intercept =
                (targets - data * result.solution.x).mean();
        Vector<Scalar> residual =
            data * result.solution.x +
            Vector<Scalar>::Constant(targets.size(),
                                     result.solution.intercept) -
            targets;
        result.solution.delta = std::sqrt(rho) / std::sqrt(beta);
        result.solution.grad = data.transpose() * residual;
        result.constant =
            residual.squaredNorm() + beta * result.solution.x.squaredNorm();
        for (Scalar value : result.solution.x)
            result.cardinality += value != Scalar(0);
        result.originalUpperEstimate =
            result.constant + rho * Scalar(result.cardinality);
        if (!result.solution.x.allFinite() ||
            !std::isfinite(result.originalUpperEstimate))
            throw std::runtime_error("nonfinite support refit");
        return result;
    }

    /** @brief One lower sample in rho, with explicit source and target
     * metadata.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct CurvatureLowerSample
    {
        Scalar rho = 0; ///< Original L0 parameter beta*delta^2.
        Scalar lower =
            0; ///< Lower value or numerical estimate, as indicated by status.
        Scalar beta = 1;       ///< Original target ridge.
        Scalar extraRidge = 0; ///< Nonzero identifies a perturbed target, not
                               ///< the original problem.
        CurvatureCertificateStatus status =
            CurvatureCertificateStatus::NumericalEstimate; ///< Source strength.
        std::string
            source; ///< Certificate provenance or numerical-method identifier.
    };
    /** @brief Original-problem gap accounting, separate from relaxation primal
     * accuracy.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct CurvatureBoundSummary
    {
        Scalar relaxationPrimal =
            0; ///< Numerical relaxation value at the inspected point.
        Scalar numericalDualEstimate =
            0; ///< Uncertified relaxation dual estimate.
        Scalar originalUpperEstimate = 0; ///< Best inspected/refitted original
                                          ///< feasible objective estimate.
        std::optional<Scalar>
            certifiedLowerBound; ///< External certified original lower value,
                                 ///< if supplied.
        std::optional<Scalar>
            gapEstimate; ///< Upper estimate minus available lower/dual
                         ///< estimate, never a rigorously rounded gap.
        bool perturbedRelaxationTarget =
            false; ///< Nonzero extra ridge changes the relaxation's original
                   ///< target.
        bool gapRigorouslyCertified =
            false; ///< Built-in feasible-objective evaluation has no
                   ///< outward-rounding certificate.
    };
    /** @brief Summarize numerical gap estimates without promoting a primal
     * value to a lower bound.
     * @param evaluation Inspected fixed-model objectives and numerical gap
     * diagnostics.
     * @param refit Optional original-beta support refit.
     * @param lower Optional externally certified UNPERTURBED original-target
     * lower sample.
     * @return Separate primal/lower/upper/gap fields and explicit certificate
     * strength.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar>
    CurvatureBoundSummary<Scalar> summarizeCurvatureBounds(
        const CurvatureEvaluation<Scalar> &evaluation,
        const std::optional<CurvatureSupportRefit<Scalar>> &refit =
            std::nullopt,
        const std::optional<CurvatureLowerSample<Scalar>> &lower = std::nullopt)
    {
        CurvatureBoundSummary<Scalar> out;
        if (evaluation.partitionIdentity != 0)
            throw std::invalid_argument(
                "node lower evidence cannot be summarized as an unrestricted "
                "original lower bound");
        out.relaxationPrimal = evaluation.relaxationPrimal;
        out.numericalDualEstimate = evaluation.numericalDualEstimate;
        out.originalUpperEstimate = evaluation.originalObjective;
        out.perturbedRelaxationTarget = evaluation.extraRidge != 0;
        if (refit)
        {
            if (refit->beta != evaluation.beta)
                throw std::invalid_argument(
                    "support refit uses a different original beta");
            out.originalUpperEstimate = std::min(
                out.originalUpperEstimate,
                refit->constant + evaluation.rho * Scalar(refit->cardinality));
        }
        if (lower)
        {
            if (lower->status !=
                    CurvatureCertificateStatus::ExternallyCertified ||
                lower->extraRidge != 0 || lower->beta != evaluation.beta ||
                lower->rho != evaluation.rho || !std::isfinite(lower->lower))
                throw std::invalid_argument(
                    "mismatched original lower-bound certificate");
            out.certifiedLowerBound = lower->lower;
            out.gapEstimate = out.originalUpperEstimate - lower->lower;
        }
        else if (!out.perturbedRelaxationTarget)
            out.gapEstimate =
                out.originalUpperEstimate - out.numericalDualEstimate;
        return out;
    }
    /** @brief Default interpolation retains source provenance without claiming
     * rigorous rounding.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct NumericalCurvatureInterpolation
    {
        /** @brief Form a numerical convex combination inside a certified sample
         * interval.
         * @param left Lower-rho source sample.
         * @param right Higher-rho source sample.
         * @param rho Interior evaluation parameter.
         * @return Numerical estimate; certification requires an injected
         * rigorous rounding policy.
         */
        CurvatureLowerSample<Scalar>
        combine(const CurvatureLowerSample<Scalar> &left,
                const CurvatureLowerSample<Scalar> &right, Scalar rho) const
        {
            const long double t =
                (static_cast<long double>(rho) - left.rho) /
                (static_cast<long double>(right.rho) - left.rho);
            const Scalar value = Scalar((1 - t) * left.lower + t * right.lower);
            return {rho,
                    value,
                    left.beta,
                    0,
                    CurvatureCertificateStatus::NumericalEstimate,
                    left.source + " + " + right.source};
        }
    };
    /** @brief Static lower-curve interpolation/rounding contract.
     * @tparam Policy Numerical or externally rigorous interpolation backend.
     * @tparam Scalar Floating-point data type.
     */
    template <class Policy, class Scalar>
    concept CurvatureLowerInterpolation =
        requires(const Policy &policy, const CurvatureLowerSample<Scalar> &left,
                 const CurvatureLowerSample<Scalar> &right, Scalar rho) {
            {
                policy.combine(left, right, rho)
            } -> std::same_as<CurvatureLowerSample<Scalar>>;
        };

    /** @brief Least concave majorant of certified original lower samples in
     * rho.
     * @tparam Scalar Floating-point data type.
     * @tparam Rounding Numerical or externally certified interpolation policy.
     */
    template <std::floating_point Scalar,
              class Rounding = NumericalCurvatureInterpolation<Scalar>>
        requires CurvatureLowerInterpolation<Rounding, Scalar>
    class CurvatureLowerCurve
    {
      public:
        std::vector<CurvatureLowerSample<Scalar>>
            knots; ///< Upper hull knots and their source certificates.
        /** @brief Validate sources, merge duplicate rho values by maximum and
         * build the upper hull.
         * @param samples Externally certified original-target lower samples.
         * @param rounding Explicit interpolation and rounding policy.
         */
        explicit CurvatureLowerCurve(
            std::vector<CurvatureLowerSample<Scalar>> samples,
            Rounding rounding = {})
            : m_Rounding(std::move(rounding))
        {
            for (const auto &sample : samples)
                if (!std::isfinite(sample.rho) || sample.rho < 0 ||
                    !std::isfinite(sample.lower) ||
                    !std::isfinite(sample.beta) || sample.beta <= 0 ||
                    sample.extraRidge != 0 ||
                    sample.status !=
                        CurvatureCertificateStatus::ExternallyCertified ||
                    (!samples.empty() && sample.beta != samples.front().beta))
                    throw std::invalid_argument(
                        "uncertified or mismatched original lower sample");
            std::sort(
                samples.begin(), samples.end(),
                [](const auto &a, const auto &b) { return a.rho < b.rho; });
            std::vector<CurvatureLowerSample<Scalar>> unique;
            for (auto &sample : samples)
            {
                if (!unique.empty() && sample.rho == unique.back().rho)
                {
                    if (sample.lower > unique.back().lower)
                        unique.back() = std::move(sample);
                }
                else
                    unique.push_back(std::move(sample));
            }
            for (auto &sample : unique)
            {
                while (knots.size() >= 2)
                {
                    const auto &a = knots[knots.size() - 2];
                    const auto &b = knots.back();
                    const long double left =
                        (static_cast<long double>(b.lower) - a.lower) *
                        (static_cast<long double>(sample.rho) - b.rho);
                    const long double right =
                        (static_cast<long double>(sample.lower) - b.lower) *
                        (static_cast<long double>(b.rho) - a.rho);
                    if (left > right)
                        break;
                    knots.pop_back();
                }
                knots.push_back(std::move(sample));
            }
        }
        /** @brief Evaluate only inside the sampled rho interval.
         * @param rho Nonnegative finite original L0 coefficient.
         * @return Exact source at a knot or an interpolation with explicit
         * rounding status; no extrapolation.
         */
        std::optional<CurvatureLowerSample<Scalar>> evaluate(Scalar rho) const
        {
            if (!std::isfinite(rho) || rho < 0)
                throw std::invalid_argument(
                    "invalid original lower-curve parameter");
            if (knots.empty() || rho < knots.front().rho ||
                rho > knots.back().rho)
                return std::nullopt;
            auto right = std::lower_bound(knots.begin(), knots.end(), rho,
                                          [](const auto &point, Scalar value) {
                                              return point.rho < value;
                                          });
            if (right->rho == rho)
                return *right;
            return m_Rounding.combine(*(right - 1), *right, rho);
        }

      private:
        Rounding m_Rounding; ///< Explicit interpolation-certification policy.
    };
} // namespace l0l2::linearmodel::leastsquares
