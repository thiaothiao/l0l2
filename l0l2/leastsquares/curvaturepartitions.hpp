/** @file
 * @brief Node-domain curvature validation in original coordinate indices.
 */
#pragma once
#include <l0l2/leastsquares/curvature.hpp>
#include <l0l2/leastsquares/partitions.hpp>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Validate undecided curvature on the allowed node domain,
     * retaining original index maps.
     * @param data Centered or original full design.
     * @param targets Corresponding targets.
     * @param input Full original-index q or kappa; ignored paid/excluded
     * entries need not be positive.
     * @param canonical True for kappa input, false for the legacy beta+q
     * convention.
     * @param beta Positive construction ridge.
     * @param delta Nonnegative threshold; zero removes all curvature penalties.
     * @param states Original-index node partition.
     * @param qValidator Original root q validation policy.
     * @param kappaValidator Allowed-domain canonical validation policy.
     * @return Full coefficients with zero effective curvature on
     * selected/excluded coordinates.
     * @tparam Scalar Floating-point type.
     * @tparam QValidator Root q validator type.
     * @tparam KappaValidation Canonical node validator type.
     */
    template <std::floating_point Scalar, class QValidator,
              class KappaValidation>
    PathCoefficients<Scalar> makePartitionCurvatureCoefficients(
        const Matrix<Scalar> &data, const Vector<Scalar> &targets,
        const Vector<Scalar> &input, bool canonical, Scalar beta, Scalar delta,
        const CoordinateStates &states, const QValidator &qValidator,
        const KappaValidation &kappaValidator)
    {
        detail::validateData(data, targets);
        detail::validateRidgeBeta(beta);
        const CoordinatePartition partition(states, data.cols());
        if ((input.size() != data.cols() &&
             !(input.size() == 0 && partition.undecided.empty())) ||
            !input.allFinite())
            throw std::invalid_argument(
                "partition curvature must use original feature indices");
        Vector<Scalar> kappa = Vector<Scalar>::Zero(data.cols());
        for (Index j : partition.undecided)
        {
            if (input[j] < 0)
                throw std::invalid_argument(
                    "negative undecided curvature input");
            kappa[j] = delta == 0  ? Scalar(0)
                       : canonical ? input[j]
                                   : beta + input[j];
        }
        if (!kappa.allFinite())
            throw std::overflow_error("nonfinite node curvature");
        if (partition.identity == 0 && delta != 0)
            return canonical ? makeKappaCoefficients(data, targets, input, beta,
                                                     kappaValidator)
                             : makeCurvatureCoefficients(data, targets, input,
                                                         beta, qValidator);
        if (partition.identity == 0 && delta == 0)
        {
            const auto evidence =
                canonical ? kappaValidator.validate(data, input, beta)
                          : qValidator.validate(data, input);
            if (evidence.status ==
                CurvatureFeasibility::FeasibleWithinTolerance)
            {
                const Vector<Scalar> actual =
                    canonical ? input
                              : Vector<Scalar>((input.array() + beta).matrix());
                auto result = assembleKappaCoefficients(data, targets, actual,
                                                        beta, evidence);
                if (!canonical)
                    result.q = input;
                result.convention =
                    canonical ? CurvatureParameterConvention::CanonicalKappa
                              : CurvatureParameterConvention::DirectQ;
                return result;
            }
            // rho=0 removes curvature: use the equivalent effective ridge
            // model.
        }
        CurvatureValidation<Scalar> validation;
        if (partition.allowed.empty() || delta == 0 ||
            partition.undecided.empty())
        {
            validation.status = CurvatureFeasibility::FeasibleWithinTolerance;
            validation.minimumEigenvalue = beta;
            validation.mathematicallyCertified =
                true; // No undecided curvature subtraction remains.
        }
        else
        {
            Matrix<Scalar> allowed(data.rows(), partition.allowed.size());
            Vector<Scalar> local(partition.allowed.size());
            for (std::size_t j = 0; j < partition.allowed.size(); ++j)
            {
                allowed.col(Index(j)) = data.col(partition.allowed[j]);
                local[Index(j)] = kappa[partition.allowed[j]];
            }
            validation = kappaValidator.validate(allowed, local, beta);
            if (validation.status == CurvatureFeasibility::Infeasible)
                throw std::invalid_argument(
                    "curvature violates the allowed node domain");
            if (validation.status !=
                CurvatureFeasibility::FeasibleWithinTolerance)
                throw std::runtime_error(
                    "indeterminate node curvature feasibility");
        }
        auto result =
            assembleKappaCoefficients(data, targets, kappa, beta, validation);
        result.convention = canonical
                                ? CurvatureParameterConvention::CanonicalKappa
                                : CurvatureParameterConvention::DirectQ;
        return result;
    }
} // namespace l0l2::linearmodel::leastsquares
