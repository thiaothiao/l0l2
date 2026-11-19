/** @file
 * @brief Optional radial curvature selection for reduced paid-support CCD
 * nodes.
 */
#pragma once
#include <l0l2/leastsquares/curvature.hpp>
#include <l0l2/leastsquares/curvatureradial.hpp>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Fixed radial families, without outer curvature optimization. */
    enum class CCDNodeCurvatureFamily
    {
        Disabled,               ///< Retain the caller's fixed curvature.
        ProjectedMaximum,       ///< q=c_max*d on the reduced node.
        ProjectedUniformActive, ///< q=d/k, k counts strictly positive d
                                ///< entries.
        RidgeMaximum            ///< kappa=c_max*eta on the reduced node.
    };
    /** @brief Node-local geometry and selected canonical CCD curvature.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct CCDNodeCurvatureSelection
    {
        Vector<Scalar> d;   ///< Reduced projection residuals for q families.
        Vector<Scalar> eta; ///< Reduced inverse-diagonal ridge curvatures.
        Vector<Scalar>
            kappa; ///< Chosen total curvature on undecided indices; the CCD
                   ///< solver canonicalizes it to zero at delta=0.
        Scalar multiplier = 0; ///< Radial multiplier before optional shrinking.
        Index activeCount = 0; ///< Number of positive entries in d or eta.
    };
    /** @brief Opt-in radial refinement after selected ridge variables have
     * been eliminated; all state is call-local.
     * @details Spectral frontiers are numerical estimates, not certificates.
     * Total-curvature shrinking can produce negative derived q=kappa-beta.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct CCDNodeCurvatureRefinement
    {
        CCDNodeCurvatureFamily family = CCDNodeCurvatureFamily::Disabled;
        ///< Disabled preserves inherited fixed curvature.
        Scalar shrinkFraction =
            0; ///< Fraction of total kappa removed, in [0,1].
        /** @brief Inspect whether a radial family was requested.
         * @return True unless the family is Disabled.
         */
        bool enabled() const
        {
            return family != CCDNodeCurvatureFamily::Disabled;
        }
        /** @brief Validate family and explicit total-curvature shrink controls.
         * @throws std::invalid_argument For invalid controls.
         */
        void validate() const
        {
            switch (family)
            {
            case CCDNodeCurvatureFamily::Disabled:
            case CCDNodeCurvatureFamily::ProjectedMaximum:
            case CCDNodeCurvatureFamily::ProjectedUniformActive:
            case CCDNodeCurvatureFamily::RidgeMaximum:
                break;
            default:
                throw std::invalid_argument(
                    "invalid CCD node curvature family");
            }
            if (!std::isfinite(shrinkFraction) || shrinkFraction < 0 ||
                shrinkFraction > 1 ||
                (shrinkFraction > 0 && Scalar(1) - shrinkFraction == Scalar(1)))
                throw std::invalid_argument(
                    "invalid CCD node curvature shrink");
            if (!enabled() && shrinkFraction != 0)
                throw std::invalid_argument(
                    "CCD node shrink requires a radial family");
        }
        /** @brief Compute curvature on a centered, selected-eliminated node.
         * @param data Reduced design R_F^(1/2)*A_U; never raw A_U when F is
         * nonempty.
         * @param beta Original strictly positive ridge.
         * @param avoidGram Use SVD eta and sample-space radial solves.
         * @return Local d or eta, multiplier and total kappa; empty for a leaf.
         * Disabled returns baseline kappa=beta for standalone policy
         * composition.
         * @throws std::invalid_argument For invalid data or controls.
         * @throws std::runtime_error For unresolved rank or spectral
         * calculations.
         */
        CCDNodeCurvatureSelection<Scalar> select(const Matrix<Scalar> &data,
                                                 Scalar beta,
                                                 bool avoidGram = false) const
        {
            validate();
            if (!data.rows() || !data.allFinite() || !std::isfinite(beta) ||
                beta <= 0)
                throw std::invalid_argument(
                    "invalid reduced CCD node geometry");
            CCDNodeCurvatureSelection<Scalar> out;
            out.kappa = Vector<Scalar>::Constant(data.cols(), beta);
            if (!data.cols() || !enabled())
                return out;
            if (family == CCDNodeCurvatureFamily::RidgeMaximum)
            {
                if (avoidGram)
                {
                    out.eta = computeRidgeCurvature(data, beta, false, true);
                    out.multiplier =
                        computeRidgeCMax(data, out.eta, beta, false, true);
                }
                else
                {
                    Matrix<Scalar> hessian = data.transpose() * data;
                    hessian.diagonal().array() += beta;
                    if (!hessian.allFinite())
                        throw std::overflow_error(
                            "nonfinite CCD node ridge Hessian");
                    const Eigen::LDLT<Matrix<Scalar>> factor(hessian);
                    out.eta = computeRidgeCurvature(factor);
                    out.multiplier = computeRidgeCMax(factor, out.eta);
                }
                out.activeCount = out.eta.size();
                out.kappa = out.multiplier * out.eta;
                if (shrinkFraction != 0)
                    out.kappa = shrinkTotalCurvature(out.kappa, shrinkFraction);
            }
            else
            {
                out.d = computeProjectedCurvature(data);
                out.activeCount = (out.d.array() > Scalar(0)).count();
                if (out.activeCount)
                {
                    out.multiplier =
                        family == CCDNodeCurvatureFamily::ProjectedMaximum
                            ? computeProjectedCMax(data, out.d)
                            : Scalar(1) / Scalar(out.activeCount);
                    out.kappa.array() +=
                        ((Scalar(1) - shrinkFraction) * out.multiplier) *
                        out.d.array();
                }
            }

            if (!out.kappa.allFinite())
                throw std::overflow_error(
                    "nonfinite refined CCD node curvature");
            return out;
        }
    };
} // namespace l0l2::linearmodel::leastsquares
