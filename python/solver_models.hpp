/** @file
 * @brief Native policy adapters used to expose concrete solver choices without
 * duplicating kernels.
 */
#pragma once
#include "solvers.hpp"
#include <l0l2/leastsquares/linear/ksi.hpp>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

namespace l0l2::python
{
    /** @brief Copy-valued result property, preserving diagnostic consistency
     * after Python array edits.
     * @param binding Registered Python result class.
     * @param name Property name.
     * @param member Owned C++ field to copy.
     * @tparam Type Result class.
     * @tparam Field Copyable field type.
     */
    template <class Type, class Field>
    void ownedField(pybind11::class_<Type> &binding, const char *name,
                    Field Type::*member)
    {
        binding.def_property_readonly(
            name, [member](const Type &value) { return Field(value.*member); });
    }
    /** @brief Runtime choice among existing fixed path coefficient adapters.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct PythonPathModel
    {
        PathModelKind kind =
            PathModelKind::BCR; ///< Actual coefficient adapter.
        Vector<Scalar>
            omega;        ///< Legacy simplex weights, empty for other adapters.
        Vector<Scalar> q; ///< Direct WBCR q, empty for other adapters.
        Vector<Scalar>
            kappa; ///< Canonical OTR curvature, empty for other adapters.
        /** @brief Assemble validated coefficients through the existing native
         * adapter.
         * @param A Actual centered or original design.
         * @param b Actual matching targets.
         * @param beta Original construction ridge.
         * @return Native shared coefficient metadata.
         */
        linearmodel::leastsquares::PathCoefficients<Scalar>
        coefficients(const Matrix<Scalar> &A, const Vector<Scalar> &b,
                     Scalar beta) const
        {
            namespace ls = linearmodel::leastsquares;
            if ((kind != PathModelKind::LegacyWeighted && omega.size()) ||
                (kind != PathModelKind::DirectQ && q.size()) ||
                (kind != PathModelKind::CanonicalKappa && kappa.size()))
                throw std::invalid_argument("path coefficient inputs do not "
                                            "match the selected adapter");
            switch (kind)
            {
            case PathModelKind::BCR:
                return ls::BCRKSIModel<Scalar>{}.coefficients(A, b, beta);
            case PathModelKind::LegacyWeighted:
                return ls::WBCRKSIModel<Scalar>{omega}.coefficients(A, b, beta);
            case PathModelKind::DirectQ:
                return ls::WBCRKSIQModel<Scalar>{q}.coefficients(A, b, beta);
            case PathModelKind::CanonicalKappa:
                return ls::OTRKappaModel<Scalar>{kappa}.coefficients(A, b,
                                                                     beta);
            }
            throw std::invalid_argument(
                "invalid continuation coefficient adapter");
        }
    };
    /** @brief One shared native continuation instantiation for all exposed
     * coefficient adapters.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar>
    using PythonPath =
        linearmodel::leastsquares::BCRNEW<Scalar, PythonPathModel<Scalar>>;
    /** @brief Stateful choice among native flat-interval tie policies. */
    struct PythonCurvatureTie
    {
        static constexpr const char *name =
            "python-selected"; ///< Overridden with the actual native policy
                               ///< name in returned diagnostics.
        CurvatureTiePolicy policy =
            CurvatureTiePolicy::Closest; ///< Concrete selection rule.
        /** @brief Delegate scalar tie selection without changing the coordinate
         * kernel.
         * @param sign Correlation sign.
         * @param current Current coordinate.
         * @param threshold End of the aligned flat interval.
         * @return Chosen native minimizer.
         * @tparam Scalar Floating-point type.
         */
        template <std::floating_point Scalar>
        Scalar select(Scalar sign, Scalar current, Scalar threshold) const
        {
            namespace ls = linearmodel::leastsquares;
            switch (policy)
            {
            case CurvatureTiePolicy::Closest:
                return ls::ClosestCurvatureTie{}.select(sign, current,
                                                        threshold);
            case CurvatureTiePolicy::Zero:
                return ls::ZeroCurvatureTie{}.select(sign, current, threshold);
            case CurvatureTiePolicy::Threshold:
                return ls::ThresholdCurvatureTie{}.select(sign, current,
                                                          threshold);
            case CurvatureTiePolicy::Midpoint:
                return ls::MidpointCurvatureTie{}.select(sign, current,
                                                         threshold);
            }
            throw std::invalid_argument("invalid curvature tie policy");
        }
        /** @brief Report the actual selected native rule.
         * @return Stable native tie identifier.
         */
        const char *label() const
        {
            switch (policy)
            {
            case CurvatureTiePolicy::Closest:
                return "closest-to-current";
            case CurvatureTiePolicy::Zero:
                return "zero";
            case CurvatureTiePolicy::Threshold:
                return "threshold";
            case CurvatureTiePolicy::Midpoint:
                return "midpoint";
            }
            throw std::invalid_argument("invalid curvature tie policy");
        }
    };
} // namespace l0l2::python
