/** @file
 * @brief H-based OTR vertex domains, implicit parameter maps and scoped
 * numerical bounds.
 */
#pragma once
#include <chrono>
#include <l0l2/leastsquares/curvature.hpp>
#include <l0l2/leastsquares/spectral.hpp>
#include <string>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Scope of a saddle bound, distinct from the original sparse
     * optimum. */
    enum class OTRDomainScope
    {
        ContractedPolytope,   ///< Positive-curvature contracted vertex hull.
        UncontractedPolytope, ///< Original vertex hull, including zero
                              ///< curvature.
        FullOTR,              ///< Full matrix-admissible canonical domain.
        WBCR                  ///< Restricted kappa>=beta domain.
    };
    /** @brief Type of an implicitly represented vertex. */
    enum class OTRAtomKind
    {
        Zero,       ///< Zero curvature.
        Coordinate, ///< eta_i e_i.
        Radial,     ///< Safe radial H-based curvature.
        BCR,        ///< beta times the all-ones vector.
        ShiftedWBCR ///< beta plus an imported direct-q vertex.
    };
    /** @brief One implicit atom descriptor. */
    struct OTRAtom
    {
        OTRAtomKind kind = OTRAtomKind::Zero; ///< Atom construction.
        Index index = 0;        ///< Coordinate or imported-column index.
        std::string provenance; ///< Source/construction label.
    };
    /** @brief Compact H-based curvature hull; no dense coordinate-atom matrix.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRPolytope
    {
        Scalar beta = 1;    ///< Construction ridge.
        Vector<Scalar> eta; ///< Numerically safe coordinate curvatures.
        Vector<Scalar>
            etaUpper; ///< Numerical full-domain coordinate upper estimates.
        Vector<Scalar>
            radial; ///< eta divided by a safely enlarged spectral estimate.
        Matrix<Scalar> importedQ;   ///< Optional dense WBCR q vertices, without
                                    ///< duplicated beta offsets.
        std::vector<OTRAtom> atoms; ///< Deduplicated implicit atom list.
        std::vector<CurvatureValidation<Scalar>>
            validations; ///< Numerical construction/domain evidence per atom.
        Scalar lambdaEstimate =
            1; ///< Estimated largest scaled-inverse eigenvalue.
        Scalar lambdaUpper = 1; ///< Enlarged spectral upper estimate
                                ///< used in radial construction.
        Scalar conditionEstimate =
            1; ///< Estimated spectral condition number of H.
        std::uint64_t domainVersion =
            0; ///< Data, beta and actual-vertex identity.
        bool mathematicallyCertified =
            false; ///< Built-in floating-point construction is not
                   ///< outward-rounded proof.

        /** @brief Materialize one atom on demand.
         * @param atom Implicit atom descriptor.
         * @return Canonical curvature vector.
         */
        Vector<Scalar> materialize(const OTRAtom &atom) const
        {
            Vector<Scalar> value = Vector<Scalar>::Zero(eta.size());
            if (atom.kind == OTRAtomKind::Coordinate)
                value[atom.index] = eta[atom.index];
            else if (atom.kind == OTRAtomKind::Radial)
                value = radial;
            else if (atom.kind == OTRAtomKind::BCR)
                value.setConstant(beta);
            else if (atom.kind == OTRAtomKind::ShiftedWBCR)
                value = importedQ.col(atom.index).array() + beta;
            return value;
        }
        /** @brief Obtain an actual, optionally contracted vertex.
         * @param index Vertex index.
         * @param zeta Contraction in [0,1), with zero selecting the original
         * hull.
         * @return Actual canonical vertex, including the shared contraction
         * offset.
         */
        Vector<Scalar> vertex(std::size_t index, Scalar zeta = 0) const
        {
            if (index >= atoms.size() || !std::isfinite(zeta) || zeta < 0 ||
                zeta >= 1)
                throw std::invalid_argument("invalid OTR vertex query");
            return (Scalar(1) - zeta) * materialize(atoms[index]) +
                   Vector<Scalar>::Constant(eta.size(), zeta * beta);
        }
        /** @brief Apply the implicit vertex matrix to arbitrary coefficients.
         * @param weights Vertex coefficients; simplex constraints belong to the
         * outer strategy.
         * @param zeta Contraction in [0,1).
         * @return Linear map W_zeta*weights without a dense coordinate-atom
         * matrix.
         */
        Vector<Scalar> map(const Vector<Scalar> &weights, Scalar zeta = 0) const
        {
            if (weights.size() != Index(atoms.size()) || !weights.allFinite() ||
                zeta < 0 || zeta >= 1 || !std::isfinite(zeta))
                throw std::invalid_argument("invalid OTR parameter map");
            Vector<Scalar> value = Vector<Scalar>::Zero(eta.size());
            Scalar offset = 0;
            for (std::size_t j = 0; j < atoms.size(); ++j)
            {
                const auto &atom = atoms[j];
                const Scalar w = weights[Index(j)];
                if (atom.kind == OTRAtomKind::Coordinate)
                    value[atom.index] += w * eta[atom.index];
                else if (atom.kind == OTRAtomKind::Radial)
                    value.noalias() += w * radial;
                else if (atom.kind == OTRAtomKind::BCR)
                    offset += w * beta;
                else if (atom.kind == OTRAtomKind::ShiftedWBCR)
                {
                    offset += w * beta;
                    value.noalias() += w * importedQ.col(atom.index);
                }
            }
            value.array() += offset;
            value *= Scalar(1) - zeta;
            value.array() += zeta * beta * weights.sum();
            return value;
        }
        /** @brief Apply the adjoint vertex map.
         * @param gradient Canonical curvature gradient.
         * @param zeta Contraction in [0,1).
         * @return One score per vertex.
         */
        Vector<Scalar> adjoint(const Vector<Scalar> &gradient,
                               Scalar zeta = 0) const
        {
            if (gradient.size() != eta.size() || !gradient.allFinite() ||
                !std::isfinite(zeta) || zeta < 0 || zeta >= 1)
                throw std::invalid_argument("invalid OTR adjoint");
            Vector<Scalar> scores(atoms.size());
            const Scalar offset = beta * gradient.sum();
            for (std::size_t j = 0; j < atoms.size(); ++j)
            {
                const auto &atom = atoms[j];
                Scalar value = 0;
                if (atom.kind == OTRAtomKind::Coordinate)
                    value = eta[atom.index] * gradient[atom.index];
                else if (atom.kind == OTRAtomKind::Radial)
                    value = radial.dot(gradient);
                else if (atom.kind == OTRAtomKind::BCR)
                    value = offset;
                else if (atom.kind == OTRAtomKind::ShiftedWBCR)
                    value = offset + importedQ.col(atom.index).dot(gradient);
                scores[Index(j)] = (Scalar(1) - zeta) * value + zeta * offset;
            }
            return scores;
        }
        /** @brief Evaluate numerical support over a vertex hull or the
         * full-domain safe box.
         * @param gradient Finite canonical gradient.
         * @param scope Contracted, original, or full OTR support scope.
         * @param zeta Positive contraction for the contracted scope.
         * @return Support upper estimate with numerical, not rigorous, rounding
         * semantics.
         */
        Scalar supportUpper(const Vector<Scalar> &gradient,
                            OTRDomainScope scope, Scalar zeta) const
        {
            if (gradient.size() != eta.size() || !gradient.allFinite())
                throw std::invalid_argument("invalid OTR support gradient");
            if (scope == OTRDomainScope::FullOTR)
                return etaUpper.dot(gradient.cwiseMax(Scalar(0)));
            if (scope == OTRDomainScope::UncontractedPolytope)
                return adjoint(gradient, 0).maxCoeff();
            if (scope == OTRDomainScope::ContractedPolytope)
                return adjoint(gradient, zeta).maxCoeff();
            throw std::invalid_argument(
                "WBCR support requires a separate domain oracle");
        }
        /** @brief Identify the exact domain scope and contraction stage.
         * @param scope Requested domain scope.
         * @param zeta Current contraction.
         * @return Domain identity preventing mixed-scope/stage gap comparisons.
         */
        std::uint64_t identity(OTRDomainScope scope, Scalar zeta) const
        {
            auto identity =
                curvatureIdentity(domainVersion, Scalar(int(scope) + 1));
            return curvatureIdentity(
                identity,
                scope == OTRDomainScope::ContractedPolytope ? zeta : Scalar(0));
        }
    };
    /** @brief Alternative scaled-inverse spectral calculations for OTR. */
    enum class OTRSpectralMethod
    {
        Eigen,        ///< Existing eigensolver and row-sum enlargement.
        GramIteration ///< Rescaled Schatten-norm upper estimate (Algorithm 2).
    };
    /** @brief Builder setup controls.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRBuildContext
    {
        const Matrix<Scalar>
            &data;       ///< Design, centered by the caller if desired.
        Scalar beta = 1; ///< Positive construction ridge.
        Matrix<Scalar> wbcrQVertices; ///< Optional validated WBCR q vertices to
                                      ///< shift by beta.
        OTRSpectralMethod spectralMethod =
            OTRSpectralMethod::Eigen; ///< Radial backend.
        unsigned gramIterations = 8;  ///< Gram products in [0,64].
    };
    /** @brief Numerical build completion state. */
    enum class OTRBuildStatus
    {
        Built, ///< All vertices were constructed and numerically checked.
        NumericalFailure ///< Conditioning or numerical validation prevented
                         ///< construction.
    };
    /** @brief H setup and construction diagnostics.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRPolytopeBuildResult
    {
        OTRBuildStatus status =
            OTRBuildStatus::NumericalFailure; ///< Actual numerical outcome.
        OTRPolytope<Scalar>
            polytope; ///< Owned implicit vertex domain on success.
        std::size_t factorizationSolves =
            0; ///< H solves, including the scaled spectral matrix solve.
        double hSetupSeconds = 0; ///< Wall time for H assembly, factorization
                                  ///< and conditioning analysis.
        double vertexSeconds = 0; ///< Wall time for intercept solves, radial
                                  ///< construction and vertex validation.
    };
    /** @brief Dense version-one H-based vertex construction, valid for singular
     * Q.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct DenseOTRPolytopeBuilder
    {
        /** @brief Construct/deduplicate OTR and imported WBCR vertices.
         * @param context Design, construction beta and optional WBCR q
         * vertices.
         * @return Actual vertices, conditioning/spectral diagnostics and
         * numerical evidence.
         * @throws std::invalid_argument If inputs or imported vertices are
         * invalid.
         */
        OTRPolytopeBuildResult<Scalar>
        build(const OTRBuildContext<Scalar> &context) const
        {
            const auto setupStart = std::chrono::steady_clock::now();
            detail::validateRidgeBeta(context.beta);
            const auto &A = context.data;
            const Index n = A.cols();
            if ((context.spectralMethod != OTRSpectralMethod::Eigen &&
                 context.spectralMethod != OTRSpectralMethod::GramIteration) ||
                context.gramIterations > 64)
                throw std::invalid_argument("invalid OTR spectral controls");
            if (!A.rows() || !n || !A.allFinite() ||
                (context.wbcrQVertices.size() &&
                 (context.wbcrQVertices.rows() != n ||
                  !context.wbcrQVertices.allFinite())))
                throw std::invalid_argument("invalid OTR vertex inputs");
            OTRPolytopeBuildResult<Scalar> out;
            auto &poly = out.polytope;
            poly.beta = context.beta;
            poly.importedQ = context.wbcrQVertices;
            // TODO find more efficient matrix products and eigen val computes
            Matrix<Scalar> H = A.transpose() * A;
            H.diagonal().array() += context.beta;
            if (!H.allFinite())
                return out;
            Eigen::SelfAdjointEigenSolver<Matrix<Scalar>> spectralH(
                H, Eigen::EigenvaluesOnly);
            Eigen::LDLT<Matrix<Scalar>> factor(H);
            const Scalar tolerance = Scalar(128) *
                                     std::numeric_limits<Scalar>::epsilon() *
                                     Scalar(n) * H.stableNorm();
            if (factor.info() != Eigen::Success ||
                spectralH.info() != Eigen::Success ||
                spectralH.eigenvalues()[0] <= tolerance)
                return out;
            const Scalar minimum = spectralH.eigenvalues()[0] - tolerance;
            poly.conditionEstimate =
                spectralH.eigenvalues()[n - 1] / spectralH.eigenvalues()[0];
            const auto vertexStart = std::chrono::steady_clock::now();
            out.hSetupSeconds =
                std::chrono::duration<double>(vertexStart - setupStart).count();
            poly.eta.resize(n);
            poly.etaUpper.resize(n);
            bool diagonal = true;
            for (Index i = 0; i < n; ++i)
                for (Index j = 0; j < n; ++j)
                    if (i != j && H(i, j) != 0)
                        diagonal = false;
            for (Index i = 0; i < n; ++i)
            {
                Vector<Scalar> e = Vector<Scalar>::Unit(n, i),
                               column = factor.solve(e);
                ++out.factorizationSolves;
                if (!column.allFinite() || column[i] <= 0)
                    return out;
                const Scalar residual = (H * column - e).stableNorm();
                const Scalar uncertainty =
                    residual / minimum +
                    Scalar(64) * std::numeric_limits<Scalar>::epsilon() *
                        column.stableNorm();
                const Scalar lower = column[i] - uncertainty;
                poly.eta[i] =
                    diagonal
                        ? H(i, i)
                        : std::nextafter(Scalar(1) / (column[i] + uncertainty),
                                         Scalar(0));
                poly.etaUpper[i] =
                    lower > 0
                        ? std::min(H(i, i) + tolerance,
                                   std::nextafter(
                                       Scalar(1) / lower,
                                       std::numeric_limits<Scalar>::infinity()))
                        : H(i, i) + tolerance;
            }
            if (diagonal)
            {
                poly.lambdaEstimate = poly.lambdaUpper = 1;
                poly.radial = H.diagonal();
            }
            else
            {
                const Vector<Scalar> roots = poly.eta.array().sqrt();
                const Matrix<Scalar> rhs = roots.asDiagonal();
                const Matrix<Scalar> solved = factor.solve(rhs);
                ++out.factorizationSolves;
                Matrix<Scalar> scaled = roots.asDiagonal() * solved;
                scaled = (scaled * Scalar(.5) + scaled.transpose() * Scalar(.5))
                             .eval();
                if (!scaled.allFinite())
                    return out;
                if (context.spectralMethod == OTRSpectralMethod::GramIteration)
                {
                    try
                    {
                        poly.lambdaEstimate = gramSpectralNormUpperBound(
                            scaled, context.gramIterations);
                    }
                    catch (const std::overflow_error &)
                    {
                        return out;
                    }
                    catch (const std::runtime_error &)
                    {
                        return out;
                    }
                }
                else
                {
                    Eigen::SelfAdjointEigenSolver<Matrix<Scalar>> eigen(
                        scaled, Eigen::EigenvaluesOnly);
                    if (eigen.info() != Eigen::Success)
                        return out;
                    poly.lambdaEstimate = eigen.eigenvalues()[n - 1];
                }
                const Scalar error =
                    roots.maxCoeff() * (H * solved - rhs).stableNorm() /
                        minimum +
                    Scalar(128) * std::numeric_limits<Scalar>::epsilon() *
                        Scalar(n) * scaled.stableNorm();
                const Scalar rowBound =
                    scaled.cwiseAbs().rowwise().sum().maxCoeff();
                poly.lambdaUpper = std::nextafter(
                    (context.spectralMethod == OTRSpectralMethod::Eigen
                         ? std::max(rowBound, poly.lambdaEstimate)
                         : poly.lambdaEstimate) +
                        error,
                    std::numeric_limits<Scalar>::infinity());
                poly.radial = poly.eta / poly.lambdaUpper;
            }
            DenseKappaValidator<Scalar> validator;
            auto append = [&](OTRAtom atom, bool coordinate = false) {
                const Vector<Scalar> value = poly.materialize(atom);
                if (!coordinate)
                    for (const auto &existing : poly.atoms)
                        if ((poly.materialize(existing) - value)
                                .isZero(Scalar(0)))
                            return;
                CurvatureValidation<Scalar> evidence;
                if (coordinate)
                {
                    evidence.status =
                        CurvatureFeasibility::FeasibleWithinTolerance;
                    evidence.minimumEigenvalue = 0;
                    evidence.tolerance = tolerance;
                }
                else
                    evidence = validator.validate(A, value, context.beta);
                if (evidence.status !=
                    CurvatureFeasibility::FeasibleWithinTolerance)
                    throw std::runtime_error(
                        "OTR vertex PSD validation failed");
                poly.atoms.push_back(std::move(atom));
                poly.validations.push_back(evidence);
            };
            append({OTRAtomKind::Zero, 0, "zero curvature"});
            for (Index i = 0; i < n; ++i)
                append({OTRAtomKind::Coordinate, i,
                        "H solve / coordinate Schur condition"},
                       true);
            append({OTRAtomKind::Radial, 0,
                    "scaled H-inverse spectral/row-sum upper estimate"});
            append({OTRAtomKind::BCR, 0, "BCR / zero WBCR q vertex"});
            for (Index j = 0; j < context.wbcrQVertices.cols(); ++j)
            {
                if (DenseCurvatureValidator<Scalar>{}
                        .validate(A, context.wbcrQVertices.col(j))
                        .status !=
                    CurvatureFeasibility::FeasibleWithinTolerance)
                    throw std::invalid_argument(
                        "invalid imported WBCR q vertex");
                append({OTRAtomKind::ShiftedWBCR, j,
                        "validated imported WBCR q vertex"});
            }
            poly.domainVersion =
                curvatureIdentity<Scalar>(1469598103934665603ULL, context.beta);
            for (Scalar value : A.reshaped())
                poly.domainVersion =
                    curvatureIdentity(poly.domainVersion, value);
            for (std::size_t j = 0; j < poly.atoms.size(); ++j)
                for (Scalar value : poly.vertex(j))
                    poly.domainVersion =
                        curvatureIdentity(poly.domainVersion, value);
            out.vertexSeconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              vertexStart)
                    .count();
            out.status = OTRBuildStatus::Built;
            return out;
        }
    };
    /** @brief Static vertex-builder contract.
     * @tparam Builder H-based or external domain builder.
     * @tparam Scalar Floating-point data type.
     */
    template <class Builder, class Scalar>
    concept CurvaturePolytopeBuilder = requires(
        const Builder &builder, const OTRBuildContext<Scalar> &context) {
        {
            builder.build(context)
        } -> std::same_as<OTRPolytopeBuildResult<Scalar>>;
    };

    /** @brief Explicit contracted parameter map.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRVertexMap
    {
        const OTRPolytope<Scalar>
            &polytope;   ///< Referenced domain; caller owns its lifetime.
        Scalar zeta = 0; ///< Fixed domain contraction.
        /** @brief Map coefficients to actual canonical curvature.
         * @param lambda Vertex coefficients.
         * @return Canonical curvature.
         */
        Vector<Scalar> toCurvature(const Vector<Scalar> &lambda) const
        {
            return polytope.map(lambda, zeta);
        }
        /** @brief Pull back a canonical gradient.
         * @param gradient Canonical curvature gradient.
         * @return Vertex-coordinate gradient.
         */
        Vector<Scalar> adjoint(const Vector<Scalar> &gradient) const
        {
            return polytope.adjoint(gradient, zeta);
        }
    };
    /** @brief Static parameter-map contract.
     * @tparam Map Concrete parameterization, not necessarily a simplex
     * internally.
     * @tparam Scalar Floating-point data type.
     */
    template <class Map, class Scalar>
    concept OTRParameterMap =
        requires(const Map &map, const Vector<Scalar> &value) {
            { map.toCurvature(value) } -> std::same_as<Vector<Scalar>>;
            { map.adjoint(value) } -> std::same_as<Vector<Scalar>>;
        };

    /** @brief Bound together with scope, target and actual reference-point
     * provenance.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar> struct OTRScopedBound
    {
        Scalar value = 0; ///< Numerical bound estimate, or certified value when
                          ///< explicitly flagged.
        OTRDomainScope scope =
            OTRDomainScope::ContractedPolytope; ///< Exact target domain scope.
        std::uint64_t domainVersion =
            0; ///< Includes contraction stage for contracted scope.
        std::uint64_t targetVersion =
            0; ///< Data, beta, delta and extra-ridge target identity.
        bool certified = false; ///< Requires numerical error/rounding evidence
                                ///< beyond tolerance tests.
        Vector<Scalar> curvature; ///< Actual reference curvature, not
                                  ///< necessarily the support maximizer.
        Solution<Scalar>
            point; ///< Actual primal reference used for this estimate.
    };
    /** @brief Compare only compatible scoped saddle bounds.
     * @param lower Lower estimate with its scope and provenance.
     * @param upper Upper estimate with matching target and domain scope.
     * @return Numerical upper-minus-lower gap; no automatic certification
     * promotion.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar>
    Scalar otrScopedGap(const OTRScopedBound<Scalar> &lower,
                        const OTRScopedBound<Scalar> &upper)
    {
        if (lower.scope != upper.scope ||
            lower.domainVersion != upper.domainVersion ||
            lower.targetVersion != upper.targetVersion)
            throw std::invalid_argument(
                "incompatible OTR bound scopes or targets");
        return upper.value - lower.value;
    }
    /** @brief Tangent saddle upper estimate, valid for any primal point at a
     * positive reference.
     * @param polytope Original vertex domain.
     * @param data Design.
     * @param targets Targets.
     * @param coefficients Validated strictly positive reference curvature.
     * @param point Arbitrary finite primal point at the requested delta.
     * @param beta Construction ridge.
     * @param zeta Contraction stage.
     * @param scope Support domain to bound.
     * @param extraRidge Explicit inner perturbation.
     * @return Numerically evaluated tangent upper estimate with correct scope;
     * not a rigorous rounded certificate.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar>
    OTRScopedBound<Scalar>
    otrTangentUpper(const OTRPolytope<Scalar> &polytope,
                    const Matrix<Scalar> &data, const Vector<Scalar> &targets,
                    const PathCoefficients<Scalar> &coefficients,
                    const Solution<Scalar> &point, Scalar beta, Scalar zeta,
                    OTRDomainScope scope, Scalar extraRidge = 0)
    {
        if ((coefficients.kappa.array() <= 0).any())
            throw std::invalid_argument(
                "OTR tangent requires a positive reference curvature");
        const auto evaluation = evaluateCurvature(data, targets, coefficients,
                                                  point, beta, extraRidge);
        const Vector<Scalar> gradient =
            curvatureSupergradient(coefficients, point.x, beta, point.delta);
        const Scalar value = evaluation.relaxationPrimal +
                             polytope.supportUpper(gradient, scope, zeta) -
                             gradient.dot(coefficients.kappa);
        if (!std::isfinite(value))
            throw std::runtime_error("nonfinite OTR tangent upper estimate");
        auto target = curvatureIdentity(coefficients.dataIdentity, beta);
        target = curvatureIdentity(target, point.delta);
        target = curvatureIdentity(target, extraRidge);
        return {value,  scope, polytope.identity(scope, zeta),
                target, false, coefficients.kappa,
                point};
    }

    /** @brief Convert nonnegative OTR thresholds to canonical curvature for
     * positive delta.
     * @param s OTR threshold-domain parameter.
     * @param beta Construction ridge.
     * @param delta Strictly positive threshold; zero uses the ridge model
     * directly.
     * @return rho*s^2, including exact zero components.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar>
    Vector<Scalar> otrCurvatureFromThresholds(const Vector<Scalar> &s,
                                              Scalar beta, Scalar delta)
    {
        detail::validateRidgeBeta(beta);
        if (!std::isfinite(delta) || delta <= 0 || !s.allFinite() ||
            (s.array() < 0).any())
            throw std::invalid_argument("invalid OTR threshold correspondence");
        Vector<Scalar> roots = std::sqrt(beta) * delta * s;
        Vector<Scalar> kappa = roots.array().square();
        if (!kappa.allFinite())
            throw std::overflow_error("OTR threshold correspondence overflow");
        return kappa;
    }
    /** @brief Convert actual canonical curvature to s for positive delta.
     * @param kappa Nonnegative canonical curvature.
     * @param beta Construction ridge.
     * @param delta Strictly positive threshold.
     * @return sqrt(kappa/rho), including exact zeros.
     * @tparam Scalar Floating-point data type.
     */
    template <std::floating_point Scalar>
    Vector<Scalar> otrThresholdsFromCurvature(const Vector<Scalar> &kappa,
                                              Scalar beta, Scalar delta)
    {
        detail::validateRidgeBeta(beta);
        if (!std::isfinite(delta) || delta <= 0 || !kappa.allFinite() ||
            (kappa.array() < 0).any())
            throw std::invalid_argument("invalid OTR curvature correspondence");
        Vector<Scalar> s = kappa.array().sqrt() / std::sqrt(beta) / delta;
        if (!s.allFinite())
            throw std::overflow_error("OTR curvature correspondence overflow");
        return s;
    }
} // namespace l0l2::linearmodel::leastsquares
