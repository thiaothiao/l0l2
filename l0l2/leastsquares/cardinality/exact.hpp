/** @file
 * @brief Exact dyadic-input arithmetic, original ridge refits and cardinality
 * geometry.
 */
#pragma once
#include <algorithm>
#include <bit>
#include <boost/multiprecision/cpp_int.hpp>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <iomanip>
#include <l0l2/leastsquares/branchandbound/node.hpp>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Eager arbitrary-precision rational arithmetic; no dangling
     * expression templates. */
    using CardinalityRational = boost::multiprecision::number<
        boost::multiprecision::cpp_rational_backend,
        boost::multiprecision::et_off>;
    /** @brief Supported binary input types.
     * @tparam Scalar Input and approximate output type.
     */
    template <class Scalar>
    concept CardinalityScalar =
        std::same_as<Scalar, float> || std::same_as<Scalar, double>;
    /** @brief Convert every finite binary input exactly, including subnormal
     * values.
     * @param value Finite input coefficient.
     * @return Exact rational representation.
     * @tparam Scalar Binary floating-point input type.
     */
    template <CardinalityScalar Scalar>
    CardinalityRational cardinalityExact(Scalar value)
    {
        if (!std::isfinite(value))
            throw std::invalid_argument("nonfinite cardinality input");
        if (value == 0)
            return 0;
        int exponent = 0;
        Scalar fraction = std::frexp(std::abs(value), &exponent);
        boost::multiprecision::cpp_int numerator = 0;
        for (int i = 0; i < std::numeric_limits<Scalar>::digits; ++i)
        {
            fraction *= 2;
            numerator <<= 1;
            if (fraction >= 1)
            {
                ++numerator;
                fraction -= 1;
            }
        }
        CardinalityRational out(numerator);
        exponent -= std::numeric_limits<Scalar>::digits;
        if (exponent >= 0)
            out *= boost::multiprecision::cpp_int(1) << exponent;
        else
            out /= boost::multiprecision::cpp_int(1) << (-exponent);
        return value < 0 ? -out : out;
    }
    /** @brief Original centered problem built exactly from the supplied binary
     * coefficients.
     * @tparam Scalar Input type.
     */
    template <CardinalityScalar Scalar> struct CardinalityModel
    {
        Matrix<Scalar> rawData;    ///< Original numerical proposal inputs.
        Vector<Scalar> rawTargets; ///< Original numerical response.
        Scalar rawBeta;            ///< Original binary ridge input.
        bool withIntercept;        ///< Exact centering convention.
        std::vector<std::vector<CardinalityRational>>
            data; ///< Exactly centered design.
        std::vector<CardinalityRational>
            targets; ///< Exactly centered response.
        std::vector<CardinalityRational>
            means; ///< Exact original column means.
        CardinalityRational responseMean =
            0;                    ///< Exact unpenalized intercept origin.
        CardinalityRational beta; ///< Original positive ridge.
        std::vector<std::vector<CardinalityRational>>
            hessian;                                  ///< A' A + beta I.
        std::vector<CardinalityRational> correlation; ///< A' b.
        CardinalityRational constant = 0; ///< Squared centered response norm.
        bool diagonal =
            true; ///< Whether the original Hessian is exactly diagonal.
        std::uint64_t identity =
            1469598103934665603ULL; ///< Target identity, independent of rho.
        std::string signature; ///< Collision-checkable complete binary input
                               ///< definition.
        /** @brief Center once and construct the original exact normal
         * equations.
         * @param A Finite original design.
         * @param b Finite original response.
         * @param ridge Positive original ridge.
         * @param intercept Whether to fit a free intercept.
         */
        CardinalityModel(const Matrix<Scalar> &A, const Vector<Scalar> &b,
                         Scalar ridge, bool intercept)
            : rawData(A), rawTargets(b), rawBeta(ridge),
              withIntercept(intercept), beta(cardinalityExact(ridge))
        {
            detail::validateData(A, b);
            detail::validateRidgeBeta(ridge);
            std::ostringstream description;
            description.imbue(std::locale::classic());
            description << sizeof(Scalar) << ' ' << A.rows() << ' ' << A.cols()
                        << ' ' << intercept << ' ';
            auto append = [&](Scalar value) {
                if constexpr (sizeof(Scalar) == 4)
                    description << std::bit_cast<std::uint32_t>(value) << ' ';
                else
                    description << std::bit_cast<std::uint64_t>(value) << ' ';
            };
            append(ridge);
            for (Scalar value : A.reshaped())
                append(value);
            for (Scalar value : b)
                append(value);
            signature = description.str();
            for (unsigned char byte : signature)
            {
                identity ^= byte;
                identity *= 1099511628211ULL;
            }
            const auto m = std::size_t(A.rows()), n = std::size_t(A.cols());
            data.assign(m, std::vector<CardinalityRational>(n));
            targets.resize(m);
            means.resize(n);
            for (std::size_t i = 0; i < m; ++i)
            {
                targets[i] = cardinalityExact(b[Index(i)]);
                responseMean += targets[i];
                for (std::size_t j = 0; j < n; ++j)
                {
                    data[i][j] = cardinalityExact(A(Index(i), Index(j)));
                    means[j] += data[i][j];
                }
            }
            if (intercept)
            {
                responseMean /= m;
                for (auto &mean : means)
                    mean /= m;
            }
            else
            {
                responseMean = 0;
                std::fill(means.begin(), means.end(), CardinalityRational(0));
            }
            for (std::size_t i = 0; i < m; ++i)
            {
                targets[i] -= responseMean;
                constant += targets[i] * targets[i];
                for (std::size_t j = 0; j < n; ++j)
                    data[i][j] -= means[j];
            }
            hessian.assign(n, std::vector<CardinalityRational>(n));
            correlation.resize(n);
            for (std::size_t j = 0; j < n; ++j)
            {
                for (std::size_t i = 0; i < m; ++i)
                    correlation[j] += data[i][j] * targets[i];
                for (std::size_t k = 0; k <= j; ++k)
                {
                    CardinalityRational value = 0;
                    for (std::size_t i = 0; i < m; ++i)
                        value += data[i][j] * data[i][k];
                    if (j == k)
                        value += beta;
                    else if (value != 0)
                        diagonal = false;
                    hessian[j][k] = value;
                    hessian[k][j] = value;
                }
            }
        }
    };
    /** @brief Immutable published actual-cardinality ridge witness.
     * @tparam Scalar Approximate output type.
     */
    template <CardinalityScalar Scalar> struct CardinalitySupport
    {
        std::size_t id = std::numeric_limits<std::size_t>::
            max(); ///< Stable coordinator identity after publication.
        std::vector<Index>
            indices; ///< Actual exact nonzeros, sorted and unique.
        std::vector<CardinalityRational>
            coefficients;             ///< Exact full coefficient vector.
        CardinalityRational cost = 0; ///< Exact original ridge intercept cost.
        CardinalityRational intercept = 0; ///< Exact free intercept.
        /** @brief Materialize a numerical display vector only when all nonzeros
         * remain representable.
         * @return Owned approximation, or nullopt if conversion would lose
         * actual support.
         */
        std::optional<Vector<Scalar>> approximation() const
        {
            Vector<Scalar> out(Index(coefficients.size()));
            for (std::size_t i = 0; i < coefficients.size(); ++i)
            {
                out[Index(i)] = coefficients[i].template convert_to<Scalar>();
                if (!std::isfinite(out[Index(i)]) ||
                    (coefficients[i] != 0 && out[Index(i)] == 0))
                    return std::nullopt;
            }
            return out;
        }
    };
    /** @brief Exact selected-system certificate backend, cached by support
     * prefix.
     * @tparam Scalar Input type.
     */
    template <CardinalityScalar Scalar> class CardinalityRefitter
    {
        /** @brief Cached exact unit-lower LDL' factorization. */
        struct Factor
        {
            std::vector<std::vector<CardinalityRational>>
                lower; ///< Unit-lower triangular factor.
            std::vector<CardinalityRational>
                diagonal; ///< Strictly positive exact pivots.
        };
        std::shared_ptr<const CardinalityModel<Scalar>>
            model_; ///< Immutable original target.
        std::map<std::vector<Index>, std::shared_ptr<const Factor>>
            factors_; ///< Prefix updates reused between assignments.
        std::map<std::vector<Index>,
                 std::shared_ptr<const CardinalitySupport<Scalar>>>
            cache_; ///< Canonical refit cache.
        /** @brief Extend a cached selected factorization by one coordinate.
         * @param indices Sorted requested support.
         * @return Stable cached factorization.
         */
        const Factor &factor(const std::vector<Index> &indices)
        {
            if (auto found = factors_.find(indices); found != factors_.end())
                return *found->second;
            Factor out;
            if (!indices.empty())
            {
                auto prefix = indices;
                const Index last = prefix.back();
                prefix.pop_back();
                out = factor(prefix);
                const auto n = prefix.size();
                std::vector<CardinalityRational> row(n + 1);
                row[n] = 1;
                for (std::size_t j = 0; j < n; ++j)
                {
                    CardinalityRational value =
                        model_->hessian[std::size_t(last)]
                                       [std::size_t(indices[j])];
                    for (std::size_t k = 0; k < j; ++k)
                        value -= row[k] * out.diagonal[k] * out.lower[j][k];
                    row[j] = value / out.diagonal[j];
                }
                CardinalityRational pivot =
                    model_->hessian[std::size_t(last)][std::size_t(last)];
                for (std::size_t k = 0; k < n; ++k)
                    pivot -= row[k] * row[k] * out.diagonal[k];
                if (pivot <= 0)
                    throw std::logic_error(
                        "exact original ridge lost positive definiteness");
                for (auto &previous : out.lower)
                    previous.resize(n + 1);
                out.lower.push_back(std::move(row));
                out.diagonal.push_back(pivot);
            }
            return *factors_
                        .emplace(indices,
                                 std::make_shared<const Factor>(std::move(out)))
                        .first->second;
        }

      public:
        /** @brief Own a worker-local refit cache for an immutable target.
         * @param model Shared original problem.
         */
        explicit CardinalityRefitter(
            std::shared_ptr<const CardinalityModel<Scalar>> model)
            : model_(std::move(model))
        {
        }
        /** @brief Refit, verify and canonicalize exact-zero coefficients.
         * @param indices Sorted requested paid support.
         * @return Immutable actual-support witness; paid size is never
         * substituted for actual size.
         */
        std::shared_ptr<const CardinalitySupport<Scalar>>
        fit(std::vector<Index> indices)
        {
            if (!std::is_sorted(indices.begin(), indices.end()) ||
                std::adjacent_find(indices.begin(), indices.end()) !=
                    indices.end())
                throw std::invalid_argument(
                    "support must be sorted and unique");
            for (Index i : indices)
                if (i < 0 || std::size_t(i) >= model_->correlation.size())
                    throw std::invalid_argument(
                        "support index outside original target");
            if (auto found = cache_.find(indices); found != cache_.end())
                return found->second;
            const auto &f = factor(indices);
            const auto n = indices.size();
            std::vector<CardinalityRational> x(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                x[i] = model_->correlation[std::size_t(indices[i])];
                for (std::size_t j = 0; j < i; ++j)
                    x[i] -= f.lower[i][j] * x[j];
            }
            for (std::size_t i = 0; i < n; ++i)
                x[i] /= f.diagonal[i];
            for (std::size_t i = n; i-- > 0;)
                for (std::size_t j = i + 1; j < n; ++j)
                    x[i] -= f.lower[j][i] * x[j];
            std::vector<Index> actual;
            for (std::size_t i = 0; i < n; ++i)
                if (x[i] != 0)
                    actual.push_back(indices[i]);
            if (actual != indices)
            {
                auto canonical = fit(actual);
                cache_.emplace(std::move(indices), canonical);
                return canonical;
            }
            auto out = std::make_shared<CardinalitySupport<Scalar>>();
            out->indices = indices;
            out->coefficients.resize(model_->correlation.size());
            out->cost = model_->constant;
            out->intercept = model_->responseMean;
            for (std::size_t i = 0; i < n; ++i)
            {
                CardinalityRational residual =
                    -model_->correlation[std::size_t(indices[i])];
                for (std::size_t j = 0; j < n; ++j)
                    residual += model_->hessian[std::size_t(indices[i])]
                                               [std::size_t(indices[j])] *
                                x[j];
                if (residual != 0)
                    throw std::logic_error("exact ridge verification failed");
                out->coefficients[std::size_t(indices[i])] = x[i];
                out->cost -=
                    model_->correlation[std::size_t(indices[i])] * x[i];
                out->intercept -= model_->means[std::size_t(indices[i])] * x[i];
            }
            if (out->cost < 0)
                throw std::logic_error("negative exact squared-loss cost");
            cache_.emplace(std::move(indices), out);
            return out;
        }
    };
    /** @brief Closed/open parameter region, with an explicitly symbolic
     * infinite end. */
    struct CardinalityRegion
    {
        CardinalityRational lower = 0; ///< Finite nonnegative lower endpoint.
        std::optional<CardinalityRational>
            upper;                ///< Missing denotes positive infinity.
        bool includeLower = true; ///< Lower endpoint is included.
        bool includeUpper = true; ///< Finite upper endpoint is included.
        bool empty = false;       ///< Explicitly empty domain.
        /** @brief Compare exact region definitions.
         * @return Whether all endpoints and conventions agree.
         */
        bool operator==(const CardinalityRegion &) const = default;
        /** @brief Test a finite original penalty.
         * @param rho Nonnegative rational query.
         * @return Whether the query belongs to this region.
         */
        bool contains(const CardinalityRational &rho) const
        {
            return !empty && (rho > lower || (rho == lower && includeLower)) &&
                   (!upper || rho < *upper || (rho == *upper && includeUpper));
        }
        /** @brief Intersect with one affine nonpositivity condition.
         * @param intercept Constant term.
         * @param slope Rho coefficient.
         */
        void restrict(const CardinalityRational &intercept, Index slope)
        {
            if (empty)
                return;
            if (slope == 0)
            {
                if (intercept > 0)
                    empty = true;
                return;
            }
            CardinalityRational crossing = -intercept / slope;
            if (slope > 0)
            {
                if (!upper || crossing < *upper)
                {
                    upper = crossing;
                    includeUpper = true;
                }
            }
            else if (crossing > lower)
            {
                lower = crossing;
                includeLower = true;
            }
            if (upper && (*upper < lower || (*upper == lower &&
                                             (!includeLower || !includeUpper))))
                empty = true;
        }
    };
    /** @brief Cardinality classification is separate from value-path
     * completion. */
    enum class CardinalityStatus
    {
        Initial,
        InProgress,
        Solved,
        SolvedEmpty,
        Unknown
    };
    /** @brief Auditable exact proof rule. */
    enum class CardinalityProofKind
    {
        Refit,
        RidgeEndpoint,
        ZeroEndpoint,
        PointLower,
        PointOptimal,
        InterceptLower,
        AdjacentSlopes,
        Handshake,
        Segment,
        GlobalExclusion,
        RidgeUniqueness,
        FullActivity,
        CompletionWitness,
        CompletionExhausted,
        RidgeGrowth
    };
    /** @brief Exact scoped proof dependency record. */
    struct CardinalityProof
    {
        std::size_t id = 0; ///< Stable proof identity.
        CardinalityProofKind kind =
            CardinalityProofKind::Segment; ///< Verification rule.
        CardinalityRegion domain;          ///< Exact original-rho scope.
        std::vector<std::size_t>
            dependencies; ///< Earlier proofs used by this rule.
        std::vector<std::size_t>
            supports; ///< Already defined actual witnesses.
        CardinalityRational lower =
            0; ///< Original lower evidence, where relevant.
        CardinalityRational upper =
            0; ///< Original upper evidence, where relevant.
        std::size_t sourceTask = 0; ///< Core task ownership and proof
                                    ///< provenance, independent of observation.
    };
    /** @brief Primary n+1 path entry, always maintained even without
     * observation. */
    struct CardinalityRecord
    {
        CardinalityStatus status =
            CardinalityStatus::Initial; ///< Exact state-machine classification.
        std::optional<std::size_t>
            bestActualCandidate; ///< Actual-size witness, never paid size
                                 ///< alone.
        CardinalityRational interceptLower =
            0; ///< Valid global lower bound on actual D_k.
        std::optional<CardinalityRational>
            interceptUpper; ///< Actual witness upper cost, if discovered.
        std::optional<CardinalityRational>
            queryRho; ///< Current or prospective handshake.
        CardinalityRegion possibleActivity; ///< Globally possible domain under
                                            ///< committed bounds.
        std::vector<CardinalityRegion>
            certifiedActivity; ///< Already proven active portions.
        std::optional<CardinalityRegion>
            completeActivity; ///< Complete closed interval/singleton/empty
                              ///< activity when solved.
        std::vector<std::size_t> evidence; ///< Proof provenance.
        std::size_t version = 0;           ///< Monotone coordinator version.
        /** @brief Compare core record state.
         * @return Whether all mathematical and version fields agree.
         */
        bool operator==(const CardinalityRecord &) const = default;
    };
} // namespace l0l2::linearmodel::leastsquares
