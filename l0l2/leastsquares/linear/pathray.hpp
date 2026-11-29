/** @file
 * @brief Matrix-free extension of a physical ray under general BCR optimality.
 */
#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <l0l2/leastsquares/linear/pathmodel.hpp>
#include <stop_token>

namespace l0l2::linearmodel::leastsquares::detail
{
    /** @brief Extend a validated positive witness using full model conditions.
     * @tparam Scalar Floating-point coefficient type.
     * @param data Fixed centered design, with excluded coordinates removed.
     * @param targets Fixed centered targets in the same local model.
     * @param coefficients Fixed curvature and threshold coefficients; selected
     * coordinates have zero curvature.
     * @param ridge Smooth ridge coefficient, including any extra ridge.
     * @param anchor Immutable physical coefficient anchor.
     * @param endpoint Validated positive physical witness.
     * @param delta Anchor threshold.
     * @param direction Parameter orientation, either minus or plus one.
     * @param step Positive witness distance in the parameter.
     * @param bound Finite remaining parameter distance.
     * @param tolerance Relative numerical optimality tolerance.
     * @param cancellation Cooperative cancellation checked per coordinate.
     * @return Connected feasible ray distance, never less than the original
     * witness. Unrepresentable arithmetic or cancellation retains the witness.
     */
    template <std::floating_point Scalar>
    Scalar extendOptimalityRay(const Matrix<Scalar> &data,
                               const Vector<Scalar> &targets,
                               const PathCoefficients<Scalar> &coefficients,
                               Scalar ridge, const Vector<Scalar> &anchor,
                               const Vector<Scalar> &endpoint, Scalar delta,
                               int direction, Scalar step, Scalar bound,
                               Scalar tolerance,
                               std::stop_token cancellation = {})
    {
        const Index n = anchor.size();
        assert(data.cols() == n && data.rows() == targets.size() &&
               endpoint.size() == n && coefficients.kappa.size() == n &&
               coefficients.a.size() == n && coefficients.h.size() == n &&
               "ray model dimensions must agree");
        assert((direction == -1 || direction == 1) &&
               "ray parameter orientation must be signed");
        if (!(step > 0) || !(bound > step) || !std::isfinite(bound) ||
            cancellation.stop_requested())
            return step;
        const Scalar sigma = Scalar(direction);
        const Vector<Scalar> v = (endpoint - anchor) / step;
        const Vector<Scalar> g =
            data.transpose() * (data * anchor - targets) + ridge * anchor;
        const Vector<Scalar> w = data.transpose() * (data * v) + ridge * v;
        if (!v.allFinite() || !g.allFinite() || !w.allFinite())
            return step;
        Scalar limit = bound;
        if (direction < 0)
            limit = std::min(limit, delta);
        for (Index i = 0; i < n; ++i)
        {
            if (cancellation.stop_requested())
                return step;
            const Scalar kappa = coefficients.kappa[i];
            const Scalar a = coefficients.a[i], h = coefficients.h[i];
            // Coordinate optimality has at most three isolated case events.
            // Intersect connected coordinate prefixes instead of building a
            // global event list or retaining the initial LP's regime labels.
            std::array<Scalar, 5> events{Scalar(0), limit};
            std::size_t count = 2;
            auto root = [&](Scalar constant, Scalar slope) {
                if (slope != 0)
                {
                    const Scalar value = -constant / slope;
                    if (std::isfinite(value) && value > 0 && value < limit)
                        events[count++] = value;
                }
            };
            if (kappa > 0)
            {
                root(anchor[i], v[i]);
                root(anchor[i] - h * delta, v[i] - h * sigma);
                root(anchor[i] + h * delta, v[i] + h * sigma);
            }
            std::sort(events.begin(), events.begin() + count);
            for (std::size_t j = 1; j < count; ++j)
            {
                const Scalar left = events[j - 1], right = events[j];
                if (!(right > left) || left >= limit)
                    continue;
                const Scalar middle = left + (right - left) / 2;
                const Scalar value = anchor[i] + middle * v[i];
                const Scalar threshold = delta + sigma * middle;
                if (kappa > 0 && anchor[i] == 0 && v[i] == 0)
                {
                    // The full zero-coordinate dual inequalities can bind
                    // without any coefficient or threshold case event.
                    for (Scalar sign : {Scalar(-1), Scalar(1)})
                    {
                        const Scalar slack = a * delta - sign * g[i];
                        const Scalar rate = sign * w[i] - a * sigma;
                        const Scalar scale =
                            1 + std::abs(a * delta) + std::abs(g[i]);
                        if (!std::isfinite(scale) || slack < -tolerance * scale)
                            return step;
                        if (rate > 0)
                            limit = std::min(limit,
                                             std::max(Scalar(0), slack) / rate);
                    }
                    break;
                }
                Scalar constant = g[i], slope = w[i];
                if (kappa > 0 && std::abs(value) < h * threshold)
                {
                    const Scalar sign = value < 0 ? Scalar(-1) : Scalar(1);
                    constant += -kappa * anchor[i] + sign * a * delta;
                    slope += -kappa * v[i] + sign * a * sigma;
                }
                // An affine equality holds throughout this interval iff it
                // holds at both ends. Check its extrapolated error, not only
                // the small residual of the first-positive witness.
                bool valid = true;
                for (Scalar t : {left, right})
                {
                    const Scalar x = anchor[i] + t * v[i];
                    const Scalar d = delta + sigma * t;
                    const Scalar gradient = g[i] + t * w[i];
                    const Scalar scale = 1 + std::abs(gradient) +
                                         std::abs(kappa * x) + std::abs(a * d) +
                                         std::abs(ridge * x);
                    const Scalar residual = constant + t * slope;
                    valid = valid && std::isfinite(scale) &&
                            std::isfinite(residual) &&
                            std::abs(residual) <= tolerance * scale;
                }
                if (!valid)
                {
                    limit = left;
                    break;
                }
            }
            if (!(limit > step))
                return step;
        }
        return std::isfinite(limit) ? std::max(step, limit) : step;
    }
} // namespace l0l2::linearmodel::leastsquares::detail
