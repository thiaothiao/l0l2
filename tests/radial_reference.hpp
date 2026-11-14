#pragma once
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <l0l2/leastsquares/utils.hpp>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Small-matrix test oracles only. No production selector or inverse is used.
namespace radial_test
{
    using l0l2::Index;
    using l0l2::Matrix;
    using l0l2::Vector;
    inline void require(bool value, const std::string &message)
    {
        if (!value)
            throw std::runtime_error(message);
    }
    template <class F> void rejects(F &&operation)
    {
        bool rejected = false;
        try
        {
            operation();
        }
        catch (const std::exception &)
        {
            rejected = true;
        }
        require(rejected, "expected invalid-domain rejection");
    }
    template <class S> S tolerance()
    {
        return S(512) * std::numeric_limits<S>::epsilon();
    }
    template <class S> S rankTolerance(const Matrix<S> &A)
    {
        return S(10) * std::numeric_limits<S>::epsilon() *
               S(std::max(A.rows(), A.cols()));
    }
    template <class S>
    void close(S actual, S expected, S tol, const std::string &message)
    {
        if (!std::isfinite(actual) ||
            std::abs(actual - expected) >
                tol * std::max(S(1), std::abs(expected)))
        {
            std::cerr << message << ": actual=" << actual
                      << " expected=" << expected << " tolerance=" << tol
                      << '\n';
            throw std::runtime_error(message);
        }
    }
    template <class S>
    void close(const Vector<S> &actual, const Vector<S> &expected, S tol,
               const std::string &message)
    {
        require(actual.size() == expected.size(), message + " dimension");
        close(S((actual - expected).stableNorm()), S(0),
              tol * std::max(S(1), expected.stableNorm()), message);
    }
    // Same documented relative rank/snap policy as the QR geometry, independent
    // SVD solves.
    template <class S> Vector<S> residualD(const Matrix<S> &A)
    {
        require(A.rows() > 0 && A.cols() > 0 && A.allFinite(),
                "invalid reference design");
        Vector<S> d(A.cols());
        for (Index i = 0; i < A.cols(); ++i)
        {
            Vector<S> residual = A.col(i);
            if (A.cols() > 1)
            {
                Matrix<S> others(A.rows(), A.cols() - 1);
                for (Index j = 0, k = 0; j < A.cols(); ++j)
                    if (j != i)
                        others.col(k++) = A.col(j);
                Eigen::JacobiSVD<Matrix<S>> svd(
                    others, Eigen::ComputeThinU | Eigen::ComputeThinV);
                require(svd.info() == Eigen::Success,
                        "reference projection SVD failure");
                svd.setThreshold(rankTolerance(A));
                const Vector<S> coefficients = svd.solve(Vector<S>(A.col(i)));
                residual.noalias() -= others * coefficients;
            }
            d[i] = residual.stableNorm() <=
                           rankTolerance(A) * A.col(i).stableNorm()
                       ? S(0)
                       : residual.squaredNorm();
        }
        return d;
    }
    enum class Status
    {
        FiniteBound,
        ZeroDirection,
        NoPositiveStep,
        NumericallyUncertain
    };
    template <class S> struct Bound
    {
        Status status = Status::NumericallyUncertain;
        Index rank = 0;
        std::vector<Index> active;
        S cMax = 0, lambda = 0, symmetryError = 0;
        Matrix<S> normalized, range;
        Vector<S> witness;
    };
    // Congruence on the SVD range avoids Gram-condition squaring for rank
    // decisions. Close-to-threshold singular values yield uncertainty, never a
    // positive-step claim.
    template <class S>
    Bound<S> radialBound(const Matrix<S> &A, const Vector<S> &d)
    {
        require(A.rows() > 0 && A.cols() > 0 && A.allFinite() &&
                    d.size() == A.cols() && d.allFinite() &&
                    (d.array() >= 0).all(),
                "invalid radial reference input");
        Bound<S> out;
        Eigen::JacobiSVD<Matrix<S>> svd(A, Eigen::ComputeThinU |
                                               Eigen::ComputeThinV);
        require(svd.info() == Eigen::Success, "radial SVD failure");
        svd.setThreshold(rankTolerance(A));
        out.rank = svd.rank();
        out.range = svd.matrixV().leftCols(out.rank);
        for (Index i = 0; i < d.size(); ++i)
            if (d[i] > 0)
                out.active.push_back(i);
        if (out.active.empty())
        {
            out.status = Status::ZeroDirection;
            out.cMax = std::numeric_limits<S>::infinity();
            return out;
        }
        const S cutoff = rankTolerance(A) * svd.singularValues()[0];
        for (S s : svd.singularValues())
            if (s > cutoff / S(4) && s < S(4) * cutoff)
                return out;
        if (out.rank && svd.singularValues()[out.rank - 1] <
                            S(8) *
                                std::sqrt(std::numeric_limits<S>::epsilon()) *
                                svd.singularValues()[0])
            return out;
        for (Index i : out.active)
        {
            const Vector<S> e = Vector<S>::Unit(A.cols(), i);
            const Vector<S> remainder =
                e - out.range * (out.range.transpose() * e);
            if (remainder.stableNorm() > S(8) * rankTolerance(A))
            {
                out.status = Status::NoPositiveStep;
                return out;
            }
        }
        Matrix<S> C(out.rank, out.active.size());
        for (std::size_t j = 0; j < out.active.size(); ++j)
            C.col(Index(j)) =
                (out.range.row(out.active[j]).transpose().array() /
                 svd.singularValues().head(out.rank).array()) *
                std::sqrt(d[out.active[j]]);
        out.normalized = C.transpose() * C;
        out.symmetryError =
            (out.normalized - out.normalized.transpose()).stableNorm();
        require(out.symmetryError <=
                    tolerance<S>() *
                        std::max(S(1), out.normalized.stableNorm()),
                "asymmetric radial reference");
        Eigen::SelfAdjointEigenSolver<Matrix<S>> eigen(out.normalized);
        require(eigen.info() == Eigen::Success, "radial spectral failure");
        out.lambda = eigen.eigenvalues().tail(1)[0];
        require(out.lambda > 0 && std::isfinite(out.lambda),
                "invalid radial eigenvalue");
        out.cMax = S(1) / out.lambda;
        Vector<S> rootV = Vector<S>::Zero(A.cols());
        for (std::size_t j = 0; j < out.active.size(); ++j)
            rootV[out.active[j]] =
                std::sqrt(d[out.active[j]]) *
                eigen.eigenvectors()(Index(j), Index(out.active.size()) - 1);
        out.witness =
            out.range * ((out.range.transpose() * rootV).array() /
                         svd.singularValues().head(out.rank).array().square())
                            .matrix();
        out.status = Status::FiniteBound;
        return out;
    }
    template <class S> S minimumEigenvalue(const Matrix<S> &Q)
    {
        Eigen::SelfAdjointEigenSolver<Matrix<S>> e(Q, Eigen::EigenvaluesOnly);
        require(e.info() == Eigen::Success,
                "PSD reference eigensolver failure");
        return e.eigenvalues()[0];
    }
    template <class S> S psdTolerance(const Matrix<S> &Q)
    {
        return S(128) * std::numeric_limits<S>::epsilon() * S(Q.cols()) *
                   Q.stableNorm() +
               std::numeric_limits<S>::denorm_min();
    }
    template <class S>
    std::vector<S> multipliers(const Bound<S> &bound, Index columns)
    {
        if (bound.status == Status::ZeroDirection)
            return {S(0), S(1), S(100)};
        require(bound.status == Status::FiniteBound,
                "sampling nonfinite radial bound");
        std::vector<S> values{0,
                              S(1) / S(columns),
                              S(1) / S(bound.active.size()),
                              bound.cMax / S(2),
                              S(.99) * bound.cMax,
                              bound.cMax,
                              S(1.01) * bound.cMax};
        std::sort(values.begin(), values.end());
        values.erase(std::unique(values.begin(), values.end()), values.end());
        return values;
    }
} // namespace radial_test
