#include "radial_reference.hpp"
#include <l0l2/leastsquares/otrsaddle.hpp>
#include <l0l2/pca/envelope.hpp>
#include <random>

namespace
{
    using namespace radial_test;
    using namespace l0l2::linearmodel::leastsquares;

    template <class S> void spectralTests()
    {
        const double eps = std::numeric_limits<S>::epsilon();
        // Analytic Schatten norms catch missing rescaling or a wrong exponent.
        for (unsigned steps = 0; steps <= 8; ++steps)
        {
            Matrix<S> diagonal = Matrix<S>::Identity(3, 3) * S(7);
            const double expected =
                7 * std::pow(3., std::ldexp(1., -int(steps) - 1));
            const S upper = gramSpectralNormUpperBound(diagonal, steps);
            require(upper >= expected * (1 - 4 * eps) &&
                        std::abs(upper / expected - 1) < 1000 * eps,
                    "analytic repeated-eigenvalue Schatten norm");
        }
        std::mt19937 rng(28471);
        std::normal_distribution<double> normal;
        for (const auto shape :
             {std::pair{7, 3}, std::pair{3, 7}, std::pair{4, 4}})
        {
            Matrix<S> A(shape.first, shape.second);
            for (Index i = 0; i < A.size(); ++i)
                A.data()[i] = S(normal(rng));
            A.col(A.cols() - 1).setZero(); // Rank-deficient rectangular inputs.
            const Matrix<double> reference = A.template cast<double>();
            Eigen::JacobiSVD<Matrix<double>> svd(reference);
            const double truth = svd.singularValues()[0];
            S previous = std::numeric_limits<S>::infinity();
            for (unsigned steps = 0; steps <= 10; ++steps)
            {
                const S upper = gramSpectralNormUpperBound(A, steps);
                require(upper >= truth, "Gram bound below independent SVD");
                require(upper <= previous * (1 + 200 * eps),
                        "Gram bounds must decrease up to roundoff margin");
                previous = upper;
            }
            require(previous / truth - 1 < 4000 * eps,
                    "Gram convergence against SVD");
            for (const S scale : {S(1e-20), S(1e20), S(-3)})
            {
                const S upper = gramSpectralNormUpperBound((A * scale).eval());
                require(std::isfinite(upper) &&
                            upper >= std::abs(scale) * truth &&
                            upper / (std::abs(scale) * truth) - 1 < 4000 * eps,
                        "Gram scale recovery without overflow/underflow");
            }
            const S transposed = gramSpectralNormUpperBound(A.transpose());
            require(std::abs(transposed / gramSpectralNormUpperBound(A) - 1) <
                        200 * eps,
                    "wide and tall spectral norm agreement");
        }
        Matrix<S> scalar(1, 1);
        scalar(0, 0) = std::numeric_limits<S>::denorm_min();
        require(gramSpectralNormUpperBound(scalar) >= scalar(0, 0),
                "subnormal scale recovery");
        Matrix<S> zero = Matrix<S>::Zero(2, 4);
        require(gramSpectralNormUpperBound(zero) == 0, "zero spectral norm");
        rejects([&] { gramSpectralNormUpperBound(zero, 65); });
        rejects([&] { gramSpectralNormUpperBound(Matrix<S>(0, 2)); });
        scalar(0, 0) = std::numeric_limits<S>::quiet_NaN();
        rejects([&] { gramSpectralNormUpperBound(scalar); });
        scalar(0, 0) = std::numeric_limits<S>::infinity();
        rejects([&] { gramSpectralNormUpperBound(scalar); });
        scalar(0, 0) = std::numeric_limits<S>::max();
        rejects([&] { gramSpectralNormUpperBound(scalar); });
    }

    template <class S> void otrTests()
    {
        Matrix<S> A(3, 4);
        A << 1, S(.8), 0, 0, 0, S(.6), 1, 1, S(.5), 0, 0, 0;
        const S beta = S(.7);
        DenseOTRPolytopeBuilder<S> builder;
        const auto baseline = builder.build({A, beta});
        require(baseline.status == OTRBuildStatus::Built, "default OTR build");
        for (unsigned steps : {0u, 4u, 8u})
        {
            const auto built = builder.build(
                {A, beta, {}, OTRSpectralMethod::GramIteration, steps});
            require(built.status == OTRBuildStatus::Built, "Gram OTR build");
            const auto &poly = built.polytope;
            Matrix<double> H = A.template cast<double>().transpose() *
                               A.template cast<double>();
            H.diagonal().array() += double(beta);
            const Matrix<double> roots = poly.eta.template cast<double>()
                                             .array()
                                             .sqrt()
                                             .matrix()
                                             .asDiagonal();
            Matrix<double> scaled = roots * H.ldlt().solve(roots);
            scaled = (scaled + scaled.transpose()).eval() * .5;
            Eigen::SelfAdjointEigenSolver<Matrix<double>> eigen(scaled);
            require(poly.lambdaEstimate >= eigen.eigenvalues().maxCoeff() &&
                        poly.lambdaUpper >= poly.lambdaEstimate,
                    "OTR Gram eigenvalue upper estimate");
            Matrix<double> residual = H;
            residual.diagonal() -= poly.radial.template cast<double>();
            require(minimumEigenvalue(residual) >= -psdTolerance(H),
                    "Gram radial curvature must be admissible");
            require(!poly.mathematicallyCertified,
                    "numerical bound is not a proof");
            require((poly.eta - baseline.polytope.eta).norm() == 0,
                    "spectral alternative preserves coordinate intercepts");
            // The public outer options must select the same actual hull.
            OTROptions<S> options;
            options.spectralMethod = OTRSpectralMethod::GramIteration;
            options.gramIterations = steps;
            options.maximumIterations = 1;
            const Vector<S> targets = Vector<S>::Ones(A.rows());
            const auto result =
                OTRVertexSolver<S>{}.solve(A, targets, beta, S(.5), options);
            require(result.domain.lambdaEstimate == poly.lambdaEstimate,
                    "outer OTR spectral options are propagated");
            namespace pca = l0l2::linearmodel;
            const auto backend =
                pca::makeSPCABackend(pca::SPCAFactorData<S>{A});
            pca::SPCAEnvelopeLoading<S> loading;
            loading.options = options;
            const auto workspaces = loading.prepare(backend, beta, S(.5), 1);
            require(workspaces.front().domain->lambdaEstimate ==
                        poly.lambdaEstimate,
                    "prepared SPCA envelope spectral options are propagated");
            const Vector<S> direction = Vector<S>::Unit(A.cols(), 0);
            const Vector<S> target = backend.design * direction;
            const pca::SPCALoadingProblem<S> problem{backend, direction, target,
                                                     beta, S(.5)};
            loading.options.gramIterations = steps + 1;
            rejects([&] {
                loading.value(problem, Vector<S>::Zero(A.cols()),
                              workspaces.front());
            });
        }
        Matrix<S> diagonal = Matrix<S>::Identity(2, 2);
        const auto orthogonal = builder.build(
            {diagonal, beta, {}, OTRSpectralMethod::GramIteration});
        require(orthogonal.status == OTRBuildStatus::Built &&
                    orthogonal.polytope.lambdaUpper == 1,
                "diagonal exact shortcut");
        rejects([&] {
            builder.build({A, beta, {}, OTRSpectralMethod::GramIteration, 65});
        });
        rejects([&] {
            builder.build({A, beta, {}, static_cast<OTRSpectralMethod>(-1)});
        });
    }
} // namespace

int main()
{
    try
    {
        spectralTests<float>();
        spectralTests<double>();
        otrTests<float>();
        otrTests<double>();
        std::cout << "Gram spectral and OTR tests passed (float/double)\n";
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
