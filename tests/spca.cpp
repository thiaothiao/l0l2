#include "../examples/pca/pitprops.hpp"
#include <iostream>
#include <l0l2/pca/relaxations.hpp>
#include <random>
using namespace l0l2;
using namespace l0l2::linearmodel;
using namespace l0l2::linearmodel::leastsquares;
void require(bool ok, const char *message)
{
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f)
{
    bool caught = false;
    try
    {
        f();
    }
    catch (const std::exception &)
    {
        caught = true;
    }
    require(caught, "expected invalid SPCA request rejection");
}
static_assert(LoadingSolver<SPCAFixedLoading<double>, double>);
static_assert(LoadingSolver<SPCAEnvelopeLoading<double>, double>);
static_assert(OrthogonalUpdate<SPCASVDUpdate<double>, double> &&
              OrthogonalUpdate<SPCAPolarUpdate<double>, double>);
static_assert(PrimalRecovery<SPCAVerifiedSaddleRecovery<double>, double>);
static_assert(!LoadingSolver<int, double> && !PrimalRecovery<int, double>);

void check(const SPCAResult<double> &result, const SPCAOptions<double> &options)
{
    require(result.B.allFinite() && result.U.allFinite() &&
                !result.globallyOptimal && !result.rigorous,
            "invalid SPCA variables/certificate promotion");
    require(result.orthogonality < 1e-7 && result.procrustesResidual < 1e-7,
            "SPCA orthogonal block not optimal");
    for (const auto &step : result.history)
    {
        require(step.afterLoading <=
                    step.before + 1e-7 * (1 + std::abs(step.before)),
                "loading objective increased");
        require(step.afterOrthogonal <=
                    step.afterLoading +
                        1e-7 * (1 + std::abs(step.afterLoading)),
                "Procrustes objective increased");
    }
    require(result.objectiveUpper <=
                result.originalSparseObjective +
                    1e-7 * (1 + result.originalSparseObjective),
            "relaxation is not an original-objective minorant");
    require(result.spanVarianceFraction >= -1e-10 &&
                result.spanVarianceFraction <= 1 + 1e-8,
            "invalid span variance fraction");
    require(result.iterations <= options.maximumIterations &&
                result.objectiveHistory.size() == result.iterations + 1,
            "SPCA budget/history off by one");
}
Matrix<double> observations()
{
    Matrix<double> X(6, 3);
    X << 1, 2, -1, 2, .2, 1, -.3, 1, 2, 1, -2, .4, -1, .4, .2, .7, 1.2, -.8;
    X.rowwise() += Eigen::RowVector3d(2, -3, 1);
    return X;
}
void dataAndRidge()
{
    const Matrix<double> X = observations();
    Matrix<double> centered = X;
    centered.rowwise() -= X.colwise().mean();
    const Matrix<double> Q = centered.transpose() * centered;
    const auto raw = makeSPCABackend(SPCARawData<double>{X, .25, true});
    const auto gram = makeSPCABackend(SPCAGramData<double>{Q, .25});
    const auto factor = makeSPCABackend(SPCAFactorData<double>{centered, .25});
    require((raw.gram - gram.gram).norm() < 1e-12 &&
                (raw.gram - factor.gram).norm() < 1e-12,
            "raw/Gram/factor geometry mismatch");
    SPCAOptions<double> options;
    options.components = 2;
    options.beta = .7;
    options.delta = 0;
    options.maximumIterations = 1;
    options.initialU = SPCALeadingInitialization<double>{}.initialize(raw, 2);
    options.normalizedDisplay = true;
    const Matrix<double> expected =
        (raw.gram + .7 * Matrix<double>::Identity(3, 3))
            .ldlt()
            .solve(raw.gram * options.initialU);
    SPCA<double> solver;
    const auto a = solver.solve(raw, options), b = solver.solve(gram, options),
               c = solver.solve(factor, options);
    require((a.B - expected).norm() < 1e-10 &&
                (b.B - expected).norm() < 1e-10 &&
                (c.B - expected).norm() < 1e-10,
            "delta-zero loading or Q-squared regression error");
    require(std::abs(a.objectiveUpper - b.objectiveUpper) < 1e-10 &&
                std::abs(a.objectiveUpper - c.objectiveUpper) < 1e-10,
            "data-convention objective mismatch");
    require((a.B - a.displayLoadings.value()).norm() > .01,
            "raw B was silently normalized");
    for (Index j = 0; j < 2; ++j)
        require(std::abs(a.displayLoadings->col(j).norm() - 1) < 1e-12,
                "display normalization");
    const double direct =
        (raw.design - raw.design * a.B * a.U.transpose()).squaredNorm() +
        options.beta * a.B.squaredNorm();
    require(std::abs(a.objectiveUpper - direct) < 1e-10,
            "lost target regression constant");
    check(a, options);
    check(b, options);
    check(c, options);
    const auto ridgePath =
        SPCA<double, SPCAFixedLoading<double, OTRPathMinimizer<double>>>{}
            .solve(raw, options);
    require((ridgePath.B - expected).norm() < 1e-10,
            "continuation ridge limit");
    SPCA<double, SPCAEnvelopeLoading<double>> ridgeEnvelope;
    ridgeEnvelope.loading.options.maximumIterations = 2;
    const auto ridgeOTR = ridgeEnvelope.solve(raw, options);
    require((ridgeOTR.B - expected).norm() < 1e-10 &&
                ridgeOTR.status != SPCAStatus::UnsupportedRecovery,
            "OTR envelope ridge limit");
    ridgeEnvelope.loading.wbcrOnly = true;
    const auto ridgeWBCR = ridgeEnvelope.solve(raw, options);
    require((ridgeWBCR.B - expected).norm() < 1e-10 &&
                ridgeWBCR.status != SPCAStatus::UnsupportedRecovery,
            "WBCR envelope ridge limit");
    options.maximumIterations = 50;
    options.delta = .4;
    options.initialU = SPCALeadingInitialization<double>{}.initialize(raw, 2);
    const auto serial = solver.solve(raw, options),
               g = solver.solve(gram, options);
    options.workers = 2;
    const auto parallel = solver.solve(raw, options);
    check(serial, options);
    check(g, options);
    check(parallel, options);
    require(serial.status != SPCAStatus::InnerFailure &&
                parallel.status != SPCAStatus::InnerFailure,
            "unexpected fixed loading failure");
    require((serial.B - g.B).norm() < 1e-5 &&
                std::abs(serial.objectiveUpper - g.objectiveUpper) < 1e-8,
            "raw/Gram alternation mismatch");
    require((serial.B - parallel.B).norm() < 1e-10 &&
                std::abs(serial.objectiveUpper - parallel.objectiveUpper) <
                    1e-10,
            "parallel component state leaked");
    require(serial.componentCalls[0] > 1 && serial.componentCalls[1] > 1,
            "component workspaces were not reused");
    SPCAFixedLoading<double> loading;
    auto work = loading.prepare(raw, .7, .4, 1);
    Vector<double> u = options.initialU.col(0), target = raw.design * u;
    SPCALoadingRequest<double> request;
    request.previous = Vector<double>::Zero(3);
    loading.solve({raw, u, target, .7, .4}, request, work[0]);
    const auto *persistent = &*work[0].inner.solver;
    u = options.initialU.col(1);
    target = raw.design * u;
    loading.solve({raw, u, target, .7, .4}, request, work[0]);
    require(work[0].inner.calls == 2 && &*work[0].inner.solver == persistent,
            "persistent CCD regressor was replaced");
    const auto changed = makeSPCABackend(SPCARawData<double>{X, 1, true});
    rejects([&] {
        loading.value({changed, u, target, .7, .4}, request.previous, work[0]);
    });
}
double scalar(double diagonal, double correlation, double beta, double delta,
              double kappa)
{
    const double K = diagonal + beta;
    if (delta == 0 || kappa == 0)
        return correlation / K;
    const double lambda = std::sqrt(beta * kappa) * delta,
                 T = std::sqrt(beta / kappa) * delta;
    if (std::abs(correlation) <= lambda)
        return 0;
    if (std::abs(correlation) < K * T)
        return (correlation - std::copysign(lambda, correlation)) / (K - kappa);
    return correlation / K;
}
void diagonalAndEdges()
{
    Matrix<double> Q = Matrix<double>::Zero(3, 3);
    Q.diagonal() << 4, 1, .25;
    for (double delta : {0.0, .1, .7, 5.0})
        for (int family = 0; family < 3; ++family)
        {
            SPCA<double> solver;
            SPCAOptions<double> options;
            options.components = 3;
            options.maximumIterations = 1;
            options.delta = delta;
            options.initialU = Matrix<double>::Identity(3, 3);
            Vector<double> kappa(3);
            if (family == 0)
                kappa.setOnes();
            else if (family == 1)
                kappa << 2, 1.5, 1.25;
            else
                kappa << 2, .2, 0;
            solver.loading.kappa = kappa;
            solver.loading.requireWBCR = family == 1;
            const auto result = solver.fit(SPCAGramData<double>{Q}, options);
            check(result, options);
            for (Index j = 0; j < 3; ++j)
                require(std::abs(result.B(j, j) -
                                 scalar(Q(j, j), Q(j, j), 1, delta, kappa[j])) <
                            1e-9,
                        "diagonal analytic loading mismatch");
        }
    SPCAOptions<double> options;
    options.components = 3;
    options.delta = 100;
    options.maximumIterations = 5;
    options.normalizedDisplay = true;
    const auto zeros = SPCA<double>{}.fit(SPCAGramData<double>{Q}, options);
    require(zeros.B.isZero(0) && zeros.displayLoadings->isZero(0) &&
                zeros.spanRank == 0 && zeros.zeroComponents[0],
            "zero components normalized or lost");
    check(zeros, options);
    Matrix<double> wide(2, 4);
    wide << 1, 2, 2, 1, -1, -2, -2, -1;
    options.components = 4;
    options.delta = 0;
    options.maximumIterations = 2;
    const auto rank = SPCA<double>{}.fit(SPCARawData<double>{wide}, options);
    check(rank, options);
    require(rank.U.cols() == 4, "wide thin-vector component limit");
    const Matrix<double> constant = Matrix<double>::Constant(4, 3, 2);
    options.components = 3;
    const auto zero =
        SPCA<double>{}.fit(SPCARawData<double>{constant}, options);
    require(zero.B.isZero(0) && zero.objectiveUpper == 0 && zero.means[0] == 2,
            "constant centered data failure");
    check(zero, options);
    options.maximumIterations = 0;
    options.initialB = Matrix<double>::Constant(3, 3, .1);
    const auto initial = SPCA<double>{}.fit(SPCAGramData<double>{Q}, options);
    require(initial.iterations == 0 &&
                (initial.B - options.initialB).norm() == 0,
            "zero outer budget modified B");
    options.components = 2;
    options.initialB = Matrix<double>::Zero(3, 2);
    options.initialB.row(0).setOnes();
    const auto span = SPCA<double>{}.fit(SPCAGramData<double>{Q}, options);
    require(span.spanRank == 1 && std::abs(span.spanVariance - 4) < 1e-12 &&
                std::abs(span.scaledScores.squaredNorm() - 8) < 1e-12,
            "nonorthogonal component variances were summed as independent "
            "variance");
    options.initialB.resize(0, 0);
    options.components = 4;
    rejects([&] { SPCA<double>{}.fit(SPCAGramData<double>{Q}, options); });
    options.components = 2;
    options.beta = 0;
    rejects([&] { SPCA<double>{}.fit(SPCAGramData<double>{Q}, options); });
    options.beta = 1;
    Matrix<double> invalid = Q;
    invalid(2, 2) = -.1;
    rejects([&] { makeSPCABackend(SPCAGramData<double>{invalid}); });
    invalid = Q;
    invalid(0, 1) = .1;
    rejects([&] { makeSPCABackend(SPCAGramData<double>{invalid}); });
    invalid = Q;
    invalid(2, 2) = -1e-12;
    require(makeSPCABackend(SPCAGramData<double>{invalid}).repairNorm > 0,
            "tolerance-level PSD repair not reported");
    rejects([&] {
        makeSPCABackend(SPCAGramData<double>{invalid},
                        SPCAPSDPolicy<double>{1e-10, false});
    });
    invalid = Q;
    invalid(0, 0) = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { makeSPCABackend(SPCAGramData<double>{invalid}); });
    SPCA<double> weighted;
    weighted.loading.requireWBCR = true;
    weighted.loading.kappa = Vector<double>::Constant(3, .5);
    rejects([&] { weighted.fit(SPCAGramData<double>{Q}, options); });
}
void orthogonal()
{
    std::mt19937 rng(37);
    std::normal_distribution<double> normal;
    for (int trial = 0; trial < 12; ++trial)
    {
        Matrix<double> product(5, 3);
        for (double &x : product.reshaped())
            x = normal(rng);
        if (trial % 3 == 0)
            product.col(2) = product.col(1);
        if (trial == 0)
            product.setZero();
        const Matrix<double> previous = Matrix<double>::Identity(5, 3);
        const auto svd = SPCASVDUpdate<double>{}.solve(product, previous, 1e-9),
                   polar =
                       SPCAPolarUpdate<double>{}.solve(product, previous, 1e-9);
        Eigen::JacobiSVD<Matrix<double>> reference(
            product, Eigen::ComputeThinU | Eigen::ComputeThinV);
        require(svd.orthogonality < 1e-10 && polar.orthogonality < 1e-8,
                "Procrustes orthogonality");
        require(std::abs((svd.directions.cwiseProduct(product)).sum() -
                         reference.singularValues().sum()) < 1e-8,
                "SVD trace optimum");
        require(std::abs((polar.directions.cwiseProduct(product)).sum() -
                         reference.singularValues().sum()) < 1e-7,
                "polar trace optimum");
    }
    Matrix<double> X = observations();
    SPCAOptions<double> options;
    options.delta = .3;
    options.maximumIterations = 10;
    const auto result =
        SPCA<double, SPCAFixedLoading<double>, SPCAPolarUpdate<double>>{}.fit(
            SPCARawData<double>{X}, options);
    check(result, options);
}
struct IncreasingLoading
{
    using Workspace = SPCAFixedLoading<double>::Workspace;
    SPCAFixedLoading<double> base;
    bool stale = false;
    bool incomplete = false;
    auto prepare(const SPCABackend<double> &b, double beta, double delta,
                 Index k) const
    {
        return base.prepare(b, beta, delta, k);
    }
    auto value(const SPCALoadingProblem<double> &p, const Vector<double> &x,
               const Workspace &w) const
    {
        return base.value(p, x, w);
    }
    SPCALoadingResult<double> solve(const SPCALoadingProblem<double> &p,
                                    const SPCALoadingRequest<double> &request,
                                    Workspace &w) const
    {
        if (stale || incomplete)
        {
            auto r = base.solve(p, request, w);
            if (stale)
                r.value.modelIdentity++;
            if (incomplete)
                r.status = SPCALoadingStatus::WorkLimit;
            return r;
        }
        SPCALoadingResult<double> r;
        r.point = Vector<double>::Constant(p.backend.design.cols(), 100);
        r.status = SPCALoadingStatus::Converged;
        r.value = base.value(p, r.point, w);
        return r;
    }
};
struct AlternateSaddle
{
    OTRVertexSolver<double, OTRCCDMinimizer<double>,
                    SPCACachedPolytopeBuilder<double>>
        solver;
    void configure(std::shared_ptr<const OTRPolytope<double>> domain,
                   const SPCABackend<double> &backend)
    {
        solver.builder = {std::move(domain), &backend.design};
    }
    OTRResult<double> solve(const Matrix<double> &A, const Vector<double> &b,
                            double beta, double delta,
                            OTROptions<double> options) const
    {
        options.maximumIterations = 1;
        return solver.solve(A, b, beta, delta, options);
    }
};
static_assert(OTROuterAlgorithm<AlternateSaddle, double>);
void substitutionAndEnvelope()
{
    const Matrix<double> X = observations();
    SPCAOptions<double> options;
    options.delta = .2;
    options.maximumIterations = 4;
    options.innerTolerance = 1e-8;
    const auto ccd = SPCA<double>{}.fit(SPCARawData<double>{X}, options);
    const auto path =
        SPCA<double, SPCAFixedLoading<double, OTRPathMinimizer<double>>>{}.fit(
            SPCARawData<double>{X}, options);
    check(path, options);
    require(path.status != SPCAStatus::InnerFailure &&
                std::abs(path.objectiveUpper - ccd.objectiveUpper) < 1e-6,
            "CCD/path loading substitution");
    SPCA<double, SPCAFixedLoading<double, OTRPathMinimizer<double>>> boundary;
    boundary.loading.kappa = Vector<double>::Zero(3);
    const auto unsupported = boundary.fit(SPCARawData<double>{X}, options);
    require(unsupported.status == SPCAStatus::UnsupportedBoundary &&
                unsupported.B.isZero(0),
            "unsupported zero-curvature path boundary was hidden");
    const auto failed =
        SPCA<double, IncreasingLoading>{}.fit(SPCARawData<double>{X}, options);
    require(failed.B.isZero(0) && failed.status == SPCAStatus::InnerFailure &&
                failed.rejectedLoadings == 2,
            "increasing approximate loading accepted");
    SPCA<double, IncreasingLoading> rejected;
    rejected.loading.stale = true;
    const auto staleRun = rejected.fit(SPCARawData<double>{X}, options);
    require(staleRun.B.isZero(0) && staleRun.status == SPCAStatus::InnerFailure,
            "stale loading certificate accepted");
    rejected.loading.stale = false;
    rejected.loading.incomplete = true;
    const auto incomplete = rejected.fit(SPCARawData<double>{X}, options);
    require(incomplete.B.isZero(0) &&
                incomplete.columns[0].status == SPCALoadingStatus::WorkLimit,
            "incomplete inner solve was silently accepted");
    Matrix<double> Q = 4 * Matrix<double>::Identity(2, 2);
    options.components = 2;
    options.delta = .1;
    options.maximumIterations = 3;
    options.initialU = Matrix<double>::Identity(2, 2);
    SPCA<double, SPCAEnvelopeLoading<double>> envelope;
    envelope.loading.options.maximumIterations = 20;
    const auto optimized = envelope.fit(SPCAGramData<double>{Q}, options);
    check(optimized, options);
    require(optimized.status != SPCAStatus::UnsupportedRecovery &&
                optimized.status != SPCAStatus::InnerFailure,
            "easy saddle pair was not recovered");
    const auto alternate =
        SPCA<double,
             SPCAEnvelopeLoading<double, SPCAVerifiedSaddleRecovery<double>,
                                 OTRCCDMinimizer<double>, AlternateSaddle>>{}
            .fit(SPCAGramData<double>{Q}, options);
    check(alternate, options);
    require(std::abs(alternate.objectiveUpper - optimized.objectiveUpper) <
                1e-8,
            "saddle-controller substitution failed");
    envelope.loading.wbcrOnly = true;
    envelope.loading.wbcrQVertices = Matrix<double>::Constant(2, 1, 1);
    const auto weighted = envelope.fit(SPCAGramData<double>{Q}, options);
    check(weighted, options);
    require(weighted.status != SPCAStatus::UnsupportedRecovery,
            "fixed WBCR envelope recovery");
    const auto backend = makeSPCABackend(SPCAGramData<double>{Q});
    auto w = envelope.loading.prepare(backend, 1, .1, 1);
    Vector<double> u = Vector<double>::Unit(2, 0), target = backend.design * u,
                   point = Vector<double>::Zero(2);
    const SPCALoadingProblem<double> p{backend, u, target, 1, .1};
    auto before = envelope.loading.value(p, point, w[0]);
    auto stale = before;
    stale.modelIdentity++;
    rejects(
        [&] { SPCABoundAcceptance<double>{}.accept(before, stale, 1e-10); });
    envelope.loading.options.zeta = .2;
    rejects([&] { envelope.loading.value(p, point, w[0]); });
    Matrix<double> rankOne(1, 2);
    rankOne << 1, 1;
    const auto nonunique = makeSPCABackend(SPCAFactorData<double>{rankOne});
    SPCAEnvelopeLoading<double> loading;
    loading.options.maximumIterations = 1;
    auto workspace = loading.prepare(nonunique, 1, .5, 1);
    Vector<double> direction = Vector<double>::Constant(2, 1 / std::sqrt(2.0)),
                   response = nonunique.design * direction;
    SPCALoadingProblem<double> fixture{nonunique, direction, response, 1, .5};
    SPCALoadingRequest<double> request;
    request.previous = Vector<double>::Zero(2);
    request.tolerance = 1e-9;
    auto saddle = workspace[0].outer.solve(nonunique.design, response, 1, .5,
                                           loading.options);
    require(saddle.bestPoint &&
                saddle.bestPoint->inner.evaluation.fenchelGap < 1e-8,
            "nonunique inner fixture did not solve convex point");
    const auto recovery = loading.recovery.recover(
        fixture, request, *workspace[0].domain, loading.options.zeta,
        workspace[0].identity, saddle);
    require(recovery.status == SPCALoadingStatus::UnsupportedRecovery &&
                recovery.saddleGap > 1e-7,
            "best outer lower point was automatically accepted as an envelope "
            "primal");
    saddle.lower->domainVersion++;
    rejects([&] {
        loading.recovery.recover(fixture, request, *workspace[0].domain,
                                 loading.options.zeta, workspace[0].identity,
                                 saddle);
    });
}
void pitprops()
{
    const Matrix<double> Q = spcaPitpropsFixture<double>();
    const auto backend = makeSPCABackend(SPCAGramData<double>{Q});
    SPCAOptions<double> options;
    options.components = 3;
    options.beta = .01;
    options.delta = .5;
    options.maximumIterations = 4;
    options.maximumInnerWork = 50000;
    options.innerTolerance = 1e-8;
    const auto result = SPCA<double>{}.solve(backend, options);
    check(result, options);
    require(result.status != SPCAStatus::InnerFailure &&
                result.status != SPCAStatus::NumericalFailure,
            "Pitprops implementation smoke failed");
}
int main()
{
    try
    {
        dataAndRidge();
        diagonalAndEdges();
        orthogonal();
        substitutionAndEnvelope();
        pitprops();
        std::cout << "SPCA tests passed\n";
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
