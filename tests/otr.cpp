#include <iostream>
#include <l0l2/leastsquares/linear/ksi.hpp>
#include <l0l2/leastsquares/otrsaddle.hpp>
using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;
void require(bool ok, const char *message)
{
    if (!ok)
        throw std::runtime_error(message);
}
template <class Function> void rejects(Function work)
{
    bool failed = false;
    try
    {
        work();
    }
    catch (const std::exception &)
    {
        failed = true;
    }
    require(failed, "expected invalid OTR operation rejection");
}
static_assert(MinimizationSolver<OTRCCDMinimizer<double>, double>);
static_assert(MinimizationSolver<OTRPathMinimizer<double>, double>);
static_assert(
    CurvaturePolytopeBuilder<DenseOTRPolytopeBuilder<double>, double>);
static_assert(OTRParameterMap<OTRVertexMap<double>, double>);
static_assert(OTROuterAlgorithm<OTRVertexSolver<double>, double>);
static_assert(!MinimizationSolver<int, double> &&
              !OTROuterAlgorithm<int, double>);
// Test-only full-domain oracle: in one dimension the inner value is
// nondecreasing in kappa, so the H endpoint maximizes the entire interval.
struct ScalarFullOTROracle
{
    OTRResult<double> solve(const Matrix<double> &A, const Vector<double> &b,
                            double beta, double delta,
                            OTROptions<double> options) const
    {
        require(A.cols() == 1,
                "scalar full-domain fixture requires one column");
        const OTRInnerProblem<double> problem{A, b, beta, delta,
                                              options.extraRidge};
        OTRMinimizationRequest<double> request;
        request.kappa = Vector<double>::Constant(1, A.squaredNorm() + beta);
        OTRCCDMinimizer<double>::Workspace workspace;
        auto inner =
            OTRCCDMinimizer<double>{}.solve(problem, request, workspace);
        require(inner.status == OTRInnerStatus::Converged,
                "scalar full-domain inner failed");
        OTRResult<double> result;
        result.status = OTRSolveStatus::NumericalGapReached;
        result.lower =
            OTRScopedBound<double>{inner.evaluation.numericalDualEstimate,
                                   OTRDomainScope::FullOTR,
                                   1,
                                   1,
                                   false,
                                   request.kappa,
                                   inner.point};
        result.upperFullOTR = *result.lower;
        result.upperFullOTR->value = inner.evaluation.relaxationPrimal;
        return result;
    }
};
static_assert(OTROuterAlgorithm<ScalarFullOTROracle, double>);
void commonKernels()
{
    Matrix<double> A = Matrix<double>::Identity(2, 2);
    Vector<double> b(2);
    b << 2, -1;
    const Vector<double> kappa = (Vector<double>(2) << 0, .5).finished();
    const auto model = makeKappaCoefficients(A, b, kappa, 1.0);
    require(model.q[0] == -1 && model.q[1] == -.5 && model.h[0] == 0 &&
                model.a[0] == 0,
            "canonical negative-q/zero adapter");
    bool rejected = false;
    try
    {
        makeCurvatureCoefficients(A, b, model.q, 1.0);
    }
    catch (const std::invalid_argument &)
    {
        rejected = true;
    }
    require(rejected, "WBCR accepted negative q");
    DirectQWeightedBCRRegressor<double>::Param options;
    options.kappa = kappa;
    options.delta = .7;
    const auto point = DirectQWeightedBCRRegressor<double>(options).solve(A, b);
    require(point.status ==
                DirectQWeightedBCRRegressor<double>::Status::Converged,
            "zero-kappa CCD convergence");
    require(std::abs(point.solution.x[0] - 1) < 1e-10 &&
                point.solution.dualityGap < 1e-9,
            "zero-kappa ridge update/certificate");
    require(std::abs(point.evaluation.originalObjective -
                     point.evaluation.relaxationPrimal -
                     point.evaluation.contactGap) < 1e-10,
            "OTR contact identity");
    const auto derivative =
        curvatureSupergradient(model, point.solution.x, 1.0, .7);
    require(std::isinf(derivative[0]),
            "zero-kappa infinite derivative silently replaced");
    options.kappa.setZero();
    const auto ridge = DirectQWeightedBCRRegressor<double>(options).solve(A, b);
    require((ridge.solution.x - b / 2).norm() < 1e-12 && ridge.sweeps == 0,
            "all-zero curvature must solve ridge directly");
    OTRKSI<double>::Param pathOptions;
    const auto unsupported =
        OTRKSI<double>(pathOptions, OTRKappaModel<double>{kappa}).fit(A, b);
    require(unsupported.status ==
                OTRKSI<double>::Status::UnsupportedBoundaryPath,
            "zero-kappa path must report unsupported mode");
    pathOptions.delta = 0;
    const auto endpoint =
        OTRKSI<double>(pathOptions, OTRKappaModel<double>{kappa}).fit(A, b);
    require(endpoint.status == OTRKSI<double>::Status::Complete &&
                (endpoint.solution.x - b / 2).norm() < 1e-12,
            "zero-threshold boundary path point");
    pathOptions.delta = -1;
    const Vector<double> positive = Vector<double>::Constant(2, .5);
    const auto path =
        OTRKSI<double>(pathOptions, OTRKappaModel<double>{positive}).fit(A, b);
    require(path.status == OTRKSI<double>::Status::Complete,
            "negative-q positive-curvature continuation");
    Vector<double> x(2);
    x << .3, -.7;
    const auto thresholds = otrThresholdsFromCurvature(kappa, 1.0, .7);
    require((otrCurvatureFromThresholds(thresholds, 1.0, .7) - kappa).norm() <
                1e-12,
            "s/kappa bijection");
    const double rho = .49;
    double manuscript = (A * x - b).squaredNorm() + x.squaredNorm();
    for (Index i = 0; i < x.size(); ++i)
        manuscript +=
            rho *
            (1 -
             std::pow(std::max(0.0, 1 - thresholds[i] * std::abs(x[i])), 2));
    const auto value =
        evaluateCurvature(A, b, model, Solution<double>(.7, x), 1.0);
    require(std::abs(value.relaxationPrimal - manuscript) < 1e-12,
            "OTR manuscript identity including zero s");
    rejects([&] { otrThresholdsFromCurvature(kappa, 1.0, 0.0); });
    require(curvatureSupergradient(model, x, 1.0, 0.0).isZero(),
            "delta=0 parameter derivative");
    CurvatureCoordinate<double> tiny;
    tiny.diagonal = 0;
    tiny.beta = 1e308;
    tiny.kappa = std::numeric_limits<double>::denorm_min();
    tiny.q = tiny.kappa - tiny.beta;
    tiny.correlation = 1;
    tiny.delta = 1;
    tiny.a = std::sqrt(tiny.beta) * std::sqrt(tiny.kappa);
    tiny.h = 0;
    const auto tinyUpdate =
        ExactCurvatureScalarSolver<double>{}.solve(tiny, ClosestCurvatureTie{});
    require(tinyUpdate.valid && tinyUpdate.value > 0 &&
                std::isfinite(tinyUpdate.value),
            "tiny positive kappa overflowed its threshold");
}

void domainFixture(const Matrix<double> &A)
{
    const Index n = A.cols();
    OTRBuildContext<double> context{A, 1};
    context.wbcrQVertices = Matrix<double>::Zero(n, 1);
    const auto built = DenseOTRPolytopeBuilder<double>{}.build(context);
    require(built.status == OTRBuildStatus::Built,
            "H-based OTR construction failed");
    const auto &poly = built.polytope;
    require(poly.eta.minCoeff() > 0 && poly.conditionEstimate >= 1 &&
                poly.lambdaUpper >= poly.lambdaEstimate,
            "OTR setup diagnostics");
    for (std::size_t i = 0; i < poly.atoms.size(); ++i)
    {
        const auto vertex = poly.vertex(i);
        require(DenseKappaValidator<double>{}.validate(A, vertex, 1).status ==
                    CurvatureFeasibility::FeasibleWithinTolerance,
                "invalid OTR vertex PSD");
        for (std::size_t j = 0; j < i; ++j)
            require(!(poly.vertex(j) - vertex).isZero(0),
                    "OTR hull retains exact duplicate vertices");
        const auto contracted = poly.vertex(i, .1);
        require(contracted.minCoeff() >= .1 - 1e-14 &&
                    DenseKappaValidator<double>{}
                            .validate(A, contracted, 1)
                            .status ==
                        CurvatureFeasibility::FeasibleWithinTolerance,
                "contracted OTR vertex positivity/PSD");
    }
    Matrix<double> W(n, poly.atoms.size());
    for (std::size_t i = 0; i < poly.atoms.size(); ++i)
        W.col(i) = poly.vertex(i, .1);
    Vector<double> lambda = Vector<double>::LinSpaced(
        poly.atoms.size(), 1, double(poly.atoms.size()));
    lambda /= lambda.sum();
    const Vector<double> gradient = Vector<double>::LinSpaced(n, -.3, .8);
    const OTRVertexMap<double> map{poly, .1};
    require((map.toCurvature(lambda) - W * lambda).norm() < 1e-11,
            "implicit vertex map");
    require((map.adjoint(gradient) - W.transpose() * gradient).norm() < 1e-11,
            "implicit vertex adjoint");
    require(std::abs(gradient.dot(map.toCurvature(lambda)) -
                     lambda.dot(map.adjoint(gradient))) < 1e-11,
            "map/adjoint identity");
    require(std::abs(poly.supportUpper(gradient,
                                       OTRDomainScope::ContractedPolytope, .1) -
                     (W.transpose() * gradient).maxCoeff()) < 1e-11,
            "vertex support upper");
    require(poly.identity(OTRDomainScope::ContractedPolytope, .1) !=
                poly.identity(OTRDomainScope::ContractedPolytope, .2),
            "contraction stage identity");
}

double scalarMinimum(double kappa, double delta)
{
    const double lambda = delta * std::sqrt(kappa),
                 threshold = kappa > 0 ? delta / std::sqrt(kappa) : 0;
    double x;
    if (kappa == 0 || delta == 0)
        x = .5;
    else if (1 <= lambda)
        x = 0;
    else if (kappa < 2 && 1 < 2 * threshold)
        x = (1 - lambda) / (2 - kappa);
    else
        x = .5;
    if (kappa == 0)
        return (x - 1) * (x - 1) + x * x;
    return (x - 1) * (x - 1) + (x <= threshold
                                    ? 2 * lambda * x + (1 - kappa) * x * x
                                    : x * x + delta * delta);
}

void saddleAndBounds()
{
    const Matrix<double> A = Matrix<double>::Ones(1, 1);
    const Vector<double> b = Vector<double>::Ones(1);
    OTROptions<double> options;
    options.zeta = .1;
    options.maximumIterations = 80;
    options.initialStep = 20;
    options.gapTolerance = 1e-9;
    options.retainWBCandidates = true;
    const auto solved = OTROptimizer<double>{}.solve(A, b, 1, .7, options);
    require(solved.status == OTRSolveStatus::NumericalGapReached &&
                solved.bestPoint && !solved.outerOptimumCertified &&
                !solved.fullDomainOptimumCertified,
            "contracted scalar saddle completion/certificate metadata");
    const double contracted = scalarMinimum(1.9, .7),
                 closed = scalarMinimum(2, .7);
    require(solved.lower && solved.upperContracted &&
                solved.upperUncontracted && solved.upperFullOTR &&
                solved.correctedUpperUncontracted,
            "scoped OTR bounds missing");
    require(solved.lower->value <= contracted + 1e-9 &&
                solved.upperContracted->value >= contracted - 1e-9,
            "contracted saddle bracket");
    require(std::abs(solved.lower->value - contracted) < 1e-7 &&
                std::abs(solved.upperContracted->value - contracted) < 1e-7,
            "independent scalar contracted optimum");
    require(closed - contracted > 1e-5 &&
                closed - contracted <= solved.contractionLossBound + 1e-12,
            "contraction loss bound/non-exactness");
    require(solved.upperUncontracted->value >= closed - 1e-9 &&
                solved.upperFullOTR->value >= closed - 1e-9 &&
                solved.correctedUpperUncontracted->value >= closed - 1e-9,
            "uncontracted/full/corrected upper scopes");
    require(solved.upperContracted->value < closed &&
                solved.originalUpper->originalUpperEstimate >= closed - 1e-12,
            "restricted saddle upper confused with original upper");
    require(!solved.retainedWBCR.empty(), "separate WBCR candidates missing");
    require((solved.bestPoint->inner.point.x - solved.lower->point.x).norm() ==
                    0 &&
                (solved.bestPoint->kappa - solved.lower->curvature).norm() == 0,
            "best-bound provenance mismatch");
    rejects([&] { otrScopedGap(*solved.lower, *solved.upperFullOTR); });
    const auto staged =
        OTROptimizer<double>{}.solve(A, b, 1, .7, OTROptions<double>{});
    require(staged.contractedDomainVersion != solved.contractedDomainVersion,
            "new contraction stage reused domain identity");
    rejects([&] { otrScopedGap(*solved.lower, *staged.upperContracted); });
    const auto coefficients = makeKappaCoefficients<double>(
        A, b, Vector<double>::Constant(1, 1.2), 1.0);
    const Solution<double> inexact(.7, Vector<double>::Constant(1, .9));
    const auto tangent =
        otrTangentUpper(solved.domain, A, b, coefficients, inexact, 1.0, .1,
                        OTRDomainScope::UncontractedPolytope);
    require(tangent.value >= closed - 1e-12,
            "inexact-inner tangent upper invalid");
    rejects([&] {
        otrTangentUpper(solved.domain, A, b, coefficients, inexact, 1.0, .1,
                        OTRDomainScope::WBCR);
    });
    auto otherTarget = *solved.upperContracted;
    otherTarget.targetVersion++;
    rejects([&] { otrScopedGap(*solved.lower, otherTarget); });
    options.absoluteContractionBudget = .02;
    const auto budget = OTROptimizer<double>{}.solve(A, b, 1, .7, options);
    require(budget.zeta <= .02 && budget.contractionLossBound <= .02 + 1e-15,
            "absolute contraction error budget");
    const auto zero = OTROptimizer<double>{}.solve(A, Vector<double>::Zero(1),
                                                   1, .7, options);
    require(zero.status == OTRSolveStatus::ZeroDataCertified &&
                zero.fullDomainOptimumCertified &&
                zero.upperFullOTR->value == 0,
            "zero-target exact saddle shortcut");
    const auto ridge = OTROptimizer<double>{}.solve(A, b, 1, 0, options);
    require(ridge.bestPoint &&
                std::abs(ridge.bestPoint->inner.point.x[0] - .5) < 1e-12 &&
                ridge.iterations == 1,
            "delta=0 ridge saddle");
    options.zeta = 0;
    rejects([&] { OTROptimizer<double>{}.solve(A, b, 1, .7, options); });
}

void strategySubstitution()
{
    const Matrix<double> scalarA = Matrix<double>::Ones(1, 1);
    const Vector<double> scalarB = Vector<double>::Ones(1);
    const auto full = OTROptimizer<double, ScalarFullOTROracle>{}.solve(
        scalarA, scalarB, 1, .7);
    require(full.lower->scope == OTRDomainScope::FullOTR &&
                std::abs(full.lower->value - scalarMinimum(2, .7)) < 1e-10 &&
                otrScopedGap(*full.lower, *full.upperFullOTR) < 1e-10,
            "complete full-domain outer substitution failed");
    Matrix<double> A(3, 2);
    A << 1, .3, .2, 1, -.4, .5;
    Vector<double> b(3);
    b << 1.5, -.5, .8;
    OTROptions<double> options;
    options.maximumIterations = 12;
    options.initialStep = 3;
    options.innerTolerance = 1e-9;
    const auto ccd = OTRVertexSolver<double>{}.solve(A, b, 1, .7, options);
    const auto path = OTRVertexSolver<double, OTRPathMinimizer<double>>{}.solve(
        A, b, 1, .7, options);
    require(ccd.lower && path.lower && ccd.upperContracted &&
                path.upperContracted,
            "substituted inner oracle returned no saddle bounds");
    require(std::abs(ccd.lower->value - path.lower->value) < 1e-6,
            "CCD/continuation saddle oracle disagreement");
    const OTRInnerProblem<double> problem{A, b, 1, .7, 0};
    OTRMinimizationRequest<double> request;
    request.kappa = Vector<double>::Constant(2, .5);
    OTRCCDMinimizer<double>::Workspace cw;
    OTRPathMinimizer<double>::Workspace pw;
    const auto first = OTRCCDMinimizer<double>{}.solve(problem, request, cw);
    const auto second = OTRPathMinimizer<double>{}.solve(problem, request, pw);
    require(first.status == OTRInnerStatus::Converged &&
                second.status == OTRInnerStatus::Converged &&
                std::abs(first.evaluation.relaxationPrimal -
                         second.evaluation.relaxationPrimal) < 1e-8 &&
                !second.completePath,
            "typed inner adapters confused point success/full path");
    request.kappa.setZero();
    require(OTRPathMinimizer<double>{}.solve(problem, request, pw).status ==
                OTRInnerStatus::UnsupportedBoundary,
            "path adapter zero boundary capability");
}

int main()
{
    try
    {
        commonKernels();
        domainFixture(Matrix<double>::Identity(2, 2));
        domainFixture(Matrix<double>::Ones(1, 2));
        domainFixture(Matrix<double>::Zero(3, 2));
        Matrix<double> coupled(4, 3);
        coupled << 1, .2, -.3, .1, 1, .5, -.2, .4, 1, .7, -.1, .3;
        domainFixture(coupled);
        const auto diagonal = DenseOTRPolytopeBuilder<double>{}.build(
            {Matrix<double>(Matrix<double>::Identity(2, 2)), 1, {}});
        require((diagonal.polytope.radial - Vector<double>::Constant(2, 2))
                        .norm() == 0,
                "orthogonal radial curvature must equal diag(H)");
        Matrix<double> imports = Matrix<double>::Zero(2, 3);
        imports(0, 1) = .4;
        imports(1, 2) = .8;
        const auto imported = DenseOTRPolytopeBuilder<double>{}.build(
            {Matrix<double>(Matrix<double>::Identity(2, 2)), 1, imports});
        for (Index i = 0; i < imports.cols(); ++i)
        {
            bool found = false;
            for (std::size_t j = 0; j < imported.polytope.atoms.size(); ++j)
                found |= (imported.polytope.vertex(j) -
                          (imports.col(i).array() + 1).matrix())
                             .isZero(0);
            require(found, "WBCR imported vertex inclusion");
        }
        Matrix<double> invalid = Matrix<double>::Constant(2, 1, 2);
        rejects([&] {
            DenseOTRPolytopeBuilder<double>{}.build(
                {Matrix<double>(Matrix<double>::Identity(2, 2)), 1, invalid});
        });
        saddleAndBounds();
        strategySubstitution();
        std::cout << "OTR tests passed\n";
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
