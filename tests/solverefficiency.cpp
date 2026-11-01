#include <atomic>
#include <iostream>
#include <l0l2/leastsquares/cycliccoordinatedescent/bcr.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/elasticnet.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/lasso.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/paramconverter.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/weightedbcr.hpp>
#include <memory>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;

void require(bool ok, const char *message)
{
    if (!ok)
        throw std::runtime_error(message);
}

static_assert(param::getGamma(2.0, 3.0) == 12.0);
static_assert(param::getDelta(2.0, 12.0) == 3.0);
static_assert(param::getBeta(3.0, 12.0) == 2.0);
constexpr BCRImplementation<double>::Param bcrParam(0.5, 2);
constexpr LASSOImplementation<double>::Param lassoParam(2);
constexpr ELASTICNETImplementation<double>::Param elasticParam(2, 0.5);
static_assert(bcrParam.deltaBeta == 1 && lassoParam.gammaOver2 == 1 &&
              elasticParam.gammaOver2 == 1);

// Detect full-data copies in parallel dispatch and unused constrained updates.
struct ProbeImplementation : ImplementationBase<double>
{
    struct Param
    {
        static constexpr double beta = .7, delta = 0, tolerance = 1e-12,
                                innerEpsilon = 1e-12;
        static constexpr unsigned maximumNumberOfIterations = 1000,
                                  innerMaximumNumberOfIterations = 1000;
        static constexpr bool hasIntercept = false, recordHistory = false,
                              allowChangedModelWarmStart = false;
        const Strategy strategy;
        const double *design;
        const double *targets;
        bool constrainedOnly;
        std::shared_ptr<std::atomic<int>> preparations =
            std::make_shared<std::atomic<int>>(0);
        Param(const Matrix<double> &a, const Vector<double> &b,
              Strategy strategyInput, bool only = false)
            : strategy(strategyInput), design(a.data()), targets(b.data()),
              constrainedOnly(only)
        {
        }
    };
    const Param param;
    explicit ProbeImplementation(const Param &p) : param(p) {}
    Prepared prepare(const Matrix<double> &a, const Vector<double> &b,
                     const CoordinateStates &states = {}) const
    {
        require(a.data() == param.design && b.data() == param.targets,
                "parallel dispatch copied input buffers");
        ++*param.preparations;
        return detail::prepareCoordinateDescent(a, b, param, 4., states);
    }
    Strategy initializationStrategy() const { return param.strategy; }
    Result run(const Prepared &prepared, const Matrix<double> &a,
               const Vector<double> &b, bool ridge, const Result *warm,
               const Vector<double> *initial) const
    {
        return detail::runCoordinateDescent(*this, prepared, a, b, ridge, warm,
                                            initial);
    }
    double stepJ(double z, double u, Index) const
    {
        require(!param.constrainedOnly, "unused constrained update evaluated");
        return u / (z + param.beta);
    }
    double otherJ(double z, double u, Index) const
    {
        return u / (z + param.beta);
    }
    double optimalityResidual(double gradient, double x, CoordinateState) const
    {
        return std::abs(gradient + param.beta * x);
    }
    BCRImplementation<double>::Certificate
    computeCertificate(const Matrix<double> &a, const Vector<double> &b,
                       const CoordinateStates &states,
                       const Solution<double> &solution) const
    {
        return BCRImplementation<double>({0, param.beta})
            .computeCertificate(a, b, states, solution);
    }
};

struct ProbeSolver : CyclicCoordinateDescentDetails<ProbeImplementation>
{
    using Base = CyclicCoordinateDescentDetails<ProbeImplementation>;
    explicit ProbeSolver(const ProbeImplementation::Param &p) : Base(p) {}
    using Base::fit;
};

void coordinateStrategies()
{
    const Matrix<double> a = Matrix<double>::Identity(3, 3);
    Vector<double> b(3), expectedBCR(3), expectedLasso(3);
    b << 2, -0.7, 0.1;
    expectedBCR << 2 / 1.7, -0.28, 0;
    expectedLasso << 1.75, -0.45, 0;
    for (const auto strategy :
         {Strategy::SequentialFromZeroSolution,
          Strategy::SequentialFromL2Solution, Strategy::Parallel})
    {
        BCRRegressor<double> bcr({0.6, 0.7, false, strategy, 1e-12});
        LASSORegressor<double> lasso({0.5, false, strategy, 1e-12});
        ELASTICNETRegressor<double> elastic({0.5, 0.7, false, strategy, 1e-12});
        for (int repeat = 0; repeat < 3; ++repeat)
        {
            require((bcr.fit(a, b).x - expectedBCR).norm() < 1e-10,
                    "BCR solution");
            require((lasso.fit(a, b).x - expectedLasso).norm() < 1e-10,
                    "Lasso solution");
            require((elastic.fit(a, b).x - expectedLasso / 1.7).norm() < 1e-10,
                    "Elastic Net solution");
        }
    }
    const ProbeImplementation::Param parallelParam(a, b, Strategy::Parallel);
    ProbeSolver parallel(parallelParam);
    require((parallel.fit(a, b, {}).x - b / 1.7).norm() < 1e-10,
            "borrowed parallel data");
    require(*parallelParam.preparations == 1,
            "parallel geometry prepared more than once");
    ProbeSolver constrained({a, b, Strategy::SequentialFromZeroSolution, true});
    const CoordinateStates states =
        CoordinateStates::Constant(3, CoordinateState::Nonzero);
    require((constrained.fit(a, b, states).x - b / 1.7).norm() < 1e-10,
            "constrained dispatch");
}

void ridgeAndOwnership()
{
    Matrix<double> a(5, 2);
    a << 1, 0, 2, 1, -1, 2, 0, -2, 3, 1;
    Vector<double> b(5);
    b << 4, 1, 3, -2, 5;
    const Matrix<double> original = a;
    const Vector<double> targets = b;
    const Matrix<double> centered = a.rowwise() - a.colwise().mean();
    const Vector<double> centeredTargets = b.array() - b.mean();
    const Vector<double> expected =
        LDLTL2Regressor<double>(0.7, false).fit(centered, centeredTargets).x;
    const auto check = [&](const auto &solution) {
        require((solution.x - expected).norm() < 1e-8,
                "centered ridge solution");
        require(std::abs(solution.intercept - (b - a * solution.x).mean()) <
                    1e-10,
                "ridge intercept");
    };
    check(LDLTL2Regressor<double>(0.7, true).fit(a, b));
    check(QRL2Regressor<double>(0.7, true).fit(a, b));
    check(PCGL2Regressor<double>(0.7, true).fit(a, b, 1e-12, 1000));
    require(a == original && b == targets, "ridge modified inputs");

    Vector<double> x = Vector<double>::Ones(3),
                   gradient = Vector<double>::Constant(3, 2);
    Solution<double> copied(0.5, x, gradient);
    x[0] = 9;
    require(copied.x[0] == 1 && copied.grad[0] == 2,
            "solution lvalue ownership");
    const double *xBuffer = x.data(), *gBuffer = gradient.data();
    Solution<double> moved(0.5, std::move(x), std::move(gradient));
    require(moved.x.data() == xBuffer && moved.grad.data() == gBuffer,
            "solution rvalue buffers copied");
    require(!Utils<double>::print(3, Vector<double>::Ones(1)).empty(),
            "scalar formatting");
    require(Utils<double>::print(3, Vector<double>{}).empty(),
            "empty formatting");
}

template <std::floating_point T> void coordinateMetadata()
{
    Matrix<T> a(4, 2);
    a << 2, 1, 0, 1, 1, 2, 1, 0;
    Vector<T> b(4);
    b << 4, -1, 3, 0;
    const T tolerance = std::is_same_v<T, float> ? T(1e-5) : T(1e-11);
    for (const auto strategy :
         {Strategy::SequentialFromZeroSolution,
          Strategy::SequentialFromL2Solution, Strategy::Parallel})
        for (const bool intercept : {false, true})
        {
            const auto check = [&](auto &solver, T delta) {
                for (int repeat = 0; repeat < 2; ++repeat)
                {
                    // Different targets ensure repeated fits refresh metadata.
                    const Vector<T> target = b.array() + T(repeat) * T(0.3);
                    const auto result = solver.fit(a, target);
                    Vector<T> residual = a * result.x - target;
                    if (intercept)
                        residual.array() += result.intercept;
                    const Vector<T> expected = a.transpose() * residual;
                    require(result.grad.size() == a.cols() &&
                                result.grad.allFinite(),
                            "CCD gradient shape and finiteness");
                    require((result.grad - expected).norm() <=
                                tolerance * (T(1) + expected.norm()),
                            "CCD loss gradient convention and intercept");
                    require(result.delta == delta, "CCD delta metadata");
                }
            };
            BCRRegressor<T> bcr(
                {T(0.6), T(0.7), intercept, strategy, tolerance});
            LASSORegressor<T> lasso({T(0.5), intercept, strategy, tolerance});
            ELASTICNETRegressor<T> elastic(
                {T(0.5), T(0.7), intercept, strategy, tolerance});
            WeightedBCRRegressor<T> weighted({Vector<T>::Constant(2, T(0.5)),
                                              T(0.6), T(0.7), intercept,
                                              strategy, tolerance});
            check(bcr, T(0.6));
            check(lasso, T(0));
            check(elastic, T(0));
            check(weighted, T(0.6));
        }
}

int main()
{
    try
    {
        coordinateStrategies();
        ridgeAndOwnership();
        coordinateMetadata<float>();
        coordinateMetadata<double>();
        std::cout << "solver efficiency regression tests passed\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
