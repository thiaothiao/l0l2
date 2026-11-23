#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <ios>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

#include <../simu.hpp>
#include <l0l2/core.hpp>
#include <l0l2/version.hpp>

template <std::floating_point Scalar>
auto loss(const l0l2::Matrix<Scalar> &mat, const l0l2::Vector<Scalar> &vect,
          const l0l2::Vector<Scalar> &x)
{
    return (mat * x - vect).squaredNorm();
}

template <std::floating_point Scalar>
auto l2RegularizedLoss(const l0l2::Matrix<Scalar> &mat,
                       const l0l2::Vector<Scalar> &vect, Scalar beta,
                       const l0l2::Vector<Scalar> &x)
{
    return loss(mat, vect, x) + beta * x.squaredNorm();
}

template <std::floating_point Scalar>
auto l0(const l0l2::Vector<Scalar> &x,
        Scalar epsilon = static_cast<Scalar>(1e-6))
{
    return (x.cwiseAbs().array() > epsilon).count();
}

template <std::floating_point Scalar>
const auto obj(const l0l2::Matrix<Scalar> &mat,
               const l0l2::Vector<Scalar> &vect, Scalar beta, Scalar delta,
               const l0l2::Vector<Scalar> &x,
               Scalar epsilon = static_cast<Scalar>(1e-6))
{
    return l2RegularizedLoss(mat, vect, beta, x) +
           beta * delta * delta * l0(x, epsilon);
}

template <std::floating_point Scalar>
const auto objective(const l0l2::Matrix<Scalar> &mat,
                     const l0l2::Vector<Scalar> &vect, Scalar beta,
                     Scalar delta, const l0l2::Vector<Scalar> &x)
{
    double primal = loss(mat, vect, x);
    const double rho = beta * delta * delta;
    const double twoBetaDelta = 2 * beta * delta;
    for (double xi : x)
        primal += std::abs(xi) <= delta ? twoBetaDelta * std::abs(xi)
                                        : beta * xi * xi + rho;

    return primal;
};

template <std::floating_point Scalar>
void relaxations(const l0l2::Matrix<Scalar> &mat,
                 const l0l2::Vector<Scalar> &vect, Scalar beta, Scalar delta,
                 Scalar shrink,
                 l0l2::linearmodel::leastsquares::Strategy strategy,
                 bool withIntercept)
{
    using BCRCCD =
        l0l2::linearmodel::leastsquares::DirectQWeightedBCRRegressor<Scalar>;
    using BCRCCDParam = BCRCCD::Param;

    using BCRPath = l0l2::linearmodel::leastsquares::OTRKSI<Scalar>;
    using BCRPathParam = BCRPath::Param;

    using PathModel = l0l2::linearmodel::leastsquares::OTRKappaModel<Scalar>;

    using Family = l0l2::linearmodel::leastsquares::CCDNodeCurvatureFamily;

    const auto n = mat.cols();

    const Scalar tolerance = static_cast<Scalar>(1e-6);
    const unsigned int maximumNumberOfIterations = 100000U;

    const Scalar innerEpsilon = static_cast<Scalar>(1e-6);
    const unsigned int innerMaximumNumberOfIterations = 100000U;

    std::cout << "\nUnweighted relaxations----" << "\n";

    std::cout << "\n"
              << "solver" << "\n"
              << "obj" << "\t"
              << "cardinality" << "\t"
              << "loss" << "\t" << "microseconds" << "\t" << "gap";

    //
    const auto bCRCCDStart = std::chrono::high_resolution_clock::now();

    BCRCCDParam bCRCCDParam;
    bCRCCDParam.kappa = l0l2::Vector<Scalar>::Constant(n, beta);
    bCRCCDParam.beta = beta;
    bCRCCDParam.delta = delta;
    bCRCCDParam.withIntercept = withIntercept;
    bCRCCDParam.strategy = strategy;
    bCRCCDParam.absoluteTolerance = bCRCCDParam.relativeTolerance = tolerance;
    bCRCCDParam.avoidGram = true;
    bCRCCDParam.maximumSweeps = maximumNumberOfIterations;

    const auto bCRCCDSolution = BCRCCD{bCRCCDParam}.fit(mat, vect);

    const auto bCRCCDStop = std::chrono::high_resolution_clock::now();

    const auto bCRCCDDurationUs =
        std::chrono::duration_cast<std::chrono::microseconds>(bCRCCDStop -
                                                              bCRCCDStart);

    std::cout << "\n"
              << "BCRCCD" << "\n"
              << objective(mat, vect, beta, delta, bCRCCDSolution.x) << "\t"
              << l0(bCRCCDSolution.x) << "\t"
              << loss(mat, vect, bCRCCDSolution.x) << "\t"
              << bCRCCDDurationUs.count() << "\t" << bCRCCDSolution.dualityGap;
    std::cout << "\n" << bCRCCDSolution.x.transpose() << "\n";

    //
    const auto bCRPathStart = std::chrono::high_resolution_clock::now();

    const auto bCRPathModel =
        PathModel{l0l2::Vector<Scalar>::Constant(n, beta)};

    BCRPathParam bCRPathParam;
    bCRPathParam.beta = beta;
    bCRPathParam.delta = delta;
    bCRPathParam.withIntercept = withIntercept;
    bCRPathParam.strategy = strategy;
    // p.stopping = mode;
    // p.workers = workers;
    // p.selection = selection;
    bCRPathParam.blockingAcceleration = true;
    bCRPathParam.tolerance = tolerance;
    bCRPathParam.relocation =
        l0l2::linearmodel::leastsquares::PathRelocation::Exhaustive;

    const auto bCRPathResult =
        BCRPath{bCRPathParam, bCRPathModel}.fit(mat, vect);
    const auto bCRPathSolution = bCRPathResult.solution;

    const auto bCRPathStop = std::chrono::high_resolution_clock::now();

    const auto bCRPathDurationUs =
        std::chrono::duration_cast<std::chrono::microseconds>(bCRPathStop -
                                                              bCRPathStart);

    std::cout << "\n"
              << "BCRPath" << "\n"
              << objective(mat, vect, beta, delta, bCRPathSolution.x) << "\t"
              << l0(bCRPathSolution.x) << "\t"
              << loss(mat, vect, bCRPathSolution.x) << "\t"
              << bCRPathDurationUs.count() << "\t"
              << bCRPathSolution.dualityGap;
    std::cout << "\n" << bCRPathSolution.x.transpose() << "\n";

    //
    const auto dStart = std::chrono::high_resolution_clock::now();

    l0l2::Matrix<Scalar> centered;
    if (withIntercept)
        centered = mat.rowwise() - mat.colwise().mean();
    const l0l2::Matrix<Scalar> &design = withIntercept ? centered : mat;
    const auto d =
        l0l2::linearmodel::leastsquares::computeProjectedCurvature(design);

    const auto cdMax =
        l0l2::linearmodel::leastsquares::computeProjectedCMax(design, d);
    l0l2::Vector<Scalar> cdEndpoint = l0l2::Vector<Scalar>::Zero(n);
    if (std::isfinite(cdMax))
        cdEndpoint = cdMax * d;

    const auto dStop = std::chrono::high_resolution_clock::now();

    const auto dDurationUs =
        std::chrono::duration_cast<std::chrono::microseconds>(dStop - dStart);

    const auto etaStart = std::chrono::high_resolution_clock::now();

    l0l2::Matrix<Scalar> H = design.transpose() * design;
    H.diagonal().array() += beta;
    Eigen::LDLT<l0l2::Matrix<Scalar>> factor(H);
    const auto eta =
        l0l2::linearmodel::leastsquares::computeRidgeCurvature(factor);

    const auto cMax =
        l0l2::linearmodel::leastsquares::computeRidgeCMax(factor, eta);
    const l0l2::Vector<Scalar> cetaEndpoint = cMax * eta;

    const auto etaStop = std::chrono::high_resolution_clock::now();

    std::cout << "\nUnRefined global----" << "\n";

    const auto etaDurationUs =
        std::chrono::duration_cast<std::chrono::microseconds>(etaStop -
                                                              etaStart);

    const Scalar ratio = static_cast<Scalar>(1) / n;

    //
    const auto simplexBCRPathStart = std::chrono::high_resolution_clock::now();

    const auto simplexBCRPathModel = PathModel{
        static_cast<l0l2::Vector<Scalar>>((ratio * d).array() + beta)};

    BCRPathParam simplexBCRPathParam;
    simplexBCRPathParam.beta = beta;
    simplexBCRPathParam.delta = delta;
    simplexBCRPathParam.withIntercept = withIntercept;
    simplexBCRPathParam.strategy = strategy;
    // p.stopping = mode;
    // p.workers = workers;
    // p.selection = selection;
    simplexBCRPathParam.blockingAcceleration = true;
    simplexBCRPathParam.tolerance = tolerance;
    simplexBCRPathParam.relocation =
        l0l2::linearmodel::leastsquares::PathRelocation::Exhaustive;

    const auto simplexBCRPathResult =
        BCRPath{simplexBCRPathParam, simplexBCRPathModel}.fit(mat, vect);
    const auto simplexBCRPathSolution = simplexBCRPathResult.solution;

    const auto simplexBCRPathStop = std::chrono::high_resolution_clock::now();

    const auto simplexBCRPathDurationUs =
        std::chrono::duration_cast<std::chrono::microseconds>(
            simplexBCRPathStop - simplexBCRPathStart) +
        dDurationUs;

    std::cout << "\n"
              << "simplexBCRPath" << "\n"
              << objective(mat, vect, beta, delta, simplexBCRPathSolution.x)
              << "\t" << l0(simplexBCRPathSolution.x) << "\t"
              << loss(mat, vect, simplexBCRPathSolution.x) << "\t"
              << simplexBCRPathDurationUs.count() << "\t"
              << simplexBCRPathSolution.dualityGap;
    std::cout << "\n" << simplexBCRPathSolution.x.transpose() << "\n";

    //
    const auto qBCRPathStart = std::chrono::high_resolution_clock::now();

    const auto qBCRPathModel = PathModel{static_cast<l0l2::Vector<Scalar>>(
        l0l2::linearmodel::leastsquares::shrinkTotalCurvature(cdEndpoint,
                                                              shrink)
            .array() +
        beta)};

    BCRPathParam qBCRPathParam;
    qBCRPathParam.beta = beta;
    qBCRPathParam.delta = delta;
    qBCRPathParam.withIntercept = withIntercept;
    qBCRPathParam.strategy = strategy;
    // p.stopping = mode;
    // p.workers = workers;
    // p.selection = selection;
    qBCRPathParam.blockingAcceleration = true;
    qBCRPathParam.tolerance = tolerance;
    qBCRPathParam.relocation =
        l0l2::linearmodel::leastsquares::PathRelocation::Exhaustive;

    const auto qBCRPathResult =
        BCRPath{qBCRPathParam, qBCRPathModel}.fit(mat, vect);
    const auto qBCRPathSolution = qBCRPathResult.solution;

    const auto qBCRPathStop = std::chrono::high_resolution_clock::now();

    const auto qBCRPathDurationUs =
        std::chrono::duration_cast<std::chrono::microseconds>(qBCRPathStop -
                                                              qBCRPathStart) +
        dDurationUs;

    std::cout << "\n"
              << "qBCRPath" << "\n"
              << objective(mat, vect, beta, delta, qBCRPathSolution.x) << "\t"
              << l0(qBCRPathSolution.x) << "\t"
              << loss(mat, vect, qBCRPathSolution.x) << "\t"
              << qBCRPathDurationUs.count() << "\t"
              << qBCRPathSolution.dualityGap;
    std::cout << "\n" << qBCRPathSolution.x.transpose() << "\n";

    //
    const auto kappaBCRPathStart = std::chrono::high_resolution_clock::now();

    const auto kappaBCRPathModel = PathModel{static_cast<l0l2::Vector<Scalar>>(
        l0l2::linearmodel::leastsquares::shrinkTotalCurvature(cetaEndpoint,
                                                              shrink))};

    BCRPathParam kappaBCRPathParam;
    kappaBCRPathParam.beta = beta;
    kappaBCRPathParam.delta = delta;
    kappaBCRPathParam.withIntercept = withIntercept;
    kappaBCRPathParam.strategy = strategy;
    // p.stopping = mode;
    // p.workers = workers;
    // p.selection = selection;
    kappaBCRPathParam.blockingAcceleration = true;
    kappaBCRPathParam.tolerance = tolerance;
    kappaBCRPathParam.relocation =
        l0l2::linearmodel::leastsquares::PathRelocation::Exhaustive;

    const auto kappaBCRPathResult =
        BCRPath{kappaBCRPathParam, kappaBCRPathModel}.fit(mat, vect);
    const auto kappaBCRPathSolution = kappaBCRPathResult.solution;

    const auto kappaBCRPathStop = std::chrono::high_resolution_clock::now();

    const auto kappaBCRPathDurationUs =
        std::chrono::duration_cast<std::chrono::microseconds>(
            kappaBCRPathStop - kappaBCRPathStart) +
        etaDurationUs;

    std::cout << "\n"
              << "kappaBCRPath" << "\n"
              << objective(mat, vect, beta, delta, kappaBCRPathSolution.x)
              << "\t" << l0(kappaBCRPathSolution.x) << "\t"
              << loss(mat, vect, kappaBCRPathSolution.x) << "\t"
              << kappaBCRPathDurationUs.count() << "\t"
              << kappaBCRPathSolution.dualityGap;
    std::cout << "\n" << kappaBCRPathSolution.x.transpose() << "\n";
}

template <std::floating_point Scalar>
void fullpaths(const l0l2::Matrix<Scalar> &mat,
               const l0l2::Vector<Scalar> &vect, Scalar beta, Scalar shrink,
               l0l2::linearmodel::leastsquares::Strategy strategy,
               bool withIntercept)
{
    using BCRCCD =
        l0l2::linearmodel::leastsquares::DirectQWeightedBCRRegressor<Scalar>;
    using BCRCCDParam = BCRCCD::Param;

    using BCRPath = l0l2::linearmodel::leastsquares::OTRKSI<Scalar>;
    using BCRPathParam = BCRPath::Param;

    using PathModel = l0l2::linearmodel::leastsquares::OTRKappaModel<Scalar>;

    using Family = l0l2::linearmodel::leastsquares::CCDNodeCurvatureFamily;

    const auto n = mat.cols();
    const auto delta = static_cast<Scalar>(-1);
    const auto epstol = static_cast<Scalar>(1e-10);

    const auto tolerance = static_cast<Scalar>(1e-6);
    const unsigned int maximumNumberOfIterations = 100000U;

    const auto innerEpsilon = static_cast<Scalar>(1e-6);
    const unsigned int innerMaximumNumberOfIterations = 100000U;

    std::cout << "\nUnweighted relaxations----" << "\n";

    //
    const auto bCRPathStart = std::chrono::high_resolution_clock::now();

    const auto bCRPathModel =
        PathModel{l0l2::Vector<Scalar>::Constant(n, beta)};

    BCRPathParam bCRPathParam;
    bCRPathParam.beta = beta;
    bCRPathParam.delta = delta;
    bCRPathParam.withIntercept = withIntercept;
    bCRPathParam.strategy = strategy;
    // p.stopping = mode;
    // p.workers = workers;
    // p.selection = selection;
    bCRPathParam.blockingAcceleration = true;
    bCRPathParam.tolerance = tolerance;
    bCRPathParam.relocation =
        l0l2::linearmodel::leastsquares::PathRelocation::Exhaustive;

    const auto bCRPathResult =
        BCRPath{bCRPathParam, bCRPathModel}.fit(mat, vect);
    // const auto bCRPathSolution = bCRPathResult.solution;

    const auto bCRPathStop = std::chrono::high_resolution_clock::now();

    const auto bCRPathDurationUs =
        std::chrono::duration_cast<std::chrono::microseconds>(bCRPathStop -
                                                              bCRPathStart);

    std::cout << "\n"
              << "BCRPath in " << bCRPathDurationUs << "\n";
    if (bCRPathResult.fullPath)
    {
        const auto groups =
            bCRPathResult.solutionsByCardinality(mat, vect, epstol);
        for (const auto &[k, group] : groups)
        {
            std::cout << k << ": " << group.minimum.loss << ", "
                      << group.maximum.loss << "\n";
        }
    }

    //
    const auto dStart = std::chrono::high_resolution_clock::now();

    l0l2::Matrix<Scalar> centered;
    if (withIntercept)
        centered = mat.rowwise() - mat.colwise().mean();
    const l0l2::Matrix<Scalar> &design = withIntercept ? centered : mat;
    const auto d =
        l0l2::linearmodel::leastsquares::computeProjectedCurvature(design);

    const auto cdMax =
        l0l2::linearmodel::leastsquares::computeProjectedCMax(design, d);
    l0l2::Vector<Scalar> cdEndpoint = l0l2::Vector<Scalar>::Zero(n);
    if (std::isfinite(cdMax))
        cdEndpoint = cdMax * d;

    const auto dStop = std::chrono::high_resolution_clock::now();

    const auto dDurationUs =
        std::chrono::duration_cast<std::chrono::microseconds>(dStop - dStart);

    const auto etaStart = std::chrono::high_resolution_clock::now();

    l0l2::Matrix<Scalar> H = design.transpose() * design;
    H.diagonal().array() += beta;
    Eigen::LDLT<l0l2::Matrix<Scalar>> factor(H);
    const auto eta =
        l0l2::linearmodel::leastsquares::computeRidgeCurvature(factor);

    const auto cMax =
        l0l2::linearmodel::leastsquares::computeRidgeCMax(factor, eta);
    const l0l2::Vector<Scalar> cetaEndpoint = cMax * eta;

    const auto etaStop = std::chrono::high_resolution_clock::now();

    std::cout << "\nUnRefined global----" << "\n";

    const auto etaDurationUs =
        std::chrono::duration_cast<std::chrono::microseconds>(etaStop -
                                                              etaStart);

    const Scalar ratio = static_cast<Scalar>(1) / n;

    //
    const auto simplexBCRPathStart = std::chrono::high_resolution_clock::now();

    const auto simplexBCRPathModel = PathModel{
        static_cast<l0l2::Vector<Scalar>>((ratio * d).array() + beta)};

    BCRPathParam simplexBCRPathParam;
    simplexBCRPathParam.beta = beta;
    simplexBCRPathParam.delta = delta;
    simplexBCRPathParam.withIntercept = withIntercept;
    simplexBCRPathParam.strategy = strategy;
    // p.stopping = mode;
    // p.workers = workers;
    // p.selection = selection;
    simplexBCRPathParam.blockingAcceleration = true;
    simplexBCRPathParam.tolerance = tolerance;
    simplexBCRPathParam.relocation =
        l0l2::linearmodel::leastsquares::PathRelocation::Exhaustive;

    const auto simplexBCRPathResult =
        BCRPath{simplexBCRPathParam, simplexBCRPathModel}.fit(mat, vect);

    const auto simplexBCRPathStop = std::chrono::high_resolution_clock::now();

    const auto simplexBCRPathDurationUs =
        std::chrono::duration_cast<std::chrono::microseconds>(
            simplexBCRPathStop - simplexBCRPathStart) +
        dDurationUs;

    std::cout << "\n"
              << "simplexBCRPath in " << simplexBCRPathDurationUs << "\n";
    if (simplexBCRPathResult.fullPath)
    {
        const auto groups =
            simplexBCRPathResult.solutionsByCardinality(mat, vect, epstol);
        for (const auto &[k, group] : groups)
        {
            std::cout << k << ": " << group.minimum.loss << ", "
                      << group.maximum.loss << "\n";
        }
    }

    //
    const auto qBCRPathStart = std::chrono::high_resolution_clock::now();

    const auto qBCRPathModel = PathModel{static_cast<l0l2::Vector<Scalar>>(
        l0l2::linearmodel::leastsquares::shrinkTotalCurvature(cdEndpoint,
                                                              shrink)
            .array() +
        beta)};

    BCRPathParam qBCRPathParam;
    qBCRPathParam.beta = beta;
    qBCRPathParam.delta = delta;
    qBCRPathParam.withIntercept = withIntercept;
    qBCRPathParam.strategy = strategy;
    // p.stopping = mode;
    // p.workers = workers;
    // p.selection = selection;
    qBCRPathParam.blockingAcceleration = true;
    qBCRPathParam.tolerance = tolerance;
    qBCRPathParam.relocation =
        l0l2::linearmodel::leastsquares::PathRelocation::Exhaustive;

    const auto qBCRPathResult =
        BCRPath{qBCRPathParam, qBCRPathModel}.fit(mat, vect);

    const auto qBCRPathStop = std::chrono::high_resolution_clock::now();

    const auto qBCRPathDurationUs =
        std::chrono::duration_cast<std::chrono::microseconds>(qBCRPathStop -
                                                              qBCRPathStart) +
        dDurationUs;

    std::cout << "\n"
              << "qBCRPath in " << qBCRPathDurationUs << "\n";
    if (qBCRPathResult.fullPath)
    {
        const auto groups =
            qBCRPathResult.solutionsByCardinality(mat, vect, epstol);
        for (const auto &[k, group] : groups)
        {
            std::cout << k << ": " << group.minimum.loss << ", "
                      << group.maximum.loss << "\n";
        }
    }

    //
    const auto kappaBCRPathStart = std::chrono::high_resolution_clock::now();

    const auto kappaBCRPathModel = PathModel{static_cast<l0l2::Vector<Scalar>>(
        l0l2::linearmodel::leastsquares::shrinkTotalCurvature(cetaEndpoint,
                                                              shrink))};

    BCRPathParam kappaBCRPathParam;
    kappaBCRPathParam.beta = beta;
    kappaBCRPathParam.delta = delta;
    kappaBCRPathParam.withIntercept = withIntercept;
    kappaBCRPathParam.strategy = strategy;
    // p.stopping = mode;
    // p.workers = workers;
    // p.selection = selection;
    kappaBCRPathParam.blockingAcceleration = true;
    kappaBCRPathParam.tolerance = tolerance;
    kappaBCRPathParam.relocation =
        l0l2::linearmodel::leastsquares::PathRelocation::Exhaustive;

    const auto kappaBCRPathResult =
        BCRPath{kappaBCRPathParam, kappaBCRPathModel}.fit(mat, vect);

    const auto kappaBCRPathStop = std::chrono::high_resolution_clock::now();

    const auto kappaBCRPathDurationUs =
        std::chrono::duration_cast<std::chrono::microseconds>(
            kappaBCRPathStop - kappaBCRPathStart) +
        etaDurationUs;

    std::cout << "\n"
              << "kappaBCRPath in " << kappaBCRPathDurationUs
              << " microseconds\n";
    if (kappaBCRPathResult.fullPath)
    {
        const auto groups = kappaBCRPathResult.solutionsByCardinality(
            mat, vect, static_cast<Scalar>(1e-6));
        for (const auto &[k, group] : groups)
        {
            std::cout << k << ": " << group.minimum.loss << ", "
                      << group.maximum.loss << "\n";
        }
    }

    using ElasticNetPath =
        l0l2::linearmodel::leastsquares::ElasticNetPath<Scalar>;
    typename ElasticNetPath::Param elasticNetParam;
    elasticNetParam.betaPrime = beta;
    elasticNetParam.gamma = -1;
    elasticNetParam.strategy = strategy;
    elasticNetParam.withIntercept = withIntercept;
    elasticNetParam.tolerance = tolerance;
    elasticNetParam.avoidGram = true;
    const auto elasticNetStart = std::chrono::high_resolution_clock::now();
    const auto elasticNetResult =
        ElasticNetPath{elasticNetParam}.fit(mat, vect);
    const auto elasticNetStop = std::chrono::high_resolution_clock::now();
    const auto elasticNetDurationUs =
        std::chrono::duration_cast<std::chrono::microseconds>(elasticNetStop -
                                                              elasticNetStart);
    std::cout << "\nElasticNetPath (betaPrime=" << beta << ") in "
              << elasticNetDurationUs
              << "; status=" << static_cast<int>(elasticNetResult.status)
              << "; fullPath=" << elasticNetResult.fullPath << "\n";
    if (!elasticNetResult.fullPath)
        std::cerr << "ElasticNetPath: " << elasticNetResult.message
                  << "; reporting stored partial coverage only\n";
    const auto elasticNetGroups =
        elasticNetResult.solutionsByCardinality(mat, vect, epstol);
    for (const auto &[k, group] : elasticNetGroups)
        std::cout << k << ": " << group.minimum.loss << ", "
                  << group.maximum.loss << "\n";
}

int main(int argc, char *argv[])
try
{
    using Scalar = double;
    auto beta = static_cast<Scalar>(0.001);
    auto delta = static_cast<Scalar>(1.0);
    auto shrink = static_cast<Scalar>(.01);

    const auto usage = [&](std::ostream &stream) {
        stream << "Usage: " << (argc > 0 ? argv[0] : "main.exe")
               << " [beta] [delta] [shrink]\n"
                  "  beta:  finite positive number (default: 0.001)\n"
                  "  delta: finite nonnegative number (default: 1900)\n"
                  "  shrink: removed total-curvature fraction in [0,1) "
                  "(default: 0.01)\n";
    };
    if (argc == 2 && (std::string_view(argv[1]) == "--help" ||
                      std::string_view(argv[1]) == "-h"))
    {
        usage(std::cout);
        return EXIT_SUCCESS;
    }
    if (argc > 4)
    {
        std::cerr << "Error: expected at most three arguments.\n";
        usage(std::cerr);
        return EXIT_FAILURE;
    }
    const auto parse = [](std::string_view argument, const char *name,
                          bool positive) {
        const bool doubleSign = argument.starts_with("+-");
        if (argument.starts_with('+'))
            argument.remove_prefix(1);
        Scalar value = 0;
        const auto [end, error] = std::from_chars(
            argument.data(), argument.data() + argument.size(), value);
        if (doubleSign || error != std::errc{} ||
            end != argument.data() + argument.size() || !std::isfinite(value) ||
            value < 0 || (positive && value == 0))
            throw std::invalid_argument(
                std::string(name) + " must be a finite " +
                (positive ? "positive" : "nonnegative") + " number");
        return value;
    };
    try
    {
        if (argc > 1)
            beta = parse(argv[1], "beta", true);
        if (argc > 2)
            delta = parse(argv[2], "delta", false);
        if (argc > 3)
            shrink = parse(argv[3], "shrink", false);
        if (shrink >= Scalar(1) ||
            (shrink > 0 && Scalar(1) - shrink == Scalar(1)))
            throw std::invalid_argument(
                "shrink must be in [0,1) and representable in the scalar "
                "precision");
        if (!std::isfinite(beta * delta * delta))
            throw std::invalid_argument(
                "beta * delta^2 must be finite; reduce beta or delta");
    }
    catch (const std::invalid_argument &error)
    {
        std::cerr << "Error: " << error.what() << ".\n";
        usage(std::cerr);
        return EXIT_FAILURE;
    }

    std::cout << "l0l2 library version " << l0l2::metadata::libVersion << "\n";

    using Strategy = l0l2::linearmodel::leastsquares::Strategy;

    using BCRCCD =
        l0l2::linearmodel::leastsquares::DirectQWeightedBCRRegressor<Scalar>;
    using BCRCCDParam = BCRCCD::Param;

    using BCRPath = l0l2::linearmodel::leastsquares::OTRKSI<Scalar>;
    using BCRPathParam = BCRPath::Param;

    using BranchAndBound = l0l2::linearmodel::leastsquares::BranchAndBound<
        Scalar, l0l2::linearmodel::leastsquares::BBStateCurvatureBound<Scalar>>;

    using PathModel = l0l2::linearmodel::leastsquares::OTRKappaModel<Scalar>;

    using BranchAndBoundPath = l0l2::linearmodel::leastsquares::BranchAndBound<
        Scalar, l0l2::linearmodel::leastsquares::BBPartitionPathBound<
                    Scalar, PathModel>>;

    using Family = l0l2::linearmodel::leastsquares::CCDNodeCurvatureFamily;

    Family projectedUniformActive = Family::ProjectedUniformActive;
    Family projectedMaximum = Family::ProjectedMaximum;
    Family ridgeMaximum = Family::RidgeMaximum;

    const auto withIntercept = false;

    std::cout << std::boolalpha;
    std::cout << "\nbeta: " << beta;
    std::cout << "\ndelta: " << delta;
    std::cout << "\nshrink: " << shrink;

    const std::streamsize streamSize = 6;

    /*const auto [matt, vectt] = l0l2::linearmodel::diabetes<Scalar>();
    const auto n = matt.cols();
    const l0l2::Index m = n / 2;
    l0l2::Matrix<Scalar> mat = matt.block(0, 0, m, n);
    l0l2::Vector<Scalar> vect = vectt.head(m);*/

    /***************************************/
    std::mt19937 rng(184);
    std::normal_distribution<double> normal;
    l0l2::Matrix<Scalar> mat;
    l0l2::Vector<Scalar> vect;
    l0l2::Vector<Scalar> sol;
    const l0l2::Index n = 10;
    const l0l2::Index m = 5;
    mat.resize(m, n);
    sol.resize(n);
    for (auto &value : mat.reshaped())
    {
        value = normal(rng);
    }
    for (auto &value : sol)
    {
        value = normal(rng);
    }
    sol.tail(n - m + 1).setZero();
    vect = mat * sol;
    std::cout << "Possible true solution\n" << sol.transpose() << "\n";
    /***************************************/

    {
        const Strategy strategy = Strategy::
            SequentialFromL2Solution; // Strategy::SequentialFromZeroSolution;

        {
            // relaxations(mat, vect, beta, delta, shrink, strategy,
            //             withIntercept);

            fullpaths(mat, vect, beta, shrink, strategy, withIntercept);

            return 0;

            //
            const auto dStart = std::chrono::high_resolution_clock::now();

            l0l2::Matrix<Scalar> centered;
            if (withIntercept)
                centered = mat.rowwise() - mat.colwise().mean();
            const l0l2::Matrix<Scalar> &design = withIntercept ? centered : mat;
            const auto d =
                l0l2::linearmodel::leastsquares::computeProjectedCurvature(
                    design);

            const auto cdMax =
                l0l2::linearmodel::leastsquares::computeProjectedCMax(design,
                                                                      d);
            l0l2::Vector<Scalar> cdEndpoint = l0l2::Vector<Scalar>::Zero(n);
            if (std::isfinite(cdMax))
                cdEndpoint = cdMax * d;

            const auto dStop = std::chrono::high_resolution_clock::now();

            const auto dDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(dStop -
                                                                      dStart);

            const auto etaStart = std::chrono::high_resolution_clock::now();

            l0l2::Matrix<Scalar> H = design.transpose() * design;
            H.diagonal().array() += beta;
            Eigen::LDLT<l0l2::Matrix<Scalar>> factor(H);
            const auto eta =
                l0l2::linearmodel::leastsquares::computeRidgeCurvature(factor);

            const auto cMax =
                l0l2::linearmodel::leastsquares::computeRidgeCMax(factor, eta);
            const l0l2::Vector<Scalar> cetaEndpoint = cMax * eta;

            const auto etaStop = std::chrono::high_resolution_clock::now();

            std::cout << "\nUnRefined global----" << "\n";

            const auto etaDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(etaStop -
                                                                      etaStart);

            const Scalar ratio = static_cast<Scalar>(1) / n;

            l0l2::linearmodel::leastsquares::BBOptions<Scalar> options;
            options.beta = beta;
            options.delta = delta;
            options.withIntercept = withIntercept;
            options.avoidGram = true;
            options.avoidHessian = true;

            // options.absoluteTolerance = controls.relativeTolerance = tol;
            // options.innerTolerance = tol / S(100);

            //
            const auto simplexStart = std::chrono::high_resolution_clock::now();

            // const Scalar ratio = static_cast<Scalar>(1) / n;
            const l0l2::Vector<Scalar> simplexKappa =
                (ratio * d).array() + beta;

            BranchAndBound simplex;
            simplex.bound.kappa = simplexKappa;

            const auto simplexResult = simplex.solve(mat, vect, options);

            const auto simplexStop = std::chrono::high_resolution_clock::now();

            const auto simplexDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    simplexStop - simplexStart) +
                dDurationUs;

            std::cout << "\n"
                      << "simplex" << "\n"
                      << obj(mat, vect, beta, delta, simplexResult.solution.x)
                      << "\t" << l0(simplexResult.solution.x) << "\t"
                      << loss(mat, vect, simplexResult.solution.x) << "\t"
                      << simplexDurationUs.count() << "\t"
                      << simplexResult.solution.dualityGap << "\t"
                      << simplexResult.processed << "\t"
                      << simplexResult.generated << "\t"
                      << simplexResult.branched << "\t" << simplexResult.pruned;

            //
            const auto simplexPathStart =
                std::chrono::high_resolution_clock::now();

            // const Scalar ratio = static_cast<Scalar>(1) / n;
            const l0l2::Vector<Scalar> simplexPathKappa =
                (ratio * d).array() + beta;

            BranchAndBoundPath simplexPath;
            simplexPath.bound.model.kappa = simplexPathKappa;

            const auto simplexPathResult =
                simplexPath.solve(mat, vect, options);

            const auto simplexPathStop =
                std::chrono::high_resolution_clock::now();

            const auto simplexPathDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    simplexPathStop - simplexPathStart) +
                dDurationUs;

            std::cout << "\n"
                      << "simplexpath" << "\n"
                      << obj(mat, vect, beta, delta,
                             simplexPathResult.solution.x)
                      << "\t" << l0(simplexPathResult.solution.x) << "\t"
                      << loss(mat, vect, simplexPathResult.solution.x) << "\t"
                      << simplexPathDurationUs.count() << "\t"
                      << simplexPathResult.solution.dualityGap << "\t"
                      << simplexPathResult.processed << "\t"
                      << simplexPathResult.generated << "\t"
                      << simplexPathResult.branched << "\t"
                      << simplexPathResult.pruned;

            //
            const auto betapluscdStart =
                std::chrono::high_resolution_clock::now();

            BranchAndBound betapluscd;
            betapluscd.bound.kappa =
                l0l2::linearmodel::leastsquares::shrinkTotalCurvature(
                    cdEndpoint, shrink)
                    .array() +
                beta;

            const auto betapluscdResult = betapluscd.solve(mat, vect, options);

            const auto betapluscdStop =
                std::chrono::high_resolution_clock::now();

            const auto betapluscdDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    betapluscdStop - betapluscdStart) +
                dDurationUs;

            std::cout << "\n"
                      << "betapluscd" << "\n"
                      << obj(mat, vect, beta, delta,
                             betapluscdResult.solution.x)
                      << "\t" << l0(betapluscdResult.solution.x) << "\t"
                      << loss(mat, vect, betapluscdResult.solution.x) << "\t"
                      << betapluscdDurationUs.count() << "\t"
                      << betapluscdResult.solution.dualityGap << "\t"
                      << betapluscdResult.processed << "\t"
                      << betapluscdResult.generated << "\t"
                      << betapluscdResult.branched << "\t"
                      << betapluscdResult.pruned;

            //
            const auto betapluscdPathStart =
                std::chrono::high_resolution_clock::now();

            BranchAndBoundPath betapluscdPath;
            betapluscdPath.bound.model.kappa =
                l0l2::linearmodel::leastsquares::shrinkTotalCurvature(
                    cdEndpoint, shrink)
                    .array() +
                beta;

            const auto betapluscdPathResult =
                betapluscdPath.solve(mat, vect, options);

            const auto betapluscdPathStop =
                std::chrono::high_resolution_clock::now();

            const auto betapluscdPathDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    betapluscdPathStop - betapluscdPathStart) +
                dDurationUs;

            std::cout << "\n"
                      << "betapluscdPath" << "\n"
                      << obj(mat, vect, beta, delta,
                             betapluscdPathResult.solution.x)
                      << "\t" << l0(betapluscdPathResult.solution.x) << "\t"
                      << loss(mat, vect, betapluscdPathResult.solution.x)
                      << "\t" << betapluscdPathDurationUs.count() << "\t"
                      << betapluscdPathResult.solution.dualityGap << "\t"
                      << betapluscdPathResult.processed << "\t"
                      << betapluscdPathResult.generated << "\t"
                      << betapluscdPathResult.branched << "\t"
                      << betapluscdPathResult.pruned;

            //
            const auto cetaStart = std::chrono::high_resolution_clock::now();

            BranchAndBound ceta;
            ceta.bound.kappa =
                l0l2::linearmodel::leastsquares::shrinkTotalCurvature(
                    cetaEndpoint, shrink);

            const auto cetaResult = ceta.solve(mat, vect, options);

            const auto cetaStop = std::chrono::high_resolution_clock::now();

            const auto cetaDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    cetaStop - cetaStart) +
                etaDurationUs;

            std::cout << "\n"
                      << "ceta" << "\n"
                      << obj(mat, vect, beta, delta, cetaResult.solution.x)
                      << "\t" << l0(cetaResult.solution.x) << "\t"
                      << loss(mat, vect, cetaResult.solution.x) << "\t"
                      << cetaDurationUs.count() << "\t"
                      << cetaResult.solution.dualityGap << "\t"
                      << cetaResult.processed << "\t" << cetaResult.generated
                      << "\t" << cetaResult.branched << "\t"
                      << cetaResult.pruned;

            //
            const auto cetaPathStart =
                std::chrono::high_resolution_clock::now();

            BranchAndBoundPath cetaPath;
            cetaPath.bound.model.kappa =
                l0l2::linearmodel::leastsquares::shrinkTotalCurvature(
                    cetaEndpoint, shrink);

            const auto cetaPathResult = cetaPath.solve(mat, vect, options);

            const auto cetaPathStop = std::chrono::high_resolution_clock::now();

            const auto cetaPathDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    cetaPathStop - cetaPathStart) +
                etaDurationUs;

            std::cout << "\n"
                      << "cetaPath" << "\n"
                      << obj(mat, vect, beta, delta, cetaPathResult.solution.x)
                      << "\t" << l0(cetaPathResult.solution.x) << "\t"
                      << loss(mat, vect, cetaPathResult.solution.x) << "\t"
                      << cetaPathDurationUs.count() << "\t"
                      << cetaPathResult.solution.dualityGap << "\t"
                      << cetaPathResult.processed << "\t"
                      << cetaPathResult.generated << "\t"
                      << cetaPathResult.branched << "\t"
                      << cetaPathResult.pruned;

            std::cout << "\nRefined global----" << "\n";

            //
            const auto projectedUniformActiveBBStart =
                std::chrono::high_resolution_clock::now();

            BranchAndBound projectedUniformActiveBB;
            projectedUniformActiveBB.bound.refinement.family =
                projectedUniformActive;
            projectedUniformActiveBB.bound.refinement.shrinkFraction = 0.01;

            const auto projectedUniformActiveBBResult =
                projectedUniformActiveBB.solve(mat, vect, options);

            const auto projectedUniformActiveBBStop =
                std::chrono::high_resolution_clock::now();

            const auto projectedUniformActiveBBDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    projectedUniformActiveBBStop -
                    projectedUniformActiveBBStart);

            std::cout << "\n"
                      << "ProjectedUniformActiveBB" << "\n"
                      << obj(mat, vect, beta, delta,
                             projectedUniformActiveBBResult.solution.x)
                      << "\t" << l0(projectedUniformActiveBBResult.solution.x)
                      << "\t"
                      << loss(mat, vect,
                              projectedUniformActiveBBResult.solution.x)
                      << "\t" << projectedUniformActiveBBDurationUs.count()
                      << "\t"
                      << projectedUniformActiveBBResult.solution.dualityGap
                      << "\t" << projectedUniformActiveBBResult.processed
                      << "\t" << projectedUniformActiveBBResult.generated
                      << "\t" << projectedUniformActiveBBResult.branched << "\t"
                      << projectedUniformActiveBBResult.pruned;

            //
            const auto projectedUniformActiveBBPathStart =
                std::chrono::high_resolution_clock::now();

            BranchAndBoundPath projectedUniformActiveBBPath;
            projectedUniformActiveBBPath.bound.options.refinement.family =
                projectedUniformActive;
            projectedUniformActiveBBPath.bound.options.refinement
                .shrinkFraction = 0.01;

            const auto projectedUniformActiveBBPathResult =
                projectedUniformActiveBBPath.solve(mat, vect, options);

            const auto projectedUniformActiveBBPathStop =
                std::chrono::high_resolution_clock::now();

            const auto projectedUniformActiveBBPathDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    projectedUniformActiveBBPathStop -
                    projectedUniformActiveBBPathStart);

            std::cout << "\n"
                      << "ProjectedUniformActiveBBPath" << "\n"
                      << obj(mat, vect, beta, delta,
                             projectedUniformActiveBBPathResult.solution.x)
                      << "\t"
                      << l0(projectedUniformActiveBBPathResult.solution.x)
                      << "\t"
                      << loss(mat, vect,
                              projectedUniformActiveBBPathResult.solution.x)
                      << "\t" << projectedUniformActiveBBPathDurationUs.count()
                      << "\t"
                      << projectedUniformActiveBBPathResult.solution.dualityGap
                      << "\t" << projectedUniformActiveBBPathResult.processed
                      << "\t" << projectedUniformActiveBBPathResult.generated
                      << "\t" << projectedUniformActiveBBPathResult.branched
                      << "\t" << projectedUniformActiveBBPathResult.pruned;

            //
            const auto projectedMaximumBBStart =
                std::chrono::high_resolution_clock::now();

            BranchAndBound projectedMaximumBB;
            projectedMaximumBB.bound.refinement.family = projectedMaximum;
            projectedMaximumBB.bound.refinement.shrinkFraction = 0.01;

            const auto projectedMaximumBBResult =
                projectedMaximumBB.solve(mat, vect, options);

            const auto projectedMaximumBBStop =
                std::chrono::high_resolution_clock::now();

            const auto projectedMaximumBBDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    projectedMaximumBBStop - projectedMaximumBBStart);

            std::cout << "\n"
                      << "ProjectedMaximumBB" << "\n"
                      << obj(mat, vect, beta, delta,
                             projectedMaximumBBResult.solution.x)
                      << "\t" << l0(projectedMaximumBBResult.solution.x) << "\t"
                      << loss(mat, vect, projectedMaximumBBResult.solution.x)
                      << "\t" << projectedMaximumBBDurationUs.count() << "\t"
                      << projectedMaximumBBResult.solution.dualityGap << "\t"
                      << projectedMaximumBBResult.processed << "\t"
                      << projectedMaximumBBResult.generated << "\t"
                      << projectedMaximumBBResult.branched << "\t"
                      << projectedMaximumBBResult.pruned;

            //
            const auto projectedMaximumBBPathStart =
                std::chrono::high_resolution_clock::now();

            BranchAndBoundPath projectedMaximumBBPath;
            projectedMaximumBBPath.bound.options.refinement.family =
                projectedMaximum;
            projectedMaximumBBPath.bound.options.refinement.shrinkFraction =
                0.01;

            const auto projectedMaximumBBPathResult =
                projectedMaximumBBPath.solve(mat, vect, options);

            const auto projectedMaximumBBPathStop =
                std::chrono::high_resolution_clock::now();

            const auto projectedMaximumBBPathDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    projectedMaximumBBPathStop - projectedMaximumBBPathStart);

            std::cout << "\n"
                      << "ProjectedMaximumBBPath" << "\n"
                      << obj(mat, vect, beta, delta,
                             projectedMaximumBBPathResult.solution.x)
                      << "\t" << l0(projectedMaximumBBPathResult.solution.x)
                      << "\t"
                      << loss(mat, vect,
                              projectedMaximumBBPathResult.solution.x)
                      << "\t" << projectedMaximumBBPathDurationUs.count()
                      << "\t"
                      << projectedMaximumBBPathResult.solution.dualityGap
                      << "\t" << projectedMaximumBBPathResult.processed << "\t"
                      << projectedMaximumBBPathResult.generated << "\t"
                      << projectedMaximumBBPathResult.branched << "\t"
                      << projectedMaximumBBPathResult.pruned;

            //
            const auto ridgeMaximumBBStart =
                std::chrono::high_resolution_clock::now();

            BranchAndBound ridgeMaximumBB;
            ridgeMaximumBB.bound.refinement.family = ridgeMaximum;
            ridgeMaximumBB.bound.refinement.shrinkFraction = 0.01;

            const auto ridgeMaximumBBResult =
                ridgeMaximumBB.solve(mat, vect, options);

            const auto ridgeMaximumBBStop =
                std::chrono::high_resolution_clock::now();

            const auto ridgeMaximumBBDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    ridgeMaximumBBStop - ridgeMaximumBBStart);

            std::cout << "\n"
                      << "RidgeMaximumBB" << "\n"
                      << obj(mat, vect, beta, delta,
                             ridgeMaximumBBResult.solution.x)
                      << "\t" << l0(ridgeMaximumBBResult.solution.x) << "\t"
                      << loss(mat, vect, ridgeMaximumBBResult.solution.x)
                      << "\t" << ridgeMaximumBBDurationUs.count() << "\t"
                      << ridgeMaximumBBResult.solution.dualityGap << "\t"
                      << ridgeMaximumBBResult.processed << "\t"
                      << ridgeMaximumBBResult.generated << "\t"
                      << ridgeMaximumBBResult.branched << "\t"
                      << ridgeMaximumBBResult.pruned;

            //
            const auto ridgeMaximumBBPathStart =
                std::chrono::high_resolution_clock::now();

            BranchAndBoundPath ridgeMaximumBBPath;
            ridgeMaximumBBPath.bound.options.refinement.family = ridgeMaximum;
            ridgeMaximumBBPath.bound.options.refinement.shrinkFraction = 0.01;

            const auto ridgeMaximumBBPathResult =
                ridgeMaximumBBPath.solve(mat, vect, options);

            const auto ridgeMaximumBBPathStop =
                std::chrono::high_resolution_clock::now();

            const auto ridgeMaximumBBPathDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    ridgeMaximumBBPathStop - ridgeMaximumBBPathStart);

            std::cout << "\n"
                      << "RidgeMaximumBBPath" << "\n"
                      << obj(mat, vect, beta, delta,
                             ridgeMaximumBBPathResult.solution.x)
                      << "\t" << l0(ridgeMaximumBBPathResult.solution.x) << "\t"
                      << loss(mat, vect, ridgeMaximumBBPathResult.solution.x)
                      << "\t" << ridgeMaximumBBPathDurationUs.count() << "\t"
                      << ridgeMaximumBBPathResult.solution.dualityGap << "\t"
                      << ridgeMaximumBBPathResult.processed << "\t"
                      << ridgeMaximumBBPathResult.generated << "\t"
                      << ridgeMaximumBBPathResult.branched << "\t"
                      << ridgeMaximumBBPathResult.pruned;
        }
    }

    return EXIT_SUCCESS;
}
catch (const std::exception &error)
{
    std::cerr << "Error: branch-and-bound example failed: " << error.what()
              << '\n';
    return EXIT_FAILURE;
}
