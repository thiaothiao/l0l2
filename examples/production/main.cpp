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

    using BCRCCD = l0l2::linearmodel::leastsquares::DirectQWeightedBCRRegressor<
        Scalar>; // l0l2::linearmodel::leastsquares::BCRRegressor<Scalar>;
    using BCRCCDParam = BCRCCD::Param;

    using BCRPath = l0l2::linearmodel::leastsquares::BCRNEW<Scalar>;
    using BCRPathParam = BCRPath::Param;

    using BranchAndBound = l0l2::linearmodel::leastsquares::BranchAndBound<
        Scalar, l0l2::linearmodel::leastsquares::BBStateCurvatureBound<Scalar>>;

    using BranchAndBoundPath = l0l2::linearmodel::leastsquares::BranchAndBound<
        Scalar,
        l0l2::linearmodel::leastsquares::BBPartitionPathBound<
            Scalar, l0l2::linearmodel::leastsquares::OTRKappaModel<Scalar>>>;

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

    const auto [matt, vectt] = l0l2::linearmodel::diabetes<Scalar>();
    const auto n = matt.cols();
    const l0l2::Index m = n / 2;
    l0l2::Matrix<Scalar> mat = matt.block(0, 0, m, n);
    l0l2::Vector<Scalar> vect = vectt.head(m);

    /***************************************
    std::mt19937 rng(184);
    std::normal_distribution<double> normal;
    l0l2::Matrix<Scalar> mat;
    l0l2::Vector<Scalar> vect;
    l0l2::Vector<Scalar> sol;
    const l0l2::Index n = 50;
    const l0l2::Index m = 20;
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
    sol.tail(n - m + 5).setZero();
    vect = mat * sol;
    std::cout << "Possible true solution\n" << sol.transpose() << "\n";
    ***************************************/

    const Scalar tolerance = static_cast<Scalar>(1e-6);
    const unsigned int maximumNumberOfIterations = 100000U;

    const Scalar innerEpsilon = static_cast<Scalar>(1e-6);
    const unsigned int innerMaximumNumberOfIterations = 100000U;

    const auto loss = [&](const l0l2::Vector<Scalar> &x) {
        return (mat * x - vect).squaredNorm();
    };
    const auto l2RegularizedLoss = [&](const l0l2::Vector<Scalar> &x) {
        return loss(x) + beta * x.squaredNorm();
    };
    const auto obj = [&](const l0l2::Vector<Scalar> &x) {
        return l2RegularizedLoss(x) +
               beta * delta * delta * (x.cwiseAbs().array() > 0.000001).count();
    };

    const auto objective = [&](const l0l2::Vector<Scalar> &x) {
        double primal = loss(x);
        const double rho = beta * delta * delta;
        for (double xi : x)
            primal += std::abs(xi) <= delta ? 2 * beta * delta * std::abs(xi)
                                            : beta * xi * xi + rho;

        return primal;
    };

    {
        const Strategy strategy = Strategy::SequentialFromZeroSolution;

        {

            std::cout << "\n"
                      << "solver" << "\t"
                      << "obj" << "\t"
                      << "l2RegularizedLoss" << "\t"
                      << "loss" << "\t" << "microseconds" << "\t" << "gap";

            std::cout << "\nUnweighted----" << "\n";
            //
            const auto bCRCCDStart = std::chrono::high_resolution_clock::now();

            /*BCRCCDParam bCRCCDParam{
                delta,         beta,
                withIntercept, strategy,
                tolerance,     maximumNumberOfIterations,
                innerEpsilon,  innerMaximumNumberOfIterations};*/

            BCRCCDParam bCRCCDParam;
            bCRCCDParam.q = l0l2::Vector<Scalar>::Zero(n);
            bCRCCDParam.beta = beta;
            bCRCCDParam.delta = delta;
            bCRCCDParam.withIntercept = withIntercept;
            bCRCCDParam.strategy = strategy;
            bCRCCDParam.absoluteTolerance = bCRCCDParam.relativeTolerance =
                tolerance;
            bCRCCDParam.avoidGram = true;
            bCRCCDParam.maximumSweeps = 10 * maximumNumberOfIterations;

            const auto bCRCCDSolution = BCRCCD{bCRCCDParam}.fit(mat, vect);

            const auto bCRCCDStop = std::chrono::high_resolution_clock::now();

            const auto bCRCCDDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    bCRCCDStop - bCRCCDStart);

            std::cout << "\n"
                      << "BCRCCD" << "\t" << objective(bCRCCDSolution.x) << "\t"
                      << l2RegularizedLoss(bCRCCDSolution.x) << "\t"
                      << loss(bCRCCDSolution.x) << "\t"
                      << bCRCCDDurationUs.count() << "\t"
                      << bCRCCDSolution.dualityGap;

            //
            const auto bCRPathStart = std::chrono::high_resolution_clock::now();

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

            const auto bCRPathSolver = BCRPath{bCRPathParam};
            const auto bCRPathResult = bCRPathSolver.fit(mat, vect);
            const auto bCRPathSolution = bCRPathResult.solution;

            const auto bCRPathStop = std::chrono::high_resolution_clock::now();

            const auto bCRPathDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    bCRPathStop - bCRPathStart);

            std::cout << "\n"
                      << "BCRPath" << "\t" << objective(bCRPathSolution.x)
                      << "\t" << l2RegularizedLoss(bCRPathSolution.x) << "\t"
                      << loss(bCRPathSolution.x) << "\t"
                      << bCRPathDurationUs.count() << "\t"
                      << bCRPathSolution.dualityGap;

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

            std::cout << "\nUnRefined----" << "\n";

            const auto etaDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(etaStop -
                                                                      etaStart);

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

            const Scalar ratio = static_cast<Scalar>(1) / n;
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
                      << "simplex" << "\t" << obj(simplexResult.solution.x)
                      << "\t" << l2RegularizedLoss(simplexResult.solution.x)
                      << "\t" << loss(simplexResult.solution.x) << "\t"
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
                      << "simplexpath" << "\t"
                      << obj(simplexPathResult.solution.x) << "\t"
                      << l2RegularizedLoss(simplexPathResult.solution.x) << "\t"
                      << loss(simplexPathResult.solution.x) << "\t"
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
                      << "betapluscd" << "\t"
                      << obj(betapluscdResult.solution.x) << "\t"
                      << l2RegularizedLoss(betapluscdResult.solution.x) << "\t"
                      << loss(betapluscdResult.solution.x) << "\t"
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
                      << "betapluscdPath" << "\t"
                      << obj(betapluscdPathResult.solution.x) << "\t"
                      << l2RegularizedLoss(betapluscdPathResult.solution.x)
                      << "\t" << loss(betapluscdPathResult.solution.x) << "\t"
                      << betapluscdPathDurationUs.count() << "\t"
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
                      << "ceta" << "\t" << obj(cetaResult.solution.x) << "\t"
                      << l2RegularizedLoss(cetaResult.solution.x) << "\t"
                      << loss(cetaResult.solution.x) << "\t"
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
                      << "cetaPath" << "\t" << obj(cetaPathResult.solution.x)
                      << "\t" << l2RegularizedLoss(cetaPathResult.solution.x)
                      << "\t" << loss(cetaPathResult.solution.x) << "\t"
                      << cetaPathDurationUs.count() << "\t"
                      << cetaPathResult.solution.dualityGap << "\t"
                      << cetaPathResult.processed << "\t"
                      << cetaPathResult.generated << "\t"
                      << cetaPathResult.branched << "\t"
                      << cetaPathResult.pruned;

            std::cout << "\nRefined----" << "\n";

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
                      << "ProjectedUniformActiveBB" << "\t"
                      << obj(projectedUniformActiveBBResult.solution.x) << "\t"
                      << l2RegularizedLoss(
                             projectedUniformActiveBBResult.solution.x)
                      << "\t" << loss(projectedUniformActiveBBResult.solution.x)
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
                      << "ProjectedUniformActiveBBPath" << "\t"
                      << obj(projectedUniformActiveBBPathResult.solution.x)
                      << "\t"
                      << l2RegularizedLoss(
                             projectedUniformActiveBBPathResult.solution.x)
                      << "\t"
                      << loss(projectedUniformActiveBBPathResult.solution.x)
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
                      << "ProjectedMaximumBB" << "\t"
                      << obj(projectedMaximumBBResult.solution.x) << "\t"
                      << l2RegularizedLoss(projectedMaximumBBResult.solution.x)
                      << "\t" << loss(projectedMaximumBBResult.solution.x)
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
                      << "ProjectedMaximumBBPath" << "\t"
                      << obj(projectedMaximumBBPathResult.solution.x) << "\t"
                      << l2RegularizedLoss(
                             projectedMaximumBBPathResult.solution.x)
                      << "\t" << loss(projectedMaximumBBPathResult.solution.x)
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
                      << "RidgeMaximumBB" << "\t"
                      << obj(ridgeMaximumBBResult.solution.x) << "\t"
                      << l2RegularizedLoss(ridgeMaximumBBResult.solution.x)
                      << "\t" << loss(ridgeMaximumBBResult.solution.x) << "\t"
                      << ridgeMaximumBBDurationUs.count() << "\t"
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
                      << "RidgeMaximumBBPath" << "\t"
                      << obj(ridgeMaximumBBPathResult.solution.x) << "\t"
                      << l2RegularizedLoss(ridgeMaximumBBPathResult.solution.x)
                      << "\t" << loss(ridgeMaximumBBPathResult.solution.x)
                      << "\t" << ridgeMaximumBBPathDurationUs.count() << "\t"
                      << ridgeMaximumBBPathResult.solution.dualityGap << "\t"
                      << ridgeMaximumBBPathResult.processed << "\t"
                      << ridgeMaximumBBPathResult.generated << "\t"
                      << ridgeMaximumBBPathResult.branched << "\t"
                      << ridgeMaximumBBPathResult.pruned;

            std::cout << "\nsolutions\n";
            std::cout << "============ unweighted ============\n";
            std::cout << l0l2::linearmodel::toString(bCRCCDSolution, streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(bCRPathSolution,
                                                     streamSize)
                      << "\n";

            std::cout << "=========== branch and bound =============\n";
            std::cout << l0l2::linearmodel::toString(simplexResult.solution,
                                                     streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(simplexPathResult.solution,
                                                     streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(betapluscdResult.solution,
                                                     streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(
                             betapluscdPathResult.solution, streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(cetaResult.solution,
                                                     streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(cetaPathResult.solution,
                                                     streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(
                             projectedUniformActiveBBResult.solution,
                             streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(
                             projectedUniformActiveBBPathResult.solution,
                             streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(
                             projectedMaximumBBResult.solution, streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(
                             projectedMaximumBBPathResult.solution, streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(
                             ridgeMaximumBBResult.solution, streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(
                             ridgeMaximumBBPathResult.solution, streamSize)
                      << "\n";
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
