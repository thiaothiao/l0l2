#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <ios>
#include <iostream>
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
    auto delta = static_cast<Scalar>(1900.0);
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

    using BranchAndBound = l0l2::linearmodel::leastsquares::BranchAndBound<
        Scalar, l0l2::linearmodel::leastsquares::BBStateCurvatureBound<Scalar>>;

    const auto withIntercept = false;

    std::cout << std::boolalpha;
    std::cout << "\nbeta: " << beta;
    std::cout << "\ndelta: " << delta;
    std::cout << "\nshrink: " << shrink;

    const std::streamsize streamSize = 6;

    const auto [mat, vect] = l0l2::linearmodel::diabetes<Scalar>();
    const auto n = mat.cols();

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

            const auto etaDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(etaStop -
                                                                      etaStart);

            l0l2::linearmodel::leastsquares::BBOptions<Scalar> options;
            options.beta = beta;
            options.delta = delta;
            options.withIntercept = withIntercept;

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
                      << "solver" << "\t"
                      << "obj" << "\t"
                      << "l2RegularizedLoss" << "\t"
                      << "loss" << "\t" << "microseconds" << "\t" << "gap";
            std::cout << "\n"
                      << "simplex" << "\t" << obj(simplexResult.solution.x)
                      << "\t" << l2RegularizedLoss(simplexResult.solution.x)
                      << "\t" << loss(simplexResult.solution.x) << "\t"
                      << simplexDurationUs.count() << "\t"
                      << simplexResult.solution.dualityGap << "\t"
                      << simplexResult.processed << "\t"
                      << simplexResult.generated << "\t"
                      << simplexResult.branched << "\t" << simplexResult.pruned;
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
            std::cout << "\n"
                      << "ceta" << "\t" << obj(cetaResult.solution.x) << "\t"
                      << l2RegularizedLoss(cetaResult.solution.x) << "\t"
                      << loss(cetaResult.solution.x) << "\t"
                      << cetaDurationUs.count() << "\t"
                      << cetaResult.solution.dualityGap << "\t"
                      << cetaResult.processed << "\t" << cetaResult.generated
                      << "\t" << cetaResult.branched << "\t"
                      << cetaResult.pruned;
            std::cout << "\nsolution\n";
            std::cout << l0l2::linearmodel::toString(simplexResult.solution,
                                                     streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(betapluscdResult.solution,
                                                     streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(cetaResult.solution,
                                                     streamSize)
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
