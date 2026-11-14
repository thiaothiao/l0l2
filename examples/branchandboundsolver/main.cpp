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

#include <../../tests/radial_reference.hpp>
#include <../simu.hpp>
#include <l0l2/core.hpp>
#include <l0l2/version.hpp>

int main(int argc, char *argv[])
try
{
    using Scalar = double;
    auto beta = static_cast<Scalar>(0.001);
    auto delta = static_cast<Scalar>(1900.0);

    const auto usage = [&](std::ostream &stream) {
        stream << "Usage: " << (argc > 0 ? argv[0] : "main.exe")
               << " [beta] [delta]\n"
                  "  beta:  finite positive number (default: 0.001)\n"
                  "  delta: finite nonnegative number (default: 1900)\n";
    };
    if (argc == 2 && (std::string_view(argv[1]) == "--help" ||
                      std::string_view(argv[1]) == "-h"))
    {
        usage(std::cout);
        return EXIT_SUCCESS;
    }
    if (argc > 3)
    {
        std::cerr << "Error: expected at most two arguments.\n";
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
    using SimpleBranchAndBound =
        l0l2::linearmodel::leastsquares::SimpleBranchAndBound<Scalar>;
    using SimpleBranchAndBoundParam = SimpleBranchAndBound::BBParam;
    using BranchAndBound =
        l0l2::linearmodel::leastsquares::BranchAndBound<Scalar>;
    using BranchAndBCRBound = l0l2::linearmodel::leastsquares::BranchAndBound<
        Scalar, l0l2::linearmodel::leastsquares::BBStateBCRBound<Scalar>>;
    using BranchAndCurvatureBound =
        l0l2::linearmodel::leastsquares::BranchAndBound<
            Scalar,
            l0l2::linearmodel::leastsquares::BBStateCurvatureBound<Scalar>>;
    using BranchAndReducedFixedCurvatureBound =
        l0l2::linearmodel::leastsquares::BranchAndBound<
            Scalar,
            l0l2::linearmodel::leastsquares::BBReducedBound<
                Scalar,
                l0l2::linearmodel::leastsquares::BBFixedQCurvature<Scalar>>>;

    using BCRRegressor = l0l2::linearmodel::leastsquares::BCRRegressor<Scalar>;
    using BCRRegressorParam = BCRRegressor::Param;
    using WBCRRegressor =
        l0l2::linearmodel::leastsquares::WeightedBCRRegressor<Scalar>;
    using WBCRRegressorParam = WBCRRegressor::Param;
    using QBCRRegressor =
        l0l2::linearmodel::leastsquares::DirectQWeightedBCRRegressor<Scalar>;
    using QBCRRegressorParam = QBCRRegressor::Param;

    const auto withIntercept = false;

    std::cout << std::boolalpha;
    std::cout << "\nbeta: " << beta;
    std::cout << "\ndelta: " << delta;

    const std::streamsize streamSize = 6;

    const auto [mat, vect] = l0l2::linearmodel::diabetes<Scalar>();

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

    {
        const Strategy strategy = Strategy::SequentialFromZeroSolution;

        {
            const auto start = std::chrono::high_resolution_clock::now();

            BCRRegressorParam param{
                delta,         beta,
                withIntercept, strategy,
                tolerance,     maximumNumberOfIterations,
                innerEpsilon,  innerMaximumNumberOfIterations};

            const auto solution = BCRRegressor{param}.fit(mat, vect);

            const auto stop = std::chrono::high_resolution_clock::now();

            const auto durationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(stop -
                                                                      start);

            const auto wStart = std::chrono::high_resolution_clock::now();

            const auto n = mat.cols();
            const Scalar ratio = static_cast<Scalar>(1) / n;
            const l0l2::Vector<Scalar> weights =
                l0l2::Vector<Scalar>::Constant(n, ratio);
            WBCRRegressorParam wParam(weights, delta, beta, withIntercept,
                                      strategy, static_cast<Scalar>(1e-11),
                                      100000, static_cast<Scalar>(1e-12));
            const auto wSolution = WBCRRegressor(wParam).fit(mat, vect);

            const auto wStop = std::chrono::high_resolution_clock::now();

            const auto wDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(wStop -
                                                                      wStart);

            const auto qStart = std::chrono::high_resolution_clock::now();

            l0l2::Vector<Scalar> q(n);
            l0l2::Vector<Scalar> d(n);

            {
                if (mat.cols() != wParam.weights.size() || !mat.rows() ||
                    !mat.allFinite())
                    throw std::invalid_argument("invalid weighted BCR design");
                l0l2::Matrix<Scalar> centered;
                if (wParam.hasIntercept)
                    centered = mat.rowwise() - mat.colwise().mean();
                const l0l2::Matrix<Scalar> &a =
                    param.hasIntercept ? centered : mat;

                const Scalar rankTolerance =
                    static_cast<Scalar>(10) *
                    std::numeric_limits<Scalar>::epsilon() *
                    static_cast<Scalar>(std::max(a.rows(), a.cols()));
                l0l2::Matrix<Scalar> others(a.rows(), n - 1);
                l0l2::Vector<Scalar> residual(a.rows()),
                    projectionCoefficients(n - 1);
                Eigen::ColPivHouseholderQR<l0l2::Matrix<Scalar>> qr;
                for (l0l2::Index j = 0; j < n; ++j)
                {
                    residual = a.col(j);
                    if (n > 1 && wParam.weights[j] > static_cast<Scalar>(0))
                    {
                        if (j)
                            others.leftCols(j) = a.leftCols(j);
                        if (j + 1 < n)
                            others.rightCols(n - j - 1) =
                                a.rightCols(n - j - 1);
                        qr.compute(others);
                        qr.setThreshold(rankTolerance);
                        projectionCoefficients = qr.solve(a.col(j));
                        residual.noalias() -= others * projectionCoefficients;
                    }
                    const Scalar z = a.col(j).squaredNorm();
                    d[j] = residual.squaredNorm();
                    if (std::sqrt(d[j]) <= rankTolerance * std::sqrt(z))
                        d[j] = static_cast<Scalar>(0);
                    d[j] = std::clamp(d[j], Scalar(0), z);
                    q[j] = wParam.weights[j] * d[j];
                }
            }

            const auto bound = radial_test::radialBound(mat, d);
            const auto c = static_cast<Scalar>(.99) * bound.cMax;

            QBCRRegressorParam qParam;
            qParam.q = q;
            qParam.delta = delta;
            qParam.beta = beta;
            qParam.absoluteTolerance = static_cast<Scalar>(1e-12);
            qParam.relativeTolerance = static_cast<Scalar>(1e-12);
            qParam.strategy = strategy;

            const auto qSolution = QBCRRegressor(qParam).fit(mat, vect);
            // QBCRRegressor(qParam).solve(mat, vect)
            // require(qSolution.status == QBCRRegressor::Status::Converged,
            //         "direct-q CCD failed KKT convergence");

            const auto qStop = std::chrono::high_resolution_clock::now();

            const auto qDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(qStop -
                                                                      qStart);

            // std::cout << "\n" << qParam.q.transpose() << "\n";
            const auto qC = c * d;
            const auto qCStart = std::chrono::high_resolution_clock::now();

            auto qParamC = qParam;
            qParamC.q = qC;

            const auto qCSolution = QBCRRegressor(qParamC).fit(mat, vect);
            // QBCRRegressor(qParam).solve(mat, vect)
            // require(qSolution.status == QBCRRegressor::Status::Converged,
            //         "direct-q CCD failed KKT convergence");

            const auto qCStop = std::chrono::high_resolution_clock::now();

            const auto qCDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(qCStop -
                                                                      qCStart);

            const auto bbStart = std::chrono::high_resolution_clock::now();

            SimpleBranchAndBound::RegressorParam regressorParam{
                delta,         beta,
                withIntercept, strategy,
                tolerance,     maximumNumberOfIterations,
                innerEpsilon,  innerMaximumNumberOfIterations};

            Scalar globalGapEpsilon = static_cast<Scalar>(1e-8);
            Scalar localGapEpsilon = static_cast<Scalar>(1e-8);
            unsigned int maximumNumberOfBranchAndBoundIterations = 1000000U;

            SimpleBranchAndBoundParam bbParam{
                regressorParam, globalGapEpsilon, localGapEpsilon,
                maximumNumberOfBranchAndBoundIterations};

            auto branchAndBound = SimpleBranchAndBound{bbParam};

            const auto bbSolution = branchAndBound.fit(mat, vect);

            const auto bbStop = std::chrono::high_resolution_clock::now();

            const auto bbDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(bbStop -
                                                                      bbStart);

            const auto bandbStart = std::chrono::high_resolution_clock::now();

            l0l2::linearmodel::leastsquares::BBOptions<Scalar> options;
            options.beta = beta;
            options.delta = delta;
            options.withIntercept = withIntercept;
            const auto bandbResult = BranchAndBound{}.solve(mat, vect, options);

            const auto bandbStop = std::chrono::high_resolution_clock::now();

            const auto bandbDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    bandbStop - bandbStart);

            const auto bandbcrbStart =
                std::chrono::high_resolution_clock::now();

            const auto bandbcrbResult =
                BranchAndBCRBound{}.solve(mat, vect, options);

            const auto bandbcrbStop = std::chrono::high_resolution_clock::now();

            const auto bandbcrbDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    bandbcrbStop - bandbcrbStart);

            const auto bandCurvaturebStart =
                std::chrono::high_resolution_clock::now();

            const auto bandCurvaturebResult =
                BranchAndCurvatureBound{}.solve(mat, vect, options);

            const auto bandCurvaturebStop =
                std::chrono::high_resolution_clock::now();

            const auto bandCurvaturebDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    bandCurvaturebStop - bandCurvaturebStart);

            const auto bandReducedFixedCurvaturebStart =
                std::chrono::high_resolution_clock::now();

            BranchAndReducedFixedCurvatureBound weighted;
            weighted.bound.curvature.q = q;

            const auto bandReducedFixedCurvaturebResult =
                weighted.solve(mat, vect, options);

            const auto bandReducedFixedCurvaturebStop =
                std::chrono::high_resolution_clock::now();

            const auto bandReducedFixedCurvaturebDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    bandReducedFixedCurvaturebStop -
                    bandReducedFixedCurvaturebStart);

            const auto bandReducedFixedCurvaturebCStart =
                std::chrono::high_resolution_clock::now();

            BranchAndReducedFixedCurvatureBound weightedC;
            weightedC.bound.curvature.q = qC;

            const auto bandReducedFixedCurvaturebCResult =
                weightedC.solve(mat, vect, options);

            const auto bandReducedFixedCurvaturebCStop =
                std::chrono::high_resolution_clock::now();

            const auto bandReducedFixedCurvaturebCDurationUs =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    bandReducedFixedCurvaturebCStop -
                    bandReducedFixedCurvaturebCStart);

            std::cout << "\n"
                      << "solver" << "\t"
                      << "obj" << "\t"
                      << "l2RegularizedLoss" << "\t"
                      << "loss" << "\t" << "microseconds" << "\t" << "gap";
            std::cout << "\n"
                      << "BCRRegressor" << "\t" << obj(solution.x) << "\t"
                      << l2RegularizedLoss(solution.x) << "\t"
                      << loss(solution.x) << "\t" << durationUs.count() << "\t"
                      << solution.dualityGap;
            std::cout << "\n"
                      << "WBCRRegressor" << "\t" << obj(wSolution.x) << "\t"
                      << l2RegularizedLoss(wSolution.x) << "\t"
                      << loss(wSolution.x) << "\t" << wDurationUs.count()
                      << "\t" << wSolution.dualityGap;
            std::cout << "\n"
                      << "QBCRRegressor" << "\t" << obj(qSolution.x) << "\t"
                      << l2RegularizedLoss(qSolution.x) << "\t"
                      << loss(qSolution.x) << "\t" << qDurationUs.count()
                      << "\t" << qSolution.dualityGap;
            std::cout << "\n"
                      << "QCBCRRegressor" << "\t" << obj(qCSolution.x) << "\t"
                      << l2RegularizedLoss(qCSolution.x) << "\t"
                      << loss(qCSolution.x) << "\t" << qCDurationUs.count()
                      << "\t" << qCSolution.dualityGap;
            std::cout << "\n"
                      << "SimpleBranchAndBound" << "\t" << obj(bbSolution.x)
                      << "\t" << l2RegularizedLoss(bbSolution.x) << "\t"
                      << loss(bbSolution.x) << "\t" << bbDurationUs.count()
                      << "\t" << bbSolution.dualityGap;
            std::cout << "\n"
                      << "BranchAndBound" << "\t" << obj(bandbResult.solution.x)
                      << "\t" << l2RegularizedLoss(bandbResult.solution.x)
                      << "\t" << loss(bandbResult.solution.x) << "\t"
                      << bandbDurationUs.count() << "\t"
                      << bandbResult.solution.dualityGap << "\t"
                      << bandbResult.processed << "\t" << bandbResult.generated
                      << "\t" << bandbResult.branched << "\t"
                      << bandbResult.pruned;
            std::cout << "\n"
                      << "BranchAndBCRBound" << "\t"
                      << obj(bandbcrbResult.solution.x) << "\t"
                      << l2RegularizedLoss(bandbcrbResult.solution.x) << "\t"
                      << loss(bandbcrbResult.solution.x) << "\t"
                      << bandbcrbDurationUs.count() << "\t"
                      << bandbcrbResult.solution.dualityGap << "\t"
                      << bandbcrbResult.processed << "\t"
                      << bandbcrbResult.generated << "\t"
                      << bandbcrbResult.branched << "\t"
                      << bandbcrbResult.pruned;
            std::cout << "\n"
                      << "BranchAndCurvatureBound" << "\t"
                      << obj(bandCurvaturebResult.solution.x) << "\t"
                      << l2RegularizedLoss(bandCurvaturebResult.solution.x)
                      << "\t" << loss(bandCurvaturebResult.solution.x) << "\t"
                      << bandCurvaturebDurationUs.count() << "\t"
                      << bandCurvaturebResult.solution.dualityGap << "\t"
                      << bandCurvaturebResult.processed << "\t"
                      << bandCurvaturebResult.generated << "\t"
                      << bandCurvaturebResult.branched << "\t"
                      << bandCurvaturebResult.pruned;
            std::cout << "\n"
                      << "BranchAndReducedFixedCurvatureBound" << "\t"
                      << obj(bandReducedFixedCurvaturebResult.solution.x)
                      << "\t"
                      << l2RegularizedLoss(
                             bandReducedFixedCurvaturebResult.solution.x)
                      << "\t"
                      << loss(bandReducedFixedCurvaturebResult.solution.x)
                      << "\t" << bandReducedFixedCurvaturebDurationUs.count()
                      << "\t"
                      << bandReducedFixedCurvaturebResult.solution.dualityGap
                      << "\t" << bandReducedFixedCurvaturebResult.processed
                      << "\t" << bandReducedFixedCurvaturebResult.generated
                      << "\t" << bandReducedFixedCurvaturebResult.branched
                      << "\t" << bandReducedFixedCurvaturebResult.pruned;
            std::cout << "\n"
                      << "BranchAndReducedFixedCurvatureBoundC" << "\t"
                      << obj(bandReducedFixedCurvaturebCResult.solution.x)
                      << "\t"
                      << l2RegularizedLoss(
                             bandReducedFixedCurvaturebCResult.solution.x)
                      << "\t"
                      << loss(bandReducedFixedCurvaturebCResult.solution.x)
                      << "\t" << bandReducedFixedCurvaturebCDurationUs.count()
                      << "\t"
                      << bandReducedFixedCurvaturebCResult.solution.dualityGap
                      << "\t" << bandReducedFixedCurvaturebCResult.processed
                      << "\t" << bandReducedFixedCurvaturebCResult.generated
                      << "\t" << bandReducedFixedCurvaturebCResult.branched
                      << "\t" << bandReducedFixedCurvaturebCResult.pruned;

            std::cout << "\nsolution\n";
            std::cout << l0l2::linearmodel::toString(solution, streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(wSolution, streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(qSolution, streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(qCSolution, streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(bbSolution, streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(bandbResult.solution,
                                                     streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(bandbcrbResult.solution,
                                                     streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(
                             bandCurvaturebResult.solution, streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(
                             bandReducedFixedCurvaturebResult.solution,
                             streamSize)
                      << "\n";
            std::cout << l0l2::linearmodel::toString(
                             bandReducedFixedCurvaturebCResult.solution,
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
