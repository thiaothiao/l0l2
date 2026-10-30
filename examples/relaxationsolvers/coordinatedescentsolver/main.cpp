#include <chrono>
#include <ios>
#include <iostream>

#include <string_view>

#include <../../simu.hpp>
#include <l0l2/core.hpp>
#include <l0l2/version.hpp>

int main()
{
    using Scalar = double;

    using BCRRegressor = l0l2::linearmodel::leastsquares::BCRRegressor<Scalar>;
    using BCRRegressorParam = BCRRegressor::Param;
    using Regressor =
        l0l2::linearmodel::leastsquares::WeightedBCRRegressor<double>;
    using Param = Regressor::Param;

    using Strategy = l0l2::linearmodel::leastsquares::Strategy;

    std::cout << "l0l2 library version " << l0l2::metadata::libVersion << "\n";

    const Scalar beta = static_cast<Scalar>(0.1);
    const auto delta = static_cast<Scalar>(1000.0);

    std::cout << "\nbeta: " << beta;
    std::cout << "\ndelta: " << delta;

    const std::streamsize streamSize = 6;

    const auto [mat, vect] = l0l2::linearmodel::diabetes<Scalar>();

    const Scalar tolerance = static_cast<Scalar>(1e-6);
    const unsigned int maximumNumberOfIterations = 100000U;

    const Scalar innerEpsilon = static_cast<Scalar>(1e-6);
    const unsigned int innerMaximumNumberOfIterations = 100000U;

    const auto obj = [&](const l0l2::Vector<double> &x) {
        return (mat * x - vect).squaredNorm() + beta * x.squaredNorm() +
               beta * delta * delta * (x.cwiseAbs().array() > 0.000001).count();
    };

    {
        const auto start = std::chrono::high_resolution_clock::now();

        const Strategy strategy = Strategy::SequentialFromZeroSolution;

        const auto withIntercept = false;

        BCRRegressorParam param{delta,         beta,
                                withIntercept, strategy,
                                tolerance,     maximumNumberOfIterations,
                                innerEpsilon,  innerMaximumNumberOfIterations};

        const auto solution = BCRRegressor{param}.fit(mat, vect);

        const auto stop = std::chrono::high_resolution_clock::now();

        const auto durationUs =
            std::chrono::duration_cast<std::chrono::microseconds>(stop - start);
        std::cout << "\n\njob done in " << durationUs.count()
                  << " microseconds!\n\n";
        std::cout << "\nsolution\n"
                  << l0l2::linearmodel::toString(solution, streamSize) << "\n";

        std::cout << "obj: " << obj(solution.x) << "\n";
    }

    {
        const Strategy strategy = Strategy::SequentialFromZeroSolution;

        const auto withIntercept = false;
        const auto n = mat.cols();
        const double ratio = 1.0 / n;
        const l0l2::Vector<double> weights =
            l0l2::Vector<double>::Constant(n, ratio);
        Param param(weights, delta, beta, withIntercept, strategy, 1e-11,
                    100000, 1e-12);
        const auto solution = Regressor(param).fit(mat, vect);
        std::cout << "\nsolution WEIGHTED\n"
                  << l0l2::linearmodel::toString(solution, streamSize) << "\n";

        std::cout << "obj: " << obj(solution.x) << "\n";
    }

    {
        const auto start = std::chrono::high_resolution_clock::now();

        const Strategy strategy = Strategy::SequentialFromL2Solution;

        const auto withIntercept = false;

        BCRRegressorParam param{delta,         beta,
                                withIntercept, strategy,
                                tolerance,     maximumNumberOfIterations,
                                innerEpsilon,  innerMaximumNumberOfIterations};

        const auto solution = BCRRegressor{param}.fit(mat, vect);

        const auto stop = std::chrono::high_resolution_clock::now();

        const auto durationUs =
            std::chrono::duration_cast<std::chrono::microseconds>(stop - start);
        std::cout << "\n\njob done in " << durationUs.count()
                  << " microseconds!\n\n";
        std::cout << "\nsolution\n"
                  << l0l2::linearmodel::toString(solution, streamSize) << "\n";
    }

    {
        const auto start = std::chrono::high_resolution_clock::now();

        const Strategy strategy = Strategy::Parallel;

        const auto withIntercept = false;

        BCRRegressorParam param{delta,         beta,
                                withIntercept, strategy,
                                tolerance,     maximumNumberOfIterations,
                                innerEpsilon,  innerMaximumNumberOfIterations};

        const auto solution = BCRRegressor{param}.fit(mat, vect);

        const auto stop = std::chrono::high_resolution_clock::now();

        const auto durationUs =
            std::chrono::duration_cast<std::chrono::microseconds>(stop - start);
        std::cout << "\n\njob done in " << durationUs.count()
                  << " microseconds!\n\n";
        std::cout << "\nsolution\n"
                  << l0l2::linearmodel::toString(solution, streamSize) << "\n";
    }

    {
        const auto start = std::chrono::high_resolution_clock::now();

        const Strategy strategy = Strategy::SequentialFromZeroSolution;

        const auto withIntercept = true;

        BCRRegressorParam param{delta,         beta,
                                withIntercept, strategy,
                                tolerance,     maximumNumberOfIterations,
                                innerEpsilon,  innerMaximumNumberOfIterations};

        const auto solution = BCRRegressor{param}.fit(mat, vect);

        const auto stop = std::chrono::high_resolution_clock::now();

        const auto durationUs =
            std::chrono::duration_cast<std::chrono::microseconds>(stop - start);
        std::cout << "\n\njob done in " << durationUs.count()
                  << " microseconds!\n\n";
        std::cout << "\nsolution\n"
                  << l0l2::linearmodel::toString(solution, streamSize) << "\n";
    }

    {
        const auto start = std::chrono::high_resolution_clock::now();

        const Strategy strategy = Strategy::SequentialFromL2Solution;

        const auto withIntercept = true;

        BCRRegressorParam param{delta,         beta,
                                withIntercept, strategy,
                                tolerance,     maximumNumberOfIterations,
                                innerEpsilon,  innerMaximumNumberOfIterations};

        const auto solution = BCRRegressor{param}.fit(mat, vect);

        const auto stop = std::chrono::high_resolution_clock::now();

        const auto durationUs =
            std::chrono::duration_cast<std::chrono::microseconds>(stop - start);
        std::cout << "\n\njob done in " << durationUs.count()
                  << " microseconds!\n\n";
        std::cout << "\nsolution\n"
                  << l0l2::linearmodel::toString(solution, streamSize) << "\n";
    }

    {
        const auto start = std::chrono::high_resolution_clock::now();

        const Strategy strategy = Strategy::Parallel;

        const auto withIntercept = true;

        BCRRegressorParam param{delta,         beta,
                                withIntercept, strategy,
                                tolerance,     maximumNumberOfIterations,
                                innerEpsilon,  innerMaximumNumberOfIterations};

        const auto solution = BCRRegressor{param}.fit(mat, vect);

        const auto stop = std::chrono::high_resolution_clock::now();

        const auto durationUs =
            std::chrono::duration_cast<std::chrono::microseconds>(stop - start);
        std::cout << "\n\njob done in " << durationUs.count()
                  << " microseconds!\n\n";
        std::cout << "\nsolution\n"
                  << l0l2::linearmodel::toString(solution, streamSize) << "\n";
    }

    return 0;
}
