#include <cmath>
#include <iostream>
#include <l0l2/leastsquares/gramfree.hpp>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;
void require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}
template <class S> void close(S a, S b, S tolerance, const char *message)
{
    require(std::abs(a - b) <= tolerance * (1 + std::abs(b)), message);
}
template <class S> void gramNorms()
{
    std::mt19937 generator(271127);
    std::normal_distribution<double> normal;
    const S tolerance = std::is_same_v<S, float> ? S(3e-6) : S(3e-14);
    for (const auto shape :
         {std::pair{1, 1}, std::pair{1, 71}, std::pair{79, 1}, std::pair{3, 71},
          std::pair{37, 71}, std::pair{67, 131}, std::pair{131, 67},
          std::pair{79, 5}, std::pair{79, 41}, std::pair{37, 37},
          std::pair{0, 4}})
    {
        Matrix<S> data(shape.first, shape.second);
        for (S &value : data.reshaped())
            value = S(normal(generator));
        if (data.rows() && data.cols() > 1)
            data.col(1) = data.col(0);
        const Matrix<S> gram = data.transpose() * data;
        close(detail::gramFrobeniusNorm(data), gram.norm(), tolerance,
              "blocked Gram norm differs from dense reference");
        data.setZero();
        require(detail::gramFrobeniusNorm(data) == S(0), "zero Gram norm");
    }
    Matrix<S> scaled = Matrix<S>::Identity(3, 3);
    scaled *= std::sqrt(std::numeric_limits<S>::max()) / S(4);
    const S expected = std::sqrt(S(3)) * scaled(0, 0) * scaled(0, 0);
    const S result = detail::gramFrobeniusNorm(scaled);
    require(std::isfinite(result), "Gram norm overflowed during accumulation");
    require(std::abs(result / expected - S(1)) < tolerance, "scaled Gram norm");
    // Independent reference: AA^T = columns * I. The feature Gram here would
    // require several gigabytes of unnecessary storage.
    Matrix<S> wide(2, 32768);
    wide.row(0).setOnes();
    for (Index j = 0; j < wide.cols(); ++j)
        wide(1, j) = j % 2 ? S(-1) : S(1);
    close(detail::gramFrobeniusNorm(wide), std::sqrt(S(2)) * S(wide.cols()),
          tolerance, "wide analytic Gram norm");
}

template <class S> void gramColumns()
{
    Matrix<S> data(4, 3);
    data << 1, 2, -1, 0, 3, 1, 2, 0, -2, 1, 1, 0;
    const Matrix<S> reference = data.transpose() * data;
    detail::GramColumns<S> cache;
    for (const std::vector<Index> indices :
         {std::vector<Index>{}, {0, 2}, {2, 0}, {2, 1}, {1}, {}, {0, 1, 2}})
    {
        const auto &products = cache.update(data, indices);
        require(products.rows() == data.cols() &&
                    products.cols() == Index(indices.size()),
                "Gram column dimensions");
        for (Index j = 0; j < products.cols(); ++j)
            require(products.col(j) == reference.col(indices[std::size_t(j)]),
                    "Gram column cache differs after active-set change");
    }
    cache = {};
    data *= S(2);
    require(cache.update(data, {0}).col(0) == S(4) * reference.col(0),
            "reset Gram cache retained previous design");
}

int main()
{
    try
    {
        gramNorms<float>();
        gramNorms<double>();
        gramColumns<float>();
        gramColumns<double>();
        std::cout
            << "Gram product and norm comparisons passed (float/double)\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
