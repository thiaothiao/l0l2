#include <l0l2/leastsquares/curvaturegeometry.hpp>
#include <l0l2/leastsquares/cycliccoordinatedescent/weightedbcr.hpp>

#include <iostream>
#include <random>
#include <vector>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;

void require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

template <class F> void rejects(F &&operation)
{
    bool rejected = false;
    try
    {
        operation();
    }
    catch (const std::exception &)
    {
        rejected = true;
    }
    require(rejected, "invalid curvature geometry input was accepted");
}

template <class S>
void close(const Vector<S> &actual,
           const std::type_identity_t<Vector<S>> &expected)
{
    const S tolerance = S(512) * std::numeric_limits<S>::epsilon();
    if (actual.size() != expected.size() || !actual.allFinite() ||
        (actual - expected).norm() >
            tolerance * std::max(S(1), expected.norm()))
    {
        std::cerr << "actual: " << actual.transpose()
                  << "\nexpected: " << expected.transpose() << '\n';
        throw std::runtime_error(
            "curvature geometry disagrees with independent reference");
    }
}

// Independent SVD projections and augmented ridge least-squares fits. Neither
// reference forms a Gram matrix or calls the production helpers.
template <class S> void fixture(const Matrix<S> &input, bool intercept)
{
    Matrix<S> data = input;
    if (intercept)
        data.rowwise() -= data.colwise().mean().eval();
    const Index n = data.cols();
    const S beta = S(.7);
    Vector<S> expectedD(n), expectedEta(n);
    Matrix<S> others(data.rows(), n - 1);
    for (Index j = 0; j < n; ++j)
    {
        if (j)
            others.leftCols(j) = data.leftCols(j);
        if (j + 1 < n)
            others.rightCols(n - j - 1) = data.rightCols(n - j - 1);
        Vector<S> residual = data.col(j);
        if (n > 1)
        {
            Eigen::JacobiSVD<Matrix<S>> svd(others, Eigen::ComputeThinU |
                                                        Eigen::ComputeThinV);
            svd.setThreshold(S(10) * std::numeric_limits<S>::epsilon() *
                             S(std::max(data.rows(), n)));
            residual.noalias() -= others * svd.solve(data.col(j));
        }
        expectedD[j] = residual.squaredNorm();
        if (residual.norm() <= S(10) * std::numeric_limits<S>::epsilon() *
                                   S(std::max(data.rows(), n)) *
                                   data.col(j).norm())
            expectedD[j] = S(0);

        expectedEta[j] = beta + data.col(j).squaredNorm();
        if (n > 1)
        {
            Matrix<S> augmented = Matrix<S>::Zero(data.rows() + n - 1, n - 1);
            augmented.topRows(data.rows()) = others;
            augmented.bottomRows(n - 1).diagonal().setConstant(std::sqrt(beta));
            Vector<S> rhs = Vector<S>::Zero(augmented.rows());
            rhs.head(data.rows()) = data.col(j);
            const Vector<S> coefficients =
                augmented.colPivHouseholderQr().solve(rhs);
            expectedEta[j] =
                beta + (augmented * coefficients - rhs).squaredNorm();
        }
    }
    const auto d = computeProjectedCurvature(input, intercept);
    const auto eta = computeRidgeCurvature(input, beta, intercept);
    close(d, expectedD);
    close(eta, expectedEta);
    require((d.array() >= 0).all() && (eta.array() > 0).all(),
            "invalid curvature geometry signs");
    Matrix<S> hessian = data.transpose() * data;
    hessian.diagonal().array() += beta;
    const Eigen::LDLT<Matrix<S>> factor(hessian);
    close(computeRidgeCurvature(factor), expectedEta);

    // Both uniform and zero weights must retain the shared projection policy.
    Vector<S> weights = Vector<S>::Constant(n, S(1) / S(n));
    for (int trial = 0; trial < 2; ++trial)
    {
        typename WeightedBCRGeometry<S>::Param options(weights, S(.4), beta,
                                                       intercept);
        WeightedBCRGeometry<S> geometry(options);
        geometry.prepare(input, Vector<S>::Zero(input.rows()));
        close(geometry.q, Vector<S>(weights.cwiseProduct(expectedD)));
        weights.setZero();
        weights[0] = S(1);
    }
}

template <class S> void run()
{
    Matrix<S> diagonal = Matrix<S>::Zero(3, 2);
    diagonal(0, 0) = 2;
    diagonal(1, 1) = 3;
    close(computeProjectedCurvature(diagonal),
          Vector<S>((Vector<S>(2) << 4, 9).finished()));
    close(computeRidgeCurvature(diagonal, S(.7)),
          Vector<S>((Vector<S>(2) << S(4.7), S(9.7)).finished()));
    Matrix<S> coupled(2, 2);
    coupled << 1, S(.6), 0, S(.8);
    close(computeProjectedCurvature(coupled), Vector<S>::Constant(2, S(.64)));
    close(computeRidgeCurvature(coupled, S(.7)),
          Vector<S>::Constant(2, S(1.7) - S(.36) / S(1.7)));

    std::mt19937 generator(43127);
    std::uniform_real_distribution<double> random(-1, 1);
    Matrix<S> tall(6, 4);
    for (S &value : tall.reshaped())
        value = S(random(generator));
    Matrix<S> wide(3, 5);
    wide << 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0;
    Matrix<S> singular = tall;
    singular.col(2) = singular.col(1);
    singular.col(3).setZero();
    const std::vector<Matrix<S>> designs{
        diagonal,
        coupled,
        tall,
        singular,
        wide,
        Matrix<S>::Zero(3, 2),
        Matrix<S>::Ones(4, 2),
        Matrix<S>::Ones(1, 1),
        Matrix<S>::Ones(1, 3),
        Matrix<S>((Matrix<S>(3, 1) << 1, 2, 4).finished())};
    for (const auto &data : designs)
    {
        const Matrix<S> original = data;
        fixture(data, false);
        fixture(data, true);
        require((data.array() == original.array()).all(),
                "curvature helper modified its input");
    }
    const auto centered =
        computeRidgeCurvature(Matrix<S>(Matrix<S>::Ones(3, 2)), S(.7), true);
    close(centered, Vector<S>::Constant(2, S(.7)));
    for (S beta : {S(0), S(-1), std::numeric_limits<S>::infinity(),
                   std::numeric_limits<S>::quiet_NaN()})
        rejects([&] { computeRidgeCurvature(tall, beta); });
    for (Matrix<S> invalid : {Matrix<S>(0, 2), Matrix<S>(2, 0)})
    {
        rejects([&] { computeProjectedCurvature(invalid); });
        rejects([&] { computeRidgeCurvature(invalid, S(1)); });
    }
    for (S invalid : {std::numeric_limits<S>::infinity(),
                      std::numeric_limits<S>::quiet_NaN()})
    {
        Matrix<S> data = tall;
        data(0, 0) = invalid;
        rejects([&] { computeProjectedCurvature(data); });
        rejects([&] { computeRidgeCurvature(data, S(1)); });
    }
    const Matrix<S> excessive =
        Matrix<S>::Constant(2, 2, std::numeric_limits<S>::max());
    rejects([&] { computeProjectedCurvature(excessive); });
    rejects([&] { computeRidgeCurvature(excessive, S(1)); });
    for (S diagonalValue : {S(0), S(-1)})
    {
        const Matrix<S> hessian = diagonalValue * Matrix<S>::Identity(2, 2);
        const Eigen::LDLT<Matrix<S>> factor(hessian);
        rejects([&] { computeRidgeCurvature(factor); });
    }
}

int main()
{
    try
    {
        run<float>();
        run<double>();
        std::cout
            << "Curvature geometry tests passed (float/double, seed 43127)\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
