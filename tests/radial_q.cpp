#include "radial_reference.hpp"
#include <l0l2/leastsquares/curvatureradial.hpp>
#include <l0l2/leastsquares/curvatureselection.hpp>
#include <random>
using namespace radial_test;
using namespace l0l2::linearmodel::leastsquares;
template <class S> Matrix<S> correlated(S r)
{
    Matrix<S> A(2, 2);
    A << 1, r, 0, std::sqrt(S(1) - r * r);
    return A;
}
template <class S>
void fixture(const std::string &name, const Matrix<S> &A,
             const Vector<S> &expected, S cMax)
try
{
    const S tol = tolerance<S>() * S(A.cols());
    const Vector<S> d = residualD(A);
    close(d, expected, tol, name + " SVD residual d");
    for (Index j = 0; j < d.size(); ++j)
        if (expected[j] == 0)
            require(d[j] == 0, name + " analytic zero residual");
    const auto bound = radialBound(A, d);
    const S productionMax = computeProjectedCMax(A, d);
    const Vector<S> b = Vector<S>::Zero(A.rows());
    const auto geometry =
        LegacyCurvatureSelector<S>{
            Vector<S>::Constant(A.cols(), S(1) / S(A.cols()))}
            .select({A, b, S(.7)});
    close(Vector<S>(geometry.q * S(A.cols())), expected, tol,
          name + " production QR residual d");
    const Matrix<S> Q = A.transpose() * A;
    if (expected.isZero(S(0)))
    {
        require(bound.status == Status::ZeroDirection,
                name + " zero direction status");
        require(std::isinf(productionMax) && productionMax > 0,
                name + " zero direction must be unbounded");
        for (S c : multipliers(bound, A.cols()))
        {
            const Vector<S> q = c * d; // Always finite c; never infinity*zero.
            require(q.isZero(S(0)), name + " zero-direction multiplication");
            require(DenseCurvatureValidator<S>{}.validate(A, q).status ==
                        CurvatureFeasibility::FeasibleWithinTolerance,
                    name + " zero q rejection");
        }
        return;
    }
    require(bound.status == Status::FiniteBound, name + " finite radial bound");
    close(bound.cMax, cMax, tol, name + " analytic multiplier");
    close(productionMax, cMax, tol, name + " production multiplier");
    close(computeProjectedCMax(A, computeProjectedCurvature(A)), cMax, tol,
          name + " public geometry and multiplier");
    close(computeProjectedCMax(A, Vector<S>(S(2) * d)), cMax / S(2), tol,
          name + " direction scaling");
    close(S(bound.normalized.trace()), S(bound.active.size()), tol,
          name + " normalized trace");
    for (Index i = 0; i < bound.normalized.rows(); ++i)
        close(S(bound.normalized(i, i)), S(1), tol,
              name + " active unit diagonal");
    require(bound.cMax >= S(1) / S(bound.active.size()) - tol &&
                bound.cMax <= S(1) + tol,
            name + " universal bounds");
    // A separate LDLT solve is a second reference only for positive definite Q.
    if (bound.rank == A.cols())
    {
        const Matrix<S> roots = d.cwiseSqrt().asDiagonal();
        const Matrix<S> solved = Q.ldlt().solve(roots);
        require((Q * solved - roots).stableNorm() <=
                    tol * std::max(S(1), roots.stableNorm()),
                name + " LDLT solve residual");
        const Matrix<S> M = d.cwiseSqrt().asDiagonal() * solved;
        close(Vector<S>(M.diagonal()), Vector<S>(Vector<S>::Ones(A.cols())),
              tol, name + " independent inverse diagonal");
        close(S((M - bound.normalized).stableNorm()), S(0), tol,
              name + " SVD/LDLT active spectrum matrix");
    }
    for (S c : multipliers(bound, A.cols()))
    {
        const Vector<S> q = c * d;
        Matrix<S> R = Q;
        R.diagonal() -= q;
        const S error = psdTolerance(Q), eigen = minimumEigenvalue(R);
        const auto validation = DenseCurvatureValidator<S>{}.validate(A, q);
        if (c <= bound.cMax * S(1.005))
        {
            require(eigen >= -error, name + " feasible spectral residual");
            require(validation.status ==
                        CurvatureFeasibility::FeasibleWithinTolerance,
                    name + " production PSD rejection");
            const Matrix<S> range = bound.range.transpose() * R * bound.range;
            if (c < bound.cMax * S(.995))
                require(minimumEigenvalue(range) > 0,
                        name + " interior range positivity");
            if (bound.rank < A.cols())
                require(std::abs(eigen) <= error,
                        name + " persistent parent nullspace");
            if (c == bound.cMax)
                require(std::abs(minimumEigenvalue(range)) <= error,
                        name + " additional boundary null direction");
        }
        else
        {
            require(eigen < -error, name + " above-boundary eigenvalue");
            require(validation.status == CurvatureFeasibility::Infeasible,
                    name + " above-boundary production acceptance");
            const S witness = bound.witness.dot(R * bound.witness);
            close(witness, bound.lambda * (S(1) - c * bound.lambda), tol,
                  name + " Rayleigh witness identity");
            require(witness < -psdTolerance(Q) * bound.witness.squaredNorm(),
                    name + " negative Rayleigh witness margin");
        }
    }
}
catch (const std::exception &error)
{
    throw std::runtime_error(name + ": " + error.what());
}
template <class S> void analytic()
{
    Matrix<S> one(2, 1);
    one << 2, -1;
    fixture("one column", one, Vector<S>(Vector<S>::Constant(1, 5)), S(1));
    fixture("zero column", Matrix<S>(Matrix<S>::Zero(2, 1)),
            Vector<S>(Vector<S>::Zero(1)), S(0));
    Matrix<S> orthogonal = Matrix<S>::Zero(2, 2);
    orthogonal.diagonal() << 2, 3;
    const Matrix<S> orthogonalQ = orthogonal.transpose() * orthogonal;
    Matrix<S> interior = orthogonalQ;
    interior.diagonal() -= S(.5) * Vector<S>((Vector<S>(2) << 4, 9).finished());
    close(S((interior - S(.5) * orthogonalQ).stableNorm()), S(0),
          tolerance<S>(), "explicit orthogonal residual matrix");
    fixture("orthogonal", orthogonal,
            Vector<S>((Vector<S>(2) << 4, 9).finished()), S(1));
    for (S r : {S(0), S(.4), S(-.4), S(.8), S(-.8)})
    {
        fixture("correlation", correlated(r),
                Vector<S>(Vector<S>::Constant(2, S(1) - r * r)),
                S(1) / (S(1) + std::abs(r)));
        Matrix<S> block = Matrix<S>::Zero(3, 4);
        block.topLeftCorner(2, 2) = correlated(r);
        block(2, 2) = block(2, 3) = 1;
        fixture(
            "singular block", block,
            Vector<S>(
                (Vector<S>(4) << S(1) - r * r, S(1) - r * r, 0, 0).finished()),
            S(1) / (S(1) + std::abs(r)));
    }
    Matrix<S> mixed(2, 3);
    mixed << 1, 0, 0, 0, 1, 1;
    const Vector<S> originalNull = (Vector<S>(3) << 0, 1, -1).finished();
    close(Vector<S>(mixed * originalNull), Vector<S>(Vector<S>::Zero(2)),
          tolerance<S>(), "explicit mixed original kernel");
    Matrix<S> mixedBoundary = mixed.transpose() * mixed;
    mixedBoundary(0, 0) -= S(1);
    close(Vector<S>(mixedBoundary * Vector<S>::Unit(3, 0)),
          Vector<S>(Vector<S>::Zero(3)), tolerance<S>(),
          "explicit mixed new boundary kernel");
    fixture("mixed singular", mixed,
            Vector<S>((Vector<S>(3) << 1, 0, 0).finished()), S(1));
    fixture("duplicates", Matrix<S>(Matrix<S>::Ones(1, 2)),
            Vector<S>(Vector<S>::Zero(2)), S(0));
    fixture("all zero", Matrix<S>(Matrix<S>::Zero(2, 3)),
            Vector<S>(Vector<S>::Zero(3)), S(0));
    Matrix<S> redundant(2, 3);
    redundant << 1, 0, 1, 0, 1, 1;
    fixture("redundant", redundant, Vector<S>(Vector<S>::Zero(3)), S(0));
    Matrix<S> zero(1, 2);
    zero << 1, 0;
    fixture("placed zero", zero, Vector<S>((Vector<S>(2) << 1, 0).finished()),
            S(1));
    require(radialBound(zero, Vector<S>((Vector<S>(2) << 0, 1).finished()))
                    .status == Status::NoPositiveStep,
            "incompatible range direction");
    // Pseudoinverse diagonals alone give positive answers for these duplicate
    // columns.
    Eigen::JacobiSVD<Matrix<S>> duplicate(Matrix<S>::Ones(1, 2),
                                          Eigen::ComputeThinV);
    require(duplicate.matrixV()(0, 0) != 0,
            "redundant pseudoinverse trap fixture");
    Matrix<S> near = Matrix<S>::Identity(2, 2);
    near(1, 1) = S(2) * rankTolerance(near);
    const auto uncertain =
        radialBound(near, Vector<S>(near.colwise().squaredNorm().transpose()));
    require(uncertain.status == Status::NumericallyUncertain,
            "near-rank-change uncertainty");
    rejects([&] { radialBound(one, Vector<S>::Constant(2, 1).eval()); });
    rejects([&] { radialBound(one, Vector<S>::Constant(1, -1).eval()); });
    Matrix<S> bad = one;
    bad(0, 0) = std::numeric_limits<S>::quiet_NaN();
    rejects([&] { residualD(bad); });
    const auto valid = radialBound(one, residualD(one));
    require(valid.status == Status::FiniteBound, "valid direction recovery");
    rejects([&] {
        makeCurvatureCoefficients(one, Vector<S>::Zero(one.rows()).eval(),
                                  Vector<S>::Constant(1, -.1).eval(), S(1));
    });
}

template <class S> void publicMultiplierInputs()
{
    const Matrix<S> identity = Matrix<S>::Identity(2, 2);
    const Vector<S> ones = Vector<S>::Ones(2);
    const Vector<S> zeros = Vector<S>::Zero(2);
    require(computeProjectedCMax(Matrix<S>(Matrix<S>::Ones(1, 2)), ones) == 0,
            "duplicate columns must not use a pseudoinverse-only bound");
    require(computeProjectedCMax(Matrix<S>(Matrix<S>::Zero(2, 2)), ones) == 0,
            "positive direction on zero design must have zero maximum");
    require(std::isinf(computeProjectedCMax(identity, zeros)),
            "zero projected direction must be unbounded");
    require(std::isinf(computeRidgeCMax(identity, zeros, S(.7))),
            "zero ridge direction must be unbounded");
    Matrix<S> near = identity;
    near(1, 1) = S(2) * rankTolerance(near);
    rejects([&] { computeProjectedCMax(near, ones); });
    for (const Vector<S> &invalid : std::vector<Vector<S>>{
             Vector<S>{}, Vector<S>::Ones(3), Vector<S>::Constant(2, S(-1)),
             Vector<S>::Constant(2, std::numeric_limits<S>::quiet_NaN()),
             Vector<S>::Constant(2, std::numeric_limits<S>::infinity())})
    {
        rejects([&] { computeProjectedCMax(identity, invalid); });
        rejects([&] { computeRidgeCMax(identity, invalid, S(.7)); });
    }
    for (S beta : {S(0), S(-1), std::numeric_limits<S>::quiet_NaN(),
                   std::numeric_limits<S>::infinity()})
        rejects([&] { computeRidgeCMax(identity, ones, beta); });
    for (Matrix<S> invalid :
         {Matrix<S>(0, 2), Matrix<S>(2, 0),
          Matrix<S>::Constant(2, 2, std::numeric_limits<S>::quiet_NaN())
              .eval()})
    {
        rejects([&] { computeProjectedCMax(invalid, ones); });
        rejects([&] { computeRidgeCMax(invalid, ones, S(.7)); });
    }
    for (S value : {S(0), S(-1)})
    {
        const Matrix<S> hessian = value * identity;
        const Eigen::LDLT<Matrix<S>> factor(hessian);
        rejects([&] { computeRidgeCMax(factor, ones); });
    }
    Matrix<S> shifted(4, 2);
    shifted << 3, -2, 4, -2, 3, -1, 2, -3;
    Matrix<S> centered = shifted.rowwise() - shifted.colwise().mean();
    const Matrix<S> original = shifted;
    const Vector<S> originalOnes = ones;
    const auto bound = radialBound(centered, ones);
    close(computeProjectedCMax(shifted, ones, true), bound.cMax, tolerance<S>(),
          "centered projected multiplier");
    const S beta = S(.7);
    Matrix<S> augmented = Matrix<S>::Zero(centered.rows() + 2, 2);
    augmented.topRows(centered.rows()) = centered;
    augmented.bottomRows(2).diagonal().setConstant(std::sqrt(beta));
    const auto ridgeReference = radialBound(augmented, ones);
    close(computeRidgeCMax(shifted, ones, beta, true), ridgeReference.cMax,
          tolerance<S>(), "centered ridge multiplier");
    require((shifted.array() == original.array()).all() &&
                (ones.array() == originalOnes.array()).all(),
            "radial helpers modified an input");
}
template <class S> void invariance()
{
    std::mt19937 rng(41027);
    std::normal_distribution<double> normal;
    for (bool singular : {false, true})
        for (unsigned trial = 0; trial < 6; ++trial)
        {
            Matrix<S> random(5, 5);
            for (auto &value : random.reshaped())
                value = S(normal(rng));
            const Matrix<S> U = random.householderQr().householderQ() *
                                Matrix<S>::Identity(5, 5);
            Matrix<S> A = Matrix<S>::Zero(5, 4);
            A.topLeftCorner(2, 2) = correlated(S(.2) + S(.07) * S(trial));
            A(2, 2) = S(1.4);
            if (!singular)
                A(3, 3) = S(.8);
            else
                A.col(3) = A.col(2);
            const auto base = radialBound(A, residualD(A));
            std::vector<Matrix<S>> transforms{
                Matrix<S>(U * A), Matrix<S>(A * S(.25)), Matrix<S>(A * S(-3))};
            const Vector<S> scales =
                (Vector<S>(4) << -2, S(.5), S(1.5), -1).finished();
            transforms.push_back(Matrix<S>(A * scales.asDiagonal()));
            Matrix<S> permuted(A.rows(), A.cols());
            for (Index j = 0; j < A.cols(); ++j)
                permuted.col(j) = A.col(A.cols() - 1 - j);
            transforms.push_back(permuted);
            for (std::size_t k = 0; k < transforms.size(); ++k)
            {
                const Vector<S> actual = residualD(transforms[k]);
                Vector<S> expected = residualD(A);
                if (k == 1)
                    expected *= S(.0625);
                if (k == 2)
                    expected *= S(9);
                if (k == 3)
                    expected.array() *= scales.array().square();
                if (k == 4)
                    expected = expected.reverse().eval();
                close(actual, expected, S(4) * tolerance<S>(),
                      "transformed residual d");
                const auto transformed = radialBound(transforms[k], actual);
                require(transformed.status == Status::FiniteBound,
                        "controlled transformed rank");
                close(transformed.cMax, base.cMax, S(4) * tolerance<S>(),
                      "invariant radial maximum");
                close(computeProjectedCMax(transforms[k], actual), base.cMax,
                      S(4) * tolerance<S>(),
                      "production invariant radial maximum");
            }
        }
}
int main()
{
    try
    {
        analytic<float>();
        analytic<double>();
        publicMultiplierInputs<float>();
        publicMultiplierInputs<double>();
        invariance<float>();
        invariance<double>();
        std::cout << "Radial q analytic/SVD/PSD and metamorphic fixtures "
                     "passed (float/double, seed 41027)\n";
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
