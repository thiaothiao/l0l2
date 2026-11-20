#include <iostream>
#include <l0l2/leastsquares/partitioned.hpp>
#include <l0l2/leastsquares/spectral.hpp>
#include <random>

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
template <class S> void validators()
{
    std::mt19937 generator(190726);
    std::normal_distribution<double> normal;
    const S tolerance = std::is_same_v<S, float> ? S(.003) : S(2e-7);
    const Matrix<S> identity = Matrix<S>::Identity(2, 2);
    const S tiny = std::is_same_v<S, float> ? S(1e-5) : S(1e-14);
    const Vector<S> anisotropic =
        (Vector<S>(2) << S(1) - tiny, S(3)).finished();
    require(ProductKappaValidator<S>{}
                    .validate(identity, anisotropic, S(1))
                    .status == CurvatureFeasibility::Infeasible,
            "tiny diagonal shift hid a negative eigenvalue");
    for (unsigned trial = 0; trial < 160; ++trial)
    {
        Matrix<S> data(1 + trial % 7, 1 + trial % 6);
        for (S &v : data.reshaped())
            v = S(normal(generator));
        if (trial % 4 == 0 && data.cols() > 1)
            data.col(1) = data.col(0);
        Vector<S> kappa(data.cols());
        for (S &v : kappa)
            v = S(std::abs(normal(generator)) * 2);
        if (trial % 3 == 0)
            kappa[0] = S(.7);
        const auto dense =
            DenseKappaValidator<S>{}.validate(data, kappa, S(.7));
        const auto product =
            ProductKappaValidator<S>{}.validate(data, kappa, S(.7));
        require(dense.status == product.status,
                "dense/product inertia disagreement");
        if (product.usesSampleInertia)
            require(std::isnan(product.minimumEigenvalue) &&
                        !product.mathematicallyCertified,
                    "inertia mislabeled as eigenvalue/certificate");
        const Vector<S> eta = computeRidgeCurvature(data, S(.7), false, true);
        const Vector<S> reference = computeRidgeCurvature(data, S(.7));
        require((eta - reference).norm() <= tolerance * (1 + reference.norm()),
                "SVD eta differs from LDLT");
        const S multiplier = computeRidgeCMax(data, eta, S(.7), false, true);
        close(multiplier, computeRidgeCMax(data, eta, S(.7)), tolerance,
              "product radial maximum");
        close(largestGramEigenvalue(data, true), largestGramEigenvalue(data),
              tolerance, "SVD Gram spectrum");
        const Vector<S> interior = S(.8) * multiplier * eta;
        require(
            ProductKappaValidator<S>{}.validate(data, interior, S(.7)).status ==
                CurvatureFeasibility::FeasibleWithinTolerance,
            "product validator rejected interior");
        const Vector<S> outside = S(1.1) * multiplier * eta;
        require(
            ProductKappaValidator<S>{}.validate(data, outside, S(.7)).status ==
                CurvatureFeasibility::Infeasible,
            "product validator accepted outside radial point");
        const Vector<S> d = computeProjectedCurvature(data);
        Vector<S> q = Vector<S>::Zero(data.cols());
        const Index count = (d.array() > 0).count();
        if (count)
            q = S(.8) / S(count) * d;
        require(ProductCurvatureValidator<S>{}.validate(data, q).status ==
                    CurvatureFeasibility::FeasibleWithinTolerance,
                "product q validator rejected feasible direction");
    }
}
template <class S> void nodes()
{
    using Solver = PartitionedCurvatureSolver<S>;
    using Family = CCDNodeCurvatureFamily;
    const S tol = std::is_same_v<S, float> ? S(.003) : S(3e-7);
    Matrix<S> data(5, 3);
    data << 1, .4, 0, 0, 1, .3, .2, 0, 1, 1, -.2, .5, .3, .7, -.2;
    Vector<S> target(5);
    target << 2, -1, .4, .8, -.3;
    for (bool intercept : {false, true})
    {
        BBProblem<S> denseProblem(data, target, S(.7), S(.6), intercept);
        BBProblem<S> productProblem(data, target, S(.7), S(.6), intercept,
                                    true);
        BBProblem<S> omittedProblem(data, target, S(.7), S(.6), intercept,
                                    false, true);
        BBDenseReducer<S> reducer;
        typename BBDenseReducer<S>::Workspace denseWork, productWork,
            omittedWork;
        Solver solver;
        typename Solver::Workspace work;
        typename Solver::Param options;
        options.beta = S(.7);
        options.delta = S(.6);
        options.withIntercept = intercept;
        options.absoluteTolerance = options.relativeTolerance = tol / S(100);
        for (unsigned code = 0; code < 27; ++code)
        {
            BBNode<S> node;
            node.states.resize(3);
            unsigned digits = code;
            for (Index j = 0; j < 3; ++j)
            {
                node.states[j] = CoordinateState(digits % 3);
                digits /= 3;
            }
            const auto dense = reducer.reduce(denseProblem, node, denseWork);
            const auto products =
                reducer.reduce(productProblem, node, productWork);
            const auto omitted =
                reducer.reduce(omittedProblem, node, omittedWork);
            require(omitted.hessian.size() == 0 && !omitted.usesProducts &&
                        omitted.selectedCross.rows() ==
                            dense.selectedCross.rows() &&
                        omitted.selectedCross.cols() ==
                            dense.selectedCross.cols(),
                    "Hessian omission changed the selected recovery backend");
            require(products.hessian.size() == 0 &&
                        products.selectedCross.size() == 0 &&
                        products.usesProducts,
                    "product reduction formed a feature Hessian/cross matrix");
            Vector<S> x = Vector<S>::Constant(products.data.cols(), S(.3));
            require((omitted.applyHessian(x) - dense.hessian * x).norm() <
                        tol * (1 + x.norm()),
                    "omitted Hessian product");
            close(omitted.quadraticForm(x), x.dot(dense.hessian * x), tol,
                  "omitted Hessian quadratic form");
            require((omitted.correlation - dense.correlation).norm() < tol &&
                        (omitted.data - dense.data).norm() < tol &&
                        (omitted.targets - dense.targets).norm() < tol,
                    "Hessian omission changed the reduced model");
            require((products.applyHessian(x) - dense.hessian * x).norm() <
                        tol * (1 + x.norm()),
                    "Hessian product");
            close(products.quadraticForm(x), x.dot(dense.hessian * x), tol,
                  "quadratic product");
            const auto recovered = products.reconstruct(productProblem, x);
            const auto expected = dense.reconstruct(denseProblem, x);
            require(
                (omitted.reconstruct(omittedProblem, x).x - expected.x).norm() <
                    tol * (1 + expected.x.norm()),
                "Hessian omission changed reconstruction");
            close(omitted.constant, dense.constant, tol,
                  "Hessian omission changed paid constant");
            require((recovered.x - expected.x).norm() <
                        tol * (1 + expected.x.norm()),
                    "sample-space selected recovery");
            close(products.constant, dense.constant, tol,
                  "sample reduction constant");
            for (Family family :
                 {Family::ProjectedMaximum, Family::ProjectedUniformActive,
                  Family::RidgeMaximum})
            {
                solver.refinement.family = family;
                solver.refinement.shrinkFraction = S(.03);
                options.avoidGram = false;
                const auto reference =
                    solver.solve(data, target, options, node.states, work,
                                 PartitionExecution::EliminateSelected);
                options.avoidGram = true;
                const auto result =
                    solver.solve(data, target, options, node.states, work,
                                 PartitionExecution::EliminateSelected);
                const auto explicitResult =
                    solver.solve(data, target, options, node.states, work);
                require(result.point && explicitResult.point && reference.point,
                        "product CCD missing point");
                close(result.point->evaluation.relaxationPrimal,
                      reference.point->evaluation.relaxationPrimal, tol,
                      "dense/product CCD objective");
                close(explicitResult.point->evaluation.relaxationPrimal,
                      result.point->evaluation.relaxationPrimal, tol,
                      "explicit/product CCD objective");
                require(result.point->evaluation.fenchelGap <
                            tol * (1 + std::abs(result.point->evaluation
                                                    .relaxationPrimal)),
                        "product CCD gap");
            }
        }
        // Changing modes invalidates the selected-system factorization cache.
        BBNode<S> node;
        node.states = CoordinateStates::Constant(3, CoordinateState::Nonzero);
        const auto before = productWork.factorizations;
        reducer.reduce(denseProblem, node, productWork);
        reducer.reduce(productProblem, node, productWork);
        require(productWork.factorizations >= before + 2,
                "mode switch reused incompatible factorization");
        require(productWork.factor.rows() == 0,
                "product mode retained the dense feature factor");
        // Omitting only the Hessian leaves the selected LDLT cache compatible.
        node.states[0] = CoordinateState::Unknown;
        reducer.reduce(denseProblem, node, omittedWork);
        const auto factors = omittedWork.factorizations;
        const auto reuses = omittedWork.reuses;
        reducer.reduce(omittedProblem, node, omittedWork);
        const auto restored = reducer.reduce(denseProblem, node, omittedWork);
        require(omittedWork.factorizations == factors &&
                    omittedWork.reuses == reuses + 2,
                "Hessian omission invalidated a compatible factorization");
        require(restored.hessian.rows() == restored.data.cols(),
                "dense mode failed to restore the Hessian");
    }
}
template <class S> void wide()
{
    constexpr Index n = 4096;
    const S beta = S(.7), tol = std::is_same_v<S, float> ? S(.005) : S(1e-8);
    const Matrix<S> data = Matrix<S>::Ones(3, n);
    const Vector<S> target = Vector<S>::Ones(3);
    BBProblem<S> problem(data, target, beta, S(.6), false, true);
    BBNode<S> node;
    node.states = CoordinateStates::Constant(n, CoordinateState::Nonzero);
    node.states[0] = CoordinateState::Unknown;
    BBDenseReducer<S> reducer;
    typename BBDenseReducer<S>::Workspace workspace;
    const auto model = reducer.reduce(problem, node, workspace);
    require(model.hessian.size() == 0 && model.selectedCross.size() == 0 &&
                workspace.sampleFactor.rows() == 3 &&
                model.selectedResidualMap.cols() == 3,
            "wide reduction allocated a feature-sized square system");
    const Vector<S> eta = computeRidgeCurvature(data, beta, false, true);
    const S expected = beta * (beta + S(3 * n)) / (beta + S(3 * (n - 1)));
    close(eta[0], expected, tol, "wide analytic eta");
    close(computeRidgeCMax(data, eta, beta, false, true), beta / expected, tol,
          "wide analytic radial bound");
    close(largestGramEigenvalue(data, true), S(3 * n), tol,
          "wide SVD spectral value");
}
template <class S> void wideRoot()
{
    // A stored feature Hessian would contain ten billion entries.
    constexpr Index n = 100'000;
    const S beta = S(.7), tol = std::is_same_v<S, float> ? S(.003) : S(1e-9);
    const Matrix<S> data = Matrix<S>::Ones(2, n);
    const Vector<S> target = Vector<S>::Ones(2);
    const BBProblem<S> problem(data, target, beta, S(.6), false, false, true);
    BBNode<S> node;
    node.states = CoordinateStates::Constant(n, CoordinateState::Unknown);
    BBDenseReducer<S> reducer;
    typename BBDenseReducer<S>::Workspace workspace;
    const auto model = reducer.reduce(problem, node, workspace);
    require(model.hessian.size() == 0 && !model.usesProducts &&
                workspace.factorizations == 0,
            "wide root formed an unnecessary Hessian/factorization");
    Vector<S> x = Vector<S>::Zero(n);
    x[0] = S(2);
    x[n - 1] = S(-1);
    Vector<S> expected = Vector<S>::Constant(n, S(2));
    expected += beta * x;
    require((model.applyHessian(x) - expected).norm() <= tol,
            "wide analytic Hessian product");
    close(model.quadraticForm(x), S(2) + S(5) * beta, tol,
          "wide analytic quadratic form");
}

template <class S> void failedFactorCache()
{
    const Matrix<S> data = Matrix<S>::Ones(2, 2);
    const Vector<S> target = Vector<S>::Ones(2);
    const S epsilon = std::numeric_limits<S>::epsilon();
    // beta is positive, but rounds away when added to the unit diagonals.
    // The sample system becomes exactly singular in the working precision.
    BBProblem<S> problem(data, target, epsilon * epsilon, S(.6), false, true);
    BBNode<S> node;
    node.states.resize(2);
    node.states << CoordinateState::Nonzero, CoordinateState::Unknown;
    BBDenseReducer<S> reducer;
    typename BBDenseReducer<S>::Workspace workspace;
    for (unsigned attempt = 0; attempt < 2; ++attempt)
    {
        bool failed = false;
        try
        {
            reducer.reduce(problem, node, workspace);
        }
        catch (const std::runtime_error &)
        {
            failed = true;
        }
        require(failed,
                "failed sample factorization was reused as valid state");
    }
    // A new system can overflow before compute(), leaving an older successful
    // LLT behind. That factor must never be reused for the new target.
    const BBProblem<S> valid(data, target, S(.7), S(.6), false, true);
    reducer.reduce(valid, node, workspace);
    Matrix<S> huge = data;
    huge(0, 0) = std::numeric_limits<S>::max() / S(4);
    const BBProblem<S> overflow(huge, target, S(.7), S(.6), false, true);
    for (unsigned attempt = 0; attempt < 2; ++attempt)
    {
        bool failed = false;
        try
        {
            reducer.reduce(overflow, node, workspace);
        }
        catch (const std::runtime_error &)
        {
            failed = true;
        }
        require(failed, "overflowed sample assembly reused an older factor");
    }
}
void veryWideRank()
{
    const Matrix<float> data = Matrix<float>::Ones(1, 1'000'000);
    Vector<float> q = Vector<float>::Zero(data.cols());
    q[0] = .25F;
    // e_0-e_1 lies exactly in ker(A), independently proving infeasibility.
    const float witness =
        (data.col(0) - data.col(1)).squaredNorm() - q[0] - q[1];
    require(witness < 0,
            "wide rank fixture lacks a negative-curvature witness");
    const auto evidence = ProductCurvatureValidator<float>{}.validate(data, q);
    require(evidence.status == CurvatureFeasibility::Infeasible,
            "wide float QR threshold discarded a nonzero span");
    q.setZero();
    const auto baseline = ProductCurvatureValidator<float>{}.validate(data, q);
    require(baseline.status == CurvatureFeasibility::FeasibleWithinTolerance &&
                baseline.mathematicallyCertified,
            "wide zero-q construction lost Gram-free feasibility");
}
int main()
{
    try
    {
        validators<float>();
        validators<double>();
        nodes<float>();
        nodes<double>();
        wide<float>();
        wide<double>();
        wideRoot<float>();
        wideRoot<double>();
        failedFactorCache<float>();
        failedFactorCache<double>();
        veryWideRank();
        std::cout << "No-feature-Gram comparisons passed (float/double)\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
