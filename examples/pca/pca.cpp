/** @file
 * @brief Pitprops SPCA relaxation smoke/demo; no scientific benchmark claim.
 */
#include "pitprops.hpp"
#include <iostream>
#include <l0l2/pca/relaxations.hpp>
#include <string>
using namespace l0l2;
using namespace l0l2::linearmodel;

/** @brief Render numerical outer termination without implying global
 * optimality.
 * @param status SPCA termination reason.
 * @return Human-readable reason.
 */
const char *statusName(SPCAStatus status)
{
    switch (status)
    {
    case SPCAStatus::Converged:
        return "converged_numerically";
    case SPCAStatus::IterationLimit:
        return "iteration_limit";
    case SPCAStatus::Stagnated:
        return "stagnated";
    case SPCAStatus::InnerFailure:
        return "inner_failure";
    case SPCAStatus::UnsupportedRecovery:
        return "unsupported_primal_recovery";
    case SPCAStatus::UnsupportedBoundary:
        return "unsupported_curvature_boundary";
    case SPCAStatus::NumericalFailure:
        return "numerical_failure";
    }
    return "unknown";
}

/** @brief Run one selected relaxation and report raw penalized quantities.
 * @param solver Concrete SPCA strategy.
 * @param Q Validated input covariance fixture.
 * @param options Fixed objective and numerical controls.
 * @return Process exit status; incomplete recovery is reported without a
 * global-optimality claim.
 * @tparam Solver Static SPCA solver type.
 */
template <class Solver>
int report(const Solver &solver, const Matrix<double> &Q,
           const SPCAOptions<double> &options)
{
    const auto result = solver.fit(SPCAGramData<double>{Q}, options);
    std::cout << "status=" << statusName(result.status)
              << " iterations=" << result.iterations
              << " reconstruction=" << result.reconstructionLoss << " relaxed=["
              << result.objectiveLower << ", " << result.objectiveUpper
              << "] original_sparse=" << result.originalSparseObjective
              << "\nspan_rank=" << result.spanRank
              << " span_variance=" << result.spanVariance
              << " orthogonality=" << result.orthogonality
              << " loading_residual=" << result.loadingResidual
              << "\nsetup_seconds=" << result.setupSeconds
              << " loading_seconds=" << result.loadingSeconds
              << " orthogonal_seconds=" << result.orthogonalSeconds
              << " evaluation_seconds=" << result.evaluationSeconds
              << "\nraw loadings:\n"
              << result.B << "\nsupports:";
    for (auto count : result.supports)
        std::cout << ' ' << count;
    std::cout << "\n";
    if (result.status == SPCAStatus::UnsupportedRecovery ||
        result.status == SPCAStatus::UnsupportedBoundary)
        return 2;
    return result.status == SPCAStatus::NumericalFailure ||
                   result.status == SPCAStatus::InnerFailure
               ? 1
               : 0;
}
/** @brief Select a BCR, fixed WBCR/OTR or optimized-envelope SPCA
 * demonstration.
 * @param argc Argument count.
 * @param argv Optional engine name.
 * @return Zero for a completed numerical demo; failures return nonzero.
 */
int main(int argc, char **argv)
{
    try
    {
        const std::string mode = argc > 1 ? argv[1] : "bcr";
        const auto Q = spcaPitpropsFixture<double>();
        const auto backend = makeSPCABackend(SPCAGramData<double>{Q});
        SPCAOptions<double> options;
        options.beta = .01;
        options.delta = .5;
        options.components = 3;
        options.maximumIterations = 30;
        options.innerTolerance = 1e-8;
        options.maximumInnerWork = 50000;
        Eigen::SelfAdjointEigenSolver<Matrix<double>> eigen(
            backend.gram, Eigen::EigenvaluesOnly);
        const double q = std::max(0.0, eigen.eigenvalues().minCoeff()) * .5;
        const auto geometry =
            leastsquares::DenseOTRPolytopeBuilder<double>{}.build(
                {backend.design, options.beta, {}});
        if (geometry.status != leastsquares::OTRBuildStatus::Built)
            throw std::runtime_error(
                "PCA curvature geometry construction failed");
        std::cout << "engine=" << mode
                  << " loss_scale=1 "
                     "fixture=repository_Pitprops_original_source_unverified\n";
        if (mode == "bcr" || mode == "wbcr" || mode == "otr")
        {
            SPCA<double> solver;
            if (mode == "wbcr")
            {
                solver.loading.kappa =
                    Vector<double>::Constant(Q.cols(), options.beta + q);
                solver.loading.requireWBCR = true;
            }
            if (mode == "otr")
                solver.loading.kappa = geometry.polytope.radial;
            return report(solver, Q, options);
        }
        if (mode == "bcr-path" || mode == "wbcr-path" || mode == "otr-path")
        {
            SPCA<double, SPCAFixedLoading<
                             double, leastsquares::OTRPathMinimizer<double>>>
                solver;
            if (mode == "wbcr-path")
            {
                solver.loading.kappa =
                    Vector<double>::Constant(Q.cols(), options.beta + q);
                solver.loading.requireWBCR = true;
            }
            if (mode == "otr-path")
                solver.loading.kappa = geometry.polytope.radial;
            return report(solver, Q, options);
        }
        if (mode == "wbcr-envelope" || mode == "otr-envelope")
        {
            SPCA<double, SPCAEnvelopeLoading<double>> solver;
            solver.loading.wbcrOnly = mode == "wbcr-envelope";
            if (solver.loading.wbcrOnly)
                solver.loading.wbcrQVertices =
                    Matrix<double>::Constant(Q.cols(), 1, q);
            solver.loading.options.maximumIterations = 100;
            return report(solver, Q, options);
        }
        std::cerr << "engine must be bcr, wbcr, otr, bcr-path, wbcr-path, "
                     "otr-path, wbcr-envelope or otr-envelope\n";
        return 2;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
