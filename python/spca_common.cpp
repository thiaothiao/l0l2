/** @file
 * @brief Python enums for SPCA model choice, termination and objective scope.
 */
#include "spca.hpp"
#include <l0l2/pca/relaxations.hpp>

namespace l0l2::python
{
    void bindSPCACommon(pybind11::module_ &module)
    {
        namespace py = pybind11;
        namespace pca = l0l2::linearmodel;
        py::enum_<SPCAEngine>(module, "SPCAEngine")
            .value("BCR", SPCAEngine::BCR)
            .value("WBCR", SPCAEngine::WBCR)
            .value("OTR", SPCAEngine::OTR)
            .value("WBCREnvelope", SPCAEngine::WBCREnvelope)
            .value("OTREnvelope", SPCAEngine::OTREnvelope);
        py::enum_<SPCAInnerSolver>(module, "SPCAInnerSolver")
            .value("CCD", SPCAInnerSolver::CCD)
            .value("Continuation", SPCAInnerSolver::Continuation);
        py::enum_<SPCAOrthogonalMethod>(module, "SPCAOrthogonalMethod")
            .value("SVD", SPCAOrthogonalMethod::SVD)
            .value("Polar", SPCAOrthogonalMethod::Polar);
        py::enum_<pca::SPCAStatus>(module, "SPCAStatus")
            .value("Converged", pca::SPCAStatus::Converged)
            .value("IterationLimit", pca::SPCAStatus::IterationLimit)
            .value("Stagnated", pca::SPCAStatus::Stagnated)
            .value("InnerFailure", pca::SPCAStatus::InnerFailure)
            .value("UnsupportedRecovery", pca::SPCAStatus::UnsupportedRecovery)
            .value("UnsupportedBoundary", pca::SPCAStatus::UnsupportedBoundary)
            .value("NumericalFailure", pca::SPCAStatus::NumericalFailure);
        py::enum_<pca::SPCALoadingStatus>(module, "SPCALoadingStatus")
            .value("Converged", pca::SPCALoadingStatus::Converged)
            .value("WorkLimit", pca::SPCALoadingStatus::WorkLimit)
            .value("UnsupportedRecovery",
                   pca::SPCALoadingStatus::UnsupportedRecovery)
            .value("UnsupportedBoundary",
                   pca::SPCALoadingStatus::UnsupportedBoundary)
            .value("NumericalFailure",
                   pca::SPCALoadingStatus::NumericalFailure);
        py::enum_<pca::SPCALoadingScope>(module, "SPCALoadingScope")
            .value("FixedCurvature", pca::SPCALoadingScope::FixedCurvature)
            .value("FixedEnvelope", pca::SPCALoadingScope::FixedEnvelope);
        py::enum_<pca::SPCAInputKind>(module, "SPCAInputKind")
            .value("Raw", pca::SPCAInputKind::Raw)
            .value("Gram", pca::SPCAInputKind::Gram)
            .value("Factor", pca::SPCAInputKind::Factor);
    }
} // namespace l0l2::python
