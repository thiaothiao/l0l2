/** @file
 * @brief Shared Python enums and cooperative cancellation for every native
 * solver family.
 */
#include "partition_binding_utils.hpp"
#include "solver_models.hpp"
#include "spca.hpp"
#include <l0l2/leastsquares/branchandbound/engine.hpp>
#include <l0l2/leastsquares/curvatureselection.hpp>
#include <l0l2/leastsquares/partitioned.hpp>

namespace l0l2::python
{
    void bindSolverEnums(pybind11::module_ &module)
    {
        namespace py = pybind11;
        namespace ls = linearmodel::leastsquares;
        using P = PythonPath<double>;
        py::enum_<ls::PartitionExecution>(module, "PartitionExecution")
            .value("ExplicitStates", ls::PartitionExecution::ExplicitStates)
            .value("EliminateSelected",
                   ls::PartitionExecution::EliminateSelected);
        py::enum_<ls::PartitionReductionStatus>(module,
                                                "PartitionReductionStatus")
            .value("NotRequested", ls::PartitionReductionStatus::NotRequested)
            .value("Applied", ls::PartitionReductionStatus::Applied)
            .value("UnsupportedZeroRidge",
                   ls::PartitionReductionStatus::UnsupportedZeroRidge)
            .value("UnsupportedExtraRidge",
                   ls::PartitionReductionStatus::UnsupportedExtraRidge);
        py::enum_<ls::PartitionCapability>(module, "PartitionCapability")
            .value("Unsupported", ls::PartitionCapability::Unsupported)
            .value("PaidSupport", ls::PartitionCapability::PaidSupport);
        py::enum_<ls::GapNormalization>(module, "GapNormalization")
            .value("RelativePrimal", ls::GapNormalization::RelativePrimal)
            .value("MaxOnePrimal", ls::GapNormalization::MaxOnePrimal);
        py::enum_<ls::CurvatureParameterConvention>(
            module, "CurvatureParameterConvention")
            .value("DirectQ", ls::CurvatureParameterConvention::DirectQ)
            .value("CanonicalKappa",
                   ls::CurvatureParameterConvention::CanonicalKappa);
        py::class_<ls::CoordinatePartition>(module, "CoordinatePartition")
            .def(py::init([](Index columns, const py::object &states) {
                     return ls::CoordinatePartition(ccdRestrictions(states),
                                                    columns);
                 }),
                 py::arg("columns"), py::arg("states") = py::none())
            .def_property_readonly("states",
                                   [](const ls::CoordinatePartition &value) {
                                       return ccdStateValues(value.states);
                                   })
            .def_readonly("allowed", &ls::CoordinatePartition::allowed)
            .def_readonly("undecided", &ls::CoordinatePartition::undecided)
            .def_readonly("selected", &ls::CoordinatePartition::selected)
            .def_readonly("excluded", &ls::CoordinatePartition::excluded)
            .def_readonly("originalToAllowed",
                          &ls::CoordinatePartition::originalToAllowed)
            .def_readonly("originalToUndecided",
                          &ls::CoordinatePartition::originalToUndecided)
            .def_readonly("identity", &ls::CoordinatePartition::identity);
        py::enum_<ls::CoordinateDescentStatus>(module,
                                               "CoordinateDescentStatus")
            .value("Converged", ls::CoordinateDescentStatus::Converged)
            .value("SweepLimit", ls::CoordinateDescentStatus::SweepLimit)
            .value("Stagnated", ls::CoordinateDescentStatus::Stagnated)
            .value("NumericalFailure",
                   ls::CoordinateDescentStatus::NumericalFailure);
        using Point =
            ls::DirectQWeightedBCRRegressor<double, PythonCurvatureTie>;
        py::enum_<Point::Status>(module, "CurvatureSolveStatus")
            .value("Converged", Point::Status::Converged)
            .value("SweepLimit", Point::Status::SweepLimit)
            .value("Stagnated", Point::Status::Stagnated)
            .value("NumericalFailure", Point::Status::NumericalFailure);
        py::enum_<PathModelKind>(module, "PathModelKind")
            .value("BCR", PathModelKind::BCR)
            .value("LegacyWeighted", PathModelKind::LegacyWeighted)
            .value("DirectQ", PathModelKind::DirectQ)
            .value("CanonicalKappa", PathModelKind::CanonicalKappa);
        py::enum_<CurvatureTiePolicy>(module, "CurvatureTiePolicy")
            .value("Closest", CurvatureTiePolicy::Closest)
            .value("Zero", CurvatureTiePolicy::Zero)
            .value("Threshold", CurvatureTiePolicy::Threshold)
            .value("Midpoint", CurvatureTiePolicy::Midpoint);
        py::enum_<BBBoundFamily>(module, "BBBoundFamily")
            .value("BCR", BBBoundFamily::BCR)
            .value("StateBCR", BBBoundFamily::StateBCR)
            .value("WBCR", BBBoundFamily::WBCR)
            .value("OTR", BBBoundFamily::OTR)
            .value("StateWBCR", BBBoundFamily::StateWBCR);
        py::enum_<CurvatureProjectionBackend>(module,
                                              "CurvatureProjectionBackend")
            .value("Unavailable", CurvatureProjectionBackend::Unavailable)
            .value("Orthogonal", CurvatureProjectionBackend::Orthogonal);
        py::enum_<typename P::StoppingMode>(module, "PathStoppingMode")
            .value("FirstPositive", P::StoppingMode::FirstPositive)
            .value("RegimeOptimal", P::StoppingMode::RegimeOptimal);
        py::enum_<typename P::Selection>(module, "PathSelection")
            .value("Fast", P::Selection::Fast)
            .value("Deterministic", P::Selection::Deterministic);
        py::enum_<typename P::Status>(module, "PathStatus")
            .value("Complete", P::Status::Complete)
            .value("ExhaustedSearch", P::Status::ExhaustedSearch)
            .value("SegmentLimit", P::Status::SegmentLimit)
            .value("NumericalFailure", P::Status::NumericalFailure)
            .value("RelocationRequired", P::Status::RelocationRequired)
            .value("SearchInconclusive", P::Status::SearchInconclusive)
            .value("WorkLimit", P::Status::WorkLimit)
            .value("Cancelled", P::Status::Cancelled)
            .value("UnsupportedBoundaryPath",
                   P::Status::UnsupportedBoundaryPath);
        py::enum_<typename P::Result::Representative>(module,
                                                      "PathRepresentative")
            .value("Left", P::Result::Representative::Left)
            .value("Right", P::Result::Representative::Right)
            .value("Midpoint", P::Result::Representative::Midpoint)
            .value("Interval", P::Result::Representative::Interval);
        py::enum_<ls::PathRelocation>(module, "PathRelocation")
            .value("Disabled", ls::PathRelocation::Disabled)
            .value("Exhaustive", ls::PathRelocation::Exhaustive);
        py::enum_<ls::PathProgress>(module, "PathProgress")
            .value("Fast", ls::PathProgress::Fast)
            .value("Hybrid", ls::PathProgress::Hybrid)
            .value("CertifiedFullCell", ls::PathProgress::CertifiedFullCell);
        py::enum_<ls::CurvatureFeasibility>(module, "CurvatureFeasibility")
            .value("FeasibleWithinTolerance",
                   ls::CurvatureFeasibility::FeasibleWithinTolerance)
            .value("Infeasible", ls::CurvatureFeasibility::Infeasible)
            .value("Indeterminate", ls::CurvatureFeasibility::Indeterminate);
        py::enum_<ls::CurvatureSelectionStatus>(module,
                                                "CurvatureSelectionStatus")
            .value("Selected", ls::CurvatureSelectionStatus::Selected)
            .value("Unsupported", ls::CurvatureSelectionStatus::Unsupported)
            .value("Infeasible", ls::CurvatureSelectionStatus::Infeasible)
            .value("Indeterminate", ls::CurvatureSelectionStatus::Indeterminate)
            .value("InnerInconclusive",
                   ls::CurvatureSelectionStatus::InnerInconclusive)
            .value("WorkLimit", ls::CurvatureSelectionStatus::WorkLimit);
        py::enum_<ls::CurvatureCertificateStatus>(module,
                                                  "CurvatureCertificateStatus")
            .value("NumericalEstimate",
                   ls::CurvatureCertificateStatus::NumericalEstimate)
            .value("ExternallyCertified",
                   ls::CurvatureCertificateStatus::ExternallyCertified);
        py::enum_<ls::OTRDomainScope>(module, "OTRDomainScope")
            .value("ContractedPolytope", ls::OTRDomainScope::ContractedPolytope)
            .value("UncontractedPolytope",
                   ls::OTRDomainScope::UncontractedPolytope)
            .value("FullOTR", ls::OTRDomainScope::FullOTR)
            .value("WBCR", ls::OTRDomainScope::WBCR);
        py::enum_<ls::OTRAtomKind>(module, "OTRAtomKind")
            .value("Zero", ls::OTRAtomKind::Zero)
            .value("Coordinate", ls::OTRAtomKind::Coordinate)
            .value("Radial", ls::OTRAtomKind::Radial)
            .value("BCR", ls::OTRAtomKind::BCR)
            .value("ShiftedWBCR", ls::OTRAtomKind::ShiftedWBCR);
        py::enum_<ls::OTRSpectralMethod>(module, "OTRSpectralMethod")
            .value("Eigen", ls::OTRSpectralMethod::Eigen)
            .value("GramIteration", ls::OTRSpectralMethod::GramIteration);
        py::enum_<ls::OTRBuildStatus>(module, "OTRBuildStatus")
            .value("Built", ls::OTRBuildStatus::Built)
            .value("NumericalFailure", ls::OTRBuildStatus::NumericalFailure);
        py::enum_<ls::OTRInnerStatus>(module, "OTRInnerStatus")
            .value("Converged", ls::OTRInnerStatus::Converged)
            .value("WorkLimit", ls::OTRInnerStatus::WorkLimit)
            .value("UnsupportedBoundary",
                   ls::OTRInnerStatus::UnsupportedBoundary)
            .value("NumericalFailure", ls::OTRInnerStatus::NumericalFailure)
            .value("UnsupportedPartition",
                   ls::OTRInnerStatus::UnsupportedPartition);
        py::enum_<ls::OTRSolveStatus>(module, "OTRSolveStatus")
            .value("NumericalGapReached",
                   ls::OTRSolveStatus::NumericalGapReached)
            .value("CertifiedGapReached",
                   ls::OTRSolveStatus::CertifiedGapReached)
            .value("ZeroDataCertified", ls::OTRSolveStatus::ZeroDataCertified)
            .value("WorkLimit", ls::OTRSolveStatus::WorkLimit)
            .value("InnerInconclusive", ls::OTRSolveStatus::InnerInconclusive)
            .value("UnsupportedBoundary",
                   ls::OTRSolveStatus::UnsupportedBoundary)
            .value("NumericalFailure", ls::OTRSolveStatus::NumericalFailure);
        py::enum_<ls::HeuristicStatus>(module, "HeuristicStatus")
            .value("Skipped", ls::HeuristicStatus::Skipped)
            .value("Completed", ls::HeuristicStatus::Completed)
            .value("BudgetStopped", ls::HeuristicStatus::BudgetStopped)
            .value("Cancelled", ls::HeuristicStatus::Cancelled)
            .value("Failed", ls::HeuristicStatus::Failed);
        py::enum_<ls::BCRCandidateStart>(module, "BCRCandidateStart")
            .value("Primary", ls::BCRCandidateStart::Primary)
            .value("Inherited", ls::BCRCandidateStart::Inherited)
            .value("Incumbent", ls::BCRCandidateStart::Incumbent)
            .value("Zero", ls::BCRCandidateStart::Zero);
        py::class_<ls::HeuristicOutcome>(module, "HeuristicOutcome")
            .def_readonly("status", &ls::HeuristicOutcome::status)
            .def_readonly("sweeps", &ls::HeuristicOutcome::sweeps)
            .def_readonly("refits", &ls::HeuristicOutcome::refits)
            .def_readonly("candidates", &ls::HeuristicOutcome::candidates)
            .def_readonly("improvements", &ls::HeuristicOutcome::improvements)
            .def_readonly("nodeIdentity", &ls::HeuristicOutcome::nodeIdentity)
            .def_readonly("seconds", &ls::HeuristicOutcome::seconds)
            .def_readonly("objectiveDecrease",
                          &ls::HeuristicOutcome::objectiveDecrease);
        py::enum_<ls::BBReliability>(module, "BBReliability")
            .value("Numerical", ls::BBReliability::Numerical)
            .value("Strict", ls::BBReliability::Strict);
        py::enum_<ls::BBSearchStatus>(module, "BBSearchStatus")
            .value("GapReached", ls::BBSearchStatus::GapReached)
            .value("FrontierExhausted", ls::BBSearchStatus::FrontierExhausted)
            .value("NodeLimit", ls::BBSearchStatus::NodeLimit)
            .value("BoundFailure", ls::BBSearchStatus::BoundFailure)
            .value("StrictUnresolvedLeaves",
                   ls::BBSearchStatus::StrictUnresolvedLeaves);
        py::enum_<ls::CoordinateState>(module, "CoordinateState")
            .value("Unknown", ls::CoordinateState::Unknown)
            .value("Zero", ls::CoordinateState::Zero)
            .value("Nonzero", ls::CoordinateState::Nonzero);
        py::class_<std::stop_token>(module, "CancellationToken")
            .def(py::init<>())
            .def("stopRequested", &std::stop_token::stop_requested)
            .def("stopPossible", &std::stop_token::stop_possible);
        py::class_<std::stop_source>(module, "CancellationSource")
            .def(py::init<>())
            .def("requestStop", &std::stop_source::request_stop)
            .def("stopRequested", &std::stop_source::stop_requested)
            .def("token", &std::stop_source::get_token);
        module.attr("InnerSolver") = module.attr("SPCAInnerSolver");
        module.attr("BCRNEWStatus") = module.attr("PathStatus");
    }
} // namespace l0l2::python
