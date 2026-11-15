/** @file
 * @brief Once-only exact cardinality arithmetic, state and proof registrations.
 */
#include "solvers.hpp"
#include <l0l2/leastsquares/cardinality/state.hpp>
#include <pybind11/stl.h>

namespace l0l2::python
{
    void bindCardinalityCommon(pybind11::module_ &module)
    {
        namespace py = pybind11;
        namespace ls = linearmodel::leastsquares;
        using Rational = ls::CardinalityRational;
        using Region = ls::CardinalityRegion;
        using Record = ls::CardinalityRecord;
        using Segment = ls::CardinalitySegment;
        using MergedSegment = ls::CardinalityMergedSegment;
        using Handshake = ls::CardinalityHandshake;
        using Proof = ls::CardinalityProof;
        using Pending = ls::CardinalityPendingInterval;
        py::class_<Rational>(module, "CardinalityRational")
            .def(py::init<const std::string &>(), py::arg("exact"))
            .def("__str__", [](const Rational &value) { return value.str(); })
            .def("__repr__",
                 [](const Rational &value) {
                     return "CardinalityRational('" + value.str() + "')";
                 })
            .def("__float__", [](const Rational &value) {
                return value.convert_to<double>();
            });
        py::enum_<ls::CardinalityStatus>(module, "CardinalityStatus")
            .value("Initial", ls::CardinalityStatus::Initial)
            .value("InProgress", ls::CardinalityStatus::InProgress)
            .value("Solved", ls::CardinalityStatus::Solved)
            .value("SolvedEmpty", ls::CardinalityStatus::SolvedEmpty)
            .value("Unknown", ls::CardinalityStatus::Unknown);
        py::enum_<ls::CardinalityPathStatus>(module, "CardinalityPathStatus")
            .value("Ready", ls::CardinalityPathStatus::Ready)
            .value("Partial", ls::CardinalityPathStatus::Partial)
            .value("Complete", ls::CardinalityPathStatus::Complete)
            .value("Cancelled", ls::CardinalityPathStatus::Cancelled)
            .value("Failure", ls::CardinalityPathStatus::Failure)
            .value("RecordingFailure",
                   ls::CardinalityPathStatus::RecordingFailure);
        py::enum_<ls::CardinalityProofKind>(module, "CardinalityProofKind")
            .value("Refit", ls::CardinalityProofKind::Refit)
            .value("RidgeEndpoint", ls::CardinalityProofKind::RidgeEndpoint)
            .value("ZeroEndpoint", ls::CardinalityProofKind::ZeroEndpoint)
            .value("PointLower", ls::CardinalityProofKind::PointLower)
            .value("PointOptimal", ls::CardinalityProofKind::PointOptimal)
            .value("InterceptLower", ls::CardinalityProofKind::InterceptLower)
            .value("AdjacentSlopes", ls::CardinalityProofKind::AdjacentSlopes)
            .value("Handshake", ls::CardinalityProofKind::Handshake)
            .value("Segment", ls::CardinalityProofKind::Segment)
            .value("GlobalExclusion", ls::CardinalityProofKind::GlobalExclusion)
            .value("RidgeUniqueness", ls::CardinalityProofKind::RidgeUniqueness)
            .value("FullActivity", ls::CardinalityProofKind::FullActivity)
            .value("CompletionWitness",
                   ls::CardinalityProofKind::CompletionWitness)
            .value("CompletionExhausted",
                   ls::CardinalityProofKind::CompletionExhausted)
            .value("RidgeGrowth", ls::CardinalityProofKind::RidgeGrowth);
        py::class_<Region>(module, "CardinalityRegion")
            .def_readonly("lower", &Region::lower)
            .def_readonly("upper", &Region::upper)
            .def_readonly("includeLower", &Region::includeLower)
            .def_readonly("includeUpper", &Region::includeUpper)
            .def_readonly("empty", &Region::empty);
        py::class_<Record>(module, "CardinalityRecord")
            .def_readonly("status", &Record::status)
            .def_readonly("bestActualCandidate", &Record::bestActualCandidate)
            .def_readonly("interceptLower", &Record::interceptLower)
            .def_readonly("interceptUpper", &Record::interceptUpper)
            .def_readonly("queryRho", &Record::queryRho)
            .def_readonly("possibleActivity", &Record::possibleActivity)
            .def_readonly("certifiedActivity", &Record::certifiedActivity)
            .def_readonly("completeActivity", &Record::completeActivity)
            .def_readonly("evidence", &Record::evidence)
            .def_readonly("version", &Record::version);
        py::class_<Segment>(module, "CardinalitySegment")
            .def_readonly("domain", &Segment::domain)
            .def_readonly("support", &Segment::support)
            .def_readonly("proof", &Segment::proof);
        py::class_<MergedSegment>(module, "CardinalityMergedSegment")
            .def_readonly("domain", &MergedSegment::domain)
            .def_readonly("support", &MergedSegment::support)
            .def_readonly("proofs", &MergedSegment::proofs);
        py::class_<Handshake>(module, "CardinalityHandshake")
            .def_readonly("rho", &Handshake::rho)
            .def_readonly("value", &Handshake::value)
            .def_readonly("witnesses", &Handshake::witnesses)
            .def_readonly("proof", &Handshake::proof);
        py::class_<Proof>(module, "CardinalityProof")
            .def_readonly("id", &Proof::id)
            .def_readonly("kind", &Proof::kind)
            .def_readonly("domain", &Proof::domain)
            .def_readonly("dependencies", &Proof::dependencies)
            .def_readonly("supports", &Proof::supports)
            .def_readonly("lower", &Proof::lower)
            .def_readonly("upper", &Proof::upper)
            .def_readonly("sourceTask", &Proof::sourceTask);
        py::class_<Pending>(module, "CardinalityPendingInterval")
            .def_readonly("task", &Pending::task)
            .def_readonly("version", &Pending::version)
            .def_readonly("domain", &Pending::domain)
            .def_readonly("left", &Pending::left)
            .def_readonly("right", &Pending::right)
            .def_readonly("rho", &Pending::rho)
            .def_readonly("lower", &Pending::lower)
            .def_readonly("upper", &Pending::upper);
    }
} // namespace l0l2::python
