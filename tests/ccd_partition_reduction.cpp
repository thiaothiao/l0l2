#include <iostream>
#include <l0l2/leastsquares/partitioned.hpp>
using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;
namespace
{
    void require(bool ok, const char *message)
    {
        if (!ok)
            throw std::runtime_error(message);
    }
    struct NeverConverged
    {
        bool converged(const CurvatureEvaluation<double> &, double,
                       double) const
        {
            return false;
        }
    };
    void stoppingPolicy()
    {
        using Native = DirectQWeightedBCRRegressor<
            double, ClosestCurvatureTie, ExactCurvatureScalarSolver<double>,
            CurvatureResidualCache<double>, NeverConverged>;
        using Solver = PartitionedCurvatureSolver<double, Native>;
        Native::Param options;
        options.q = Vector<double>::Zero(2);
        options.maximumSweeps = 1;
        CoordinateStates states(2);
        states << CoordinateState::Nonzero, CoordinateState::Unknown;
        Solver::Workspace workspace;
        const auto result = Solver{}.solve(
            Matrix<double>::Identity(2, 2), Vector<double>::Zero(2), options,
            states, workspace, PartitionExecution::EliminateSelected);
        require(result.point &&
                    result.point->status == Native::Status::SweepLimit &&
                    result.point->sweeps == 1,
                "reconstruction overrode the configured stopping policy");
    }
    template <class T> void reduction()
    {
        using Solver = PartitionedCurvatureSolver<T>;
        using Native = DirectQWeightedBCRRegressor<T>;
        Matrix<T> a(5, 3);
        a << 1, 0, 2, 0, 1, -1, 2, -1, 0, -1, 2, 1, 1, 1, -2;
        Vector<T> b(5);
        b << 2, -1, 1, 3, -2;
        CoordinateStates states(3);
        states << CoordinateState::Nonzero, CoordinateState::Unknown,
            CoordinateState::Unknown;
        const T tolerance = std::is_same_v<T, float> ? T(2e-6) : T(1e-10);
        const T error = std::is_same_v<T, float> ? T(4e-4) : T(2e-7);
        for (bool intercept : {false, true})
        {
            typename Native::Param options;
            options.beta = T(.7);
            options.delta = T(.6);
            options.kappa = Vector<T>::Constant(3, T(.7));
            options.withIntercept = intercept;
            options.absoluteTolerance = options.relativeTolerance = tolerance;
            options.recordHistory = true;
            typename Solver::Workspace workspace;
            Solver solver;
            const auto explicitResult =
                solver.solve(a, b, options, states, workspace);
            const auto reduced =
                solver.solve(a, b, options, states, workspace,
                             PartitionExecution::EliminateSelected);
            require(reduced.reduction == PartitionReductionStatus::Applied &&
                        reduced.point.has_value(),
                    "selected reduction did not produce a full point");
            const auto &full = *explicitResult.point, &point = *reduced.point;
            require(point.status == Native::Status::Converged,
                    "recovered full point did not pass node KKT");
            require((point.solution.x - full.solution.x).norm() <
                        error * (1 + full.solution.x.norm()),
                    "explicit/reduced coefficients differ");
            require(std::abs(point.evaluation.relaxationPrimal -
                             full.evaluation.relaxationPrimal) <
                        error *
                            (1 + std::abs(full.evaluation.relaxationPrimal)),
                    "paid offset was lost or counted twice");
            require(reduced.localToOriginal == std::vector<Index>({1, 2}) &&
                        reduced.originalToLocal ==
                            std::vector<Index>({-1, 0, 1}),
                    "reduced maps lost original indices");
            require(point.nodeIdentity == full.nodeIdentity &&
                        reduced.reductionIdentity != 0,
                    "reconstructed model/node provenance differs");
            require(!point.evaluation.certifiedLowerBound,
                    "selected solve manufactured a certified lower bound");
            require(workspace.reduction.factorizations == 1,
                    "selected factorization missing");
            CoordinateStates child = states;
            child[2] = CoordinateState::Zero;
            const auto childPoint =
                solver.solve(a, b, options, child, workspace,
                             PartitionExecution::EliminateSelected, &point);
            require(childPoint.point && childPoint.point->solution.x[2] == 0 &&
                        childPoint.point->warmStartAccepted,
                    "reduced child failed to mask a primal warm start");
            require(workspace.reduction.factorizations == 1 &&
                        workspace.reduction.reuses > 0,
                    "excluded child did not reuse selected factorization");
            options.beta = 0;
            const auto unsupported =
                solver.solve(a, b, options, states, workspace,
                             PartitionExecution::EliminateSelected);
            require(!unsupported.point &&
                        unsupported.reduction ==
                            PartitionReductionStatus::UnsupportedZeroRidge,
                    "zero-ridge reduction assumed an invertible selected Gram");
            options.beta = T(.7);
            options.extraRidge = T(.1);
            const auto fallback =
                solver.solve(a, b, options, states, workspace,
                             PartitionExecution::EliminateSelected);
            require(fallback.point &&
                        fallback.reduction ==
                            PartitionReductionStatus::UnsupportedExtraRidge,
                    "extra-ridge reduction did not disclose its explicit-state "
                    "fallback");
        }
        b.setZero();
        states.setConstant(CoordinateState::Nonzero);
        typename Native::Param options;
        options.beta = T(.7);
        options.delta = T(.6);
        typename Solver::Workspace workspace;
        const auto selected =
            Solver{}.solve(a, b, options, states, workspace,
                           PartitionExecution::EliminateSelected);
        require(selected.point && selected.point->solution.x.isZero(T(0)) &&
                    selected.point->evaluation.originalObjective == 0 &&
                    std::abs(selected.point->evaluation.relaxationPrimal -
                             T(3) * T(.7) * T(.6) * T(.6)) < error,
                "empty reduced problem lost selected-zero node charges");
    }
    void outer()
    {
        Matrix<double> a(4, 3);
        a << 1, 0, 2, 0, 1, -1, 2, -1, 0, -1, 2, 1;
        Vector<double> b(4);
        b << 2, -1, 1, 3;
        CoordinateStates states(3);
        states << CoordinateState::Nonzero, CoordinateState::Unknown,
            CoordinateState::Zero;
        PartitionedOTRSolver<double> solver;
        PartitionedOTRSolver<double>::Workspace workspace;
        OTROptions<double> controls;
        controls.maximumIterations = 3;
        controls.innerTolerance = 1e-9;
        const auto result =
            solver.solve(a, b, .7, .6, states, controls, workspace, true);
        require(result.outer && result.solution && result.evaluation &&
                    result.numericalLower,
                "partition OTR did not retain node evidence");
        require(result.solution->x[2] == 0 &&
                    result.localToOriginal == std::vector<Index>({1}),
                "OTR curvature domain included paid/excluded coordinates");
        require(*result.numericalLower <=
                        result.evaluation->relaxationPrimal + 1e-7 &&
                    !result.certifiedLowerBound,
                "OTR primal or saddle upper was promoted to a certified lower");
        require(result.saddleUpper &&
                    *result.saddleUpper + 1e-7 >= *result.numericalLower,
                "OTR inner lower and scoped saddle upper were mixed");
        require(result.evaluation->originalObjective <=
                    result.evaluation->paidOriginalObjective + 1e-7,
                "OTR candidate counted selected zeros as support");
        states.setConstant(CoordinateState::Nonzero);
        b.setZero();
        const auto terminal =
            solver.solve(a, b, .7, .6, states, controls, workspace);
        require(!terminal.outer && terminal.solution &&
                    terminal.numericalLower &&
                    std::abs(*terminal.numericalLower - 3 * .7 * .36) < 1e-8,
                "all-selected OTR node did not solve the closed ridge leaf");
    }
} // namespace
int main()
{
    try
    {
        reduction<float>();
        reduction<double>();
        stoppingPolicy();
        outer();
        std::cout << "CCD partition reduction regressions passed\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
