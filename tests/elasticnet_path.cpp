#include <cmath>
#include <iostream>
#include <l0l2/leastsquares/cycliccoordinatedescent/elasticnet.hpp>
#include <l0l2/leastsquares/linear/elasticnetpath.hpp>
#include <random>
#include <stdexcept>

using namespace l0l2;
using namespace l0l2::linearmodel::leastsquares;

void require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

template <class S>
void compare(const Matrix<S> &a, const Vector<S> &b,
             const typename ElasticNetPath<S>::Result &path, S beta,
             bool intercept)
{
    using Solver = ElasticNetPath<S>;
    if (path.status != Solver::Status::Complete)
    {
        std::cerr << "status " << int(path.status) << " message "
                  << path.message << " segments " << path.segments.size()
                  << " assignments " << path.assignments << " gamma "
                  << (path.solution ? path.solution->gamma : S(-1)) << '\n';
    }
    require(path.status == Solver::Status::Complete && path.fullPath,
            "path incomplete");
    const S epsilon = std::same_as<S, float> ? S(2e-3) : S(3e-7);
    for (S fraction :
         {S(0), S(.03), S(.17), S(.41), S(.73), S(.98), S(1), S(1.5)})
    {
        const S gamma = path.gammaZero * fraction;
        auto point = path.solutionAtGamma(gamma);
        require(point.has_value(), "stored coverage gap");
        typename ELASTICNETRegressor<S>::Param param(
            gamma, beta, intercept, Strategy::SequentialFromZeroSolution,
            std::same_as<S, float> ? S(1e-6) : S(1e-11), 100000, S(1e-8),
            100000);
        const auto reference = ELASTICNETRegressor<S>(param).fit(a, b);
        if ((point->x - reference.x).norm() >
            epsilon * (1 + reference.x.norm()))
            std::cerr << "gamma " << gamma << " x " << point->x.transpose()
                      << " ref " << reference.x.transpose() << '\n';
        require((point->x - reference.x).norm() <=
                    epsilon * (1 + reference.x.norm()),
                "CCD coefficients mismatch");
        const S loss =
            (a * point->x + Vector<S>::Constant(b.size(), point->intercept) - b)
                .squaredNorm();
        require(std::abs(loss - point->evaluation.loss) <= epsilon * (1 + loss),
                "query loss mismatch");
        require(std::abs(point->evaluation.gap) <=
                    epsilon * (1 + point->evaluation.primal),
                "query dual gap");
        require(point->evaluation.normalizedKkt <= epsilon, "query KKT");
    }
    for (const auto &segment : path.segments)
    {
        require(segment.begin.gamma != segment.end.gamma,
                "zero-length segment accepted");
        for (S fraction : {S(0), S(.2), S(.5), S(.8), S(1)})
        {
            const S gamma = (1 - fraction) * segment.begin.gamma +
                            fraction * segment.end.gamma;
            auto point = path.solutionAtGamma(gamma);
            require(point && point->evaluation.normalizedKkt <= epsilon,
                    "segment KKT failure");
        }
    }
}

template <class S> void run()
{
    using Solver = ElasticNetPath<S>;
    typename Solver::Param options;
    options.betaPrime = S(.7);
    options.tolerance = std::same_as<S, float> ? S(2e-6) : S(1e-10);
    Matrix<S> a(3, 4);
    a << 1, 1, 0, .2, 0, 0, 1, .1, .2, .2, .3, 1;
    Vector<S> b(3);
    b << 2, -1, .4;
    for (auto strategy : {Strategy::SequentialFromZeroSolution,
                          Strategy::SequentialFromL2Solution})
        for (bool gram : {false, true})
            for (bool reuse : {false, true})
            {
                options.strategy = strategy;
                options.avoidGram = !gram;
                options.reuseFactors = reuse;
                auto result = Solver(options).fit(a, b);
                compare<S>(a, b, result, options.betaPrime, false);
                const S target = result.gammaZero * S(.37);
                auto targetResult = Solver(options).fitAt(a, b, target);
                require(targetResult.status == Solver::Status::Complete &&
                            !targetResult.fullPath,
                        "target solve incomplete");
                require(targetResult.solution->gamma == target,
                        "target clipping failed");
                require((targetResult.solution->x -
                         result.solutionAtGamma(target)->x)
                                .norm() < S(.002),
                        "target point mismatch");
                const S gap = strategy == Strategy::SequentialFromL2Solution
                                  ? (target + result.gammaZero) / 2
                                  : target / 2;
                require(!targetResult.solutionAtGamma(gap),
                        "partial path fabricated coverage");
            }
    for (unsigned workers : {1u, 3u})
        for (auto selection :
             {Solver::Selection::Fast, Solver::Selection::Deterministic})
        {
            options.strategy = Strategy::SequentialFromZeroSolution;
            options.workers = workers;
            options.selection = selection;
            options.blockingAcceleration = false;
            auto result = Solver(options).fit(a, b);
            compare<S>(a, b, result, options.betaPrime, false);
            require(result.boundarySearches > 0, "fallback was not exercised");
        }
    options = typename Solver::Param{};
    options.betaPrime = 1;
    options.tolerance = std::same_as<S, float> ? S(2e-6) : S(1e-10);
    Matrix<S> eye = Matrix<S>::Identity(2, 2);
    Vector<S> response(2);
    response << 3, -1;
    for (auto strategy : {Strategy::SequentialFromZeroSolution,
                          Strategy::SequentialFromL2Solution})
    {
        options.strategy = strategy;
        const auto path = Solver(options).fit(eye, response);
        require(path.fullPath && path.gammaZero == 6, "orthogonal endpoint");
        require(path.segments.size() == 2, "orthogonal segment count");
        for (S gamma : {S(0), S(1), S(2), S(4), S(6), S(10)})
        {
            auto point = path.solutionAtGamma(gamma);
            Vector<S> expected(2);
            expected << std::max(S(0), S(3) - gamma / 2) / 2,
                -std::max(S(0), S(1) - gamma / 2) / 2;
            require((point->x - expected).norm() < S(1e-5),
                    "orthogonal exact formula");
        }
    }
    Matrix<S> centered(6, 3);
    centered.topRows(3) = Matrix<S>::Identity(3, 3);
    centered.bottomRows(3) = -Matrix<S>::Identity(3, 3);
    Vector<S> coefficients(3);
    coefficients << 1, 2, 3;
    Vector<S> targets =
        centered * coefficients + Vector<S>::Constant(6, S(2.5));
    options.withIntercept = true;
    compare<S>(centered, targets, Solver(options).fit(centered, targets), 1,
               true);
    auto constant =
        Solver(options).fit(centered, Vector<S>::Constant(6, S(2.5)));
    require(constant.fullPath && constant.segments.empty() &&
                constant.solutionAtGamma(S(99))->intercept == S(2.5),
            "constant centered response");
    options.withIntercept = false;
    options.maximumSegments = 1;
    require(Solver(options).fit(eye, response).status ==
                Solver::Status::SegmentLimit,
            "segment budget");
    options.maximumAssignments = 1;
    options.strategy = Strategy::SequentialFromZeroSolution;
    options.maximumSegments = 100;
    options.blockingAcceleration = false;
    require(Solver(options).fit(eye, response).status ==
                Solver::Status::WorkLimit,
            "assignment budget");
    std::stop_source cancellation;
    cancellation.request_stop();
    options.cancellation = cancellation.get_token();
    require(Solver(options).fit(eye, response).status ==
                Solver::Status::Cancelled,
            "cancellation");
    bool rejected = false;
    try
    {
        options.betaPrime = 0;
        Solver invalid(options);
    }
    catch (const std::invalid_argument &)
    {
        rejected = true;
    }
    require(rejected, "zero ridge accepted");

    Matrix<S> dropout(5, 4);
    dropout << -.3010582763816328, -.7113582341270167, .42039150050069357,
        1.096912847677868, .7305814044668544, 1.5651866017214282,
        .5025708238643681, -1.5536410230758098, .1794176251857665,
        1.0023841664453432, .668058047755868, .07020885523011063,
        .13534301312061703, .11222742710913708, -1.7653272886141715,
        -.8340529984473163, .5179054855354038, 1.1437108962293636,
        -.7984316677521215, -.5777889739934093;
    Vector<S> dropoutTargets(5);
    dropoutTargets << .36612369390864236, .3813373440736956,
        -.22430668632127354, -.8162416945653199, .7306479479671639;
    for (auto strategy : {Strategy::SequentialFromZeroSolution,
                          Strategy::SequentialFromL2Solution})
    {
        typename Solver::Param p;
        p.betaPrime = S(.03);
        p.strategy = strategy;
        p.tolerance = std::same_as<S, float> ? S(2e-6) : S(1e-10);
        auto warm = Solver(p).fit(dropout, dropoutTargets);
        compare<S>(dropout, dropoutTargets, warm, p.betaPrime, false);
        require(
            (warm.solutionAtGamma(S(.2))->x.array().abs() > S(1e-5)).count() ==
                    3 &&
                (warm.solutionAtGamma(S(.33))->x.array().abs() > S(1e-5))
                        .count() == 4,
            "nonmonotone support/dropout lost");
        p.reuseFactors = false;
        const auto cold = Solver(p).fit(dropout, dropoutTargets);
        require(warm.updates > 0 && cold.updates == 0 &&
                    warm.factorizations <= cold.factorizations,
                "local factor updates not reused");
        require(
            (warm.solutionAtGamma(S(.33))->x - cold.solutionAtGamma(S(.33))->x)
                    .norm() < S(.001),
            "cold and updated factors differ");
    }
    typename Solver::Param invalidGeometryOptions;
    for (auto strategy : {Strategy::SequentialFromZeroSolution,
                          Strategy::SequentialFromL2Solution})
    {
        typename Solver::Param guarded;
        guarded.strategy = strategy;
        guarded.maximumFactorUpdates = 1;
        Matrix<S> tied = Matrix<S>::Identity(4, 4);
        Vector<S> tiedResponse(4);
        tiedResponse << 2, 2, 1, 1;
        auto tiedPath = Solver(guarded).fit(tied, tiedResponse);
        require(tiedPath.fullPath && tiedPath.updates == 0,
                "simultaneous changes exceeded the factor update-chain limit");
    }
    const auto overflow =
        Solver(invalidGeometryOptions)
            .fit(Matrix<S>::Zero(2, 1),
                 Vector<S>::Constant(2, std::numeric_limits<S>::max() / 2));
    require(overflow.status == Solver::Status::NumericalFailure &&
                !overflow.zero && !overflow.solutionAtGamma(1) &&
                !overflow.message.empty(),
            "failed endpoint leaked into analytic coverage");
    const auto analytic = Solver().fitAt(eye, response, S(100));
    require(analytic.solution && analytic.solution->gamma == 100 &&
                analytic.segments.empty() && !analytic.ridge,
            "analytic high target performed unnecessary ridge continuation");
    const auto ridgeOnly = Solver().fitAt(eye, response, S(0));
    require(ridgeOnly.solution && ridgeOnly.ridge &&
                ridgeOnly.segments.empty() && ridgeOnly.solution->gamma == 0,
            "analytic ridge target continued unnecessarily");
    typename Solver::Param difficult;
    difficult.betaPrime = std::numeric_limits<S>::epsilon() / 4;
    difficult.tolerance = std::same_as<S, float> ? S(2e-6) : S(1e-10);
    const auto nearSingular =
        Solver(difficult).fit(Matrix<S>::Ones(1, 2), Vector<S>::Ones(1));
    require(nearSingular.rankFallbacks > 0,
            "augmented rank fallback not exercised");
    require(nearSingular.status == Solver::Status::Complete ||
                nearSingular.status == Solver::Status::NumericalFailure ||
                nearSingular.status == Solver::Status::SearchInconclusive,
            "near-singular solve silently exhausted or fabricated coverage");
    for (S bad : {S(-1), std::numeric_limits<S>::quiet_NaN(),
                  std::numeric_limits<S>::infinity()})
    {
        bool refused = false;
        try
        {
            (void)analytic.solutionAtGamma(bad);
        }
        catch (const std::invalid_argument &)
        {
            refused = true;
        }
        require(refused, "invalid stored query accepted");
    }

    std::mt19937 random(184);
    std::normal_distribution<double> normal;
    for (int trial = 0; trial < 12; ++trial)
    {
        Matrix<S> design(3 + trial % 3, 4);
        Vector<S> responseRandom(design.rows());
        for (auto &value : design.reshaped())
            value = S(normal(random));
        for (auto &value : responseRandom)
            value = S(normal(random));
        for (auto strategy : {Strategy::SequentialFromZeroSolution,
                              Strategy::SequentialFromL2Solution})
        {
            typename Solver::Param p;
            p.betaPrime = S(.13);
            p.strategy = strategy;
            p.stopping = trial % 2 ? Solver::StoppingMode::FirstPositive
                                   : Solver::StoppingMode::RegimeOptimal;
            p.tolerance = std::same_as<S, float> ? S(2e-6) : S(1e-10);
            p.withIntercept = trial % 2;
            p.avoidGram = trial % 3 != 0;
            auto result = Solver(p).fit(design, responseRandom);
            compare<S>(design, responseRandom, result, p.betaPrime,
                       p.withIntercept);
        }
    }
}

int main()
{
    try
    {
        run<float>();
        run<double>();
        std::cout << "Elastic Net continuation comparisons passed\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
