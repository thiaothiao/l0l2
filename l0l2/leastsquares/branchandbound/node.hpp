/** @file
 * @brief Paid-support node identities, centered targets and exact
 * selected-variable reduction.
 */
#pragma once
#include <l0l2/leastsquares/curvature.hpp>
#include <utility>
#include <vector>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Immutable original target, centered once for every node.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBProblem
    {
        Matrix<Scalar>
            data; ///< Centered design, or original without intercept.
        Vector<Scalar>
            targets; ///< Centered response, or original without intercept.
        Vector<Scalar>
            means; ///< Original column means, zero without intercept.
        Scalar responseMean =
            0;            ///< Original response mean, zero without intercept.
        Scalar beta = 1;  ///< Original ridge, never silently perturbed.
        Scalar delta = 0; ///< Fixed original threshold.
        Scalar rho = 0;   ///< Original support cost beta*delta^2.
        bool avoidGram =
            false; ///< Request CCD sample-space reduction/validation.
        bool avoidHessian =
            false; ///< Omit the reduced Hessian, retaining its product queries.
        std::uint64_t identity =
            0; ///< Original target identity, including centering metadata.
        /** @brief Center and identify one original target.
         * @param A Original design.
         * @param b Original response.
         * @param ridge Positive ridge.
         * @param threshold Nonnegative threshold.
         * @param intercept Fit a free intercept.
         */
        BBProblem(const Matrix<Scalar> &A, const Vector<Scalar> &b,
                  Scalar ridge, Scalar threshold, bool intercept = false)
            : BBProblem(A, b, ridge, threshold, intercept, false)
        {
        }
        /** @brief Configure an original target and its optional storage mode.
         * @param A Original design.
         * @param b Original response.
         * @param ridge Positive ridge.
         * @param threshold Nonnegative support threshold.
         * @param intercept Fit a free intercept.
         * @param avoidFeatureGram Use products and sample-space node systems.
         * @param avoidReducedHessian Omit the optional reduced Hessian matrix.
         */
        BBProblem(const Matrix<Scalar> &A, const Vector<Scalar> &b,
                  Scalar ridge, Scalar threshold, bool intercept,
                  bool avoidFeatureGram, bool avoidReducedHessian = false)
            : data(A), targets(b), means(Vector<Scalar>::Zero(A.cols())),
              beta(ridge), delta(threshold), avoidGram(avoidFeatureGram),
              avoidHessian(avoidReducedHessian)
        {
            detail::validateData(A, b);
            detail::validateRidgeBeta(beta);
            if (!std::isfinite(delta) || delta < 0)
                throw std::invalid_argument("invalid BB threshold");
            rho = beta * delta * delta;
            if (!std::isfinite(rho))
                throw std::overflow_error("nonfinite BB support cost");
            if (intercept)
            {
                means = A.colwise().mean();
                responseMean = b.mean();
                data.rowwise() -= means.transpose();
                targets.array() -= responseMean;
            }
            identity = curvatureIdentity<Scalar>(1469598103934665603ULL, beta);
            identity = curvatureIdentity(identity, delta);
            identity = curvatureIdentity(identity, Scalar(A.rows()));
            identity = curvatureIdentity(identity, Scalar(A.cols()));
            for (Scalar v : A.reshaped())
                identity = curvatureIdentity(identity, v);
            for (Scalar v : b)
                identity = curvatureIdentity(identity, v);
            identity = curvatureIdentity(identity, Scalar(intercept));
        }
        /** @brief Evaluate an actual original candidate, counting exact
         * nonzeros.
         * @param x Full coefficient vector; any desired thresholding must
         * already be applied.
         * @return Numerical original objective at its optimal intercept.
         */
        Scalar objective(const Vector<Scalar> &x) const
        {
            if (x.size() != data.cols() || !x.allFinite())
                throw std::invalid_argument("invalid BB candidate");
            const Scalar value = (data * x - targets).squaredNorm() +
                                 beta * x.squaredNorm() +
                                 rho * Scalar((x.array() != 0).count());
            if (!std::isfinite(value))
                throw std::runtime_error("nonfinite BB objective");
            return value;
        }
        /** @brief Reconstruct the original free intercept.
         * @param x Full coefficient vector.
         * @return Intercept consistent with original means.
         */
        Scalar intercept(const Vector<Scalar> &x) const
        {
            return responseMean - means.dot(x);
        }
    };
    /** @brief Moveable node with separate safe and numerical inherited bounds.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBNode
    {
        CoordinateStates
            states; ///< Unknown, selected-paid and excluded coordinates.
        std::uint64_t id = 0; ///< Stable per-search node identifier.
        Scalar lower = 0; ///< Effective lower estimate used by the configured
                          ///< reliability policy.
        Scalar safeLower =
            0; ///< Independently safe bound retained in strict mode.
    };
    /** @brief Ordering preserves equivalent lower bounds when used with
     * multiset.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBNodeCompare
    {
        /** @brief Compare only finite node bounds.
         * @param a Left node.
         * @param b Right node.
         * @return Strict ordering by lower bound; ties are equivalent.
         */
        bool operator()(const BBNode<Scalar> &a, const BBNode<Scalar> &b) const
        {
            return a.lower < b.lower;
        }
    };
    /** @brief Equivalent least-squares and quadratic forms of a paid node.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBReducedNode
    {
        Matrix<Scalar> data;        ///< R_F^(1/2) A_L compatibility design.
        Vector<Scalar> targets;     ///< R_F^(1/2) b compatibility response.
        Matrix<Scalar> hessian;     ///< Optional A_L' R_F A_L + beta I; empty
                                    ///< with avoidHessian or avoidGram.
        Vector<Scalar> correlation; ///< A_L' R_F b.
        Scalar constant =
            0; ///< b' R_F b + rho*|F|, already includes paid support.
        Scalar offset =
            0; ///< Only rho*|F|, added once to compatibility LS results.
        Vector<Scalar> selectedBase;        ///< G_F^-1 A_F' b.
        Matrix<Scalar> selectedCross;       ///< G_F^-1 A_F' A_L.
        Matrix<Scalar> selectedResidualMap; ///< Product mode: selected recovery
                                            ///< from the transformed residual.
        Scalar ridge = 0;          ///< Original ridge for Hessian products.
        bool usesProducts = false; ///< Sample-space recovery; selectedCross
                                   ///< and Hessian are omitted.
        std::vector<Index>
            free; ///< Stable local-to-global map for undecided L.
        std::vector<Index>
            selected; ///< Stable local-to-global map for paid selected F.
        std::uint64_t targetIdentity =
            0; ///< Original unperturbed target identity.
        std::uint64_t nodeIdentity = 0; ///< Search node identity.
        std::uint64_t identity =
            0; ///< Target and complete coordinate-state map identity.
        /** @brief Reconstruct the selected optimum, leaving excluded
         * coordinates exactly zero.
         * @param problem Original centered target.
         * @param y Reduced undecided point.
         * @return Full coefficients and original intercept.
         */
        Solution<Scalar> reconstruct(const BBProblem<Scalar> &problem,
                                     const Vector<Scalar> &y) const
        {
            if (targetIdentity != problem.identity ||
                y.size() != Index(free.size()))
                throw std::invalid_argument(
                    "BB reconstruction identity mismatch");
            Solution<Scalar> point(problem.delta,
                                   Vector<Scalar>::Zero(problem.data.cols()));
            for (std::size_t j = 0; j < free.size(); ++j)
                point.x[free[j]] = y[Index(j)];
            const Vector<Scalar> fitted =
                usesProducts
                    ? Vector<Scalar>(selectedResidualMap * (targets - data * y))
                    : Vector<Scalar>(selectedBase - selectedCross * y);
            for (std::size_t j = 0; j < selected.size(); ++j)
                point.x[selected[j]] = fitted[Index(j)];
            point.intercept = problem.intercept(point.x);
            return point;
        }
        /** @brief Apply the reduced Hessian without constructing it.
         * @param y Reduced coefficient vector.
         * @return (data^T*data+ridge*I)*y.
         */
        Vector<Scalar> applyHessian(const Vector<Scalar> &y) const
        {
            if (y.size() != data.cols() || !y.allFinite())
                throw std::invalid_argument("invalid reduced Hessian argument");
            return data.transpose() * (data * y) + ridge * y;
        }
        /** @brief Evaluate a reduced quadratic form using a design product.
         * @param y Reduced coefficient vector.
         * @return ||data*y||^2+ridge*||y||^2.
         */
        Scalar quadraticForm(const Vector<Scalar> &y) const
        {
            if (y.size() != data.cols() || !y.allFinite())
                throw std::invalid_argument(
                    "invalid reduced quadratic argument");
            return (data * y).squaredNorm() + ridge * y.squaredNorm();
        }
    };
    /** @brief Worker-local dense compatibility reduction; selected
     * factorizations are reused for excluded children.
     * @tparam Scalar Floating-point type.
     */
    template <std::floating_point Scalar> struct BBDenseReducer
    {
        static constexpr bool supportsAvoidGram =
            true; ///< Optional sample-space backend.
        static constexpr bool supportsAvoidHessian =
            true; ///< Optional omission of the reduced Hessian.
        /** @brief Selected-system cache, invalidated by target identity or
         * selected-index changes. */
        struct Workspace
        {
            std::uint64_t target = 0;    ///< Cached original target identity.
            std::vector<Index> selected; ///< Cached stable selected indices.
            Matrix<Scalar> columns;      ///< Selected centered design.
            Eigen::LDLT<Matrix<Scalar>>
                factor;                     ///< Selected ridge factorization.
            Eigen::LLT<Matrix<Scalar>> sampleFactor; ///< beta*I+A_F*A_F^T.
            bool productMode = false; ///< Cache factorization convention.
            bool sampleReady =
                false; ///< True only after successful assembly/factorization.
            std::size_t factorizations = 0; ///< Per-worker factorization count.
            std::size_t reuses = 0; ///< Same-selected-system reuse count.
        };
        /** @brief Eliminate paid selected variables without changing beta or
         * delta.
         * @param problem Original centered target.
         * @param node Coordinate restrictions.
         * @param workspace Worker-owned selected factorization cache.
         * @return Exact algebraic reduction with numerically checked factor
         * solves.
         */
        BBReducedNode<Scalar> reduce(const BBProblem<Scalar> &problem,
                                     const BBNode<Scalar> &node,
                                     Workspace &workspace) const
        {
            detail::validateStates(node.states, problem.data.cols());
            if (node.states.size() != problem.data.cols())
                throw std::invalid_argument("BB nodes require explicit states");
            BBReducedNode<Scalar> out;
            out.targetIdentity = problem.identity;
            out.nodeIdentity = node.id;
            out.identity = curvatureIdentity(problem.identity, Scalar(node.id));
            for (Index j = 0; j < node.states.size(); ++j)
            {
                const auto state = node.states[j];
                out.identity = curvatureIdentity(
                    out.identity, Scalar(static_cast<int>(state)));
                if (state == CoordinateState::Unknown)
                    out.free.push_back(j);
                else if (state == CoordinateState::Nonzero)
                    out.selected.push_back(j);
            }
            Matrix<Scalar> T(problem.data.rows(), out.free.size());
            for (std::size_t j = 0; j < out.free.size(); ++j)
                T.col(Index(j)) = problem.data.col(out.free[j]);
            const Index f = Index(out.selected.size());
            out.offset = problem.rho * Scalar(f);
            out.ridge = problem.beta;
            if (problem.avoidGram)
                return reduceProducts(problem, std::move(out), std::move(T),
                                      workspace);
            if (workspace.target != problem.identity ||
                workspace.selected != out.selected || workspace.productMode)
            {
                if (workspace.productMode)
                    workspace.sampleFactor = Eigen::LLT<Matrix<Scalar>>{};
                workspace.productMode = false;
                workspace.target = problem.identity;
                workspace.selected = out.selected;
                workspace.columns.resize(problem.data.rows(), f);
                for (Index j = 0; j < f; ++j)
                    workspace.columns.col(j) =
                        problem.data.col(out.selected[std::size_t(j)]);
                if (f)
                {
                    Matrix<Scalar> G =
                        workspace.columns.transpose() * workspace.columns;
                    G.diagonal().array() += problem.beta;
                    workspace.factor.compute(G);
                    ++workspace.factorizations;
                    if (workspace.factor.info() != Eigen::Success ||
                        !workspace.factor.isPositive())
                        throw std::runtime_error(
                            "BB selected factorization failed");
                }
            }
            else
                ++workspace.reuses;
            out.selectedBase.resize(f);
            out.selectedCross.resize(f, T.cols());
            if (!f)
            {
                out.data = std::move(T);
                out.targets = problem.targets;
                if (!problem.avoidHessian)
                {
                    out.hessian.noalias() = out.data.transpose() * out.data;
                    out.hessian.diagonal().array() += problem.beta;
                }
                out.correlation.noalias() = out.data.transpose() * out.targets;
                out.constant = out.targets.squaredNorm();
                if (!out.hessian.allFinite() || !out.correlation.allFinite() ||
                    !std::isfinite(out.constant))
                    throw std::runtime_error("nonfinite BB root reduction");
                return out;
            }
            Matrix<Scalar> R = Matrix<Scalar>::Identity(problem.data.rows(),
                                                        problem.data.rows());
            if (f)
            {
                if (workspace.factor.info() != Eigen::Success ||
                    !workspace.factor.isPositive())
                    throw std::runtime_error("BB invalid selected cache");
                const auto &B = workspace.columns;
                out.selectedBase =
                    workspace.factor.solve(B.transpose() * problem.targets);
                out.selectedCross = workspace.factor.solve(B.transpose() * T);
                const Matrix<Scalar> solved =
                    workspace.factor.solve(B.transpose());
                const Scalar error = (B.transpose() * (B * solved) +
                                      problem.beta * solved - B.transpose())
                                         .stableNorm();
                const Scalar normBound =
                    B.squaredNorm() + problem.beta * std::sqrt(Scalar(f));
                const Scalar solveTolerance = std::max(
                    Scalar(1e-8), Scalar(64) *
                                      std::numeric_limits<Scalar>::epsilon() *
                                      Scalar(std::max(Index(1), f)));
                if (!solved.allFinite() ||
                    error > solveTolerance * (1 + B.stableNorm() +
                                              normBound * solved.stableNorm()))
                    throw std::runtime_error("BB inaccurate selected solve");
                R.noalias() -= B * solved;
            }
            R = (R * Scalar(.5) + R.transpose() * Scalar(.5)).eval();
            if (f)
            {
                Eigen::SelfAdjointEigenSolver<Matrix<Scalar>> eigen(R);
                if (eigen.info() != Eigen::Success ||
                    eigen.eigenvalues().minCoeff() <= 0)
                    throw std::runtime_error(
                        "BB reduction lost positive definiteness");
                // TODO find more efficient process for this matrix products
                const Matrix<Scalar> root =
                    eigen.eigenvectors() *
                    eigen.eigenvalues().array().sqrt().matrix().asDiagonal() *
                    eigen.eigenvectors().transpose();
                out.data = root * T;
                out.targets = root * problem.targets;
            }
            if (!problem.avoidHessian)
            {
                out.hessian = T.transpose() * R * T;
                out.hessian.diagonal().array() += problem.beta;
            }
            // TODO avoid computing R * problem.targets 2 times
            out.correlation = T.transpose() * (R * problem.targets);
            out.constant =
                problem.targets.dot(R * problem.targets) + out.offset;
            if (!out.data.allFinite() || !out.targets.allFinite() ||
                !std::isfinite(out.constant))
                throw std::runtime_error("nonfinite BB reduction");
            return out;
        }

      private:
        /** @brief Eliminate selected variables using beta*I+A_F*A_F^T.
         * @param problem Original centered target.
         * @param out Owned index maps and metadata.
         * @param design Owned undecided columns, moved into the result.
         * @param workspace Worker-local factor cache.
         * @return Equivalent transformed model with no feature Hessian.
         */
        BBReducedNode<Scalar> reduceProducts(const BBProblem<Scalar> &problem,
                                             BBReducedNode<Scalar> out,
                                             Matrix<Scalar> design,
                                             Workspace &workspace) const
        {
            const Index f = Index(out.selected.size());
            const Index m = problem.data.rows();
            if (workspace.target != problem.identity ||
                workspace.selected != out.selected || !workspace.productMode)
            {
                if (!workspace.productMode)
                    workspace.factor = Eigen::LDLT<Matrix<Scalar>>{};
                workspace.sampleReady = false;
                workspace.target = problem.identity;
                workspace.selected = out.selected;
                workspace.productMode = true;
                workspace.columns.resize(m, f);
                for (Index j = 0; j < f; ++j)
                    workspace.columns.col(j) =
                        problem.data.col(out.selected[std::size_t(j)]);
                if (f)
                {
                    Matrix<Scalar> system =
                        workspace.columns * workspace.columns.transpose();
                    system.diagonal().array() += problem.beta;
                    if (!system.allFinite())
                        throw std::overflow_error("nonfinite BB sample system");
                    workspace.sampleFactor.compute(system);
                    ++workspace.factorizations;
                    if (workspace.sampleFactor.info() != Eigen::Success)
                        throw std::runtime_error(
                            "BB sample factorization failed");
                    workspace.sampleReady = true;
                }
            }
            else
                ++workspace.reuses;
            out.usesProducts = true;
            out.identity = curvatureIdentity(out.identity, Scalar(1));
            out.data = std::move(design);
            out.targets = problem.targets;
            out.selectedResidualMap.resize(f, m);
            out.selectedCross.resize(f, 0);
            if (f)
            {
                if (!workspace.sampleReady ||
                    workspace.sampleFactor.info() != Eigen::Success)
                    throw std::runtime_error(
                        "BB invalid cached sample factorization");
                const Scalar root = std::sqrt(problem.beta);
                workspace.sampleFactor.matrixL().solveInPlace(out.data);
                workspace.sampleFactor.matrixL().solveInPlace(out.targets);
                out.data *= root;
                out.targets *= root;
                out.selectedResidualMap = workspace.columns.transpose();
                auto transposed = out.selectedResidualMap.transpose();
                workspace.sampleFactor.matrixL().solveInPlace(transposed);
                out.selectedResidualMap /= root;
            }
            out.selectedBase = out.selectedResidualMap * out.targets;
            out.correlation.noalias() = out.data.transpose() * out.targets;
            out.constant = out.targets.squaredNorm() + out.offset;
            if (!out.data.allFinite() || !out.targets.allFinite() ||
                !out.selectedResidualMap.allFinite() ||
                !out.selectedBase.allFinite() || !out.correlation.allFinite() ||
                !std::isfinite(out.constant))
                throw std::runtime_error("nonfinite BB product reduction");
            return out;
        }
    };
    /** @brief Static reduction capability with worker-owned state.
     * @tparam Reducer Selected-system elimination implementation.
     * @tparam Scalar Floating-point type.
     */
    template <class Reducer, class Scalar>
    concept NodeReductionStrategy =
        requires(Reducer &reducer, const BBProblem<Scalar> &problem,
                 const BBNode<Scalar> &node,
                 typename Reducer::Workspace &workspace) {
            {
                reducer.reduce(problem, node, workspace)
            } -> std::same_as<BBReducedNode<Scalar>>;
        };
} // namespace l0l2::linearmodel::leastsquares
