/** @file
 * @brief Resumable exact paid-support point search with existing Eigen/BCR
 * proposal workers.
 */
#pragma once
#include <cassert>
#include <l0l2/leastsquares/branchandbound/engine.hpp>
#include <l0l2/leastsquares/cardinality/exact.hpp>
#include <set>
#include <stop_token>

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Existing numerical bound/reduction strategies used only for
     * proposals.
     * @tparam Scalar Input precision.
     * @tparam Bound Existing BCR, WBCR or OTR node-bound policy.
     */
    template <CardinalityScalar Scalar, class Bound = BBReducedBound<Scalar>>
    struct CardinalityNumericalProposal
    {
        BBWorker<Scalar, Bound, BBDenseReducer<Scalar>>
            worker; ///< Worker-local typed numerical caches.
        std::optional<BBProblem<Scalar>>
            query; ///< One fixed-rho numerical proposal problem.
        std::string
            targetSignature; ///< Collision-checked numerical-cache target.
        std::optional<CardinalityRational>
            parameter; ///< Cached original query parameter.
        /** @brief Obtain a finite proposal without importing its uncertified
         * lower value.
         * @param model Exact original target and corresponding numerical input.
         * @param states Paid node restrictions.
         * @param rho Exact original query parameter.
         * @param node Stable local node identity.
         * @param work Numerical inner-iteration budget.
         * @return Reconstructed proposal or nullopt; unavailable acceleration
         * never blocks exact search.
         */
        std::optional<Vector<Scalar>>
        propose(const CardinalityModel<Scalar> &model,
                const CoordinateStates &states, const CardinalityRational &rho,
                std::uint64_t node, std::size_t work)
        {
            try
            {
                if (!query || targetSignature != model.signature ||
                    parameter != rho)
                {
                    query.reset();
                    worker.boundWorkspace = typename Bound::Workspace{};
                    worker.reductionWorkspace =
                        typename BBDenseReducer<Scalar>::Workspace{};
                    const long double ratio =
                        (rho / model.beta).template convert_to<long double>();
                    const Scalar delta = Scalar(std::sqrt(ratio));
                    if (!std::isfinite(delta))
                        return std::nullopt;
                    query.emplace(model.rawData, model.rawTargets,
                                  model.rawBeta, delta, model.withIntercept);
                    targetSignature = model.signature;
                    parameter = rho;
                }
                BBNode<Scalar> restriction{states, node, 0, 0};
                const auto result = worker.evaluate(
                    *query, restriction,
                    {std::max(Scalar(1e-8),
                              Scalar(64) *
                                  std::numeric_limits<Scalar>::epsilon()),
                     work});
                if (result.reduced && result.bound && result.bound->point)
                {
                    auto point = result.reduced
                                     ->reconstruct(*query, *result.bound->point)
                                     .x;
                    if (point.allFinite())
                        return point;
                }
            }
            catch (const std::exception &)
            { /* Numerical acceleration is optional; exact bounds remain
                 authoritative. */
            }
            return std::nullopt;
        }
    };
    /** @brief Exact-only reference proposal policy.
     * @tparam Scalar Input precision.
     */
    template <CardinalityScalar Scalar> struct CardinalityNoProposal
    {
        /** @brief Request no numerical acceleration.
         * @param model Original target.
         * @param states Node restrictions.
         * @param rho Exact original penalty.
         * @param node Stable node identity.
         * @param work Inner budget.
         * @return No proposal.
         */
        std::optional<Vector<Scalar>>
        propose(const CardinalityModel<Scalar> &model,
                const CoordinateStates &states, const CardinalityRational &rho,
                std::uint64_t node, std::size_t work) const
        {
            (void)model;
            (void)states;
            (void)rho;
            (void)node;
            (void)work;
            return std::nullopt;
        }
    };
    /** @brief Static numerical-proposal capability, independent of certificate
     * arithmetic.
     * @tparam Proposal Concrete existing numerical backend adapter.
     * @tparam Scalar Input precision.
     */
    template <class Proposal, class Scalar>
    concept CardinalityProposal =
        requires(Proposal &proposal, const CardinalityModel<Scalar> &model,
                 const CoordinateStates &states, const CardinalityRational &rho,
                 std::uint64_t node, std::size_t work) {
            {
                proposal.propose(model, states, rho, node, work)
            } -> std::same_as<std::optional<Vector<Scalar>>>;
        };

    /** @brief Additional point-search work and exact stopping evidence. */
    struct CardinalityPointProgress
    {
        std::size_t processed =
            0; ///< Actual nodes processed by this advance call.
        bool complete =
            false; ///< Exact optimum, or exhaustive completion-query decision.
        bool witness = false; ///< Requested actual-cardinality witness found at
                              ///< the certified value.
        bool cancelled = false; ///< Queue and active node retained on
                                ///< cooperative cancellation.
    };

    /** @brief Worker-owned exact original point search; completion queries use
     * strict pruning.
     * @tparam Scalar Input/output precision.
     * @tparam Proposal Concrete numerical acceleration backend.
     */
    template <CardinalityScalar Scalar,
              class Proposal = CardinalityNumericalProposal<Scalar>>
        requires CardinalityProposal<Proposal, Scalar>
    class CardinalityPointSession
    {
        friend struct CardinalityCheckpoint; ///< Portable queues; numerical
                                             ///< caches are rebuilt on restore.
      public:
        /** @brief Paid-support state with an independently exact inherited
         * lower bound. */
        struct Node
        {
            CoordinateStates states; ///< Unknown, paid selected, or excluded.
            CardinalityRational lower = 0; ///< Exact original node lower bound.
            std::uint64_t id = 0;          ///< Stable point-local identity.
        };
        /** @brief Keep equivalent-bound siblings instead of deduplicating them.
         */
        struct Compare
        {
            /** @brief Stable best-bound ordering.
             * @param left First node.
             * @param right Second node.
             * @return Exact lower-bound/id ordering.
             */
            bool operator()(const Node &left, const Node &right) const
            {
                return left.lower < right.lower ||
                       (left.lower == right.lower && left.id < right.id);
            }
        };

      private:
        std::shared_ptr<const CardinalityModel<Scalar>>
            model_; ///< Immutable original target.
        CardinalityRefitter<Scalar>
            refitter_;      ///< Typed exact selected-system cache.
        Proposal proposal_; ///< Typed numerical worker state; never aliased
                            ///< between tasks.
        std::set<std::vector<Index>>
            published_; ///< Avoid duplicate core discovery messages within this
                        ///< query.
        std::uint64_t nextNode_ = 1; ///< Monotone local node counter.
        /** @brief Exact unperturbed BCR dual at an arbitrary finite
         * point-derived dual vector.
         * @param states Paid restrictions.
         * @param x Arbitrary exact coefficients used only to generate a dual
         * vector.
         * @return Independently evaluated original lower bound.
         */
        CardinalityRational
        dual(const CoordinateStates &states,
             const std::vector<CardinalityRational> &x) const
        {
            CardinalityRational bound = 0;
            std::vector<CardinalityRational> aty(model_->correlation.size());
            for (std::size_t i = 0; i < model_->data.size(); ++i)
            {
                CardinalityRational y = -model_->targets[i];
                for (std::size_t j = 0; j < x.size(); ++j)
                    y += model_->data[i][j] * x[j];
                y *= 2;
                bound -= model_->targets[i] * y + y * y / 4;
                for (std::size_t j = 0; j < aty.size(); ++j)
                    aty[j] += model_->data[i][j] * y;
            }
            for (Index j = 0; j < states.size(); ++j)
            {
                const CardinalityRational conjugate = aty[std::size_t(j)] *
                                                          aty[std::size_t(j)] /
                                                          (4 * model_->beta) -
                                                      rho;
                if (states[j] == CoordinateState::Nonzero)
                    bound -= conjugate;
                else if (states[j] == CoordinateState::Unknown)
                    bound -= std::max(CardinalityRational(0), conjugate);
            }
            return bound;
        }
        /** @brief Test pruning under the point query's exact guarantee.
         * @param bound Original exact lower value.
         * @return Whether this node can be discarded; completion equality never
         * proves absence.
         */
        bool prune(const CardinalityRational &bound) const
        {
            return requestedCardinality ? bound > *targetValue
                                        : (best && bound >= value(*best));
        }

      public:
        CardinalityRational
            rho; ///< Exact fixed original parameter; never retargeted in place.
        std::optional<Index>
            requestedCardinality; ///< Optional fixed-handshake existence query.
        std::optional<CardinalityRational>
            targetValue; ///< Already certified original value for completion.
        std::shared_ptr<const CardinalitySupport<Scalar>>
            best; ///< Actual original witness.
        std::multiset<Node, Compare>
            frontier;               ///< Every unresolved paid-support subtree.
        std::optional<Node> active; ///< Retained if computation throws before
                                    ///< committing a node.
        std::size_t processed =
            0; ///< Cumulative node work for this fixed query.
        bool witnessFound =
            false; ///< Exact requested-cardinality witness at targetValue.
        /** @brief Initialize one fixed-rho point or optional cardinality query.
         * @param model Immutable original target.
         * @param parameter Exact nonnegative rho.
         * @param seed Feasible shared incumbent, if compatible with the
         * requested cardinality.
         * @param proposal Numerical backend prototype, copied into this worker.
         * @param cardinality Optional actual cardinality to investigate.
         * @param height Already certified value for a cardinality existence
         * query.
         * @param inherited Optional quiescent same-target session; immutable
         * factors/refits are shared and mutable cache indexes copied.
         */
        CardinalityPointSession(
            std::shared_ptr<const CardinalityModel<Scalar>> model,
            CardinalityRational parameter,
            std::shared_ptr<const CardinalitySupport<Scalar>> seed,
            Proposal proposal = {}, std::optional<Index> cardinality = {},
            std::optional<CardinalityRational> height = {},
            const CardinalityPointSession *inherited = nullptr)
            : model_(std::move(model)),
              refitter_(inherited ? inherited->refitter_
                                  : CardinalityRefitter<Scalar>(model_)),
              proposal_(std::move(proposal)), rho(std::move(parameter)),
              requestedCardinality(cardinality), targetValue(std::move(height))
        {
            if (inherited && model_ &&
                inherited->model_->signature != model_->signature)
                throw std::invalid_argument(
                    "cannot inherit factors from another original target");
            if (!model_ || rho < 0 || bool(cardinality) != bool(targetValue) ||
                (cardinality &&
                 (*cardinality < 0 ||
                  std::size_t(*cardinality) > model_->correlation.size())) ||
                (targetValue && *targetValue < 0))
                throw std::invalid_argument("invalid original point query");
            if (seed &&
                (!cardinality || Index(seed->indices.size()) == *cardinality))
                improve(std::move(seed));
            if (best)
                published_.insert(best->indices);
            frontier.insert(
                {CoordinateStates::Constant(Index(model_->correlation.size()),
                                            CoordinateState::Unknown),
                 0, 0});
        }
        /** @brief Evaluate an actual support line at this query.
         * @param support Exact actual ridge witness.
         * @return Original point value.
         */
        CardinalityRational
        value(const CardinalitySupport<Scalar> &support) const
        {
            return support.cost + rho * support.indices.size();
        }
        /** @brief Share an independently feasible incumbent without changing
         * the query parameter.
         * @param support Exact original support.
         */
        void improve(std::shared_ptr<const CardinalitySupport<Scalar>> support)
        {
            if (!support)
                throw std::invalid_argument("null original support");
            const auto checked = refitter_.fit(support->indices);
            if (checked->indices != support->indices ||
                checked->cost != support->cost ||
                checked->coefficients != support->coefficients ||
                checked->intercept != support->intercept)
                throw std::invalid_argument(
                    "original incumbent does not match the fixed target");
            if (requestedCardinality &&
                Index(support->indices.size()) != *requestedCardinality)
                return;
            if (!best || value(*support) < value(*best))
                best = std::move(support);
            if (requestedCardinality && best && value(*best) == *targetValue)
                witnessFound = true;
        }
        /** @brief Inspect the exact aggregate lower bound, including an
         * interrupted active node.
         * @return Global lower value for this point search.
         */
        CardinalityRational lower() const
        {
            std::optional<CardinalityRational> out;
            if (best)
                out = value(*best);
            if (!frontier.empty())
                out = out ? std::min(*out, frontier.begin()->lower)
                          : frontier.begin()->lower;
            if (active)
                out = out ? std::min(*out, active->lower) : active->lower;
            return out.value_or(CardinalityRational(0));
        }
        /** @brief Reuse a coordinator-certified original point lower bound on
         * every remaining subtree.
         * @param bound Global original lower bound at this unchanged rho.
         */
        void applyLower(const CardinalityRational &bound)
        {
            if (best && bound > value(*best))
                throw std::logic_error(
                    "shared original lower exceeds incumbent");
            std::multiset<Node, Compare> tightened;
            for (auto node : frontier)
            {
                node.lower = std::max(node.lower, bound);
                tightened.insert(std::move(node));
            }
            frontier.swap(tightened);
            if (active)
                active->lower = std::max(active->lower, bound);
        }
        /** @brief Advance with immediate core discovery publication and no
         * optional tie enumeration.
         * @param budget Additional node budget.
         * @param innerBudget Numerical acceleration work cap per node.
         * @param cancellation Cooperative stop token.
         * @param publish Core candidate callback, independent of optional
         * observation.
         * @return Exact progress and preserved partial-work status.
         * @tparam Publish Concrete core discovery callback.
         */
        template <class Publish>
        CardinalityPointProgress
        advance(std::size_t budget, std::size_t innerBudget,
                std::stop_token cancellation, Publish publish)
        {
            CardinalityPointProgress progress;
            auto announce =
                [&](std::shared_ptr<const CardinalitySupport<Scalar>> support) {
                    improve(support);
                    if (published_.insert(support->indices).second)
                        publish(std::move(support));
                };
            if (active)
            {
                frontier.insert(std::move(*active));
                active.reset();
            }
            while (progress.processed < budget)
            {
                if (cancellation.stop_requested())
                {
                    progress.cancelled = true;
                    break;
                }
                if (witnessFound || frontier.empty() ||
                    (!requestedCardinality && best &&
                     frontier.begin()->lower >= value(*best)))
                {
                    progress.complete = true;
                    break;
                }
                active = *frontier.begin();
                frontier.erase(frontier.begin());
                auto &node = *active;
                assert(node.states.size() ==
                           Index(model_->correlation.size()) &&
                       "cardinality node dimensions must match the fixed "
                       "original model");
                std::vector<Index> allowed;
                Index selected = 0, unknown = 0;
                for (Index j = 0; j < node.states.size(); ++j)
                {
                    if (node.states[j] != CoordinateState::Zero)
                        allowed.push_back(j);
                    if (node.states[j] == CoordinateState::Nonzero)
                        ++selected;
                    if (node.states[j] == CoordinateState::Unknown)
                        ++unknown;
                }
                ++progress.processed;
                ++processed;
                if (requestedCardinality &&
                    (selected > *requestedCardinality ||
                     selected + unknown < *requestedCardinality))
                {
                    active.reset();
                    continue;
                }
                auto ridge = refitter_.fit(allowed);
                announce(ridge);
                node.lower =
                    std::max(node.lower,
                             CardinalityRational(ridge->cost + rho * selected));
                if (model_->diagonal)
                {
                    CardinalityRational diagonal = model_->constant;
                    for (Index j = 0; j < node.states.size(); ++j)
                    {
                        CardinalityRational gain =
                            model_->correlation[std::size_t(j)] *
                                model_->correlation[std::size_t(j)] /
                                model_
                                    ->hessian[std::size_t(j)][std::size_t(j)] -
                            rho;
                        if (node.states[j] == CoordinateState::Nonzero)
                            diagonal -= gain;
                        else if (node.states[j] == CoordinateState::Unknown)
                            diagonal -= std::max(CardinalityRational(0), gain);
                    }
                    node.lower = std::max(node.lower, diagonal);
                }
                if (witnessFound || prune(node.lower) || !unknown)
                {
                    active.reset();
                    continue;
                }
                auto point = proposal_.propose(*model_, node.states, rho,
                                               node.id, innerBudget);
                if (point &&
                    (point->size() != Index(model_->correlation.size()) ||
                     !point->allFinite()))
                    throw std::invalid_argument(
                        "numerical cardinality proposal has invalid dimensions "
                        "or nonfinite coefficients");
                std::vector<CardinalityRational> direction =
                    ridge->coefficients;
                if (point)
                {
                    std::vector<Index> support, thresholded;
                    const Scalar threshold =
                        Scalar(64) * std::numeric_limits<Scalar>::epsilon();
                    for (Index j = 0; j < point->size(); ++j)
                    {
                        direction[std::size_t(j)] =
                            cardinalityExact((*point)[j]);
                        if ((*point)[j] != 0)
                            support.push_back(j);
                        if (std::abs((*point)[j]) > threshold)
                            thresholded.push_back(j);
                    }
                    announce(refitter_.fit(std::move(support)));
                    announce(refitter_.fit(std::move(thresholded)));
                }
                node.lower = std::max(node.lower, dual(node.states, direction));
                if (witnessFound || prune(node.lower))
                {
                    active.reset();
                    continue;
                }
                std::vector<Index> bulk;
                for (Index j : ridge->indices)
                    if (node.states[j] == CoordinateState::Nonzero ||
                        model_->beta * direction[std::size_t(j)] *
                                direction[std::size_t(j)] >=
                            rho)
                        bulk.push_back(j);
                if (bulk.size() != ridge->indices.size())
                    announce(refitter_.fit(std::move(bulk)));
                if (witnessFound || prune(node.lower))
                {
                    active.reset();
                    continue;
                }
                Index first = -1, split = -1;
                CardinalityRational smallest = 0;
                for (Index j = 0; j < node.states.size(); ++j)
                    if (node.states[j] == CoordinateState::Unknown)
                    {
                        if (first < 0)
                            first = j;
                        CardinalityRational magnitude =
                            boost::multiprecision::abs(
                                direction[std::size_t(j)]);
                        if (magnitude != 0 &&
                            model_->beta * magnitude * magnitude < rho &&
                            (split < 0 || magnitude < smallest))
                        {
                            split = j;
                            smallest = magnitude;
                        }
                    }
                if (split < 0)
                    split = first;
                if (split < 0)
                    throw std::logic_error(
                        "unresolved original node has no complete split");
                for (auto restriction :
                     {CoordinateState::Zero, CoordinateState::Nonzero})
                {
                    auto child = node;
                    child.id = nextNode_++;
                    child.states[split] = restriction;
                    frontier.insert(std::move(child));
                }
                active.reset();
            }
            progress.witness = witnessFound;
            if (!active && (witnessFound || frontier.empty() ||
                            (!requestedCardinality && best &&
                             frontier.begin()->lower >= value(*best))))
                progress.complete = true;
            return progress;
        }
    };
} // namespace l0l2::linearmodel::leastsquares
