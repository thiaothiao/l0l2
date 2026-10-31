/** @file
 * @brief Shared sequential/thread-pool contracts with one bounded concurrency
 * budget.
 */
#pragma once
#include <concepts>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <stop_token>
#include <thread>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace l0l2::linearmodel::leastsquares
{
    /** @brief Restrict OpenMP inside an interval worker without changing other
     * threads. */
    struct CardinalitySingleThread
    {
#ifdef _OPENMP
        int previous =
            omp_get_max_threads(); ///< Calling thread's previous OpenMP budget.
        /** @brief Prevent nested numerical teams inside one interval job. */
        CardinalitySingleThread() { omp_set_num_threads(1); }
        /** @brief Restore the calling thread's prior OpenMP control. */
        ~CardinalitySingleThread() { omp_set_num_threads(previous); }
#endif
    };
    /** @brief Reference execution through the same future/task contract as the
     * pool. */
    struct CardinalitySequentialExecution
    {
        /** @brief Query the global concurrency budget.
         * @return One.
         */
        std::size_t capacity() const noexcept { return 1; }
        /** @brief Execute one owned task immediately.
         * @param work Concrete callable owning its worker state.
         * @return Ready future, including any worker exception.
         * @tparam Work Callable type.
         */
        template <class Work> auto submit(Work work)
        {
            using Result = std::invoke_result_t<Work>;
            std::packaged_task<Result()> task(
                [work = std::move(work)]() mutable {
                    CardinalitySingleThread guard;
                    return work();
                });
            auto future = task.get_future();
            task();
            return future;
        }
    };
    /** @brief Fixed central-queue pool; workers never wait for child interval
     * jobs. */
    class CardinalityThreadPoolExecution
    {
        /** @brief Shared scheduling state, distinct from every numerical
         * workspace. */
        struct State
        {
            std::mutex mutex;                  ///< Queue ownership.
            std::condition_variable_any ready; ///< Stop-aware worker wakeup.
            std::deque<std::function<void()>> jobs; ///< Owned callable queue.
            std::vector<std::jthread> workers; ///< Fixed global worker team.
            /** @brief Start the one global interval worker team.
             * @param count Positive concurrency budget.
             */
            explicit State(std::size_t count)
            {
                if (!count)
                    throw std::invalid_argument(
                        "thread pool needs a positive worker budget");
                for (std::size_t i = 0; i < count; ++i)
                    workers.emplace_back([this](std::stop_token stop) {
                        CardinalitySingleThread guard;
                        for (;;)
                        {
                            std::function<void()> job;
                            {
                                std::unique_lock lock(mutex);
                                ready.wait(lock, stop,
                                           [&] { return !jobs.empty(); });
                                if (jobs.empty())
                                {
                                    if (stop.stop_requested())
                                        return;
                                    continue;
                                }
                                job = std::move(jobs.front());
                                jobs.pop_front();
                            }
                            job();
                        }
                    });
            }
            /** @brief Drain owned jobs and join before queue resources are
             * destroyed. */
            ~State()
            {
                for (auto &worker : workers)
                    worker.request_stop();
                ready.notify_all();
                workers.clear();
            }
        };
        std::unique_ptr<State> state_; ///< Sole owner of this execution team.
      public:
        /** @brief Create a bounded execution team.
         * @param workers Global concurrency budget.
         */
        explicit CardinalityThreadPoolExecution(std::size_t workers = 1)
            : state_(std::make_unique<State>(workers))
        {
        }
        /** @brief Transfer pool ownership. */
        CardinalityThreadPoolExecution(CardinalityThreadPoolExecution &&) =
            default;
        /** @brief Transfer pool ownership.
         * @return This execution policy.
         */
        CardinalityThreadPoolExecution &
        operator=(CardinalityThreadPoolExecution &&) = default;
        /** @brief Query the fixed global concurrency budget.
         * @return Number of interval workers.
         */
        std::size_t capacity() const noexcept { return state_->workers.size(); }
        /** @brief Submit an owned interval job without nested waits or
         * numerical locks.
         * @param work Concrete callable owning its numerical state.
         * @return Future associated with that job.
         * @tparam Work Callable type.
         */
        template <class Work> auto submit(Work work)
        {
            using Result = std::invoke_result_t<Work>;
            auto task =
                std::make_shared<std::packaged_task<Result()>>(std::move(work));
            auto future = task->get_future();
            {
                std::lock_guard lock(state_->mutex);
                state_->jobs.emplace_back([task] { (*task)(); });
            }
            state_->ready.notify_one();
            return future;
        }
    };
    /** @brief Static interchangeable execution contract.
     * @tparam Execution Sequential or thread-pool policy.
     */
    template <class Execution>
    concept CardinalityExecution =
        requires(Execution &executor, std::function<void()> work) {
            { executor.capacity() } -> std::convertible_to<std::size_t>;
            { executor.submit(work) } -> std::same_as<std::future<void>>;
        };
} // namespace l0l2::linearmodel::leastsquares
