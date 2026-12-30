// Threads that stay together for many short jobs one after the other: starting them anew for each
// one would cost as much as the jobs.
#pragma once
#include <atomic>
#include <thread>
#include <vector>

#include "helper_thread.h"

namespace {

class Crew {
  public:
    explicit Crew(int threads) {
        for (int i = 1; i < threads; i++) helpers_.push_back(helperThread([this] { help(); }));
    }
    ~Crew() {
        over_ = true;
        for (auto& helper : helpers_) helper.join();
    }
    Crew(const Crew&) = delete;
    Crew& operator=(const Crew&) = delete;

    template <class Work>
    void operator()(int count, Work work) {
        if (helpers_.empty()) {
            for (int i = 0; i < count; i++) work(i);
            return;
        }
        call_ = [](void* what, int i) { (*static_cast<Work*>(what))(i); };
        work_ = &work;
        count_ = count;
        next_ = 0;
        busy_ = (int)helpers_.size();
        job_.fetch_add(1, std::memory_order_release);
        workOn();
        waitWhile([this] { return busy_.load(std::memory_order_acquire) > 0; });
    }

  private:
    // How often a thread looks for the next job before it lets others run.
    static constexpr int kLooks = 2000;

    template <class Waiting>
    static void waitWhile(Waiting waiting) {
        for (int looks = 0; waiting();)
            if (++looks > kLooks) std::this_thread::yield();
    }

    void help() {
        for (int done = 0;; done++) {
            waitWhile([&] { return job_.load(std::memory_order_acquire) == done && !over_; });
            if (job_.load(std::memory_order_acquire) == done) return;
            workOn();
            busy_.fetch_sub(1, std::memory_order_release);
        }
    }

    void workOn() {
        for (int i; (i = next_++) < count_;) call_(work_, i);
    }

    std::vector<std::thread> helpers_;
    std::atomic<int> job_{0}, next_{0}, busy_{0};
    std::atomic<bool> over_{false};
    void (*call_)(void*, int) = nullptr;
    void* work_ = nullptr;
    int count_ = 0;
};

}  // namespace
