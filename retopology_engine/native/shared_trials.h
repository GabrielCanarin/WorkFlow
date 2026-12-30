// Work of two sizes shared among threads: stretches of a guide, and the trials of each one.
// Threads that have no stretch left take single trials off the hands of the others. Who does what
// changes nothing, because every answer has its own place.
#pragma once
#include <algorithm>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "helper_thread.h"

namespace {

class SharedTrials {
  public:
    // Calls `work` with the number of each stretch and that of the thread that does it.
    template <class Work>
    void stretches(int count, int threads, Work work) {
        std::atomic<int> next(0), left(count);
        shared = threads > 1;
        auto help = [&](int thread) {
            for (int i; (i = next++) < count;) {
                work(i, thread);
                left--;
            }
            while (left > 0)
                if (!helpOut()) std::this_thread::yield();
        };
        std::vector<std::thread> helpers;
        for (int i = 1; i < threads; i++) helpers.push_back(helperThread([&help, i] { help(i); }));
        help(0);
        for (std::thread& helper : helpers) helper.join();
        shared = false;
    }

    // Called from within a stretch. Comes back when all of its trials are done.
    void trials(int count, const std::function<void(int)>& work) {
        if (count < 2 || !shared) {
            for (int i = 0; i < count; i++) work(i);
            return;
        }
        const auto load = std::make_shared<Load>();
        load->work = &work;
        load->count = count;
        {
            const std::lock_guard<std::mutex> lock(guard);
            open.push_back(load);
        }
        while (load->doOne()) {
        }
        {
            const std::lock_guard<std::mutex> lock(guard);
            open.erase(std::find(open.begin(), open.end(), load));
        }
        while (load->done < count) std::this_thread::yield();
    }

  private:
    struct Load {
        const std::function<void(int)>* work;
        int count;
        std::atomic<int> next{0}, done{0};

        bool doOne() {
            const int i = next++;
            if (i >= count) return false;
            (*work)(i);
            done++;
            return true;
        }
    };

    std::mutex guard;
    std::vector<std::shared_ptr<Load>> open;
    bool shared = false;

    bool helpOut() {
        std::shared_ptr<Load> load;
        {
            const std::lock_guard<std::mutex> lock(guard);
            for (const auto& one : open) {
                if (one->next >= one->count) continue;
                load = one;
                break;
            }
        }
        return load && load->doOne();
    }
};

}  // namespace
