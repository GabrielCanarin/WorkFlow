// Work shared among threads. What each piece of work holds does not depend on how many threads
// there are, and neither does the result.
#pragma once
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

#include "helper_thread.h"

namespace {

// Each piece is called with its own number and the number of the thread that does it.
template <class Work>
void shareOutAmong(int count, int threads, Work work) {
    if (threads < 2 || count < 2) {
        for (int i = 0; i < count; i++) work(i, 0);
        return;
    }
    std::atomic<int> next(0);
    auto help = [&](int thread) {
        for (int i; (i = next++) < count;) work(i, thread);
    };
    std::vector<std::thread> helpers;
    for (int i = 1; i < std::min(threads, count); i++)
        helpers.push_back(helperThread([&help, i] { help(i); }));
    help(0);
    for (auto& helper : helpers) helper.join();
}

template <class Work>
void shareOut(int count, int threads, Work work) {
    shareOutAmong(count, threads, [&](int i, int) { work(i); });
}

// The same for many small pieces: `size` of them at a time, each called with its own number.
template <class Work>
void shareOutInChunks(int count, int size, int threads, Work work) {
    shareOut((count + size - 1) / size, threads, [&](int chunk) {
        for (int i = chunk * size; i < std::min(count, (chunk + 1) * size); i++) work(i);
    });
}

}  // namespace
