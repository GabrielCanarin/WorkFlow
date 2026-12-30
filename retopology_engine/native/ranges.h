// Long loops shared among threads in stretches, and errors kept from leaving the library.
#pragma once
#include <cstdint>
#include <exception>
#include <mutex>

#include "parallel.h"

namespace {

// `work(from, to)` for stretches of `size`. What one thread throws comes out of this call.
template <class Work>
void shareRanges(int64_t count, int64_t size, int threads, const Work& work) {
    std::exception_ptr failure;
    std::mutex failing;
    shareOut(int((count + size - 1) / size), threads, [&](int stretch) {
        try {
            work(stretch * size, std::min(count, (stretch + 1) * size));
        } catch (...) {
            const std::lock_guard<std::mutex> alone(failing);
            failure = std::current_exception();
        }
    });
    if (failure) std::rethrow_exception(failure);
}

// Whether it was done. Whoever calls the library cannot catch what C++ throws.
template <class Work>
bool done(const Work& work) {
    try {
        work();
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace
