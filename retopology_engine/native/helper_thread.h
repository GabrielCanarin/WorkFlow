// A thread that rounds the way the one that starts it does. On Windows a new one keeps more digits
// in the sums a power or an exponential is made of, so the last digit of a result would tell which
// thread worked it out.
#pragma once
#include <cfenv>
#include <thread>
#include <utility>

namespace {

template <class Work>
std::thread helperThread(Work work) {
    std::fenv_t rounding;
    std::fegetenv(&rounding);
    return std::thread([rounding, work = std::move(work)]() mutable {
        std::fesetenv(&rounding);
        work();
    });
}

}  // namespace
