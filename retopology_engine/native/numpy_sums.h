// Sums in the order numpy makes them, so that they have the same last digit.
#pragma once
#include <algorithm>
#include <cstdint>

#include "vector.h"

namespace {

// A sum of many numbers: numpy adds in halves of halves.
[[maybe_unused]] double pairwiseSum(const double* values, int64_t count) {
    constexpr int kLanes = 8, kWhole = 128;
    if (count < kLanes) {
        double total = 0;
        for (int64_t i = 0; i < count; i++) total += values[i];
        return total;
    }
    if (count <= kWhole) {
        double lane[kLanes];
        std::copy(values, values + kLanes, lane);
        int64_t i = kLanes;
        for (; i < count - count % kLanes; i += kLanes)
            for (int k = 0; k < kLanes; k++) lane[k] += values[i + k];
        double total = ((lane[0] + lane[1]) + (lane[2] + lane[3])) +
                       ((lane[4] + lane[5]) + (lane[6] + lane[7]));
        for (; i < count; i++) total += values[i];
        return total;
    }
    int64_t half = count / 2;
    half -= half % kLanes;
    return pairwiseSum(values, half) + pairwiseSum(values + half, count - half);
}

// `einsum` takes two products at once: the first with the third.
[[maybe_unused]] inline double einsumDot(Vector a, Vector b) {
    return (a.x * b.x + a.z * b.z) + a.y * b.y;
}

[[maybe_unused]] inline Vector normalized(Vector a) {
    const double size = length(a) + 1e-20;
    return {a.x / size, a.y / size, a.z / size};
}

[[maybe_unused]] inline Vector& operator+=(Vector& a, Vector b) {
    return a = a + b;
}

}  // namespace
