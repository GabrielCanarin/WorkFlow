// The exponential of single numbers as numpy computes it, for -87 < x <= 0
// (loops_exponent_log.dispatch.c.src). It needs a processor with AVX2 and fused steps.
#pragma once
#include <cstdint>
#include <cstring>

#define WITH_AVX2 __attribute__((target("avx2,fma")))

namespace {

WITH_AVX2 inline __attribute__((always_inline)) float fused(float a, float b, float c) {
    return __builtin_fmaf(a, b, c);
}

WITH_AVX2 inline __attribute__((always_inline)) float exponential(float x) {
    // The nearest whole number of halvings: what the sum leaves in the last digits.
    constexpr float kRound = 0x1.800000p+23f;
    float halvings = x * 1.442695040888963407359924681001892137F;
    halvings = halvings + kRound;
    halvings = halvings - kRound;
    x = fused(halvings, -6.93145752e-1f, x);
    x = fused(halvings, -1.42860677e-6f, x);
    float above = fused(5.082762527590693718096e-04f, x, 6.757896990527504603057e-03f);
    above = fused(above, x, 5.114512081637298353406e-02f);
    above = fused(above, x, 2.473615434895520810817e-01f);
    above = fused(above, x, 7.257664613233124478488e-01f);
    above = fused(above, x, 9.999999999980870924916e-01f);
    float below = fused(2.159509375685829852307e-02f, x, -2.742335390411667452936e-01f);
    below = fused(below, x, 1.000000000000000000000e+00f);
    const float share = above / below;
    int32_t bits;
    std::memcpy(&bits, &share, sizeof bits);
    bits += int32_t(halvings) * (1 << 23);
    float result;
    std::memcpy(&result, &bits, sizeof result);
    return result;
}

WITH_AVX2 void exponentials(float* values, int64_t count) {
    for (int64_t i = 0; i < count; i++) values[i] = exponential(values[i]);
}

}  // namespace
