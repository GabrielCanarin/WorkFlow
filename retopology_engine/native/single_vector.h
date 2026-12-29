// A place or a direction in single precision, as Blender keeps them.
#pragma once
#include <cmath>

#include "vector.h"

namespace {

struct Single {
    float x, y, z;
};

[[maybe_unused]] inline Single single(Vector a) {
    return {(float)a.x, (float)a.y, (float)a.z};
}
[[maybe_unused]] inline Vector vector(Single a) {
    return {a.x, a.y, a.z};
}
[[maybe_unused]] inline float at(const Single& a, int axis) {
    return axis == 0 ? a.x : axis == 1 ? a.y : a.z;
}
[[maybe_unused]] inline Single operator+(Single a, Single b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
[[maybe_unused]] inline Single operator-(Single a, Single b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
[[maybe_unused]] inline Single operator*(float factor, Single a) {
    return {factor * a.x, factor * a.y, factor * a.z};
}
[[maybe_unused]] inline float dot(Single a, Single b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
[[maybe_unused]] inline Single cross(Single a, Single b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[maybe_unused]] inline Single singleUnit(Single a) {
    const float squared = dot(a, a);
    return squared > 1.0e-35f ? 1.0f / std::sqrt(squared) * a : Single{0, 0, 0};
}

[[maybe_unused]] Single nearestOnTriangle(Single place, Single a, Single b, Single c) {
    const Single ab = b - a, ac = c - a, ap = place - a;
    const float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return a;
    const Single bp = place - b;
    const float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return b;
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) return a + d1 / (d1 - d3) * ab;
    const Single cp = place - c;
    const float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return c;
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) return a + d2 / (d2 - d6) * ac;
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0)
        return (d4 - d3) / ((d4 - d3) + (d5 - d6)) * (c - b) + b;
    const float whole = 1.0f / (va + vb + vc);
    return a + vb * whole * ab + vc * whole * ac;
}

}  // namespace
