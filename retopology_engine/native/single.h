// Places and directions in single precision, as Blender keeps them.
#pragma once
#include <cmath>

namespace {

struct Single {
    float x, y, z;
    float& operator[](int axis) { return (&x)[axis]; }
    float operator[](int axis) const { return (&x)[axis]; }
};

[[maybe_unused]] inline Single operator+(Single a, Single b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
[[maybe_unused]] inline Single operator-(Single a, Single b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
[[maybe_unused]] inline Single operator*(Single a, float factor) {
    return {a.x * factor, a.y * factor, a.z * factor};
}
[[maybe_unused]] inline float dot(Single a, Single b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
[[maybe_unused]] inline Single cross(Single a, Single b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

// Nothing for what is too short to have a direction.
[[maybe_unused]] inline Single normalized(Single a) {
    constexpr float kShortest = 1.0e-35f;
    const float squared = dot(a, a);
    return squared > kShortest ? a * (1.0f / std::sqrt(squared)) : Single{0.0f, 0.0f, 0.0f};
}

[[maybe_unused]] inline Single single(const double* place) {
    return {float(place[0]), float(place[1]), float(place[2])};
}

[[maybe_unused]] inline const Single* singles(const float* numbers) {
    return reinterpret_cast<const Single*>(numbers);
}
[[maybe_unused]] inline Single* singles(float* numbers) {
    return reinterpret_cast<Single*>(numbers);
}

}  // namespace
