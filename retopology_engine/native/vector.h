// A place or a direction in double precision. Everything here is inside a nameless namespace: the
// sources are compiled with different switches, and the linker must not take one's copy for all.
#pragma once
#include <cmath>

namespace {

// Not every compiler has one under the plain standard.
constexpr double kPi = 3.14159265358979323846;

struct Vector {
    double x, y, z;
};

[[maybe_unused]] inline Vector operator+(Vector a, Vector b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
[[maybe_unused]] inline Vector operator-(Vector a, Vector b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
[[maybe_unused]] inline Vector operator*(double factor, Vector a) {
    return {factor * a.x, factor * a.y, factor * a.z};
}
[[maybe_unused]] inline double dot(Vector a, Vector b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
[[maybe_unused]] inline Vector cross(Vector a, Vector b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[maybe_unused]] inline double length(Vector a) {
    return std::sqrt(dot(a, a));
}
[[maybe_unused]] inline Vector unit(Vector a) {
    return (1 / (length(a) + 1e-15)) * a;
}

[[maybe_unused]] inline const Vector* vectors(const double* numbers) {
    return reinterpret_cast<const Vector*>(numbers);
}
[[maybe_unused]] inline Vector* vectors(double* numbers) {
    return reinterpret_cast<Vector*>(numbers);
}

}  // namespace
