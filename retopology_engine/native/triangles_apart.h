// Whether two triangles go through each other, and the shortest way to take them apart.
#pragma once
#include <algorithm>
#include <cmath>

#include "vector.h"

namespace {

struct Separation {
    Vector way;
    double depth;
};

// The directions in which two triangles can be apart: their normals first, then across two edges.
struct Axes {
    static constexpr int kCount = 11;
    Vector way[kCount];
    // Along an axis shorter than this two edges run side by side.
    double shortest[kCount];

    Axes(const Vector* a, const Vector* b) {
        Vector ofA[3] = {a[1] - a[0], a[2] - a[1], a[0] - a[2]};
        Vector ofB[3] = {b[1] - b[0], b[2] - b[1], b[0] - b[2]};
        way[0] = cross(ofA[0], ofA[1]);
        way[1] = cross(ofB[0], ofB[1]);
        shortest[0] = shortest[1] = 1e-30;
        for (int i = 0; i < 3; i++) {
            for (int k = 0; k < 3; k++) {
                way[2 + 3 * i + k] = cross(ofA[i], ofB[k]);
                shortest[2 + 3 * i + k] =
                    1e-3 * std::sqrt(dot(ofA[i], ofA[i]) * dot(ofB[k], ofB[k]));
            }
        }
    }
};

struct Shadow {
    double low = 1e300, high = -1e300;

    Shadow(const Vector* triangle, Vector way) {
        for (int k = 0; k < 3; k++) {
            double at = dot(triangle[k], way);
            low = std::min(low, at);
            high = std::max(high, at);
        }
    }
};

// The direction from the second triangle to the first when they do not touch.
bool gapBetween(const Vector* a, const Vector* b, Vector& way) {
    const Axes axes(a, b);
    double widest = -1;
    for (Vector axis : axes.way) {
        double size = length(axis);
        if (size <= 1e-30) continue;
        Vector along = (1 / size) * axis;
        Shadow ofA(a, along), ofB(b, along);
        if (ofA.low - ofB.high > widest) {
            widest = ofA.low - ofB.high;
            way = along;
        }
        if (ofB.low - ofA.high > widest) {
            widest = ofB.low - ofA.high;
            way = -1 * along;
        }
    }
    return widest >= 0;
}

// The shortest move of the first triangle that takes two crossing ones off each other.
Separation shortestWayOut(const Vector* a, const Vector* b) {
    constexpr double kAcrossEdges = 1.05;  // the normals are preferred by a little
    const Axes axes(a, b);
    Separation best{{0, 0, 0}, 1e300};
    for (int i = 0; i < Axes::kCount; i++) {
        double size = length(axes.way[i]);
        if (size <= axes.shortest[i]) continue;
        Vector along = (1 / size) * axes.way[i];
        Shadow ofA(a, along), ofB(b, along);
        double up = ofB.high - ofA.low, down = ofA.high - ofB.low;
        double cost = i < 2 ? 1. : kAcrossEdges;
        if (up * cost < best.depth) best = {along, up * cost};
        if (down * cost < best.depth) best = {-1 * along, down * cost};
    }
    return best;
}

}  // namespace
