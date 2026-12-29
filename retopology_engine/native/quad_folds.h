// Quads as four corners in a row: their two triangles, their folds, and what lies round them.
#pragma once
#include <vector>

#include "vector.h"

namespace {

struct Quads {
    int count;
    const int* corners;

    const int* operator[](int quad) const { return corners + 4 * quad; }
};

// Two triangles for each quad, both over its first corner: all the first ones, then all the second.
[[maybe_unused]] std::vector<int> halvesOf(Quads quads) {
    std::vector<int> triangles(6 * (size_t)quads.count);
    for (int i = 0; i < quads.count; i++) {
        const int* quad = quads[i];
        int *one = &triangles[3 * i], *other = &triangles[3 * (quads.count + i)];
        one[0] = quad[0];
        one[1] = quad[1];
        one[2] = quad[2];
        other[0] = quad[0];
        other[1] = quad[2];
        other[2] = quad[3];
    }
    return triangles;
}

// Whether a corner of the quad turns the other way than the whole of it.
[[maybe_unused]] inline bool folded(const int* quad, const Vector* points) {
    Vector across = cross(points[quad[2]] - points[quad[0]], points[quad[3]] - points[quad[1]]);
    for (int i = 0; i < 4; i++) {
        Vector here = points[quad[i]];
        Vector turn = cross(points[quad[(i + 1) % 4]] - here, points[quad[(i + 3) % 4]] - here);
        if (dot(turn, across) <= 0) return true;
    }
    return false;
}

[[maybe_unused]] void markFolded(Quads quads, const Vector* points, std::vector<char>& marked) {
    std::fill(marked.begin(), marked.end(), 0);
    for (int i = 0; i < quads.count; i++) {
        if (!folded(quads[i], points)) continue;
        for (int k = 0; k < 4; k++) marked[quads[i][k]] = 1;
    }
}

// The marked vertices and all that share a quad with one of them.
[[maybe_unused]] void growOverQuads(Quads quads, std::vector<char>& marked) {
    const std::vector<char> before = marked;
    for (int i = 0; i < quads.count; i++) {
        const int* quad = quads[i];
        if (before[quad[0]] || before[quad[1]] || before[quad[2]] || before[quad[3]])
            for (int k = 0; k < 4; k++) marked[quad[k]] = 1;
    }
}

}  // namespace
