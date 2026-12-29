// How many pairs of quads go through each other near a change. Asked once for each change, so
// there is no tree: only the marked quads are held against the others.
#pragma once
#include <vector>

#include "crossing_pairs.h"
#include "quad_fillings.h"

namespace {

struct Bounds {
    Vector low{1e30, 1e30, 1e30}, high{-1e30, -1e30, -1e30};

    void add(Vector place) {
        low = {std::min(low.x, place.x), std::min(low.y, place.y), std::min(low.z, place.z)};
        high = {std::max(high.x, place.x), std::max(high.y, place.y), std::max(high.z, place.z)};
    }
    bool isApart(const Bounds& other) const {
        return other.low.x > high.x || other.high.x < low.x || other.low.y > high.y ||
               other.high.y < low.y || other.low.z > high.z || other.high.z < low.z;
    }
};

[[maybe_unused]] bool quadsCross(const Quad& one, const Quad& other,
                                 const std::vector<Vector>& points) {
    for (int i = 0; i < 2; i++) {
        for (int k = 0; k < 2; k++) {
            const int a[3] = {one[0], one[1 + i], one[2 + i]};
            const int b[3] = {other[0], other[1 + k], other[2 + k]};
            if (sharesVertex(a, b)) continue;
            const Vector from[3] = {points[a[0]], points[a[1]], points[a[2]]};
            const Vector to[3] = {points[b[0]], points[b[1]], points[b[2]]};
            if (crossing(from, to)) return true;
        }
    }
    return false;
}

// The pairs in which one of the two is marked.
[[maybe_unused]] int crossingsOf(const std::vector<Quad>& quads, const std::vector<char>& marked,
                                 const std::vector<Vector>& points) {
    const int count = quads.size();
    std::vector<Bounds> bounds(count);
    Bounds all;
    Numbers chosen;
    for (int i = 0; i < count; i++) {
        for (int vertex : quads[i]) bounds[i].add(points[vertex]);
        if (!marked[i]) continue;
        chosen.push_back(i);
        all.add(bounds[i].low);
        all.add(bounds[i].high);
    }
    int found = 0;
    for (int other = 0; other < count; other++) {
        if (all.isApart(bounds[other])) continue;
        for (int i : chosen)
            if (i != other && !(marked[other] && other < i) && !bounds[i].isApart(bounds[other]))
                found += quadsCross(quads[i], quads[other], points);
    }
    return found;
}

}  // namespace
