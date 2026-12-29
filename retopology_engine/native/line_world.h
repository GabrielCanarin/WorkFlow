// What the rebuilding of rows along guides looks at and never changes: the shape and its guides.
#pragma once
#include <vector>

#include "wide_tree.h"

namespace {

constexpr double kDegrees = 57.29577951308232;

struct LineWorld {
    WideTree shape;
    // The guides as places at even steps, the way each one runs there, and the guide it is of.
    std::vector<Vector> places, ways;
    std::vector<int> guideOf;
    // The length of an edge, and the step between two places.
    double quad = 0, step = 0;
};

// From 0 at `from` to 1 at `to`.
inline double ramp(double x, double from, double to) {
    return std::min(1., std::max(0., (x - from) / (to - from)));
}

inline double toSegment(Vector place, Vector start, Vector end) {
    const Vector way = end - start;
    const double along = dot(place - start, way) / (dot(way, way) + 1e-30);
    return length(start + std::min(1., std::max(0., along)) * way - place);
}

}  // namespace
