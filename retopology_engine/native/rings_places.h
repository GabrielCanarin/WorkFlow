// The nearest place of a surface for a point whose last place on it is known: nothing farther than
// that one has to be looked at.
#pragma once
#include <cmath>

#include "triangle_tree.h"
#include "vector.h"

namespace {

// `unit` for ways that may be very short.
[[maybe_unused]] inline Vector wayOf(Vector a) {
    return (1 / (length(a) + 1e-30)) * a;
}

// The nearest triangle, by its place in the tree, and where on it. Below zero where none is nearer
// than `squared`.
[[maybe_unused]] inline int nearestWithin(const TriangleTree& tree, Vector from, double squared,
                                          Vector& place) {
    int found = -1;
    tree.search(from, squared, [&](int i) {
        const Vector on =
            TriangleTree::onTriangle(from, tree.first[i], tree.second[i], tree.third[i]);
        const Vector way = on - from;
        const double away = dot(way, way);
        if (away < squared) {
            squared = away;
            place = on;
            found = i;
        }
    });
    return found;
}

[[maybe_unused]] inline Vector normalOf(const TriangleTree& tree, int inTree) {
    return tree.normals[tree.order[inTree]];
}

}  // namespace
