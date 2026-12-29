// A ray through the search tree as Blender casts it: watertight between triangles that share an
// edge (Woop, Benthin and Wald, 2013).
#pragma once
#include <algorithm>
#include <cmath>

#include "blender_tree.h"

namespace {

class Ray {
  public:
    struct Hit {
        float away;
        int triangle = -1;
    };

    Ray(Single from, Single along) : from_(from), way_(normalized(along)) {
        for (int axis = 0; axis < 3; axis++) {
            const bool level = std::fabs(way_[axis]) < FLT_EPSILON;
            forward_[axis] = !level && way_[axis] > 0.0f;
            over_[axis] = level ? FLT_MAX : 1.0f / way_[axis];
        }
        const float x = std::fabs(way_.x), y = std::fabs(way_.y), z = std::fabs(way_.z);
        ahead_ = x > y ? (x > z ? 0 : 2) : (y > z ? 1 : 2);
        right_ = (ahead_ + 1) % 3;
        up_ = (right_ + 1) % 3;
        if (way_[ahead_] < 0.0f) std::swap(right_, up_);
        const float inverse = 1.0f / way_[ahead_];
        shear_ = {way_[right_] * inverse, way_[up_] * inverse, inverse};
    }

    // The first triangle no further than `reach`.
    Hit cast(const BlenderTree& tree, float reach) const {
        Hit hit{reach};
        if (!tree.branches.empty()) pierce(tree, tree.branches[0], hit);
        return hit;
    }

  private:
    Single from_, way_, over_{}, shear_{};
    bool forward_[3];
    int ahead_, right_, up_;

    // How far a child of the branch is, or FLT_MAX.
    float toBox(const BlenderTree::Branch& branch, int child, float reach) const {
        float in[3], out[3];
        for (int axis = 0; axis < 3; axis++) {
            const float low = (branch.low[axis][child] - from_[axis]) * over_[axis];
            const float high = (branch.high[axis][child] - from_[axis]) * over_[axis];
            in[axis] = over_[axis] < 0.0f ? high : low;
            out[axis] = over_[axis] < 0.0f ? low : high;
        }
        if (in[0] > out[1] || out[0] < in[1] || in[0] > out[2] || out[0] < in[2] ||
            in[1] > out[2] || out[1] < in[2])
            return FLT_MAX;
        for (int axis = 0; axis < 3; axis++)
            if (out[axis] < 0.0f || in[axis] > reach) return FLT_MAX;
        return std::max(std::max(in[0], in[1]), in[2]);
    }

    float toTriangle(const Single* corner) const {
        float x[3], y[3], z[3];
        for (int i = 0; i < 3; i++) {
            const Single off = corner[i] - from_;
            x[i] = off[right_] - shear_.x * off[ahead_];
            y[i] = off[up_] - shear_.y * off[ahead_];
            z[i] = off[ahead_];
        }
        const float u = x[2] * y[1] - y[2] * x[1], v = x[0] * y[2] - y[0] * x[2];
        const float w = x[1] * y[0] - y[1] * x[0], whole = u + v + w;
        if ((u < 0.0f || v < 0.0f || w < 0.0f) && (u > 0.0f || v > 0.0f || w > 0.0f))
            return FLT_MAX;
        if (whole == 0.0f || !std::isfinite(whole)) return FLT_MAX;
        const float away = (u * z[0] + v * z[1] + w * z[2]) * shear_.z;
        if ((std::signbit(whole) ? -away : away) < 0.0f) return FLT_MAX;
        return away * (1.0f / whole);
    }

    void pierce(const BlenderTree& tree, const BlenderTree::Branch& branch, Hit& hit) const {
        for (int i = 0; i < branch.count; i++) {
            const int k = forward_[branch.axis] ? i : branch.count - 1 - i;
            const int child = branch.child[k];
            if (toBox(branch, k, hit.away) >= hit.away) continue;
            if (child >= 0) {
                pierce(tree, tree.branches[child], hit);
                continue;
            }
            const float away = toTriangle(&tree.corners[3 * ~child]);
            if (away >= 0 && away < hit.away) hit = {away, tree.triangle[~child]};
        }
    }
};

}  // namespace
