// The search tree of Blender's BLI_kdopbvh, with four children to a branch as mathutils asks for.
// It is walked in Blender's order and with its precision, so ties between triangles fall the same
// way.
#pragma once
#include <emmintrin.h>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "single.h"

namespace {

constexpr int kWays = 4;

struct BlenderTree {
    // The boxes of the children side by side, to measure the four at once. A child below zero is
    // the triangle at `~child` of `corners` and `triangle`.
    struct alignas(16) Branch {
        float low[3][kWays], high[3][kWays];
        int child[kWays];
        int count, axis;
    };
    std::vector<Single> points;
    std::vector<int> triangles;
    std::vector<Branch> branches;
    // Three to a triangle, those of one branch next to each other.
    std::vector<Single> corners;
    std::vector<int> triangle;

    BlenderTree(int64_t pointCount, const double* places, int64_t triangleCount,
                const int64_t* given)
        : points(pointCount), triangles(given, given + 3 * triangleCount) {
        for (int64_t i = 0; i < pointCount; i++) points[i] = single(places + 3 * i);
    }

    const Single& corner(int face, int which) const { return points[triangles[3 * face + which]]; }

    Single normal(int face) const {
        const Single &a = corner(face, 0), &b = corner(face, 1), &c = corner(face, 2);
        return normalized(cross(a - b, b - c));
    }
};

// Builds the implicit tree: every level is full but the last, and a branch is cut across its
// longest side.
class TreeBuilder {
  public:
    explicit TreeBuilder(BlenderTree& tree) : tree_(tree) {}

    void build() {
        const int count = int(tree_.triangles.size() / 3);
        if (!count) return;
        makeLeaves(count);
        makeBranches(count);
        pack();
    }

  private:
    static constexpr int kLevels = 32;
    struct Box {
        float low[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, high[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};

        void hold(const float* lowest, const float* highest) {
            for (int axis = 0; axis < 3; axis++) {
                if (lowest[axis] < low[axis]) low[axis] = lowest[axis];
                if (highest[axis] > high[axis]) high[axis] = highest[axis];
            }
        }
        int longest() const {
            const float x = high[0] - low[0], y = high[1] - low[1], z = high[2] - low[2];
            return x > y ? (x > z ? 0 : 2) : (y > z ? 1 : 2);
        }
    };
    // First the triangles, which have no children, and then the branches.
    struct Node {
        Box box;
        int child[kWays], count = 0, axis = 0;
    };

    BlenderTree& tree_;
    std::vector<Node> nodes_;
    std::vector<int> leaves_;
    int remainder_ = 0, root_ = 0;
    int perChild_[kLevels] = {}, onLevel_[kLevels] = {};

    void makeLeaves(int count) {
        nodes_.resize(count);
        leaves_.resize(count);
        for (int face = 0; face < count; face++) {
            leaves_[face] = face;
            Box& box = nodes_[face].box;
            for (int k = 0; k < 3; k++)
                box.hold(&tree_.corner(face, k).x, &tree_.corner(face, k).x);
            for (int axis = 0; axis < 3; axis++) {
                box.low[axis] -= FLT_EPSILON;
                box.high[axis] += FLT_EPSILON;
            }
        }
    }

    void countLevels(int count) {
        for (perChild_[0] = 1; perChild_[0] < count; perChild_[0] *= kWays) {
        }
        onLevel_[0] = 1;
        for (int level = 1; level < kLevels && perChild_[level - 1]; level++) {
            onLevel_[level] = onLevel_[level - 1] * kWays;
            perChild_[level] = perChild_[level - 1] / kWays;
        }
        const int rest = count - perChild_[1];
        remainder_ = rest + (rest + kWays - 2) / (kWays - 1);
    }

    // The first triangle of a child, by its place on its level.
    int firstLeaf(int level, int child) const {
        const int least = child * perChild_[level - 1];
        if (least <= remainder_) return least;
        if (perChild_[level])
            return int(leaves_.size()) - (onLevel_[level - 1] - child) * perChild_[level];
        return remainder_;
    }

    void makeBranches(int count) {
        countLevels(count);
        const int branchCount = std::max(1, (count + kWays - 3) / (kWays - 1));
        nodes_.resize(count + branchCount + 1);
        // Branches are counted from one.
        const int before = count - 1, offset = 2 - kWays;
        root_ = before + 1;
        if (count == 1) {
            Node& root = nodes_[root_];
            root.box = nodes_[0].box;
            root.count = 1;
            root.child[0] = 0;
            root.axis = root.box.longest();
            return;
        }
        for (int first = 1, level = 1; first <= branchCount; level++) {
            const int next = first * kWays + offset;
            for (int i = first; i < std::min(next, branchCount + 1); i++) {
                Node& branch = nodes_[before + i];
                const int begin = firstLeaf(level, i - first),
                          end = firstLeaf(level, i - first + 1);
                for (int k = begin; k < end; k++) {
                    const Box& inside = nodes_[leaves_[k]].box;
                    branch.box.hold(inside.low, inside.high);
                }
                branch.axis = branch.box.longest();
                const int child = i * kWays + offset;
                divide(level + 1, child - next, begin, end, branch.axis);
                giveChildren(branch, level + 1, child - next, before + child);
            }
            first = next;
        }
    }

    // Puts the triangles of a branch in the order of its children.
    void divide(int level, int child, int begin, int end, int axis) {
        int cut[kWays + 1] = {begin};
        for (int k = 1; k < kWays; k++) cut[k] = firstLeaf(level, child + k);
        cut[kWays] = end;
        for (int k = 0; k < kWays - 1 && cut[k] < end; k++) select(cut[k], end, cut[k + 1], axis);
    }

    void giveChildren(Node& branch, int level, int child, int node) {
        for (int k = 0; k < kWays; k++) {
            const int from = firstLeaf(level, child + k), to = firstLeaf(level, child + k + 1);
            if (to <= from) return;
            branch.child[branch.count++] = to - from > 1 ? node + k : leaves_[from];
        }
    }

    float key(int leaf, int axis) const { return nodes_[leaves_[leaf]].box.high[axis]; }

    float medianKey(int low, int middle, int high, int axis) const {
        const float a = key(low, axis), b = key(middle, axis), c = key(high, axis);
        return b < a ? (c < b ? b : c < a ? c : a) : (c < b ? (c < a ? a : c) : b);
    }

    int partition(int low, int high, float pivot, int axis) {
        for (;;) {
            while (key(low, axis) < pivot) low++;
            high--;
            while (pivot < key(high, axis)) high--;
            if (!(low < high)) return low;
            std::swap(leaves_[low], leaves_[high]);
            low++;
        }
    }

    // The triangle that belongs at `wanted` goes there, the lower ones before it.
    void select(int begin, int end, int wanted, int axis) {
        while (end - begin > 3) {
            const float pivot = medianKey(begin, (begin + end) / 2, end - 1, axis);
            const int cut = partition(begin, end, pivot, axis);
            (cut <= wanted ? begin : end) = cut;
        }
        for (int i = begin; i < end; i++) {
            const int moved = leaves_[i];
            const float pivot = nodes_[moved].box.high[axis];
            int at = i;
            for (; at != begin && pivot < key(at - 1, axis); at--) leaves_[at] = leaves_[at - 1];
            leaves_[at] = moved;
        }
    }

    // The branches in the order a search meets them, without the levels in between.
    void pack() {
        std::vector<int> waiting{root_}, place(nodes_.size(), -1);
        for (size_t i = 0; i < waiting.size(); i++) {
            const Node node = nodes_[waiting[i]];
            place[waiting[i]] = int(i);
            for (int k = 0; k < node.count; k++)
                if (nodes_[node.child[k]].count) waiting.push_back(node.child[k]);
        }
        tree_.branches.resize(waiting.size());
        tree_.corners.reserve(tree_.triangles.size());
        tree_.triangle.reserve(tree_.triangles.size() / 3);
        for (size_t i = 0; i < waiting.size(); i++) packBranch(nodes_[waiting[i]], place, i);
    }

    void packBranch(const Node& node, const std::vector<int>& place, size_t at) {
        BlenderTree::Branch& branch = tree_.branches[at];
        std::memset(&branch, 0, sizeof branch);
        branch.count = node.count;
        branch.axis = node.axis;
        for (int k = 0; k < node.count; k++) {
            const Node& child = nodes_[node.child[k]];
            for (int axis = 0; axis < 3; axis++) {
                branch.low[axis][k] = child.box.low[axis];
                branch.high[axis][k] = child.box.high[axis];
            }
            if (child.count) {
                branch.child[k] = place[node.child[k]];
                continue;
            }
            branch.child[k] = ~int(tree_.triangle.size());
            tree_.triangle.push_back(node.child[k]);
            for (int c = 0; c < 3; c++) tree_.corners.push_back(tree_.corner(node.child[k], c));
        }
    }
};

[[maybe_unused]] Single closestOnTriangle(Single place, Single a, Single b, Single c) {
    const Single ab = b - a, ac = c - a, fromA = place - a;
    const float d1 = dot(ab, fromA), d2 = dot(ac, fromA);
    if (d1 <= 0.0f && d2 <= 0.0f) return a;
    const Single fromB = place - b;
    const float d3 = dot(ab, fromB), d4 = dot(ac, fromB);
    if (d3 >= 0.0f && d4 <= d3) return b;
    const float acrossC = d1 * d4 - d3 * d2;
    if (acrossC <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) return a + ab * (d1 / (d1 - d3));
    const Single fromC = place - c;
    const float d5 = dot(ab, fromC), d6 = dot(ac, fromC);
    if (d6 >= 0.0f && d5 <= d6) return c;
    const float acrossB = d5 * d2 - d1 * d6;
    if (acrossB <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) return a + ac * (d2 / (d2 - d6));
    const float acrossA = d3 * d6 - d5 * d4;
    if (acrossA <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f)
        return (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))) + b;
    const float whole = 1.0f / (acrossA + acrossB + acrossC);
    return (a + ab * (acrossB * whole)) + ac * (acrossC * whole);
}

// The nearest place of a surface.
class NearestTriangle {
  public:
    struct Found {
        Single place{};
        int triangle = -1;
        float squared = 0;
    };

    explicit NearestTriangle(const BlenderTree& tree) : tree_(tree) {}

    // Places given one after the other are often close together.
    Found nearest(Single place) {
        float most = kFarthest;
        if (last_ >= 0) {
            // Only what is beyond the nearest is left out, so it stays the first one found.
            const Single there = closestOnTriangle(place, tree_.corner(last_, 0),
                                                   tree_.corner(last_, 1), tree_.corner(last_, 2));
            most = dot(there - place, there - place) * 1.001f + 1e-30f;
        }
        Found found = within(place, most);
        if (found.triangle < 0) found = within(place, kFarthest);
        last_ = found.triangle;
        return found;
    }

    // The first of the closest ones that face `way` by more than `least`, as a cosine, in the order
    // the tree lists them.
    Found facing(Single place, Single way, double reach, double least) const {
        const float limit = float(reach);
        Facing search{place, way, limit * limit, least, {}, 0};
        look(tree_.branches[0], search);
        return search.found;
    }

    bool faces(int triangle, Single way, double least) const {
        const Single normal = tree_.normal(triangle);
        double cosine = 0.0;
        for (int axis = 2; axis >= 0; axis--) cosine += double(normal[axis]) * double(way[axis]);
        return cosine > least;
    }

  private:
    using Branch = BlenderTree::Branch;
    static constexpr float kFarthest = FLT_MAX;
    struct Facing {
        Single place, way;
        float squared;
        double least;
        Found found;
        double away;
    };

    const BlenderTree& tree_;
    int last_ = -1;

    static void toBoxes(const Branch& branch, Single place, float* squared) {
        __m128 total = _mm_setzero_ps();
        for (int axis = 0; axis < 3; axis++) {
            const __m128 at = _mm_set1_ps(place[axis]);
            const __m128 low = _mm_load_ps(branch.low[axis]), high = _mm_load_ps(branch.high[axis]);
            const __m128 off = _mm_sub_ps(_mm_min_ps(_mm_max_ps(at, low), high), at);
            total = _mm_add_ps(total, _mm_mul_ps(off, off));
        }
        _mm_storeu_ps(squared, total);
    }

    Single closest(int leaf, Single place) const {
        const Single* corner = &tree_.corners[3 * leaf];
        return closestOnTriangle(place, corner[0], corner[1], corner[2]);
    }

    Found within(Single place, float squared) const {
        Found found;
        found.squared = squared;
        dive(tree_.branches[0], place, found);
        return found;
    }

    void dive(const Branch& branch, Single place, Found& found) const {
        float away[kWays];
        toBoxes(branch, place, away);
        const bool forward = place[branch.axis] <= branch.high[branch.axis][0];
        for (int i = 0; i < branch.count; i++) {
            const int k = forward ? i : branch.count - 1 - i, child = branch.child[k];
            if (away[k] >= found.squared) continue;
            if (child >= 0) {
                dive(tree_.branches[child], place, found);
                continue;
            }
            const Single there = closest(~child, place), off = there - place;
            const float squared = dot(off, off);
            if (squared < found.squared) found = {there, tree_.triangle[~child], squared};
        }
    }

    void look(const Branch& branch, Facing& search) const {
        float box[kWays];
        toBoxes(branch, search.place, box);
        for (int k = 0; k < branch.count; k++) {
            const int child = branch.child[k];
            if (!(box[k] < search.squared)) continue;
            if (child >= 0) {
                look(tree_.branches[child], search);
                continue;
            }
            const Single there = closest(~child, search.place), off = there - search.place;
            const float squared = dot(off, off);
            if (!(squared < search.squared)) continue;
            const double away = double(std::sqrt(squared));
            if (search.found.triangle >= 0 && !(away < search.away)) continue;
            const int triangle = tree_.triangle[~child];
            if (!faces(triangle, search.way, search.least)) continue;
            search.found = {there, triangle, squared};
            search.away = away;
        }
    }
};

}  // namespace
