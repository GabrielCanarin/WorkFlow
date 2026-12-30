// The nearest place of a surface in single precision, as Blender's own tree finds it: the same
// branches, walked in the same order. Where two triangles are as near, the numbers differ in their
// last digits, and so does all that is built on them.
#pragma once
#include <emmintrin.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <vector>

#include "single_vector.h"

namespace {

// Children of a branch.
constexpr int kWays = 4;

// A box with what is inside: a triangle, or up to four more.
struct TreeNode {
    float low[3], high[3];
    int child[kWays];
    int count, axis;
};

// Which leaves and branches lie under each branch of a tree without gaps, counted level by level.
class TreePlan {
  public:
    int branches;

    explicit TreePlan(int leaves) : leaves_(leaves) {
        for (perChild_[0] = 1; perChild_[0] < leaves;) perChild_[0] *= kWays;
        onLevel_[0] = 1;
        for (int depth = 1; depth < kLevels && perChild_[depth - 1]; depth++) {
            onLevel_[depth] = onLevel_[depth - 1] * kWays;
            perChild_[depth] = perChild_[depth - 1] / kWays;
        }
        const int rest = leaves - perChild_[1];
        remain_ = rest + (rest + kWays - 2) / (kWays - 1);
        branches = std::max(1, (leaves + kWays - 3) / (kWays - 1));
    }

    // The first leaf under a branch of this depth.
    int firstLeaf(int depth, int child) const {
        const int least = child * perChild_[depth - 1];
        if (least <= remain_) return least;
        if (perChild_[depth]) return leaves_ - (onLevel_[depth - 1] - child) * perChild_[depth];
        return remain_;
    }

  private:
    // Four to the sixteenth is more than an `int` can count.
    static constexpr int kLevels = 32;
    int leaves_, remain_;
    int perChild_[kLevels] = {}, onLevel_[kLevels] = {};
};

class SingleTree {
  public:
    struct Hit {
        Single at;
        int triangle;
        float squared;
    };

    // The largest distance there is, squared.
    static constexpr float kAnywhere = 1.844674352395373e+19f * 1.844674352395373e+19f;

    SingleTree(const Vector* points, const int* corners, int count) : corners_(3 * count) {
        if (!count) return;
        nodes_.resize(count);
        for (int i = 0; i < 3 * count; i++) corners_[i] = single(points[corners[i]]);
        for (int i = 0; i < count; i++) nodes_[i] = boxRound(&corners_[3 * i]);
        divide(count);
        pack(count);
    }

    // `triangle` is below zero when nothing is nearer than `within`, a squared distance.
    Hit nearest(Single place, float within = kAnywhere) const {
        Hit best{{0, 0, 0}, -1, within};
        if (!branches_.empty()) dive(branches_[0], place, best);
        return best;
    }

    // The same, starting from the triangle that was found for a place close by, or -1.
    Hit nearest(Single place, int& last) const {
        float within = kAnywhere;
        if (last >= 0) {
            const Single* own = &corners_[3 * last];
            const Single way = nearestOnTriangle(place, own[0], own[1], own[2]) - place;
            // A little farther: what is as near as that one but comes first has to be found.
            within = dot(way, way) * 1.001f + 1e-30f;
        }
        Hit hit = nearest(place, within);
        if (hit.triangle < 0) hit = nearest(place);
        last = hit.triangle;
        return hit;
    }

    // The nearest of the triangles that look that way by more than `least`, a cosine.
    Hit nearestFacing(Single place, float within, Single facing, double least) const {
        Search search{place, facing, within, least, {{0, 0, 0}, -1, 0}, 0};
        if (!branches_.empty()) diveFacing(branches_[0], search);
        return search.best;
    }

    double looks(int triangle, Single facing) const {
        const Single* own = &corners_[3 * triangle];
        const Single way = singleUnit(cross(own[0] - own[1], own[1] - own[2]));
        return double(way.z) * double(facing.z) + double(way.y) * double(facing.y) +
               double(way.x) * double(facing.x);
    }

  private:
    // The boxes of the children side by side, to measure the four at once. A child below zero is
    // ~(the place of its triangle).
    struct alignas(16) Branch {
        float low[3][kWays], high[3][kWays];
        int child[kWays];
        int count, axis;
    };
    struct Leaf {
        Single corners[3];
        int triangle;
    };
    struct Search {
        Single place, facing;
        float within;
        double least;
        Hit best;
        double away;
    };

    std::vector<Single> corners_;
    std::vector<TreeNode> nodes_;
    std::vector<int> order_;
    std::vector<Branch> branches_;
    std::vector<Leaf> leaves_;

    static TreeNode boxRound(const Single* corners) {
        TreeNode own{};
        for (int axis = 0; axis < 3; axis++) {
            const float a = at(corners[0], axis), b = at(corners[1], axis),
                        c = at(corners[2], axis);
            own.low[axis] = std::min({a, b, c}) - FLT_EPSILON;
            own.high[axis] = std::max({a, b, c}) + FLT_EPSILON;
        }
        return own;
    }

    static int widestAxis(const TreeNode& node) {
        const float x = node.high[0] - node.low[0], y = node.high[1] - node.low[1];
        const float z = node.high[2] - node.low[2];
        return x > y ? (x > z ? 0 : 2) : (y > z ? 1 : 2);
    }

    // The branches follow the triangles in `nodes_`, level by level.
    void divide(int count) {
        const TreePlan plan(count);
        order_.resize(count);
        for (int i = 0; i < count; i++) order_[i] = i;
        nodes_.resize(count + plan.branches);
        if (count == 1) {
            TreeNode& root = nodes_[1] = nodes_[0];
            root.count = 1;
            root.axis = widestAxis(root);
            return;
        }
        int first = 0, on = 1;
        for (int depth = 1; first < plan.branches; depth++) {
            for (int child = 0; child < on && first + child < plan.branches; child++)
                divideBranch(plan, depth, first, on, child);
            first += on;
            on *= kWays;
        }
    }

    void divideBranch(const TreePlan& plan, int depth, int first, int on, int number) {
        const int count = order_.size(), below = first + on;
        TreeNode& own = nodes_[count + first + number];
        const int begin = plan.firstLeaf(depth, number), end = plan.firstLeaf(depth, number + 1);
        enclose(own, begin, end);
        own.axis = widestAxis(own);
        int cut[kWays + 1];
        for (int k = 1; k < kWays; k++) cut[k] = plan.firstLeaf(depth + 1, kWays * number + k);
        cut[0] = begin;
        cut[kWays] = end;
        for (int k = 0; k < kWays - 1 && cut[k] < end; k++)
            putInPlace(cut[k], end, cut[k + 1], own.axis);
        for (own.count = 0; own.count < kWays; own.count++) {
            const int child = kWays * number + own.count;
            const int from = plan.firstLeaf(depth + 1, child);
            const int inside = plan.firstLeaf(depth + 1, child + 1) - from;
            if (inside < 1) break;
            own.child[own.count] = inside > 1 ? count + below + child : order_[from];
        }
    }

    void enclose(TreeNode& own, int begin, int end) {
        for (int axis = 0; axis < 3; axis++) {
            own.low[axis] = FLT_MAX;
            own.high[axis] = -FLT_MAX;
            for (int i = begin; i < end; i++) {
                own.low[axis] = std::min(own.low[axis], nodes_[order_[i]].low[axis]);
                own.high[axis] = std::max(own.high[axis], nodes_[order_[i]].high[axis]);
            }
        }
    }

    float key(int i, int axis) const { return nodes_[order_[i]].high[axis]; }

    // The leaf at `wanted` as if they were sorted, the lower ones before it. Not `nth_element`:
    // where two are alike their order would not be Blender's.
    void putInPlace(int begin, int end, int wanted, int axis) {
        while (end - begin > 3) {
            const int cut =
                parted(begin, end, middleOne(begin, (begin + end) / 2, end - 1, axis), axis);
            if (cut <= wanted)
                begin = cut;
            else
                end = cut;
        }
        for (int i = begin; i < end; i++) {
            const int moved = order_[i];
            const float own = nodes_[moved].high[axis];
            int j = i;
            for (; j != begin && own < key(j - 1, axis); j--) order_[j] = order_[j - 1];
            order_[j] = moved;
        }
    }

    float middleOne(int low, int middle, int high, int axis) const {
        const float a = key(low, axis), b = key(middle, axis), c = key(high, axis);
        return std::max(std::min(a, b), std::min(std::max(a, b), c));
    }

    int parted(int begin, int end, float pivot, int axis) {
        for (int i = begin, j = end;; i++) {
            while (key(i, axis) < pivot) i++;
            j--;
            while (pivot < key(j, axis)) j--;
            if (i >= j) return i;
            std::swap(order_[i], order_[j]);
        }
    }

    // The branches in the order a search meets them, with the triangles next to each other.
    void pack(int count) {
        std::vector<int> waiting{count};
        for (size_t i = 0; i < waiting.size(); i++) {
            const TreeNode own = nodes_[waiting[i]];
            Branch branch{};
            branch.count = own.count;
            branch.axis = own.axis;
            for (int k = 0; k < own.count; k++) {
                const int child = own.child[k];
                for (int axis = 0; axis < 3; axis++) {
                    branch.low[axis][k] = nodes_[child].low[axis];
                    branch.high[axis][k] = nodes_[child].high[axis];
                }
                if (child >= count) {
                    branch.child[k] = waiting.size();
                    waiting.push_back(child);
                } else {
                    branch.child[k] = ~(int)leaves_.size();
                    const Single* corners = &corners_[3 * child];
                    leaves_.push_back({{corners[0], corners[1], corners[2]}, child});
                }
            }
            branches_.push_back(branch);
        }
        std::vector<TreeNode>().swap(nodes_);
        std::vector<int>().swap(order_);
    }

    static void toBoxes(const Branch& branch, Single place, float* away) {
        __m128 total = _mm_setzero_ps();
        for (int axis = 0; axis < 3; axis++) {
            const __m128 here = _mm_set1_ps(at(place, axis));
            const __m128 low = _mm_load_ps(branch.low[axis]), high = _mm_load_ps(branch.high[axis]);
            const __m128 off = _mm_sub_ps(_mm_min_ps(_mm_max_ps(here, low), high), here);
            total = _mm_add_ps(total, _mm_mul_ps(off, off));
        }
        _mm_storeu_ps(away, total);
    }

    float toLeaf(const Leaf& leaf, Single place, Single& on) const {
        on = nearestOnTriangle(place, leaf.corners[0], leaf.corners[1], leaf.corners[2]);
        const Single way = on - place;
        return dot(way, way);
    }

    void dive(const Branch& branch, Single place, Hit& best) const {
        float away[kWays];
        toBoxes(branch, place, away);
        const bool forward = at(place, branch.axis) <= branch.high[branch.axis][0];
        for (int i = 0; i < branch.count; i++) {
            const int k = forward ? i : branch.count - 1 - i, child = branch.child[k];
            if (away[k] >= best.squared) continue;
            if (child >= 0) {
                dive(branches_[child], place, best);
                continue;
            }
            Single on;
            const float squared = toLeaf(leaves_[~child], place, on);
            if (squared < best.squared) best = {on, leaves_[~child].triangle, squared};
        }
    }

    void diveFacing(const Branch& branch, Search& search) const {
        float away[kWays];
        toBoxes(branch, search.place, away);
        for (int k = 0; k < branch.count; k++) {
            const int child = branch.child[k];
            if (!(away[k] < search.within)) continue;
            if (child >= 0) {
                diveFacing(branches_[child], search);
                continue;
            }
            const Leaf& leaf = leaves_[~child];
            Single on;
            const float squared = toLeaf(leaf, search.place, on);
            const double here = std::sqrt(squared);
            if (!(squared < search.within)) continue;
            if (search.best.triangle >= 0 && !(here < search.away)) continue;
            if (looks(leaf.triangle, search.facing) <= search.least) continue;
            search.best = {on, leaf.triangle, squared};
            search.away = here;
        }
    }
};

}  // namespace
