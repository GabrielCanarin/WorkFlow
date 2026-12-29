// The nearest place of a surface that looks the same way, eight boxes at a time.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

#include "triangle_tree.h"
#include "vector.h"

namespace {

// For ways that may be very short.
[[maybe_unused]] inline Vector direction(Vector a) {
    return (1 / (length(a) + 1e-20)) * a;
}

class FacingTree {
  public:
    std::vector<Vector> normals;

    FacingTree(const Vector* points, int count, const int* corners) {
        std::vector<Triangle> all(count);
        std::vector<Vector> middles(count);
        order_.resize(count);
        normals.resize(count);
        for (int i = 0; i < count; i++) {
            const int* triangle = corners + 3 * i;
            Triangle& own = all[i];
            own.a = points[triangle[0]];
            own.b = points[triangle[1]];
            own.c = points[triangle[2]];
            own.middle = (1 / 3.) * (own.a + own.b + own.c);
            own.normal = normals[i] = direction(cross(own.b - own.a, own.c - own.a));
            own.radius =
                std::sqrt(std::max({squared(own.a - own.middle), squared(own.b - own.middle),
                                    squared(own.c - own.middle)})) *
                kRoundUp;
            own.number = i;
            middles[i] = own.middle;
            order_[i] = i;
        }
        if (!count) return;
        std::vector<Branch> branches;
        divide(0, count, all, middles, branches);
        for (int number : order_) triangles_.push_back(all[number]);
        place_.resize(count);
        for (int i = 0; i < count; i++) place_[order_[i]] = i;
        double farthest = 0;
        for (const Branch& branch : branches)
            for (int axis = 0; axis < 3; axis++)
                farthest = std::max(
                    {farthest, std::fabs(at(branch.low, axis)), std::fabs(at(branch.high, axis))});
        slack_ = farthest * 1e-6;
        add(branches, 0);
    }

    // The triangle, or -1 when none lies within reach.
    int find(Vector place, Vector facing, double within, Vector& found) const {
        // Most lie close by, and a short search is a quick one.
        const int near = search(place, facing, within * .12, found);
        return near >= 0 ? near : search(place, facing, within, found);
    }

    // The same, with the triangle that was found for this place before it moved, or -1.
    int find(Vector place, Vector facing, double within, Vector& found, int& before) const {
        if (before < 0 || dot(normals[before], facing) <= kFacing)
            return before = find(place, facing, within, found);
        const Triangle& last = triangles_[place_[before]];
        const Vector on = TriangleTree::onTriangle(place, last.a, last.b, last.c);
        const double away = squared(on - place);
        if (away >= within * within) return before = find(place, facing, within, found);
        const int nearer = search(place, facing, std::sqrt(away), found);
        if (nearer >= 0)
            before = nearer;
        else
            found = on;
        return before;
    }

  private:
    // As a cosine: a wall that turns more from a place is not the one the place is on.
    static constexpr double kFacing = .1;
    static constexpr int kFewest = 4;
    // Seven more for each level of eight.
    static constexpr int kMostWaiting = 160;
    static constexpr double kRoundUp = 1 + 1e-9;

    typedef float Eight __attribute__((vector_size(32)));

    struct Triangle {
        Vector a, b, c, normal, middle;
        double radius;
        int number;
    };
    struct Branch {
        Vector low, high;
        int begin, end, first = -1, second = -1;
    };
    struct alignas(64) Box {
        Eight low[3], high[3];
        // Another box, or ~(eight times the first triangle, and how many), or 0 for nothing.
        int inside[8];
    };

    std::vector<int> order_, place_;
    std::vector<Triangle> triangles_;
    std::vector<Box> boxes_;
    float slack_ = 0;

    static double squared(Vector way) { return dot(way, way); }
    static double at(Vector place, int axis) {
        return axis == 0 ? place.x : axis == 1 ? place.y : place.z;
    }

    int divide(int begin, int end, const std::vector<Triangle>& all,
               const std::vector<Vector>& middles, std::vector<Branch>& branches) {
        Branch own{{1e300, 1e300, 1e300}, {-1e300, -1e300, -1e300}, begin, end};
        for (int i = begin; i < end; i++) {
            const Triangle& triangle = all[order_[i]];
            for (Vector p : {triangle.a, triangle.b, triangle.c}) {
                own.low = {std::min(own.low.x, p.x), std::min(own.low.y, p.y),
                           std::min(own.low.z, p.z)};
                own.high = {std::max(own.high.x, p.x), std::max(own.high.y, p.y),
                            std::max(own.high.z, p.z)};
            }
        }
        const int number = branches.size();
        branches.push_back(own);
        if (end - begin <= kFewest) return number;
        Vector side = own.high - own.low;
        int axis = side.x > side.y ? (side.x > side.z ? 0 : 2) : (side.y > side.z ? 1 : 2);
        int half = (begin + end) / 2;
        std::nth_element(order_.begin() + begin, order_.begin() + half, order_.begin() + end,
                         [&](int i, int j) { return at(middles[i], axis) < at(middles[j], axis); });
        const int first = divide(begin, half, all, middles, branches);
        const int second = divide(half, end, all, middles, branches);
        branches[number].first = first;
        branches[number].second = second;
        return number;
    }

    int add(const std::vector<Branch>& branches, int top) {
        const int number = boxes_.size();
        boxes_.emplace_back();
        int taken[8], count = 1;
        taken[0] = top;
        while (count < 8) {
            int widest = -1, most = 0;
            for (int i = 0; i < count; i++) {
                const Branch& branch = branches[taken[i]];
                if (branch.first >= 0 && branch.end - branch.begin > most) {
                    most = branch.end - branch.begin;
                    widest = i;
                }
            }
            if (widest < 0) break;
            const Branch& split = branches[taken[widest]];
            taken[widest] = split.first;
            taken[count++] = split.second;
        }
        Box own;
        for (int i = 0; i < 8; i++) {
            for (int axis = 0; axis < 3; axis++) {
                own.low[axis][i] =
                    i < count ? (float)at(branches[taken[i]].low, axis) - slack_ : 1e30f;
                own.high[axis][i] =
                    i < count ? (float)at(branches[taken[i]].high, axis) + slack_ : -1e30f;
            }
            own.inside[i] = 0;
        }
        for (int i = 0; i < count; i++) {
            const Branch& branch = branches[taken[i]];
            own.inside[i] = branch.first < 0 ? ~(branch.begin * 8 + (branch.end - branch.begin))
                                             : add(branches, taken[i]);
        }
        boxes_[number] = own;
        return number;
    }

    static Eight outside(const Box& box, int axis, Eight at) {
        const Eight below = box.low[axis] - at, above = at - box.high[axis], none{};
        const Eight away = below > above ? below : above;
        return away > none ? away : none;
    }

    int search(Vector place, Vector facing, double within, Vector& found) const {
        if (boxes_.empty()) return -1;
        double best = within * within, reach = within;
        int nearest = -1, waiting[kMostWaiting], count = 1;
        float away[kMostWaiting], limit = best * 1.000001;
        waiting[0] = 0;
        away[0] = 0;
        const Eight none{};
        const Eight x = (float)place.x - none, y = (float)place.y - none, z = (float)place.z - none;
        while (count) {
            count--;
            if (away[count] > limit) continue;
            const int next = waiting[count];
            if (next < 0) {
                const int first = ~next >> 3, end = first + (~next & 7);
                for (int i = first; i < end; i++) {
                    const Triangle& own = triangles_[i];
                    const double farthest = own.radius + reach;
                    if (squared(place - own.middle) > farthest * farthest ||
                        dot(own.normal, facing) <= kFacing)
                        continue;
                    const Vector on = TriangleTree::onTriangle(place, own.a, own.b, own.c);
                    const double here = squared(on - place);
                    if (here >= best) continue;
                    best = here;
                    reach = std::sqrt(here);
                    nearest = own.number;
                    found = on;
                    limit = best * 1.000001;
                }
                continue;
            }
            const Box& box = boxes_[next];
            const Eight aside = outside(box, 0, x), along = outside(box, 1, y);
            const Eight above = outside(box, 2, z);
            const Eight apart = aside * aside + along * along + above * above;
            // The nearest one goes on top.
            const int from = count;
            for (int i = 0; i < 8; i++) {
                if (apart[i] > limit || !box.inside[i]) continue;
                int slot = count++;
                const float distance = apart[i];
                while (slot > from && away[slot - 1] < distance) {
                    away[slot] = away[slot - 1];
                    waiting[slot] = waiting[slot - 1];
                    slot--;
                }
                away[slot] = distance;
                waiting[slot] = box.inside[i];
            }
        }
        return nearest;
    }
};

}  // namespace
