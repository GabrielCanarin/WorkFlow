// The nearest place of a set of triangles, eight boxes at a time: the same distances as with
// `TriangleTree`, about twice as fast. Of two triangles that are exactly as near it may name
// either.
#pragma once
#include <vector>

#include "triangle_tree.h"

namespace {

class WideTree {
  public:
    std::vector<Vector> normals;

    void build(const Vector* points, int count, const int* corners) {
        TriangleTree tree;
        tree.build(points, count, corners, 1);
        float farthest = 0;
        for (const auto& box : tree.boxes)
            for (int axis = 0; axis < 3; axis++)
                farthest = std::max(farthest,
                                    std::max(std::fabs(box.low[axis]), std::fabs(box.high[axis])));
        slack = farthest * 1e-6f;
        boxes.clear();
        if (count) add(tree, 0);
        triangles.resize(count);
        for (int i = 0; i < count; i++)
            triangles[i] = {tree.first[i], tree.second[i], tree.third[i], tree.order[i]};
        normals.swap(tree.normals);
    }

    // The triangle, or -1 when nothing is nearer than `within`, a squared distance.
    int nearest(Vector place, Vector& at, double& squared, double within = 1e300) const {
        squared = within;
        if (boxes.empty()) return -1;
        int found = -1, waiting[kMostWaiting], count = 1;
        float away[kMostWaiting];
        waiting[0] = 0;
        away[0] = 0;
        const Eight none{};
        const Eight x = (float)place.x - none, y = (float)place.y - none, z = (float)place.z - none;
        float limit = squared < 1e30 ? (float)squared * kRoundUp : 1e30f;
        while (count) {
            count--;
            if (away[count] > limit) continue;
            const int next = waiting[count];
            if (next < 0) {
                const int first = ~next >> 2, end = first + (~next & 3);
                for (int i = first; i < end; i++) {
                    const Triangle& own = triangles[i];
                    Vector on = TriangleTree::onTriangle(place, own.a, own.b, own.c);
                    Vector way = on - place;
                    double here = dot(way, way);
                    if (here < squared) {
                        squared = here;
                        at = on;
                        found = own.number;
                        limit = (float)squared * kRoundUp;
                    }
                }
                continue;
            }
            const Box& box = boxes[next];
            const Eight aside = outside(box, 0, x), along = outside(box, 1, y);
            const Eight above = outside(box, 2, z);
            const Eight apart = aside * aside + along * along + above * above;
            const auto inReach = apart <= limit;
            // The nearest one goes on top.
            const int from = count;
            for (int i = 0; i < 8; i++) {
                if (!inReach[i] || !box.inside[i]) continue;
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
        return found;
    }

  private:
    // Seven more for each level, and a tree of two to the sixtieth triangles has twenty.
    static constexpr int kMostWaiting = 160;
    static constexpr float kRoundUp = 1.000001f;

    typedef float Eight __attribute__((vector_size(32)));

    struct alignas(64) Box {
        Eight low[3], high[3];
        // Another box, or ~(four times the first triangle, and how many), or 0 for nothing.
        int inside[8];
    };
    struct Triangle {
        Vector a, b, c;
        int number;
    };

    std::vector<Box> boxes;
    std::vector<Triangle> triangles;
    float slack = 0;

    static Eight outside(const Box& box, int axis, Eight at) {
        const Eight below = box.low[axis] - at, above = at - box.high[axis], none{};
        const Eight away = below > above ? below : above;
        return away > none ? away : none;
    }

    int add(const TriangleTree& tree, int top) {
        const int number = boxes.size();
        boxes.emplace_back();
        int taken[8], count = 1;
        taken[0] = top;
        while (count < 8) {
            int widest = -1, most = 0;
            for (int i = 0; i < count; i++) {
                const auto& box = tree.boxes[taken[i]];
                if (box.second >= 0 && box.end - box.begin > most) {
                    most = box.end - box.begin;
                    widest = i;
                }
            }
            if (widest < 0) break;
            const int split = taken[widest];
            taken[widest] = split + 1;
            taken[count++] = tree.boxes[split].second;
        }
        for (int i = 0; i < 8; i++) {
            for (int axis = 0; axis < 3; axis++) {
                Box& box = boxes[number];
                box.low[axis][i] = i < count ? tree.boxes[taken[i]].low[axis] - slack : 1e30f;
                box.high[axis][i] = i < count ? tree.boxes[taken[i]].high[axis] + slack : -1e30f;
            }
            boxes[number].inside[i] = 0;
        }
        for (int i = 0; i < count; i++) {
            const auto& box = tree.boxes[taken[i]];
            const int inside =
                box.second < 0 ? ~(box.begin * 4 + (box.end - box.begin)) : add(tree, taken[i]);
            boxes[number].inside[i] = inside;
        }
        return number;
    }
};

}  // namespace
