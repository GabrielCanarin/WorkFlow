// The triangles of a surface in a tree of boxes, to find the nearest place of it.
#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "parallel.h"
#include "vector.h"

namespace {

struct TriangleTree {
    // `begin` and `end`: the triangles inside, by their place in `order`. The first half of a box
    // is the next one, the second half is `second`, below zero for a box that is not divided.
    struct Box {
        float low[3], high[3];
        int begin, end, second;
    };
    // A box that is still to be divided, and its place.
    struct Branch {
        int begin, end, box;
    };
    static constexpr int kDeepest = 96;
    static constexpr int kFewest = 3;
    static constexpr int kWorthThreads = 6000;

    std::vector<Box> boxes;
    std::vector<int> order;
    // The corners in the order of the tree, the normals in the order of the caller.
    std::vector<Vector> first, second, third, normals;

    static float roundedDown(double x) { return std::nextafterf((float)x, -INFINITY); }
    static float roundedUp(double x) { return std::nextafterf((float)x, INFINITY); }

    void build(const Vector* points, int count, const int* triangles, int threads = 1) {
        first.resize(count);
        second.resize(count);
        third.resize(count);
        normals.resize(count);
        order.resize(count);
        std::iota(order.begin(), order.end(), 0);
        std::vector<Vector> middles(count);
        boxes.assign(count ? boxesFor(count) : 0, Box());
        for (int i = 0; i < count; i++) {
            first[i] = points[triangles[3 * i]];
            second[i] = points[triangles[3 * i + 1]];
            third[i] = points[triangles[3 * i + 2]];
            middles[i] = (1 / 3.) * (first[i] + second[i] + third[i]);
            normals[i] = unit(cross(second[i] - first[i], third[i] - first[i]));
        }
        if (!count) return;
        if (threads < 2 || count < kWorthThreads) {
            divide({0, count, 0}, middles);
        } else {
            std::vector<Branch> later;
            divide({0, count, 0}, middles, std::max(1000, count / 16), &later);
            shareOut(later.size(), threads, [&](int i) { divide(later[i], middles); });
        }
        inOrder(first);
        inOrder(second);
        inOrder(third);
    }

    static Vector onTriangle(Vector p, Vector a, Vector b, Vector c) {
        Vector ab = b - a, ac = c - a, ap = p - a;
        double d1 = dot(ab, ap), d2 = dot(ac, ap);
        if (d1 <= 0 && d2 <= 0) return a;
        Vector bp = p - b;
        double d3 = dot(ab, bp), d4 = dot(ac, bp);
        if (d3 >= 0 && d4 <= d3) return b;
        double vc = d1 * d4 - d3 * d2;
        if (vc <= 0 && d1 >= 0 && d3 <= 0) return a + (d1 / (d1 - d3)) * ab;
        Vector cp = p - c;
        double d5 = dot(ab, cp), d6 = dot(ac, cp);
        if (d6 >= 0 && d5 <= d6) return c;
        double vb = d5 * d2 - d1 * d6;
        if (vb <= 0 && d2 >= 0 && d6 <= 0) return a + (d2 / (d2 - d6)) * ac;
        double va = d3 * d6 - d5 * d4;
        if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0)
            return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b);
        double whole = 1 / (va + vb + vc);
        return a + (vb * whole) * ab + (vc * whole) * ac;
    }

    static double squaredTo(const Box& box, Vector p) {
        double sum = 0;
        const double* at = &p.x;
        for (int axis = 0; axis < 3; axis++) {
            double away =
                std::max(std::max(box.low[axis] - at[axis], at[axis] - box.high[axis]), 0.);
            sum += away * away;
        }
        return sum;
    }

    // Visits the triangles nearer than `squared`, box by box, the nearest box first. `visit` gets
    // the place of a triangle in the tree and makes `squared` smaller when it takes it.
    template <class Visit>
    void search(Vector p, double& squared, Visit visit) const {
        if (boxes.empty()) return;
        int waiting[kDeepest], count = 0;
        double away[kDeepest];
        waiting[count] = 0;
        away[count++] = squaredTo(boxes[0], p);
        while (count) {
            count--;
            if (away[count] >= squared) continue;
            int box = waiting[count];
            while (boxes[box].second >= 0) {
                int near = box + 1, far = boxes[box].second;
                double toNear = squaredTo(boxes[near], p), toFar = squaredTo(boxes[far], p);
                if (toFar < toNear) {
                    std::swap(toNear, toFar);
                    std::swap(near, far);
                }
                if (toFar < squared) {
                    waiting[count] = far;
                    away[count++] = toFar;
                }
                if (toNear >= squared) {
                    box = -1;
                    break;
                }
                box = near;
            }
            if (box < 0) continue;
            for (int i = boxes[box].begin; i < boxes[box].end; i++) visit(i);
        }
    }

    // The nearest triangle and its place, or -1 when none is nearer than `within`, a squared
    // distance.
    int nearest(Vector p, Vector& place, double& squared, double within = 1e300) const {
        int found = -1;
        squared = within;
        search(p, squared, [&](int i) {
            Vector on = onTriangle(p, first[i], second[i], third[i]);
            Vector way = on - p;
            double away = dot(way, way);
            if (away < squared) {
                squared = away;
                place = on;
                found = order[i];
            }
        });
        return found;
    }

  private:
    // Every box has its place before it is made, so that branches can be divided at the same time.
    static int boxesFor(int triangles) {
        int undivided = 1;
        while (triangles / undivided > kFewest) undivided *= 2;
        int left = triangles / undivided == kFewest ? triangles - kFewest * undivided : 0;
        return 2 * (undivided + left) - 1;
    }

    // Branches of at most `small` triangles are put down in `later` and not divided.
    void divide(Branch branch, const std::vector<Vector>& middles, int small = 0,
                std::vector<Branch>* later = nullptr) {
        const auto [begin, end, box] = branch;
        if (later && end - begin <= small) {
            later->push_back(branch);
            return;
        }
        Vector side = enclose(branch, middles);
        if (end - begin <= kFewest) return;
        int axis = side.x > side.y ? (side.x > side.z ? 0 : 2) : (side.y > side.z ? 1 : 2);
        int half = (begin + end) / 2;
        std::nth_element(order.begin() + begin, order.begin() + half, order.begin() + end,
                         [&, axis](int i, int j) {
                             double x = (&middles[i].x)[axis], y = (&middles[j].x)[axis];
                             return x != y ? x < y : i < j;
                         });
        int next = box + 1 + boxesFor(half - begin);
        boxes[box].second = next;
        divide({begin, half, box + 1}, middles, small, later);
        divide({half, end, next}, middles, small, later);
    }

    // The box round the triangles of a branch. Returns the sides of the one round their middles.
    Vector enclose(Branch branch, const std::vector<Vector>& middles) {
        double low[3] = {1e30, 1e30, 1e30}, high[3] = {-1e30, -1e30, -1e30};
        Vector least{1e30, 1e30, 1e30}, most{-1e30, -1e30, -1e30};
        for (int i = branch.begin; i < branch.end; i++) {
            int triangle = order[i];
            for (const Vector* corner : {&first[triangle], &second[triangle], &third[triangle]}) {
                const double* at = &corner->x;
                for (int axis = 0; axis < 3; axis++) {
                    low[axis] = std::min(low[axis], at[axis]);
                    high[axis] = std::max(high[axis], at[axis]);
                }
            }
            Vector m = middles[triangle];
            least = {std::min(least.x, m.x), std::min(least.y, m.y), std::min(least.z, m.z)};
            most = {std::max(most.x, m.x), std::max(most.y, m.y), std::max(most.z, m.z)};
        }
        Box& box = boxes[branch.box];
        for (int axis = 0; axis < 3; axis++) {
            box.low[axis] = roundedDown(low[axis]);
            box.high[axis] = roundedUp(high[axis]);
        }
        box.begin = branch.begin;
        box.end = branch.end;
        box.second = -1;
        return most - least;
    }

    void inOrder(std::vector<Vector>& corners) {
        std::vector<Vector> moved(corners.size());
        for (size_t i = 0; i < corners.size(); i++) moved[i] = corners[order[i]];
        corners.swap(moved);
    }
};

}  // namespace
