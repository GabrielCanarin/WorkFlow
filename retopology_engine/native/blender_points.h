// The search tree of Blender's BLI_kdtree: points around a middle one, axis after axis. It is
// walked in Blender's order, so ties between points fall the same way.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "single.h"

namespace {

class PointTree {
  public:
    struct Point {
        int before, after;
        Single place;
        int index, axis;
    };
    struct Found {
        int64_t index;
        double away;
    };

    PointTree(int64_t count, const double* places) : points_(count) {
        for (int64_t i = 0; i < count; i++)
            points_[i] = {-1, -1, single(places + 3 * i), int(i), 0};
        root_ = balance(0, int(count), 0);
    }

    class Search {
      public:
        explicit Search(const PointTree& tree) : points_(tree.points_), root_(tree.root_) {}

        // Places given one after the other are often close together.
        Found nearest(Single place) {
            const Point* best = &points_[root_];
            float least = squared(*best, place), most = least;
            // Only what is beyond the nearest is left out, so it stays the first one found.
            if (last_) most = std::min(least, squared(*last_, place) * 1.001f + 1e-30f);
            const bool below = place[best->axis] <= best->place[best->axis];
            waiting_.clear();
            wait(below ? best->after : best->before);
            wait(below ? best->before : best->after);
            while (!waiting_.empty()) {
                const Point& point = points_[waiting_.back()];
                waiting_.pop_back();
                const float gap = point.place[point.axis] - place[point.axis];
                const bool under = gap < 0;
                if (gap * gap < most) {
                    const float away = squared(point, place);
                    if (away < least) {
                        least = away;
                        most = std::min(most, away);
                        best = &point;
                    }
                    wait(under ? point.before : point.after);
                }
                wait(under ? point.after : point.before);
            }
            last_ = best;
            return {best->index, std::sqrt(least)};
        }

      private:
        const std::vector<Point>& points_;
        int root_;
        const Point* last_ = nullptr;
        std::vector<int> waiting_;

        static float squared(const Point& point, Single place) {
            const Single off = point.place - place;
            return dot(off, off);
        }
        void wait(int point) {
            if (point >= 0) waiting_.push_back(point);
        }
    };

  private:
    std::vector<Point> points_;
    int root_;

    // Puts the middle point along the axis between the lower and the higher ones; gives its place.
    int balance(int begin, int count, int axis) {
        if (count == 0) return -1;
        if (count == 1) return begin;
        Point* points = &points_[begin];
        const int middle = count / 2;
        for (int left = 0, right = count - 1; right > left;) {
            const float pivot = points[right].place[axis];
            int i = left - 1, j = right;
            for (;;) {
                while (points[++i].place[axis] < pivot) {
                }
                while (points[--j].place[axis] > pivot && j > left) {
                }
                if (i >= j) break;
                std::swap(points[i], points[j]);
            }
            std::swap(points[i], points[right]);
            if (i >= middle) right = i - 1;
            if (i <= middle) left = i + 1;
        }
        const int next = (axis + 1) % 3;
        points[middle].axis = axis;
        points[middle].before = balance(begin, middle, next);
        points[middle].after = balance(begin + middle + 1, count - (middle + 1), next);
        return begin + middle;
    }
};

}  // namespace
