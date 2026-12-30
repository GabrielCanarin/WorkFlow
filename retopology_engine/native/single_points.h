// The nearest of some points in single precision, as Blender's own tree finds it: of points that
// are as near it names the same one.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

#include "single_vector.h"

namespace {

class SinglePoints {
  public:
    SinglePoints(const Vector* places, int count) : points_(count) {
        for (int i = 0; i < count; i++) points_[i] = {-1, -1, single(places[i]), i, 0};
        root_ = balanced(0, count, 0);
    }

    // `last`: the one that was found for a place close by, or -1. A guess, only to be quicker.
    // Below zero when there are no points.
    int nearest(Single place, int& last, double& away) const {
        away = INFINITY;
        if (points_.empty()) return -1;
        const Point* best = &points_[root_];
        float least = apart(*best, place), most = least;
        if (last >= 0) most = std::min(least, apart(points_[last], place) * 1.001f + 1e-30f);
        // Never more waiting than one for each level, and one more.
        int waiting[kMostWaiting], count = 0;
        const bool below = at(place, best->axis) <= at(best->place, best->axis);
        add(below ? best->after : best->before, waiting, count);
        add(below ? best->before : best->after, waiting, count);
        while (count) {
            const Point& own = points_[waiting[--count]];
            const float gap = at(own.place, own.axis) - at(place, own.axis);
            if (gap * gap < most) {
                const float squared = apart(own, place);
                if (squared < least) {
                    least = squared;
                    most = std::min(most, squared);
                    best = &own;
                }
                add(gap < 0 ? own.before : own.after, waiting, count);
            }
            add(gap < 0 ? own.after : own.before, waiting, count);
        }
        last = best - points_.data();
        away = std::sqrt(least);
        return best->number;
    }

  private:
    static constexpr int kMostWaiting = 128;

    struct Point {
        int before, after;
        Single place;
        int number, axis;
    };

    std::vector<Point> points_;
    int root_;

    static float apart(const Point& point, Single place) {
        const Single way = point.place - place;
        return dot(way, way);
    }
    static void add(int branch, int* waiting, int& count) {
        if (branch >= 0) waiting[count++] = branch;
    }

    // Puts the middle one of a stretch in its place along an axis, and does the same on both sides
    // of it along the next one. Returns where it is.
    int balanced(int begin, int count, int axis) {
        if (count == 0) return -1;
        if (count == 1) return begin;
        const int middle = begin + count / 2;
        for (int left = begin, right = begin + count - 1; right > left;) {
            const float pivot = at(points_[right].place, axis);
            int i = left - 1, j = right;
            while (true) {
                while (at(points_[++i].place, axis) < pivot) continue;
                while (at(points_[--j].place, axis) > pivot && j > left) continue;
                if (i >= j) break;
                std::swap(points_[i], points_[j]);
            }
            std::swap(points_[i], points_[right]);
            if (i >= middle) right = i - 1;
            if (i <= middle) left = i + 1;
        }
        points_[middle].axis = axis;
        const int next = (axis + 1) % 3;
        const int before = balanced(begin, middle - begin, next);
        const int after = balanced(middle + 1, begin + count - middle - 1, next);
        points_[middle].before = before;
        points_[middle].after = after;
        return middle;
    }
};

}  // namespace
