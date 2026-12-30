// Points in cubes, for all that lie within a small reach of a place.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <tuple>
#include <vector>

#include "vector.h"

namespace {

constexpr double kEndless = std::numeric_limits<double>::max();

Vector divided(Vector a, double by) {
    return {a.x / by, a.y / by, a.z / by};
}

double part(const Vector& a, int axis) {
    return axis == 0 ? a.x : axis == 1 ? a.y : a.z;
}

struct Box {
    Vector low{kEndless, kEndless, kEndless}, high{-kEndless, -kEndless, -kEndless};

    void add(Vector a) {
        low = {std::min(low.x, a.x), std::min(low.y, a.y), std::min(low.z, a.z)};
        high = {std::max(high.x, a.x), std::max(high.y, a.y), std::max(high.z, a.z)};
    }

    int longestAxis() const {
        const Vector size = high - low;
        int axis = 0;
        for (int other = 1; other < 3; other++)
            if (part(size, other) > part(size, axis)) axis = other;
        return axis;
    }

    double squaredDistance(Vector a) const {
        const Vector away = {std::max(std::max(low.x - a.x, a.x - high.x), 0.),
                             std::max(std::max(low.y - a.y, a.y - high.y), 0.),
                             std::max(std::max(low.z - a.z, a.z - high.z), 0.)};
        return dot(away, away);
    }
};

// Column by column: the memory grows with the points and not with the room between them.
class Cells {
  public:
    Cells(const std::vector<Vector>& points, double size) : size_(size), order_(points.size()) {
        Box box;
        for (const Vector& point : points) box.add(point);
        low_ = box.low;
        const Cell last = cellOf(box.high);
        across_ = {last.x + 1, last.y + 1, last.z + 1};
        std::vector<Cell> cells;
        for (const Vector& point : points) cells.push_back(cellOf(point));
        std::iota(order_.begin(), order_.end(), 0);
        std::sort(order_.begin(), order_.end(), [&](int one, int other) {
            const Cell &a = cells[one], &b = cells[other];
            return std::tuple(a.x, a.y, a.z, one) < std::tuple(b.x, b.y, b.z, other);
        });
        columns_.assign(across_.x * across_.y + 1, 0);
        for (int point : order_) {
            columns_[cells[point].x * across_.y + cells[point].y + 1]++;
            levels_.push_back(cells[point].z);
            sorted_.push_back(points[point]);
        }
        std::partial_sum(columns_.begin(), columns_.end(), columns_.begin());
    }

    // Calls `found` with the number of each point and the way there.
    template <class Work>
    void within(Vector place, double reach, Work found) const {
        const Vector room{reach, reach, reach};
        Cell first = cellOf(place - room), last = cellOf(place + room);
        first = {std::max<int64_t>(first.x, 0), std::max<int64_t>(first.y, 0),
                 std::max<int64_t>(first.z, 0)};
        last = {std::min(last.x, across_.x - 1), std::min(last.y, across_.y - 1), last.z};
        for (int64_t x = first.x; x <= last.x; x++)
            for (int64_t y = first.y; y <= last.y; y++) {
                const int64_t column = x * across_.y + y;
                const auto end = levels_.begin() + columns_[column + 1];
                auto level = std::lower_bound(levels_.begin() + columns_[column], end, first.z);
                for (; level != end && *level <= last.z; ++level) {
                    const size_t at = level - levels_.begin();
                    const Vector over = sorted_[at] - place;
                    if (dot(over, over) < reach * reach) found(order_[at], over);
                }
            }
    }

  private:
    struct Cell {
        int64_t x, y, z;
    };

    Cell cellOf(Vector place) const {
        const Vector cell = divided(place - low_, size_);
        return {static_cast<int64_t>(std::floor(cell.x)), static_cast<int64_t>(std::floor(cell.y)),
                static_cast<int64_t>(std::floor(cell.z))};
    }

    double size_;
    Vector low_;
    Cell across_;
    std::vector<int> order_;
    std::vector<Vector> sorted_;
    std::vector<size_t> columns_;
    std::vector<int64_t> levels_;
};

}  // namespace
