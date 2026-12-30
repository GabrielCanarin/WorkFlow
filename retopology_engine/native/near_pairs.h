// The pairs of triangles that lie within reach of each other and face much the same way, with the
// weight of the distance between them.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "numpy_exponential.h"
#include "ranges.h"

namespace {

// Three numbers in single precision and a fourth, side by side for the processor.
struct Four {
    float x, y, z, more;
};

inline float squaredGap(const Four& a, const Four& b) {
    const float x = b.x - a.x, y = b.y - a.y, z = b.z - a.z;
    return (x * x + y * y) + z * z;
}

struct Nearness {
    // `sameSide`: the least cosine between two normals. `width`: what the weight falls off by.
    float reach, squaredReach, sameSide, width;
};

// Triangles sorted into cells as long as the reach: what is within reach of one lies in the cells
// around its own.
class NearCells {
  public:
    NearCells(int64_t count, const float* middles, float reach) : homes_(count), sorted_(count) {
        std::vector<int64_t> place = cellPlaces(count, middles, reach);
        std::vector<std::pair<int64_t, int>> order(count);
        for (int64_t i = 0; i < count; i++) order[i] = {number(&place[3 * i]), int(i)};
        std::sort(order.begin(), order.end());
        for (int64_t i = 0; i < count; i++) {
            sorted_[i] = order[i].second;
            if (numbers_.empty() || numbers_.back() != order[i].first) {
                numbers_.push_back(order[i].first);
                starts_.push_back(int(i));
            }
            homes_[i] = int(numbers_.size()) - 1;
        }
        starts_.push_back(int(count));
        findNeighbours();
    }

    const std::vector<int>& sorted() const { return sorted_; }
    int64_t pairCount() const { return pairs_; }

    // Calls `take` with what is after triangle `i` around it, or with what is before it: by their
    // places in `sorted`, and every pair of the two cells.
    template <class Take>
    void around(int i, bool before, const Take& take) const {
        const std::vector<int>& cells = before ? before_ : after_;
        for (size_t step = 0; step < steps_.size(); step++) {
            const int cell = cells[size_t(homes_[i]) * steps_.size() + step];
            if (cell < 0) continue;
            int from = starts_[cell], to = starts_[cell + 1];
            if (!steps_[step]) (before ? to : from) = before ? i : i + 1;
            for (int other = from; other < to; other++) take(other);
        }
    }

  private:
    int64_t rows_ = 0, columns_ = 0, pairs_ = 0;
    // The cells that hold something: their numbers, where their triangles start in `sorted_`, and
    // the cells after and before each, or -1.
    std::vector<int64_t> numbers_, steps_;
    std::vector<int> starts_, homes_, sorted_, after_, before_;

    std::vector<int64_t> cellPlaces(int64_t count, const float* middles, float reach) {
        float low[3] = {middles[0], middles[1], middles[2]};
        for (int64_t i = 0; i < 3 * count; i++) low[i % 3] = std::min(low[i % 3], middles[i]);
        std::vector<int64_t> place(3 * count);
        int64_t top[3] = {0, 0, 0};
        for (int64_t i = 0; i < 3 * count; i++) {
            place[i] = int64_t(std::floor((middles[i] - low[i % 3]) / reach)) + 1;
            top[i % 3] = std::max(top[i % 3], place[i]);
        }
        rows_ = top[1] + 2;
        columns_ = top[2] + 2;
        return place;
    }

    int64_t number(const int64_t* place) const {
        return (place[0] * rows_ + place[1]) * columns_ + place[2];
    }

    void findNeighbours() {
        for (int64_t x = -1; x <= 1; x++)
            for (int64_t y = -1; y <= 1; y++)
                for (int64_t z = -1; z <= 1; z++) {
                    const int64_t off[3] = {x, y, z};
                    if (number(off) >= 0) steps_.push_back(number(off));
                }
        const size_t cells = numbers_.size(), width = steps_.size();
        after_.assign(cells * width, -1);
        before_.assign(cells * width, -1);
        for (size_t step = 0; step < width; step++) {
            size_t other = 0;
            for (size_t cell = 0; cell < cells; cell++) {
                const int64_t wanted = numbers_[cell] + steps_[step];
                while (other < cells && numbers_[other] < wanted) other++;
                if (other == cells || numbers_[other] != wanted) continue;
                after_[cell * width + step] = int(other);
                before_[other * width + step] = int(cell);
                const int64_t here = starts_[cell + 1] - starts_[cell];
                const int64_t there = starts_[other + 1] - starts_[other];
                pairs_ += steps_[step] ? here * there : here * (here - 1) / 2;
            }
        }
    }
};

// The pairs of some triangles that follow each other in the sorted order.
struct PairBlock {
    static constexpr int kSize = 256;
    std::vector<int> others;
    std::vector<float> weights;
    // Where the pairs of each triangle end: those after it and those before it.
    int ends[2 * kSize + 1] = {};

    void fill(const NearCells& cells, const std::vector<Four>& middles,
              const std::vector<Four>& normals, const Nearness& nearness, int first) {
        const int last = std::min(int(middles.size()), first + kSize);
        for (int i = first; i < last; i++)
            for (const bool before : {false, true}) {
                const size_t begin = weights.size();
                cells.around(i, before, [&](int other) {
                    const float squared = squaredGap(middles[i], middles[other]);
                    if (!(squared < nearness.squaredReach)) return;
                    const Four &a = normals[i], &b = normals[other];
                    if (!((a.x * b.x + a.y * b.y) + a.z * b.z > nearness.sameSide)) return;
                    others.push_back(other);
                    weights.push_back(-squared / nearness.width);
                });
                exponentials(weights.data() + begin, int64_t(weights.size() - begin));
                ends[2 * (i - first) + before + 1] = int(others.size());
            }
    }
};

}  // namespace
