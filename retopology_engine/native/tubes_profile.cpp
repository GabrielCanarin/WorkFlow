// The points of a profile, each with the way it looks: the nearest one that looks the way a place
// asks for. In single precision, as the trees of Blender.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "api.h"
#include "parallel.h"

namespace {

struct Spot {
    float x, y;
};

struct Way {
    double x, y;
};

class Profile {
  public:
    Profile(int count, const double* points, const Way* ways, double wide)
        : ways_(ways, ways + count), order_(count) {
        for (int i = 0; i < count; i++)
            spots_.push_back(
                {static_cast<float>(points[2 * i]), static_cast<float>(points[2 * i + 1])});
        Spot high = low_ = spots_[0];
        for (const Spot& spot : spots_) {
            low_ = {std::min(low_.x, spot.x), std::min(low_.y, spot.y)};
            high = {std::max(high.x, spot.x), std::max(high.y, spot.y)};
        }
        // At most so many cells along each side: with more they get larger.
        constexpr int kMostCells = 4000;
        const float width = high.x - low_.x, height = high.y - low_.y;
        cell_ = std::max(static_cast<float>(wide), std::max(width, height) / kMostCells);
        columns_ = static_cast<int>(width / cell_) + 1;
        rows_ = static_cast<int>(height / cell_) + 1;
        first_.assign(static_cast<size_t>(columns_) * rows_ + 1, 0);
        for (const Spot& spot : spots_) first_[cellOf(spot) + 1]++;
        for (size_t cell = 1; cell < first_.size(); cell++) first_[cell] += first_[cell - 1];
        std::vector<int> next(first_.begin(), first_.end() - 1);
        for (int i = 0; i < count; i++) order_[next[cellOf(spots_[i])]++] = i;
    }

    // Its number, or -1; of several as near the first one. facing: the least cosine.
    int nearest(Spot place, Way way, float reach, double facing, double& away) const {
        int nearest = -1;
        float least = 0;
        const int lastColumn = column(place.x + reach);
        for (int x = column(place.x - reach); x <= lastColumn; x++) {
            const size_t start = static_cast<size_t>(x) * rows_;
            const int end = first_[start + row(place.y + reach) + 1];
            for (int at = first_[start + row(place.y - reach)]; at < end; at++) {
                const int i = order_[at];
                const float over = spots_[i].x - place.x, above = spots_[i].y - place.y;
                const float squared = over * over + above * above;
                if (!(squared <= reach * reach)) continue;
                const float distance = std::sqrt(squared);
                const bool nearer =
                    nearest < 0 || distance < least || (distance == least && i < nearest);
                if (!nearer || !(ways_[i].x * way.x + ways_[i].y * way.y > facing)) continue;
                least = distance;
                nearest = i;
            }
        }
        away = least;
        return nearest;
    }

  private:
    int column(float x) const {
        return std::clamp(static_cast<int>(std::floor((x - low_.x) / cell_)), 0, columns_ - 1);
    }
    int row(float y) const {
        return std::clamp(static_cast<int>(std::floor((y - low_.y) / cell_)), 0, rows_ - 1);
    }
    size_t cellOf(Spot spot) const {
        return static_cast<size_t>(column(spot.x)) * rows_ + row(spot.y);
    }

    std::vector<Spot> spots_;
    std::vector<Way> ways_;
    std::vector<int> order_, first_;
    Spot low_;
    float cell_;
    int columns_, rows_;
};

}  // namespace

API void* tubes_profile_new(int count, const double* points, const double* ways, double cell) {
    return new Profile(count, points, reinterpret_cast<const Way*>(ways), cell);
}

API void tubes_profile_free(void* profile) {
    delete static_cast<Profile*>(profile);
}

// For places and ways, two numbers each: the point of the profile, or -1, and how far it is.
API void tubes_profile_nearest(const void* profile, int count, const double* places,
                               const double* ways, double reach, double facing, int* nearest,
                               double* away, int threads) {
    constexpr int kChunk = 2048;
    shareOutInChunks(count, kChunk, threads, [&](int i) {
        const Spot place = {static_cast<float>(places[2 * i]),
                            static_cast<float>(places[2 * i + 1])};
        nearest[i] = static_cast<const Profile*>(profile)->nearest(
            place, reinterpret_cast<const Way*>(ways)[i], static_cast<float>(reach), facing,
            away[i]);
    });
}
