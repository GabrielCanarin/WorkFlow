// A patch laid flat on a circle and lifted back, for patches too large for the full system that
// `flat_patch.h` solves.
#pragma once
#include <array>
#include <cmath>
#include <vector>

#include "refill_mesh.h"

namespace {

using FlatPlace = std::array<double, 2>;
using FlatPlaces = std::vector<FlatPlace>;

// Every vertex inside in the middle of those beside it, by conjugate gradients.
class MiddleOfNeighbours {
  public:
    MiddleOfNeighbours(const std::vector<Quad>& quads, const FlatPlaces& flat, int around)
        : around_(around),
          count_(flat.size() - around),
          degree_(count_, 0.),
          pull_(count_, FlatPlace{0, 0}) {
        std::vector<std::uint64_t> edges;
        edges.reserve(quads.size() * 4);
        for (const Quad& quad : quads)
            for (int k = 0; k < 4; k++) edges.push_back(edgeKey(quad[k], quad[(k + 1) % 4]));
        std::sort(edges.begin(), edges.end());
        edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
        for (std::uint64_t edge : edges) {
            // The smaller number comes first, so the outline does.
            const int one = (int)(edge >> 32) - around, other = (int)(edge & 0xffffffff) - around;
            if (one >= 0) degree_[one]++;
            if (other >= 0) degree_[other]++;
            if (one >= 0 && other >= 0) {
                inside_.push_back({one, other});
            } else if (other >= 0) {
                for (int axis = 0; axis < 2; axis++) pull_[other][axis] += flat[one + around][axis];
            }
        }
    }

    bool solve(FlatPlaces& flat) const {
        for (double degree : degree_)
            if (degree < 1) return false;
        for (int axis = 0; axis < 2; axis++) solve(flat, axis);
        return true;
    }

  private:
    static constexpr int kSteps = 120;
    static constexpr double kEnough = 1e-12;

    void solve(FlatPlaces& flat, int axis) const {
        std::vector<double> places(count_), left(count_), eased(count_), way(count_);
        std::vector<double> answer(count_);
        double now = 0;
        for (int i = 0; i < count_; i++) {
            left[i] = pull_[i][axis];
            way[i] = left[i] / degree_[i];
            now += left[i] * way[i];
        }
        const double enough = kEnough * (now + 1e-30);
        for (int step = 0; step < kSteps && now > enough; step++) {
            for (int i = 0; i < count_; i++) answer[i] = degree_[i] * way[i];
            for (const auto& [one, other] : inside_) {
                answer[one] -= way[other];
                answer[other] -= way[one];
            }
            double along = 0, next = 0;
            for (int i = 0; i < count_; i++) along += way[i] * answer[i];
            const double far = now / (along + 1e-300);
            for (int i = 0; i < count_; i++) {
                places[i] += far * way[i];
                left[i] -= far * answer[i];
                eased[i] = left[i] / degree_[i];
                next += left[i] * eased[i];
            }
            const double kept = next / now;
            now = next;
            for (int i = 0; i < count_; i++) way[i] = eased[i] + kept * way[i];
        }
        for (int i = 0; i < count_; i++) flat[around_ + i][axis] = places[i];
    }

    int around_, count_;
    std::vector<double> degree_;
    FlatPlaces pull_;
    std::vector<std::array<int, 2>> inside_;
};

// The first `around` points go round the circle, as far apart as they are. False when a vertex
// has no neighbour or the outline no length.
[[maybe_unused]] bool layFlat(const Places& points, int around, const std::vector<Quad>& quads,
                              int count, FlatPlaces& flat) {
    constexpr double kTurn = 6.2831853;
    flat.assign(count, {0, 0});
    std::vector<double> along;
    double sum = 0;
    for (int i = 0; i < around; i++) {
        along.push_back(sum);
        sum += length(points[(i + 1) % around] - points[i]);
    }
    if (!(sum > 0)) return false;
    for (int i = 0; i < around; i++) {
        const double angle = kTurn * along[i] / sum;
        flat[i] = {std::cos(angle), std::sin(angle)};
    }
    return count == around || MiddleOfNeighbours(quads, flat, around).solve(flat);
}

// From a place in the flat patch to the same place of the real one.
[[maybe_unused]] Vector lifted(FlatPlace place, const FlatPlaces& flat,
                               const std::vector<Quad>& quads, const Places& points) {
    constexpr double kFlatTriangle = 1e-12, kInside = -1e-9;
    // The triangle it lies in, or the one it is least outside of.
    double most = -1e9;
    Vector found = points.front();
    for (const Quad& quad : quads) {
        for (int half = 0; half < 2; half++) {
            const int a = quad[0], b = quad[1 + half], c = quad[2 + half];
            const double x1 = flat[b][0] - flat[a][0], y1 = flat[b][1] - flat[a][1];
            const double x2 = flat[c][0] - flat[a][0], y2 = flat[c][1] - flat[a][1];
            const double area = x1 * y2 - x2 * y1;
            if (std::fabs(area) < kFlatTriangle) continue;
            const double x = place[0] - flat[a][0], y = place[1] - flat[a][1];
            double u = (x * y2 - x2 * y) / area, v = (x1 * y - x * y1) / area, w = 1 - u - v;
            const double least = std::min({u, v, w});
            if (least <= most) continue;
            most = least;
            u = std::max(u, 0.);
            v = std::max(v, 0.);
            w = std::max(w, 0.);
            found = (1 / (u + v + w)) * (w * points[a] + u * points[b] + v * points[c]);
            if (least > kInside) return found;
        }
    }
    return found;
}

}  // namespace
