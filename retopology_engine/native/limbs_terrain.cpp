// What the search for limbs asks of a mesh: the shortest ways along its edges, smooth fields over
// it and the closed lines where a field has one value.
#include <algorithm>
#include <functional>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

#include "api.h"

namespace {

// Two neighbours with the weight of the edge between them.
struct Springs {
    int count;
    const int* first;
    const int* second;
    const double* weight;

    // How hard the neighbours pull on every place.
    void pull(const std::vector<double>& height, std::vector<double>& out) const {
        pull(height.data(), out);
    }

    void pull(const double* height, std::vector<double>& out) const {
        std::fill(out.begin(), out.end(), 0.0);
        for (int k = 0; k < count; k++) {
            const double force = weight[k] * (height[first[k]] - height[second[k]]);
            out[first[k]] += force;
            out[second[k]] -= force;
        }
    }
};

// The closed lines of one mesh, asked for many levels one after the other.
class LevelLines {
  public:
    // sides: the number of the edge from each corner of a triangle to the next.
    LevelLines(int triangles, const int* corners, const int* sides, int edges, const double* points)
        : corners_(corners, corners + 3 * triangles),
          sides_(sides, sides + 3 * triangles),
          points_(points),
          next_(edges),
          waiting_(edges),
          places_(3 * static_cast<size_t>(edges)) {}

    // The places of all lines one after the other and where each one ends. There is room for one
    // place on every edge.
    int at(const double* values, double level, double* places, int* ends) {
        cross(values, level);
        int lines = 0, count = 0;
        for (const int start : started_) {
            if (!waiting_[start]) continue;
            waiting_[start] = 0;
            line_.assign(1, start);
            int edge = next_[start];
            while (edge >= 0 && waiting_[edge] && edge != start) {
                line_.push_back(edge);
                waiting_[edge] = 0;
                edge = next_[edge];
            }
            if (edge != start) continue;
            for (const int passed : line_)
                std::copy_n(&places_[3 * static_cast<size_t>(passed)], 3, places + 3 * count++);
            ends[lines++] = count;
        }
        return lines;
    }

  private:
    // In every triangle the line enters where the field falls below the level and leaves where it
    // rises above it.
    void cross(const double* values, double level) {
        started_.clear();
        for (size_t t = 0; t < corners_.size(); t += 3) {
            const int* corner = &corners_[t];
            const bool above = values[corner[0]] > level;
            if ((values[corner[1]] > level) == above && (values[corner[2]] > level) == above)
                continue;
            int rises = -1, falls = -1;
            for (int i = 0; i < 3; i++) {
                const int from = corner[i], to = corner[(i + 1) % 3];
                if ((values[from] > level) == (values[to] > level)) continue;
                const int edge = sides_[t + i];
                const double share = (level - values[from]) / (values[to] - values[from]);
                for (int axis = 0; axis < 3; axis++) {
                    const double start = points_[3 * from + axis];
                    places_[3 * static_cast<size_t>(edge) + axis] =
                        start + (points_[3 * to + axis] - start) * share;
                }
                (values[to] > level ? rises : falls) = edge;
            }
            if (rises < 0 || falls < 0) continue;
            if (!waiting_[rises]) {
                waiting_[rises] = 1;
                started_.push_back(rises);
            }
            next_[rises] = falls;
        }
    }

    std::vector<int> corners_, sides_;
    const double* points_;
    std::vector<int> next_, started_, line_;
    std::vector<char> waiting_;
    std::vector<double> places_;
};

}  // namespace

// away: the shortest way from any of the sources to each place, infinite where it is longer than
// the limit. The ways from a place are those from first[place] up to first[place + 1].
API void limbs_ways(int places, const int* first, const int* to, const double* length, int sources,
                    const int* source, double limit, double* away) {
    using Reached = std::pair<double, int>;
    std::priority_queue<Reached, std::vector<Reached>, std::greater<Reached>> waiting;
    std::fill(away, away + places, std::numeric_limits<double>::infinity());
    for (int k = 0; k < sources; k++) {
        away[source[k]] = 0;
        waiting.push({0, source[k]});
    }
    while (!waiting.empty()) {
        const auto [so_far, place] = waiting.top();
        waiting.pop();
        if (so_far > away[place]) continue;
        for (int k = first[place]; k < first[place + 1]; k++) {
            const double way = so_far + length[k];
            if (way < away[to[k]] && way <= limit) {
                away[to[k]] = way;
                waiting.push({way, to[k]});
            }
        }
    }
}

// The smooth field with the values it has where it is not free, by conjugate gradients. stiffness:
// the weights of all edges at a place together. load: what pulls on each place besides, or null.
API void limbs_smooth_field(int places, int edges, const int* first, const int* second,
                            const double* weight, const double* stiffness, const signed char* free,
                            const double* load, double* field, int rounds) {
    constexpr double kEnough = 1e-13;
    const Springs springs{edges, first, second, weight};
    std::vector<double> left(places), eased(places), way(places), pulled(places);
    springs.pull(field, pulled);
    double error = 0;
    for (int i = 0; i < places; i++) {
        left[i] = free[i] ? (load ? load[i] : 0) - pulled[i] : 0;
        eased[i] = left[i] / stiffness[i];
        way[i] = eased[i];
        error += left[i] * eased[i];
    }
    const double least = kEnough * error;
    if (error <= 0) return;
    for (int round = 0; round < rounds; round++) {
        springs.pull(way, pulled);
        double resistance = 0;
        for (int i = 0; i < places; i++) {
            if (!free[i]) pulled[i] = 0;
            resistance += way[i] * pulled[i];
        }
        const double step = error / (resistance + 1e-300);
        double rest = 0;
        for (int i = 0; i < places; i++) {
            field[i] += step * way[i];
            left[i] -= step * pulled[i];
            eased[i] = left[i] / stiffness[i];
            rest += left[i] * eased[i];
        }
        const double turn = rest / error;
        for (int i = 0; i < places; i++) way[i] = eased[i] + turn * way[i];
        error = rest;
        if (error < least) break;
    }
}

API void* limbs_level_lines_new(int triangles, const int* corners, const int* sides, int edges,
                                const double* points) {
    return new LevelLines(triangles, corners, sides, edges, points);
}

API int limbs_level_lines_at(void* lines, const double* values, double level, double* places,
                             int* ends) {
    return static_cast<LevelLines*>(lines)->at(values, level, places, ends);
}

API void limbs_level_lines_free(void* lines) {
    delete static_cast<LevelLines*>(lines);
}
