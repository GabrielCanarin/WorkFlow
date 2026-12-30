// The search for closed rows of edges round a limb: for every edge that crosses the cut and every
// count that is wanted, the cheapest row of exactly so many edges that comes back to that edge.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "api.h"
#include "parallel.h"

namespace {

constexpr float kNoWay = std::numeric_limits<float>::infinity();

// Steps from edge to edge, those that arrive at the same edge beside each other.
struct Steps {
    int count;
    const int* from;
    const int* to;
    const float* cost;
};

struct Edges {
    int count;
    const float* cost;
    // The edges across the cut, where a row may only start.
    const signed char* cut;
};

// The rows of a few starts at once. Every number has a column for each start.
class Search {
  public:
    Search(const Edges& edges, const Steps& steps, const int* starts, int width)
        : edges_(edges), steps_(steps), starts_(starts), width_(width), slot_(edges.count, -1) {
        for (int k = 0; k < steps.count; k++)
            if (!k || steps.to[k] != steps.to[k - 1]) {
                slot_[steps.to[k]] = static_cast<int>(arrivals_.size());
                arrivals_.push_back(k);
            }
        arrivals_.push_back(steps.count);
    }

    // rows: for each start and each wanted count its edges, one after the other; value: what each
    // of them costs, infinite where there is none.
    void run(int longest, const signed char* wanted, int stride, int* rows, float* values) {
        std::vector<float> now(cells(edges_.count), kNoWay), then(cells(edges_.count), kNoWay);
        std::vector<int> best(width_);
        std::vector<std::vector<unsigned short>> came(longest);
        for (int j = 0; j < width_; j++) now[cell(starts_[j], j)] = 0;
        size_t kept = 0;
        for (int count = 1; count <= longest; count++) {
            came[count - 1].resize(cells(static_cast<int>(arrivals_.size()) - 1));
            step(now, then, best, came[count - 1]);
            if (wanted[count]) {
                for (int j = 0; j < width_; j++) {
                    const float value = then[cell(starts_[j], j)];
                    values[j * static_cast<size_t>(stride) + kept] = value;
                    if (std::isfinite(value))
                        trace(came, count, j,
                              rows + (j * static_cast<size_t>(stride) + kept) * longest);
                }
                kept++;
            }
            for (int edge = 0; edge < edges_.count; edge++)
                if (edges_.cut[edge]) std::fill_n(&then[cell(edge, 0)], width_, kNoWay);
            std::swap(now, then);
        }
    }

  private:
    size_t cells(int rows) const { return static_cast<size_t>(rows) * width_; }
    size_t cell(int edge, int column) const { return static_cast<size_t>(edge) * width_ + column; }

    // The cheapest way to every edge with one step more.
    void step(const std::vector<float>& now, std::vector<float>& then, std::vector<int>& best,
              std::vector<unsigned short>& came) const {
        for (size_t group = 0; group + 1 < arrivals_.size(); group++) {
            const int first = arrivals_[group], edge = steps_.to[first];
            float* __restrict least = &then[cell(edge, 0)];
            int* __restrict chosen = best.data();
            std::fill_n(least, width_, kNoWay);
            std::fill_n(chosen, width_, 0);
            for (int k = first; k < arrivals_[group + 1]; k++) {
                const float* __restrict before = &now[cell(steps_.from[k], 0)];
                const float cost = steps_.cost[k];
                const int number = k - first;
                for (int j = 0; j < width_; j++) {
                    const float value = before[j] + cost;
                    const bool better = value < least[j];
                    least[j] = better ? value : least[j];
                    chosen[j] = better ? number : chosen[j];
                }
            }
            for (int j = 0; j < width_; j++) {
                least[j] += edges_.cost[edge];
                came[cell(static_cast<int>(group), j)] = static_cast<unsigned short>(chosen[j]);
            }
        }
    }

    void trace(const std::vector<std::vector<unsigned short>>& came, int count, int column,
               int* row) const {
        int edge = starts_[column];
        for (int k = count - 1; k >= 0; k--) {
            row[k] = edge;
            const int group = slot_[edge];
            edge = steps_.from[arrivals_[group] + came[k][cell(group, column)]];
        }
    }

    Edges edges_;
    Steps steps_;
    const int* starts_;
    int width_;
    std::vector<int> slot_, arrivals_;
};

}  // namespace

// rows: longest places for each start and each wanted count; values: one for each of them, infinite
// where no row closes.
API void limbs_closed_rows(int edges, const float* edge_cost, const signed char* cut, int steps,
                           const int* from, const int* to, const float* step_cost, int starts,
                           const int* start, int longest, const signed char* wanted, int* rows,
                           float* values, int threads) {
    // So many starts at once fill the wide registers and still fit in the cache.
    constexpr int kTogether = 16;
    const int stride = static_cast<int>(
        std::count_if(wanted, wanted + longest + 1, [](signed char x) { return x != 0; }));
    shareOut((starts + kTogether - 1) / kTogether, threads, [&](int piece) {
        const int at = piece * kTogether;
        const size_t place = static_cast<size_t>(at) * stride;
        Search search({edges, edge_cost, cut}, {steps, from, to, step_cost}, start + at,
                      std::min(kTogether, starts - at));
        search.run(longest, wanted, stride, rows + place * longest, values + place);
    });
}
