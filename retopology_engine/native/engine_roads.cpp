// The cheapest way between two vertices over the edges of a mesh, asked for many times.
#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "api.h"
#include "ranges.h"

namespace {

// Rounded only once, as `math.dist` does it.
double distance(const double* a, const double* b) {
    long double total = 0;
    for (int k = 0; k < 3; k++) {
        const auto off = static_cast<long double>(a[k] - b[k]);
        total += off * off;
    }
    return double(std::sqrt(total));
}

class Roads {
  public:
    // The neighbours of vertex v are `beside[first[v]]` up to `beside[first[v + 1]]`.
    Roads(int64_t count, const double* places, const int64_t* first, const int64_t* beside)
        : places_(places, places + 3 * count),
          first_(first, first + count + 1),
          beside_(beside, beside + first[count]),
          cheapest_(count),
          before_(count),
          searched_(count, 0) {}

    // Backwards from the end of `path`; how many vertices, or 0 for none after so many visits.
    int64_t find(int64_t start, int64_t goal, const double* costs, int64_t visits, int64_t* path) {
        search_++;
        reach(start, 0, start);
        std::vector<Waiting> waiting{{0, 0, start}};
        while (!waiting.empty() && visits > 0) {
            std::pop_heap(waiting.begin(), waiting.end());
            const Waiting now = waiting.back();
            waiting.pop_back();
            if (now.vertex == goal) return write(start, goal, path);
            if (now.cost > cheapest_[now.vertex]) continue;
            visits--;
            for (int64_t i = first_[now.vertex]; i < first_[now.vertex + 1]; i++) {
                const int64_t other = beside_[i];
                const double shared = costs[now.vertex] + costs[other];
                const double cost =
                    now.cost + distance(place(now.vertex), place(other)) * shared / 2;
                if (searched_[other] == search_ && !(cost < cheapest_[other])) continue;
                reach(other, cost, now.vertex);
                waiting.push_back({cost + distance(place(other), place(goal)), cost, other});
                std::push_heap(waiting.begin(), waiting.end());
            }
        }
        return 0;
    }

  private:
    struct Waiting {
        double whole, cost;
        int64_t vertex;
        // The heap gives its largest first.
        bool operator<(const Waiting& other) const {
            if (whole != other.whole) return whole > other.whole;
            if (cost != other.cost) return cost > other.cost;
            return vertex > other.vertex;
        }
    };

    std::vector<double> places_;
    std::vector<int64_t> first_;
    std::vector<int32_t> beside_;
    std::vector<double> cheapest_;
    std::vector<int32_t> before_, searched_;
    int32_t search_ = 0;

    const double* place(int64_t vertex) const { return &places_[3 * vertex]; }

    void reach(int64_t vertex, double cost, int64_t from) {
        cheapest_[vertex] = cost;
        before_[vertex] = int32_t(from);
        searched_[vertex] = search_;
    }

    int64_t write(int64_t start, int64_t goal, int64_t* path) const {
        int64_t* last = path + searched_.size();
        int64_t count = 1;
        for (int64_t vertex = goal; vertex != start; vertex = before_[vertex], count++)
            last[-count] = vertex;
        last[-count] = start;
        return count;
    }
};

}  // namespace

API void* roads_new(int64_t count, const double* places, const int64_t* first,
                    const int64_t* beside) {
    Roads* roads = nullptr;
    done([&] { roads = std::make_unique<Roads>(count, places, first, beside).release(); });
    return roads;
}

API void roads_free(void* roads) {
    delete static_cast<Roads*>(roads);
}

// Written backwards from the end of `path`: how many vertices, 0 for no way, -1 without memory.
API int64_t roads_path(void* roads, int64_t start, int64_t goal, const double* costs,
                       int64_t visits, int64_t* path) {
    int64_t count = -1;
    done([&] { count = static_cast<Roads*>(roads)->find(start, goal, costs, visits, path); });
    return count;
}
