// The cheapest closed row over the edges of a group of quads that goes once round something: it
// uses an odd number of the edges marked as crossed.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <queue>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "api.h"

namespace {

struct Price {
    // Of every edge; for each edge the row turns by at a vertex, from straight on; and for each
    // step a vertex lies away from the border.
    double edge, turn, deep;
};

struct Request {
    int quadCount;
    const int* quads;
    int64_t pointCount;
    // Of each point, below zero where the row may not go.
    const int* depths;
    // How far the number of edges at each point is from four.
    const double* irregular;
    Price price;
};

class RowSearch {
  public:
    RowSearch(const Request& request, int crossedCount, const int* crossed) : is_(request) {
        for (int corner = 0; corner < 4 * is_.quadCount; corner++) {
            const int next = corner % 4 == 3 ? corner - 3 : corner + 1;
            quadAt_[key(is_.quads[corner], is_.quads[next])] = corner / 4;
        }
        for (int i = 0; i < crossedCount; i++)
            crossed_.insert(edgeKey(crossed[2 * i], crossed[2 * i + 1]));
    }

    // Tries the row that begins with this edge, and keeps it where it is cheaper than the best.
    void tryFrom(int from, int to) {
        if (is_.depths[from] < 0 || is_.depths[to] < 0) return;
        const int first = stepAt(from, to);
        double cost;
        if (!reachesItself(first, cost)) return;
        std::vector<int> row = wayBack(first);
        std::vector<int> sorted = row;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) return;
        std::reverse(row.begin(), row.end());
        best = row;
        bestCost = cost;
    }

    std::vector<int> best;
    double bestCost = std::numeric_limits<double>::infinity();

  private:
    static constexpr int kMostEdges = 5;
    static constexpr double kNever = 1e9;

    struct Next {
        int step;
        // How many edges of the vertex lie between, and whether it is one of those crossed.
        int turned;
        bool crossed;
    };

    // One edge, run through one way. Each has two states: after an even and after an odd number of
    // crossed edges.
    struct Step {
        int from, to;
        bool isKnown = false;
        std::vector<Next> next;
        double cost[2] = {0, 0};
        int before[2] = {-1, -1};
        // In which search the cost was written.
        int search[2] = {0, 0};
    };

    int64_t key(int from, int to) const { return from * is_.pointCount + to; }
    int64_t edgeKey(int one, int other) const {
        return key(std::min(one, other), std::max(one, other));
    }

    int stepAt(int from, int to) {
        const auto [found, isNew] = stepOf_.emplace(key(from, to), static_cast<int>(steps_.size()));
        if (isNew) {
            steps_.emplace_back();
            steps_.back().from = from;
            steps_.back().to = to;
        }
        return found->second;
    }

    // The edges on from the end of this one, one after the other round the vertex.
    void learnNext(int number) {
        const int from = steps_[number].from, at = steps_[number].to;
        std::vector<Next> next;
        int beside = from;
        for (int turned = 1; turned <= kMostEdges; turned++) {
            const auto quad = quadAt_.find(key(at, beside));
            if (quad == quadAt_.end()) break;
            const int* corners = is_.quads + 4 * static_cast<size_t>(quad->second);
            const int corner = static_cast<int>(std::find(corners, corners + 4, at) - corners);
            const int after = corners[(corner + 1) % 4], before = corners[(corner + 3) % 4];
            beside = after == beside ? before : after;
            if (beside == from) break;
            if (is_.depths[beside] >= 0)
                next.push_back(
                    {stepAt(at, beside), turned, crossed_.count(edgeKey(at, beside)) > 0});
        }
        steps_[number].next = std::move(next);
        steps_[number].isKnown = true;
    }

    // From the first edge, with one crossed edge behind it, back to itself.
    bool reachesItself(int first, double& cost) {
        using Waiting = std::tuple<double, int, int, int, int>;
        std::priority_queue<Waiting, std::vector<Waiting>, std::greater<Waiting>> waiting;
        search_++;
        steps_[first].cost[1] = 0;
        steps_[first].search[1] = search_;
        waiting.push({0., steps_[first].from, steps_[first].to, 1, first});
        while (!waiting.empty()) {
            const auto [paid, from, at, odd, number] = waiting.top();
            waiting.pop();
            if (paid > steps_[number].cost[odd]) continue;
            if (paid >= bestCost) return false;
            if (number == first && !odd) {
                cost = paid;
                return true;
            }
            if (!steps_[number].isKnown) learnNext(number);
            for (const Next& next : steps_[number].next) {
                // The first edge was counted at the start.
                if (next.step == first && !odd) continue;
                const int nowOdd = next.step == first ? 0 : odd ^ static_cast<int>(next.crossed);
                Step& step = steps_[next.step];
                const double bend = std::abs(next.turned - 2) + is_.irregular[at] * .5;
                const double now = ((paid + is_.price.edge) + is_.price.turn * bend) +
                                   is_.price.deep * is_.depths[step.to];
                if (now >= (step.search[nowOdd] == search_ ? step.cost[nowOdd] : kNever)) continue;
                step.cost[nowOdd] = now;
                step.search[nowOdd] = search_;
                step.before[nowOdd] = 2 * number + odd;
                waiting.push({now, step.from, step.to, nowOdd, next.step});
            }
        }
        return false;
    }

    std::vector<int> wayBack(int first) const {
        std::vector<int> row;
        for (int state = 2 * first; state != 2 * first + 1;) {
            row.push_back(steps_[state / 2].to);
            state = steps_[state / 2].before[state % 2];
        }
        return row;
    }

    const Request& is_;
    std::unordered_map<int64_t, int> quadAt_, stepOf_;
    std::unordered_set<int64_t> crossed_;
    std::vector<Step> steps_;
    int search_ = 0;
};

}  // namespace

// starts: the edges to begin with, both ways round; crossed: each edge once. row: room for as many
// numbers as there are points. How many points the row has, none where there is no row.
API int tubes_closed_row(int quadCount, const int* quads, int pointCount, const int* depths,
                         const double* irregular, int startCount, const int* starts,
                         int crossedCount, const int* crossed, const double* price, double* cost,
                         int* row) {
    const Request request{quadCount, quads,     pointCount,
                          depths,    irregular, {price[0], price[1], price[2]}};
    RowSearch search(request, crossedCount, crossed);
    for (int i = 0; i < startCount; i++) search.tryFrom(starts[2 * i], starts[2 * i + 1]);
    *cost = search.bestCost;
    std::copy(search.best.begin(), search.best.end(), row);
    return static_cast<int>(search.best.size());
}
