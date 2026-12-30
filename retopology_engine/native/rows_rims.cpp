// The cheapest closed row of edges round a piece of a mesh: few edges, few turns, near the edge of
// the piece. Shortest ways over directed edges that cross a chain of quads once.
#include <climits>
#include <cstdint>
#include <memory>
#include <queue>
#include <set>

#include "api.h"
#include "parallel.h"
#include "quad_fillings.h"

namespace {

// The edges in both directions, and where a row can go on from each. One for all the searches
// round a piece.
class DirectedEdges {
  public:
    // Going on to `vertex` by edge `edge`, with so many quads on the left between the two edges.
    struct Step {
        int vertex, quads, edge;
    };
    Numbers from, to;
    // The side of a quad that runs this way, as four times the quad and the place in it, below
    // zero for none.
    Numbers sideOf;
    std::vector<char> isCut;
    std::vector<std::vector<Step>> steps;

    // `cut`: the edges that a row round the piece crosses an odd number of times.
    DirectedEdges(int vertices, const std::vector<Quad>& quads,
                  const std::vector<std::array<int, 2>>& cut)
        : quads(quads) {
        std::vector<Numbers> beside(vertices);
        auto connect = [&](int one, int other) {
            for (auto [here, there] : {std::pair(one, other), std::pair(other, one)}) {
                Numbers& own = beside[here];
                if (std::find(own.begin(), own.end(), there) == own.end()) own.push_back(there);
            }
        };
        for (const Quad& quad : quads)
            for (int k = 0; k < 4; k++) connect(quad[k], quad[(k + 1) % 4]);
        for (const auto& [one, other] : cut) connect(one, other);
        first.assign(vertices + 1, 0);
        for (int vertex = 0; vertex < vertices; vertex++) {
            first[vertex + 1] = first[vertex] + beside[vertex].size();
            for (int other : beside[vertex]) {
                from.push_back(vertex);
                to.push_back(other);
            }
        }
        isCut.assign(from.size(), 0);
        sideOf.assign(from.size(), -1);
        for (size_t i = 0; i < quads.size(); i++)
            for (int k = 0; k < 4; k++)
                sideOf[find(quads[i][k], quads[i][(k + 1) % 4])] = 4 * i + k;
        for (const auto& [one, other] : cut) isCut[find(one, other)] = isCut[find(other, one)] = 1;
        findSteps();
    }

    int count() const { return from.size(); }

    int find(int one, int other) const {
        for (int i = first[one]; i < first[one + 1]; i++)
            if (to[i] == other) return i;
        return -1;
    }

    // The quad on the left of an edge as a side, below zero for none.
    int sideAt(int one, int other) const {
        const int edge = find(one, other);
        return edge < 0 ? -1 : sideOf[edge];
    }

  private:
    const std::vector<Quad>& quads;
    Numbers first;

    void findSteps() {
        constexpr int kMostQuads = 4;
        steps.resize(count());
        for (int edge = 0; edge < count(); edge++) {
            const int back = from[edge], here = to[edge];
            int beside = back;
            for (int passed = 1; passed <= kMostQuads; passed++) {
                const int side = sideAt(here, beside);
                if (side < 0) break;
                const int next = quads[side / 4][(side + 3) % 4];
                if (next == back) break;
                steps[edge].push_back({next, passed, find(here, next)});
                beside = next;
            }
        }
    }
};

struct Rim {
    double cost = 0;
    // The row, and the quads inside of it.
    Numbers way, inside;
};

// What a row round the piece may do.
struct Piece {
    std::vector<Quad> quads;
    std::vector<std::array<int, 2>> cut;
    // For each vertex its depth from the edge of the piece and whether a row may pass, and for
    // each quad whether it is of the piece.
    Numbers depth;
    std::vector<char> isOpen, isInside;
};

struct RimCosts {
    double turn, depth;
};

class RimSearch {
  public:
    // `deepest`: how far from the edge of the piece the row may go.
    RimSearch(const DirectedEdges& edges, const Piece& piece, RimCosts costs, int deepest)
        : edges(edges), piece(piece), costs(costs), deepest(deepest) {}

    // Without a way when there is no row.
    Rim run() {
        reached.assign(2 * edges.count(), Reached{});
        Rim best;
        for (const auto& [one, other] : piece.cut) {
            for (auto [from, to] : {std::pair(one, other), std::pair(other, one)}) {
                Rim rim;
                if (isOpen(from) && isOpen(to) && findWay(edges.find(from, to), best, rim) &&
                    fillInside(rim))
                    best = std::move(rim);
            }
        }
        return best;
    }

  private:
    // The state of a search: a directed edge, and whether the chain was crossed an odd number of
    // times.
    struct Reached {
        double cost = 0;
        int search = -1, before = 0;
    };
    struct Waiting {
        double cost;
        int from, to, odd, edge;
        bool operator<(const Waiting& other) const {
            return std::tie(cost, from, to, odd) >
                   std::tie(other.cost, other.from, other.to, other.odd);
        }
    };

    const DirectedEdges& edges;
    const Piece& piece;
    const RimCosts costs;
    const int deepest;
    std::vector<Reached> reached;
    int searches = 0;

    bool isOpen(int vertex) const { return piece.isOpen[vertex] && piece.depth[vertex] <= deepest; }

    // From an edge of the chain back to it. False when there is no way, or none cheaper than the
    // best one.
    bool findWay(int start, const Rim& best, Rim& rim) {
        const int search = searches++, first = 2 * start + 1;
        std::priority_queue<Waiting> waiting;
        reached[first] = {0, search, -1};
        waiting.push({0, edges.from[start], edges.to[start], 1, start});
        while (!waiting.empty()) {
            const Waiting now = waiting.top();
            waiting.pop();
            const int state = 2 * now.edge + now.odd;
            if (now.cost > reached[state].cost) continue;
            if (!best.way.empty() && now.cost >= best.cost) return false;
            if (now.edge == start && now.odd == 0) {
                rim.cost = now.cost;
                return takeWay(state, first, rim);
            }
            for (const auto& step : edges.steps[now.edge]) {
                if (!isOpen(step.vertex)) continue;
                int odd = now.odd ^ edges.isCut[step.edge];
                if (step.edge == start) {
                    if (!now.odd) continue;
                    odd = 0;
                }
                const int next = 2 * step.edge + odd;
                const double cost = now.cost + 1 + costs.turn * std::abs(step.quads - 2) +
                                    costs.depth * piece.depth[step.vertex];
                if (reached[next].search == search && cost >= reached[next].cost) continue;
                reached[next] = {cost, search, state};
                waiting.push({cost, now.to, step.vertex, odd, step.edge});
            }
        }
        return false;
    }

    // False when the row comes by a vertex twice.
    bool takeWay(int last, int first, Rim& rim) const {
        for (int state = last; state != first; state = reached[state].before)
            rim.way.push_back(edges.to[state / 2]);
        std::reverse(rim.way.begin(), rim.way.end());
        return std::set<int>(rim.way.begin(), rim.way.end()).size() == rim.way.size();
    }

    // False when there is something inside that is not of the piece, or a border.
    bool fillInside(Rim& rim) const {
        std::set<std::pair<int, int>> row;
        const int count = rim.way.size();
        for (int i = 0; i < count; i++)
            row.insert(std::minmax(rim.way[i], rim.way[(i + 1) % count]));
        const int side = edges.sideAt(rim.way[0], rim.way[1 % count]);
        if (side < 0) return false;
        std::vector<char> seen(piece.quads.size(), 0);
        Numbers open{side / 4};
        seen[side / 4] = 1;
        while (!open.empty()) {
            const int number = open.back();
            open.pop_back();
            rim.inside.push_back(number);
            const Quad& quad = piece.quads[number];
            for (int k = 0; k < 4; k++) {
                const int one = quad[k], other = quad[(k + 1) % 4];
                if (row.count(std::minmax(one, other))) continue;
                const int beyond = edges.sideAt(other, one);
                if (beyond < 0) return false;
                if (seen[beyond / 4]) continue;
                if (!piece.isInside[beyond / 4]) return false;
                seen[beyond / 4] = 1;
                open.push_back(beyond / 4);
            }
        }
        std::sort(rim.inside.begin(), rim.inside.end());
        return true;
    }
};

}  // namespace

// One search for each of `depths`, how far from the edge of the piece the row may go. `isOpen`:
// for each vertex whether it may pass. `isInside`: for each quad whether it is of the piece.
// `cut`: the chain of edges, tried in this order.
API void* rims_new(int vertices, const std::int8_t* isOpen, const int* depth, int quads,
                   const int* corners, const std::int8_t* isInside, int cutCount, const int* cut,
                   double turnCost, double depthCost, int depthCount, const int* depths,
                   int threads) {
    Piece piece;
    piece.depth.assign(depth, depth + vertices);
    piece.isOpen.assign(isOpen, isOpen + vertices);
    piece.isInside.assign(isInside, isInside + quads);
    for (int i = 0; i < quads; i++) {
        const int* quad = corners + 4 * (size_t)i;
        piece.quads.push_back({quad[0], quad[1], quad[2], quad[3]});
    }
    for (int i = 0; i < cutCount; i++) piece.cut.push_back({cut[2 * i], cut[2 * i + 1]});
    const DirectedEdges edges(vertices, piece.quads, piece.cut);
    auto rims = std::make_unique<std::vector<Rim>>(depthCount);
    shareOut(depthCount, threads, [&](int i) {
        (*rims)[i] = RimSearch(edges, piece, {turnCost, depthCost}, depths[i]).run();
    });
    return rims.release();
}

API void rims_free(void* rims) {
    delete static_cast<std::vector<Rim>*>(rims);
}

// Gives the cost. `sizes`: of the row and of what is inside. Both are zero where there is no row.
API double rims_size(const void* rims, int number, int* sizes) {
    const Rim& rim = (*static_cast<const std::vector<Rim>*>(rims))[number];
    sizes[0] = rim.way.size();
    sizes[1] = rim.inside.size();
    return rim.cost;
}

API void rims_copy(const void* rims, int number, int* way, int* inside) {
    const Rim& rim = (*static_cast<const std::vector<Rim>*>(rims))[number];
    std::copy(rim.way.begin(), rim.way.end(), way);
    std::copy(rim.inside.begin(), rim.inside.end(), inside);
}
