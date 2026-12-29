// Vertices eased among those they share an edge with, round after round. The sums run in the order
// of numpy.bincount: first over the edges a vertex begins, then over those it ends.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "api.h"
#include "parallel.h"

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Links {
    struct Link {
        int edge, other;
        bool ends;
    };
    std::vector<int> first;
    std::vector<Link> links;

    Links(int count, int edges, const int* ends) : first(count + 1, 0), links(2 * edges) {
        for (int i = 0; i < 2 * edges; i++) first[ends[i] + 1]++;
        for (int i = 0; i < count; i++) first[i + 1] += first[i];
        std::vector<int> next = first;
        for (int side = 0; side < 2; side++)
            for (int edge = 0; edge < edges; edge++)
                links[next[ends[2 * edge + side]]++] = {edge, ends[2 * edge + 1 - side], side == 1};
    }

    int count(int vertex) const { return first[vertex + 1] - first[vertex]; }

    template <class Value>
    double sum(int vertex, Value value) const {
        double total = 0;
        for (int i = first[vertex]; i < first[vertex + 1]; i++) total += value(links[i]);
        return total;
    }
};

// An angle between minus and plus half a turn, as numpy's remainder gives it.
double halfTurn(double angle) {
    const double ahead = angle + kPi;
    if (ahead >= 0 && ahead < 2 * kPi) return ahead - kPi;
    double turned = std::fmod(ahead, 2 * kPi);
    if (turned < 0) turned += 2 * kPi;
    return turned - kPi;
}

struct Settling {
    const Links& links;
    int count, edges;
    const int* ends;
    const char* free;
    int rounds;

    // Every vertex goes to where the turns to those beside it even out. weight: of each edge.
    void turns(const double* weight, double* turn) const {
        constexpr double kStep = .9;
        std::vector<double> sums(count, 0), pull(edges), moves(count);
        for (int vertex = 0; vertex < count; vertex++)
            sums[vertex] = std::max(
                1., links.sum(vertex, [&](const Links::Link& link) { return weight[link.edge]; }));
        for (int round = 0; round < rounds; round++) {
            for (int edge = 0; edge < edges; edge++)
                pull[edge] =
                    halfTurn(turn[ends[2 * edge + 1]] - turn[ends[2 * edge]]) * weight[edge];
            for (int vertex = 0; vertex < count; vertex++)
                if (free[vertex])
                    moves[vertex] = links.sum(vertex, [&](const Links::Link& link) {
                        return link.ends ? -pull[link.edge] : pull[link.edge];
                    });
            for (int vertex = 0; vertex < count; vertex++)
                if (free[vertex]) turn[vertex] += kStep * (moves[vertex] / sums[vertex]);
        }
    }

    // Every vertex goes to the mean of those beside it, held back by where it was.
    void heights(const double* hold, double* height) const {
        const std::vector<double> before(height, height + count);
        std::vector<double> next(count);
        for (int round = 0; round < rounds; round++) {
            for (int vertex = 0; vertex < count; vertex++) {
                if (!free[vertex]) continue;
                const double total =
                    links.sum(vertex, [&](const Links::Link& link) { return height[link.other]; });
                const double beside = links.count(vertex), held = hold[vertex] * beside;
                next[vertex] = (total + held * before[vertex]) / ((beside + held) + 1e-9);
            }
            for (int vertex = 0; vertex < count; vertex++)
                if (free[vertex]) height[vertex] = next[vertex];
        }
    }
};

}  // namespace

// The turn and the height of every vertex of a band: only those that are free move.
API void tubes_settled(int count, int edges, const int* ends, const double* weight,
                       const double* hold, const char* free, int rounds, double* turn,
                       double* height) {
    const Links links(count, edges, ends);
    const Settling settling{links, count, edges, ends, free, rounds};
    shareOut(2, 2, [&](int work) {
        if (work == 0) {
            settling.turns(weight, turn);
        } else {
            settling.heights(hold, height);
        }
    });
}

// Every free place goes to the middle of those it shares an edge with, all of them at once.
API void tubes_spanned(int count, int edges, const int* ends, const char* free, int rounds,
                       double* places) {
    const Links links(count, edges, ends);
    std::vector<double> next(3 * static_cast<size_t>(count));
    for (int round = 0; round < rounds; round++) {
        for (int vertex = 0; vertex < count; vertex++)
            for (int axis = 0; axis < 3 && free[vertex]; axis++)
                next[3 * vertex + axis] = links.sum(vertex, [&](const Links::Link& link) {
                    return places[3 * link.other + axis];
                }) / links.count(vertex);
        for (int vertex = 0; vertex < count; vertex++)
            if (free[vertex]) std::copy_n(&next[3 * vertex], 3, places + 3 * vertex);
    }
}
