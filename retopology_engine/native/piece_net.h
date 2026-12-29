// Some quads of a mesh with numbers of their own: how they hang together, and what goes straight
// on through a vertex.
#pragma once
#include <algorithm>
#include <vector>

#include "quad_fillings.h"

namespace {

// A side is four times its quad and the place in it.
struct PieceNet {
    int vertices;
    std::vector<Quad> quads;
    // The two ends of each edge, and how many quads have it.
    std::vector<std::array<int, 2>> edges;
    Numbers uses;
    // For each side its edge and the one that goes straight on where it ends, below zero for none.
    Numbers edgeOf, onward;
    // The edges of each vertex, and whether it lies at the border of the piece.
    Numbers valence;
    std::vector<char> border;
    // Every edge has at most two quads, which run along it in opposite directions.
    bool sound = true;

    PieceNet(int vertices, std::vector<Quad> given)
        : vertices(vertices),
          quads(std::move(given)),
          edgeOf(4 * quads.size()),
          onward(4 * quads.size(), -1),
          valence(vertices, 0),
          border(vertices, 0) {
        const Numbers beyond = nameEdges();
        for (size_t i = 0; i < edges.size(); i++) {
            sound &= uses[i] <= 2;
            for (int end : edges[i]) {
                valence[end]++;
                if (uses[i] == 1) border[end] = 1;
            }
        }
        for (int side = 0; side < sides(); side++) {
            const int next = beyond[following(side)];
            if (valence[end(side)] == 4 && !border[end(side)] && next >= 0)
                onward[side] = following(next);
        }
    }

    int sides() const { return 4 * quads.size(); }
    int start(int side) const { return quads[side >> 2][side & 3]; }
    int end(int side) const { return quads[side >> 2][(side + 1) & 3]; }
    static int following(int side) { return (side & ~3) | ((side + 1) & 3); }

  private:
    // Gives the same edge as a side of the next quad.
    Numbers nameEdges() {
        std::vector<std::pair<long long, int>> named(sides());
        for (int side = 0; side < sides(); side++) {
            const long long one = start(side), other = end(side);
            named[side] = {std::min(one, other) * vertices + std::max(one, other), side};
        }
        std::sort(named.begin(), named.end());
        Numbers beyond(sides(), -1);
        for (size_t i = 0; i < named.size(); i++) {
            const auto [edge, side] = named[i];
            if (!i || named[i - 1].first != edge) {
                edges.push_back({(int)(edge / vertices), (int)(edge % vertices)});
                uses.push_back(0);
            } else {
                const int before = named[i - 1].second;
                beyond[before] = side;
                beyond[side] = before;
                sound &= start(before) != start(side);
            }
            uses.back()++;
            edgeOf[side] = edges.size() - 1;
        }
        return beyond;
    }
};

}  // namespace
