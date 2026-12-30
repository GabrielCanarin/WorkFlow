// The rows of a mesh of quads: every strip in the order of the edges it crosses. A strip crosses
// itself where it comes through a quad twice.
#pragma once
#include <algorithm>
#include <utility>
#include <vector>

#include "quad_fillings.h"

namespace {

struct Strip {
    // The sides it crosses, each as four times the quad and the place in it. The quad ahead of a
    // side is the one the side belongs to, but for the last side of an open strip.
    Numbers sides;
    bool closed = true;

    int size() const { return sides.size(); }
};

class Strips {
  public:
    std::vector<Strip> all;

    Strips(int vertices, const std::vector<Quad>& quads) {
        const Numbers twin = nameEdges(vertices, quads);
        stripOf.assign(higher.size(), -1);
        placeOf.assign(higher.size(), 0);
        const int sides = edgeOf.size();
        for (int side = 0; side < sides; side++)
            if (twin[side] < 0) follow(side, twin);
        for (int side = 0; side < sides; side++) follow(side, twin);
    }

    // The strip that crosses the edge between two vertices, and where along the strip that is.
    std::pair<int, int> at(int one, int other) const {
        if (one > other) std::swap(one, other);
        const auto from = higher.begin() + first[one], to = higher.begin() + first[one + 1];
        const int edge = std::find(from, to, other) - higher.begin();
        return {stripOf[edge], placeOf[edge]};
    }

    // The sum of the squared lengths over the square of their sum: one strip through all gives 1.
    double share() const {
        double squares = 0, sum = length();
        for (const Strip& strip : all) squares += (double)strip.size() * strip.size();
        return squares / (sum * sum);
    }

    double length() const {
        double sum = 0;
        for (const Strip& strip : all) sum += strip.size();
        return sum;
    }

  private:
    // Every edge by its lower vertex: where those of a vertex begin, and the higher vertex of each.
    Numbers first, higher;
    Numbers edgeOf, stripOf, placeOf;

    // Gives the side of the quad beyond each side, below zero at an open border.
    Numbers nameEdges(int vertices, const std::vector<Quad>& quads) {
        const int count = 4 * quads.size();
        std::vector<std::pair<long long, int>> sides(count);
        for (int side = 0; side < count; side++) {
            const Quad& quad = quads[side >> 2];
            const long long one = quad[side & 3], other = quad[(side + 1) & 3];
            sides[side] = {(std::min(one, other) << 32) | std::max(one, other), side};
        }
        std::sort(sides.begin(), sides.end());
        edgeOf.resize(count);
        first.assign(vertices + 1, 0);
        Numbers twin(count, -1);
        for (int i = 0; i < count; i++) {
            const auto [edge, side] = sides[i];
            if (i && sides[i - 1].first == edge) {
                twin[side] = sides[i - 1].second;
            } else {
                higher.push_back(edge & 0xffffffff);
                first[(edge >> 32) + 1]++;
                if (i + 1 < count && sides[i + 1].first == edge) twin[side] = sides[i + 1].second;
            }
            edgeOf[side] = higher.size() - 1;
        }
        for (int i = 0; i < vertices; i++) first[i + 1] += first[i];
        return twin;
    }

    void follow(int side, const Numbers& twin) {
        if (stripOf[edgeOf[side]] >= 0) return;
        Strip strip;
        while (stripOf[edgeOf[side]] < 0) {
            stripOf[edgeOf[side]] = all.size();
            strip.sides.push_back(side);
            const int across = (side & ~3) | ((side + 2) & 3);
            side = twin[across];
            if (side >= 0) continue;
            stripOf[edgeOf[across]] = all.size();
            strip.sides.push_back(across);
            strip.closed = false;
            break;
        }
        for (int i = 0; i < strip.size(); i++) placeOf[edgeOf[strip.sides[i]]] = i;
        all.push_back(std::move(strip));
    }
};

}  // namespace
