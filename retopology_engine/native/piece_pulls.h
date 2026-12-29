// The system that is solved in each turn of an easing: what pulls at the free vertices of a piece,
// and which two of them pull at each other. Who pulls whom stays the same for all turns.
#pragma once
#include <algorithm>
#include <vector>

#include "piece_net.h"
#include "vector.h"

namespace {

typedef double Lanes __attribute__((vector_size(32)));

// How strongly a vertex is drawn along each axis: a symmetric matrix by columns.
struct Pull {
    Lanes columns[3];

    void add(const Pull& other, double weight) {
        for (int i = 0; i < 3; i++) columns[i] += weight * other.columns[i];
    }
};

inline Lanes lanesOf(Vector a) {
    return Lanes{a.x, a.y, a.z, 0};
}

// The pull along one direction.
inline Pull pullAlong(Vector way, double weight) {
    const Lanes own = lanesOf(way);
    return {{(weight * way.x) * own, (weight * way.y) * own, (weight * way.z) * own}};
}

// Every pair of free vertices that pulls at each other has a slot, a vertex with itself first.
class PullPlan {
  public:
    // Three vertices one after the other on a row, and the slots of their pairs: middle with
    // middle, before and after, before with before and after, after with after.
    struct Bend {
        int before, middle, after;
        std::array<int, 6> slots;
    };
    // The slots of the corners of a quad: 00 01 02 03 11 12 13 22 23 33.
    struct Square {
        int quad;
        std::array<int, 10> slots;
    };
    // The slots of an edge: its end with itself, with its start, its start with itself.
    struct Length {
        int edge;
        std::array<int, 3> slots;
    };
    std::vector<Bend> bends;
    std::vector<Square> squares;
    std::vector<Length> lengths;
    // The free vertices, and the place of each vertex among them, below zero for those that stay.
    Numbers free, placeOf;
    std::vector<std::array<int, 2>> pairs;

    PullPlan(const PieceNet& net, const std::vector<char>& isFree) : placeOf(net.vertices, -1) {
        for (int i = 0; i < net.vertices; i++) {
            if (!isFree[i]) continue;
            placeOf[i] = free.size();
            free.push_back(i);
        }
        partners.resize(free.size());
        for (size_t i = 0; i < free.size(); i++) pairs.push_back({(int)i, (int)i});
        addSquares(net);
        addBends(net);
        for (size_t i = 0; i < net.edges.size(); i++) {
            const auto [start, end] = net.edges[i];
            if (placeOf[start] < 0 && placeOf[end] < 0) continue;
            lengths.push_back({(int)i, {slot(end, end), slot(end, start), slot(start, start)}});
        }
    }

  private:
    struct Partner {
        int place, slot;
    };
    std::vector<std::vector<Partner>> partners;

    int slot(int one, int other) {
        one = placeOf[one];
        other = placeOf[other];
        if (one < 0 || other < 0) return -1;
        if (one == other) return one;
        if (one > other) std::swap(one, other);
        for (const Partner& partner : partners[one])
            if (partner.place == other) return partner.slot;
        partners[one].push_back({other, (int)pairs.size()});
        pairs.push_back({one, other});
        return pairs.size() - 1;
    }

    void addSquares(const PieceNet& net) {
        for (size_t i = 0; i < net.quads.size(); i++) {
            const Quad& quad = net.quads[i];
            if (std::none_of(quad.begin(), quad.end(), [&](int v) { return placeOf[v] >= 0; }))
                continue;
            Square square{(int)i, {}};
            int count = 0;
            for (int one = 0; one < 4; one++)
                for (int other = one; other < 4; other++)
                    square.slots[count++] = slot(quad[one], quad[other]);
            squares.push_back(square);
        }
    }

    void addBends(const PieceNet& net) {
        for (int side = 0; side < net.sides(); side++) {
            if (net.onward[side] < 0) continue;
            const int before = net.start(side), middle = net.end(side);
            const int after = net.end(net.onward[side]);
            // Each row is met from both of its ends.
            if (before >= after) continue;
            if (placeOf[before] < 0 && placeOf[middle] < 0 && placeOf[after] < 0) continue;
            bends.push_back({before,
                             middle,
                             after,
                             {slot(middle, middle), slot(middle, before), slot(middle, after),
                              slot(before, before), slot(before, after), slot(after, after)}});
        }
    }
};

// The pulls of one turn, and how far they are from rest.
class PullSystem {
  public:
    explicit PullSystem(const PullPlan& plan)
        : plan(plan), pulls(plan.pairs.size(), Pull{}), rest(plan.free.size(), Lanes{}) {}

    void add(int slot, const Pull& pull, double weight = 1) {
        if (slot >= 0) pulls[slot].add(pull, weight);
    }

    // Of a vertex with itself. Below zero there is nothing to add to.
    int ownSlot(int vertex) const { return plan.placeOf[vertex]; }

    // The way a vertex wants to go from where it is, turned round.
    void push(int vertex, Vector way) {
        const int place = plan.placeOf[vertex];
        if (place >= 0) rest[place] -= lanesOf(way);
    }

    // How far each free vertex goes, by conjugate gradients. `least`: what holds every vertex.
    std::vector<Lanes> solved(double least, int mostTurns) {
        const int count = rest.size();
        std::vector<double> inverse(count);
        std::vector<Lanes> way(count, Lanes{}), towards(count), eased(count), against(count);
        for (int i = 0; i < count; i++) {
            Lanes* columns = pulls[i].columns;
            inverse[i] = 1 / (least + .5 * (columns[0][0] + columns[1][1] + columns[2][2]));
            for (int axis = 0; axis < 3; axis++) columns[axis][axis] += least;
        }
        Lanes sum{};
        for (int i = 0; i < count; i++) {
            eased[i] = inverse[i] * rest[i];
            towards[i] = eased[i];
            sum += rest[i] * eased[i];
        }
        double left = total(sum);
        const double enough = std::max(1e-22, 1e-9 * left);
        for (int turn = 0; turn < mostTurns && left > enough; turn++) {
            for (int i = 0; i < count; i++) against[i] = through(pulls[i], towards[i]);
            for (size_t slot = count; slot < pulls.size(); slot++) {
                const auto [one, other] = plan.pairs[slot];
                against[one] += through(pulls[slot], towards[other]);
                against[other] += through(pulls[slot], towards[one]);
            }
            sum = Lanes{};
            for (int i = 0; i < count; i++) sum += towards[i] * against[i];
            const double step = left / (total(sum) + 1e-300);
            sum = Lanes{};
            for (int i = 0; i < count; i++) {
                way[i] += step * towards[i];
                rest[i] -= step * against[i];
                eased[i] = inverse[i] * rest[i];
                sum += rest[i] * eased[i];
            }
            const double now = total(sum), kept = now / left;
            for (int i = 0; i < count; i++) towards[i] = eased[i] + kept * towards[i];
            left = now;
        }
        return way;
    }

  private:
    typedef long long Order __attribute__((vector_size(32)));

    const PullPlan& plan;
    std::vector<Pull> pulls;
    std::vector<Lanes> rest;

    static double total(Lanes a) { return a[0] + a[1] + a[2]; }

    static Lanes through(const Pull& pull, Lanes way) {
        return pull.columns[0] * __builtin_shuffle(way, Order{0, 0, 0, 0}) +
               pull.columns[1] * __builtin_shuffle(way, Order{1, 1, 1, 1}) +
               pull.columns[2] * __builtin_shuffle(way, Order{2, 2, 2, 2});
    }
};

}  // namespace
