// A mesh of quads in which patches round irregular vertices are replaced, inside the same outline,
// by other quads that meet in fewer of them. Every length is in quads.
#pragma once
#include <climits>
#include <set>

#include "flat_patch.h"
#include "wide_tree.h"

namespace {

inline void sortOnce(Numbers& numbers) {
    std::sort(numbers.begin(), numbers.end());
    numbers.erase(std::unique(numbers.begin(), numbers.end()), numbers.end());
}

inline bool holds(const Numbers& sorted, int number) {
    return std::binary_search(sorted.begin(), sorted.end(), number);
}

// Some quads with one closed outline. It starts at a corner, and `corners` are places along it.
struct QuadPatch {
    Numbers quads, outline, corners, inside;
    int irregular = 0;

    Numbers sides() const {
        Numbers lengths;
        const int count = corners.size();
        for (int i = 0; i < count; i++)
            lengths.push_back((i + 1 < count ? corners[i + 1] : (int)outline.size()) - corners[i]);
        return lengths;
    }
    Numbers vertices() const {
        Numbers names = outline;
        names.insert(names.end(), inside.begin(), inside.end());
        return names;
    }
};

// What takes the place of a patch: its outline first, then the vertices inside.
struct WovenPatch {
    QuadPatch patch;
    std::vector<Quad> quads;
    Places points;
    int gain = 0;
};

class Cloth {
  public:
    Places points;
    std::vector<Quad> quads;
    std::vector<char> alive;
    std::vector<Numbers> around;

    // `barred`: quads no patch may take, or null. `largest`: the most quads of a patch.
    Cloth(const WideTree& real, int count, const double* places, int quadCount, const int* corners,
          const char* barred, int largest)
        : points(vectors(places), vectors(places) + count),
          alive(quadCount, 1),
          around(count),
          real(real),
          largest(largest),
          large(.6 * largest),
          border(count) {
        this->barred = barred ? std::vector<char>(barred, barred + quadCount)
                              : std::vector<char>(quadCount, 0);
        for (int i = 0; i < quadCount; i++) {
            const int* quad = corners + 4 * i;
            quads.push_back({quad[0], quad[1], quad[2], quad[3]});
            for (int vertex : quads[i]) around[vertex].push_back(i);
        }
        Numbers near;
        for (int i = 0; i < count; i++) {
            beside(i, near);
            border[i] = near.size() != around[i].size();
        }
    }

    // The vertices an edge away.
    void beside(int vertex, Numbers& near) const {
        near.clear();
        for (int i : around[vertex]) {
            const Quad& quad = quads[i];
            int corner = 0;
            while (quad[corner] != vertex) corner++;
            for (int other : {quad[(corner + 3) & 3], quad[(corner + 1) & 3]})
                if (std::find(near.begin(), near.end(), other) == near.end()) near.push_back(other);
        }
    }

    bool irregular(int vertex) const {
        return !border[vertex] && around[vertex].size() != 0 && around[vertex].size() != 4;
    }

    Numbers irregularOnes() const {
        Numbers found;
        for (size_t i = 0; i < points.size(); i++)
            if (irregular(i)) found.push_back(i);
        return found;
    }

    // Until nothing gets better, at most four times over all irregular vertices.
    void reweave() {
        constexpr int kRounds = 4;
        for (int round = 0; round < kRounds; round++) {
            bool better = false;
            for (int vertex : irregularOnes()) {
                WovenPatch woven;
                if (!irregular(vertex) || !best(vertex, woven)) continue;
                replace(woven);
                better = true;
            }
            if (!better) break;
        }
    }

    void replace(const WovenPatch& woven) {
        const int outline = woven.patch.outline.size(), first = points.size();
        Numbers names = woven.patch.outline;
        for (size_t i = outline; i < woven.points.size(); i++) {
            names.push_back(first + i - outline);
            points.push_back(woven.points[i]);
            around.emplace_back();
            border.push_back(0);
        }
        for (int i : woven.patch.quads) {
            alive[i] = 0;
            for (int vertex : quads[i]) {
                auto& own = around[vertex];
                own.erase(std::find(own.begin(), own.end(), i));
            }
        }
        for (const Quad& quad : woven.quads) {
            Quad named;
            for (int k = 0; k < 4; k++) named[k] = names[quad[k]];
            const int number = quads.size();
            quads.push_back(named);
            alive.push_back(1);
            barred.push_back(0);
            for (int vertex : named) around[vertex].push_back(number);
        }
    }

  protected:
    // The patches round a vertex, larger and larger, and at each size also as far as the irregular
    // ones nearby. `look` says when that is enough.
    template <class Look>
    void visitPatches(int vertex, Look look) {
        constexpr size_t kMostNear = 6;
        Numbers chosen = around[vertex], some;
        QuadPatch patch;
        while (makePatch(chosen, patch)) {
            if (look(patch)) return;
            Numbers near;
            for (int one : patch.outline) {
                beside(one, some);
                some.push_back(one);
                for (int other : some)
                    if (irregular(other) && !holds(patch.inside, other)) near.push_back(other);
            }
            sortOnce(near);
            for (size_t i = 0; i < near.size() && i < kMostNear; i++) {
                Numbers more = patch.quads;
                more.insert(more.end(), around[near[i]].begin(), around[near[i]].end());
                QuadPatch wider;
                if (makePatch(more, wider) && look(wider)) return;
            }
            chosen = patch.quads;
            for (int one : patch.outline)
                if (!border[one])
                    chosen.insert(chosen.end(), around[one].begin(), around[one].end());
            sortOnce(chosen);
            if (chosen == patch.quads) return;
        }
    }

    // The patch in the terms of its own vertices: outline first, then inside.
    void ownTerms(const QuadPatch& patch, Places& places, std::vector<Quad>& own) const {
        std::map<int, int> name;
        places.clear();
        own.clear();
        for (int vertex : patch.vertices()) {
            name[vertex] = places.size();
            places.push_back(points[vertex]);
        }
        for (int i : patch.quads) {
            Quad quad;
            for (int k = 0; k < 4; k++) quad[k] = name[quads[i][k]];
            own.push_back(quad);
        }
    }

    // A filling of the outline, drawn where the patch was.
    Places drawn(const Places& places, int outline, const std::vector<Quad>& before,
                 const std::vector<Flat>& flat, const Weaver& weaver) const {
        auto woven = flattened(places, outline, weaver.quads, weaver.vertices);
        Places at(places.begin(), places.begin() + outline);
        lift({woven.begin() + outline, woven.end()}, flat, before, places, at);
        ease(at, weaver.quads, outline);
        return at;
    }

    static bool worse(const PatchShape& now, const PatchShape& before) {
        return now.sharpest < std::min(.35, before.sharpest) || now.slant > before.slant + .1 ||
               now.longestEdge > std::max(before.longestEdge, 3 * before.meanEdge);
    }

    // Whether the new patch lies on the shape, or at least as well as the old one, and the old one
    // on it: a point that is cut off is near nothing of what is left.
    bool stays(const Places& now, const std::vector<Quad>& quads, const PatchShape& shape,
               const Places& old, const std::vector<Quad>& oldQuads,
               const PatchShape& oldShape) const {
        constexpr double kFar = .25, kTurned = .3, kFarther = 1.6, kSquaredReach = .25;
        double turned, away = distance(now, quads, shape, turned);
        if (away > kFar || turned < kTurned) {
            double wasTurned, was = distance(old, oldQuads, oldShape, wasTurned);
            if (away > std::max(kFar, kFarther * was) || turned < std::min(kTurned, wasTurned))
                return false;
        }
        auto covered = [&](Vector place) {
            for (const Quad& quad : quads) {
                for (int half = 0; half < 2; half++) {
                    Vector way = TriangleTree::onTriangle(place, now[quad[0]], now[quad[1 + half]],
                                                          now[quad[2 + half]]) -
                                 place;
                    if (dot(way, way) <= kSquaredReach) return true;
                }
            }
            return false;
        };
        for (const Quad& quad : oldQuads) {
            for (int vertex : quad)
                if (!covered(old[vertex])) return false;
            if (!covered(.25 * (old[quad[0]] + old[quad[1]] + old[quad[2]] + old[quad[3]])))
                return false;
        }
        return true;
    }

    // Whether an edge across the outline is there already, outside of it.
    bool hasTwice(const Numbers& outline, const std::vector<Quad>& quads) const {
        const int count = outline.size();
        Numbers near;
        for (const Quad& quad : quads) {
            for (int k = 0; k < 4; k++) {
                int low = std::min(quad[k], quad[(k + 1) & 3]);
                int high = std::max(quad[k], quad[(k + 1) & 3]);
                if (high >= count || high - low == 1 || high - low == count - 1) continue;
                beside(outline[low], near);
                if (std::find(near.begin(), near.end(), outline[high]) != near.end()) return true;
            }
        }
        return false;
    }

    void onSurface(Vector place, Vector& at, Vector& normal) const {
        double squared;
        at = place;
        const int triangle = real.nearest(place, at, squared);
        normal = triangle < 0 ? Vector{0, 0, 0} : real.normals[triangle];
    }

  private:
    const WideTree& real;
    const int largest;
    // A patch of more quads than this is the last one looked at round its vertex.
    const double large;
    std::vector<char> barred, border;
    std::set<Numbers> refused;
    // Marks for one look at a patch: they hold where they carry the number of the look.
    Numbers markedQuads, markedVertices, next;
    int look = 0;

    void mark(const Numbers& chosen) {
        markedQuads.resize(quads.size(), 0);
        markedVertices.resize(points.size(), 0);
        next.resize(points.size(), 0);
        look++;
        for (int i : chosen) markedQuads[i] = look;
    }

    // Leaves the quads and the outline marked. False when it is not one whole ring.
    bool findOutline(const Numbers& chosen, Numbers& outline) {
        mark(chosen);
        outline.clear();
        int edges = 0, start = INT_MAX;
        for (int i : chosen) {
            for (int k = 0; k < 4; k++) {
                const int one = quads[i][k], other = quads[i][(k + 1) & 3];
                bool inside = false;
                for (int j : around[one]) {
                    if (j == i || markedQuads[j] != look) continue;
                    const Quad& quad = quads[j];
                    for (int m = 0; m < 4; m++) {
                        if (quad[m] == other && quad[(m + 1) & 3] == one) inside = true;
                        if (quad[m] == one && quad[(m + 1) & 3] == other) return false;
                    }
                }
                if (inside) continue;
                if (markedVertices[one] == look) return false;
                markedVertices[one] = look;
                next[one] = other;
                start = std::min(start, one);
                edges++;
            }
        }
        if (!edges) return false;
        int vertex = start;
        do {
            if (markedVertices[vertex] != look) return false;
            outline.push_back(vertex);
            vertex = next[vertex];
        } while (vertex != start && (int)outline.size() <= edges);
        return vertex == start && (int)outline.size() == edges;
    }

    // The chosen quads, and more where the outline has a notch.
    bool makePatch(Numbers chosen, QuadPatch& patch) {
        sortOnce(chosen);
        for (int i : chosen)
            if (barred[i]) return false;
        Numbers outline, used;
        while ((int)chosen.size() <= largest) {
            if (!findOutline(chosen, outline)) return false;
            used.clear();
            bool notch = false, atBorder = false;
            Numbers more;
            for (int vertex : outline) {
                int count = 0;
                for (int j : around[vertex]) count += markedQuads[j] == look;
                used.push_back(count);
                if (count > 2) {
                    notch = true;
                    atBorder |= border[vertex];
                    more.insert(more.end(), around[vertex].begin(), around[vertex].end());
                }
            }
            if (!notch) return fillPatch(chosen, outline, used, patch);
            if (atBorder) return false;
            chosen.insert(chosen.end(), more.begin(), more.end());
            sortOnce(chosen);
        }
        return false;
    }

    // `used`: how many quads of the patch each vertex of the outline has. One makes a corner.
    bool fillPatch(const Numbers& chosen, Numbers& outline, const Numbers& used, QuadPatch& patch) {
        patch = QuadPatch();
        for (int i : chosen) {
            for (int vertex : quads[i]) {
                if (markedVertices[vertex] == look) continue;
                markedVertices[vertex] = look;
                patch.inside.push_back(vertex);
            }
        }
        std::sort(patch.inside.begin(), patch.inside.end());
        for (size_t i = 0; i < used.size(); i++)
            if (used[i] == 1) patch.corners.push_back(i);
        const int vertices = patch.inside.size() + outline.size();
        const int edges = (4 * chosen.size() + outline.size()) / 2;
        const bool disc = vertices - edges + (int)chosen.size() == 1;
        if (!disc || patch.corners.empty()) return false;
        for (int vertex : patch.inside) {
            if (border[vertex]) return false;
            patch.irregular += irregular(vertex);
        }
        const int first = patch.corners[0];
        std::rotate(outline.begin(), outline.begin() + first, outline.end());
        for (int& corner : patch.corners) corner -= first;
        patch.outline = outline;
        patch.quads = chosen;
        return true;
    }

    // Every vertex inside goes towards the middle of those beside it, on the shape.
    void ease(Places& places, const std::vector<Quad>& quads, int outline) const {
        constexpr int kRounds = 4;
        constexpr double kStays = .4;
        const int count = places.size();
        std::vector<Numbers> near(count);
        for (const Quad& quad : quads) {
            for (int k = 0; k < 4; k++) {
                for (int other : {quad[(k + 1) & 3], quad[(k + 3) & 3]}) {
                    Numbers& own = near[quad[k]];
                    if (std::find(own.begin(), own.end(), other) == own.end()) own.push_back(other);
                }
            }
        }
        for (int round = 0; round < kRounds; round++) {
            Places normals(count, Vector{0, 0, 0}), moved = places;
            for (const Quad& quad : quads) {
                Vector across =
                    cross(places[quad[2]] - places[quad[0]], places[quad[3]] - places[quad[1]]);
                for (int vertex : quad) normals[vertex] = normals[vertex] + across;
            }
            for (int i = outline; i < count; i++) {
                Vector sum{0, 0, 0}, at, normal;
                for (int other : near[i]) sum = sum + places[other];
                Vector to = kStays * places[i] + (.6 / near[i].size()) * sum;
                onSurface(to, at, normal);
                moved[i] = dot(normal, normals[i]) > 0 ? at : to;
            }
            places = moved;
        }
    }

    // How far the quads are from the shape at the worst place but for a twentieth of them, and how
    // much one looks another way than the shape there.
    double distance(const Places& places, const std::vector<Quad>& quads, const PatchShape& shape,
                    double& turned) const {
        constexpr double kShare = .95;
        std::vector<double> distances;
        turned = 1e300;
        for (size_t i = 0; i < quads.size(); i++) {
            const Quad& quad = quads[i];
            Vector tried[5];
            tried[0] =
                .25 * (places[quad[0]] + places[quad[1]] + places[quad[2]] + places[quad[3]]);
            for (int k = 0; k < 4; k++)
                tried[k + 1] = .5 * (places[quad[k]] + places[quad[(k + 1) & 3]]);
            for (Vector place : tried) {
                Vector at, normal;
                onSurface(place, at, normal);
                distances.push_back(length(at - place));
                turned = std::min(turned, dot(normal, shape.normals[i]));
            }
        }
        std::sort(distances.begin(), distances.end());
        const double rank = kShare * (distances.size() - 1);
        const size_t below = rank;
        if (below + 1 >= distances.size()) return distances[below];
        return distances[below] + (rank - below) * (distances[below + 1] - distances[below]);
    }

    // The best way to weave a patch again with fewer irregular vertices.
    bool weave(const QuadPatch& patch, WovenPatch& best) const {
        // For so many corners, the fewest irregular vertices there can be.
        static constexpr int kFewest[7] = {0, 0, 2, 1, 0, 1, 2};
        constexpr size_t kTried = 2;
        const int corners = patch.corners.size(), outline = patch.outline.size();
        if (corners < 2 || corners > 6 || patch.irregular <= kFewest[corners]) return false;
        const Numbers sides = patch.sides();
        std::vector<Filling> fillings;
        for (const Filling& filling : fillingsOf(sides))
            if (filling.irregular < patch.irregular) fillings.push_back(filling);
        if (fillings.empty()) return false;
        Places places;
        std::vector<Quad> before;
        ownTerms(patch, places, before);
        const auto flat = flattened(places, outline, before, places.size());
        const PatchShape shape(places, before);
        const auto ranked = ranks(fillings, flat, sides);
        bool found = false;
        double slant = 1e300;
        for (size_t i = 0; i < ranked.size() && i < kTried; i++) {
            const Filling& filling = fillings[ranked[i].second];
            const Weaver weaver(sides, filling);
            if (hasTwice(patch.outline, weaver.quads)) continue;
            Places at = drawn(places, outline, before, flat, weaver);
            const PatchShape now(at, weaver.quads);
            if (now.slant >= slant || worse(now, shape)) continue;
            if (!stays(at, weaver.quads, now, places, before, shape)) continue;
            best = {patch, weaver.quads, at, patch.irregular - filling.irregular};
            slant = now.slant;
            found = true;
        }
        return found;
    }

    // The fillings whose cut is about as long as the way it takes and whose stars are even, first.
    static std::vector<std::pair<double, int>> ranks(const std::vector<Filling>& fillings,
                                                     const std::vector<Flat>& flat,
                                                     const Numbers& sides) {
        int outline = 0;
        Numbers starts;
        for (int side : sides) {
            starts.push_back(outline);
            outline += side;
        }
        double edge = 0;
        for (int i = 0; i < outline; i++) {
            const Flat a = flat[i], b = flat[(i + 1) % outline];
            edge += std::hypot(b.x - a.x, b.y - a.y);
        }
        edge /= outline;
        std::vector<std::pair<double, int>> ranked;
        for (size_t i = 0; i < fillings.size(); i++) {
            const Filling& filling = fillings[i];
            double rank = 0;
            if (filling.isCut()) {
                const Flat a = flat[starts[filling.one] + filling.alongOne];
                const Flat b = flat[(starts[filling.other] + filling.alongOther) % outline];
                Numbers spokes = filling.inner;
                spokes.insert(spokes.end(), filling.outer.begin(), filling.outer.end());
                double mean = 0, spread = 0;
                for (int spoke : spokes) mean += spoke;
                mean /= spokes.size();
                for (int spoke : spokes) spread += (spoke - mean) * (spoke - mean);
                const double way = std::max(std::hypot(a.x - b.x, a.y - b.y), 1e-9);
                rank = std::fabs(std::log(filling.cut * edge / way)) +
                       .3 * std::sqrt(spread / spokes.size()) / mean;
            }
            ranked.push_back({rank, (int)i});
        }
        std::sort(ranked.begin(), ranked.end());
        return ranked;
    }

    bool best(int vertex, WovenPatch& found) {
        double most = 0;
        std::set<Numbers> tried;
        visitPatches(vertex, [&](const QuadPatch& patch) {
            if (refused.count(patch.quads) || !tried.insert(patch.quads).second) return false;
            WovenPatch woven;
            if (!weave(patch, woven)) {
                refused.insert(patch.quads);
                return false;
            }
            double worth = woven.gain / std::pow((double)patch.quads.size(), .3);
            if (worth > most) {
                most = worth;
                found = woven;
            }
            return patch.quads.size() > large;
        });
        return most > 0;
    }
};

}  // namespace
