// A mesh of quads that is changed bit by bit, and the parts of it that a change looks at.
#pragma once
#include <algorithm>
#include <climits>
#include <iterator>
#include <vector>

#include "quad_fillings.h"
#include "vector.h"

namespace {

using Places = std::vector<Vector>;

// Marks that are all taken off at once.
class Marks {
  public:
    void clear(size_t count) {
        if (marked.size() < count) marked.resize(count + count / 4, 0);
        now++;
    }
    // False when it was marked before.
    bool add(int i) {
        if (marked[i] == now) return false;
        marked[i] = now;
        return true;
    }
    bool has(int i) const { return marked[i] == now; }

  private:
    Numbers marked;
    int now = 0;
};

// What one thread writes on.
struct Desk {
    Marks quads, vertices;
    Numbers next;
};

// Some quads of the mesh with all of their vertices, in order.
struct Region {
    Numbers quads, vertices;
    Places points;

    // The place of a vertex in the region, below zero when it is not in it.
    int placeOf(int vertex) const {
        const auto place = std::lower_bound(vertices.begin(), vertices.end(), vertex);
        return place != vertices.end() && *place == vertex ? place - vertices.begin() : -1;
    }
};

// Quads with one closed outline. `used`: how many of them each vertex of the outline has.
struct Disc {
    Numbers quads, outline, used, inside;
};

class LineMesh {
  public:
    Places points;
    std::vector<Quad> quads;
    std::vector<char> alive;
    std::vector<Numbers> around;
    // The vertex on the other side, below zero for none.
    Numbers mates;
    std::vector<char> border;
    double mirror = 0;

    Vector mirrored(Vector place) const { return {-place.x + 2 * mirror, place.y, place.z}; }

    void add(const Quad& quad) {
        for (int vertex : quad) around[vertex].push_back(quads.size());
        quads.push_back(quad);
        alive.push_back(1);
    }

    void remove(int number) {
        alive[number] = 0;
        for (int vertex : quads[number]) {
            Numbers& own = around[vertex];
            own.erase(std::find(own.begin(), own.end(), number));
        }
    }

    int addVertex(Vector place) {
        points.push_back(place);
        around.emplace_back();
        mates.push_back(-1);
        border.push_back(0);
        return points.size() - 1;
    }

    // Only the quads that are there and the vertices they have.
    LineMesh tidied() const {
        LineMesh tidy;
        tidy.mirror = mirror;
        Numbers names(points.size(), -1);
        for (size_t i = 0; i < points.size(); i++)
            if (!around[i].empty()) names[i] = tidy.addVertex(points[i]);
        for (size_t i = 0; i < points.size(); i++) {
            if (names[i] < 0) continue;
            tidy.mates[names[i]] = mates[i] < 0 ? -1 : names[mates[i]];
            tidy.border[names[i]] = border[i];
        }
        for (size_t i = 0; i < quads.size(); i++) {
            if (!alive[i]) continue;
            Quad quad = quads[i];
            for (int& vertex : quad) vertex = names[vertex];
            tidy.add(quad);
        }
        return tidy;
    }

    Vector middleOf(int number) const {
        const Quad& quad = quads[number];
        return .25 * (points[quad[0]] + points[quad[1]] + points[quad[2]] + points[quad[3]]);
    }

    // The quads and so many rings round them.
    Region regionOf(const Numbers& chosen, int rings, Desk& desk) const {
        Region region;
        region.quads = chosen;
        desk.quads.clear(quads.size());
        desk.vertices.clear(points.size());
        for (int i : chosen) desk.quads.add(i);
        size_t from = 0;
        for (int ring = 0; ring <= rings; ring++) {
            const size_t to = region.quads.size();
            for (size_t i = from; i < to; i++) {
                for (int vertex : quads[region.quads[i]]) {
                    if (!desk.vertices.add(vertex)) continue;
                    region.vertices.push_back(vertex);
                    if (ring == rings) continue;
                    for (int other : around[vertex])
                        if (desk.quads.add(other)) region.quads.push_back(other);
                }
            }
            from = to;
        }
        std::sort(region.quads.begin(), region.quads.end());
        std::sort(region.vertices.begin(), region.vertices.end());
        for (int vertex : region.vertices) region.points.push_back(points[vertex]);
        return region;
    }

    // The chosen quads, and more where the outline has a notch. False when no disc of at most
    // `most` quads comes of it, or it touches the open border. `seen` gets all vertices that were
    // looked at.
    bool findDisc(Numbers chosen, int most, Disc& disc, Desk& desk, Numbers& seen) const {
        desk.quads.clear(quads.size());
        for (int i : chosen) desk.quads.add(i);
        const bool isDisc = closeNotches(chosen, most, disc, desk);
        for (int i : chosen) seen.insert(seen.end(), quads[i].begin(), quads[i].end());
        if (!isDisc) return false;
        std::sort(chosen.begin(), chosen.end());
        std::sort(disc.inside.begin(), disc.inside.end());
        disc.quads = chosen;
        return true;
    }

    // The same quads on the other side. False when one of them has none there.
    bool findTwins(const Numbers& chosen, Numbers& twins, Numbers& seen) const {
        twins.clear();
        for (int i : chosen)
            for (int vertex : quads[i])
                if (mates[vertex] < 0) return false;
        for (int i : chosen)
            for (int vertex : quads[i]) seen.push_back(mates[vertex]);
        for (int i : chosen) {
            const int twin = twinOf(quads[i]);
            if (twin < 0) return false;
            twins.push_back(twin);
        }
        std::sort(twins.begin(), twins.end());
        twins.erase(std::unique(twins.begin(), twins.end()), twins.end());
        return true;
    }

  private:
    enum class Outline { ring, pinched, none };

    int twinOf(const Quad& quad) const {
        Quad there;
        for (int k = 0; k < 4; k++) there[k] = mates[quad[k]];
        for (int i : around[there[0]]) {
            int shared = 0;
            for (int vertex : there) shared += std::count(quads[i].begin(), quads[i].end(), vertex);
            if (shared == 4) return i;
        }
        return -1;
    }

    // Takes in all quads round these vertices. False when they were there already.
    bool takeAround(const Numbers& vertices, Numbers& chosen, Desk& desk) const {
        bool any = false;
        for (int vertex : vertices) {
            for (int i : around[vertex]) {
                if (!desk.quads.add(i)) continue;
                chosen.push_back(i);
                any = true;
            }
        }
        return any;
    }

    bool touchesBorder(const Numbers& vertices) const {
        return std::any_of(vertices.begin(), vertices.end(), [&](int i) { return border[i]; });
    }

    bool closeNotches(Numbers& chosen, int most, Disc& disc, Desk& desk) const {
        Numbers open;
        while ((int)chosen.size() <= most) {
            const Outline outline = findOutline(chosen, desk, disc.outline, open);
            if (outline == Outline::none) return false;
            if (outline == Outline::pinched) {
                if (!takeAround(open, chosen, desk)) return false;
                continue;
            }
            disc.used.clear();
            open.clear();
            for (int vertex : disc.outline) {
                int count = 0;
                for (int i : around[vertex]) count += desk.quads.has(i);
                disc.used.push_back(count);
                if (count > 2) open.push_back(vertex);
            }
            if (open.empty()) return isWhole(chosen, disc, desk);
            if (touchesBorder(open)) return false;
            takeAround(open, chosen, desk);
        }
        return false;
    }

    // Without a hole, and with nothing of the open border inside. The outline is marked.
    bool isWhole(const Numbers& chosen, Disc& disc, Desk& desk) const {
        disc.inside.clear();
        for (int i : chosen)
            for (int vertex : quads[i])
                if (desk.vertices.add(vertex)) disc.inside.push_back(vertex);
        const int outline = disc.outline.size(), count = chosen.size();
        const int edges = (4 * count + outline) / 2;
        return (int)disc.inside.size() + outline - edges + count == 1 &&
               !touchesBorder(disc.inside);
    }

    // The ring of vertices round the marked quads. `pinches`: where it comes by twice.
    Outline findOutline(const Numbers& chosen, Desk& desk, Numbers& outline,
                        Numbers& pinches) const {
        desk.vertices.clear(points.size());
        if (desk.next.size() < points.size()) desk.next.resize(points.size() + points.size() / 4);
        outline.clear();
        pinches.clear();
        int edges = 0, first = INT_MAX;
        bool turned = false;
        for (int i : chosen) {
            for (int k = 0; k < 4; k++) {
                const int one = quads[i][k], other = quads[i][(k + 1) & 3];
                if (isInside(i, one, other, desk, turned)) continue;
                edges++;
                if (!desk.vertices.add(one)) {
                    pinches.push_back(one);
                    continue;
                }
                desk.next[one] = other;
                first = std::min(first, one);
            }
        }
        if (!pinches.empty()) return Outline::pinched;
        if (turned || !edges) return Outline::none;
        int vertex = first;
        do {
            outline.push_back(vertex);
            vertex = desk.next[vertex];
        } while (vertex != first && (int)outline.size() <= edges && desk.vertices.has(vertex));
        return vertex == first && (int)outline.size() == edges ? Outline::ring : Outline::none;
    }

    // Whether another marked quad has the edge too. `turned`: one has it the same way round.
    bool isInside(int number, int one, int other, const Desk& desk, bool& turned) const {
        bool inside = false;
        for (int i : around[one]) {
            if (i == number || !desk.quads.has(i)) continue;
            const Quad& quad = quads[i];
            for (int k = 0; k < 4; k++) {
                const int next = quad[(k + 1) & 3];
                inside |= quad[k] == other && next == one;
                turned |= quad[k] == one && next == other;
            }
        }
        return inside;
    }
};

}  // namespace
