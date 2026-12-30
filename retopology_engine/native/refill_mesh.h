// The mesh that the refill edits: quads are taken away and others laid in their place, on both
// sides at once.
#pragma once
#include <algorithm>
#include <cstdint>
#include <set>
#include <unordered_set>
#include <utility>
#include <vector>

#include "facing_tree.h"
#include "quad_fillings.h"

namespace {

using Places = std::vector<Vector>;

// An edge, whichever way it runs.
inline std::uint64_t edgeKey(int a, int b) {
    return ((std::uint64_t)std::min(a, b) << 32) | (std::uint32_t)std::max(a, b);
}

inline bool hasSide(const Quad& quad, int from, int to) {
    for (int k = 0; k < 4; k++)
        if (quad[k] == from && quad[(k + 1) % 4] == to) return true;
    return false;
}

inline bool hasEdge(const Quad& quad, int one, int other) {
    return hasSide(quad, one, other) || hasSide(quad, other, one);
}

inline Vector middleOf(const Places& points, const Quad& quad) {
    return .25 * (points[quad[0]] + points[quad[1]] + points[quad[2]] + points[quad[3]]);
}

// Square to a quad, as long as twice its area.
inline Vector acrossQuad(const Places& points, const Quad& quad) {
    return cross(points[quad[2]] - points[quad[0]], points[quad[3]] - points[quad[1]]);
}

struct RefillMesh {
    Places points;
    std::vector<Quad> quads;
    // A quad that was taken away keeps its number.
    std::vector<char> alive;
    // The quads round each vertex.
    std::vector<Numbers> around;
    Numbers mates;
    // On an open border, and on a guide or the seam.
    std::vector<char> rim, held;
    std::unordered_set<std::uint64_t> guideEdges;

    int valence(int vertex) const { return around[vertex].size(); }
    bool irregular(int vertex) const {
        return !rim[vertex] && valence(vertex) != 4 && valence(vertex) != 0;
    }
    bool movable(int vertex) const {
        return !rim[vertex] && !held[vertex] && mates[vertex] != vertex;
    }

    // The quad on the other side, or -1.
    int twin(int quad) const {
        int corners[4];
        for (int k = 0; k < 4; k++) {
            corners[k] = mates[quads[quad][k]];
            if (corners[k] < 0) return -1;
        }
        for (int other : around[corners[0]]) {
            int shared = 0;
            for (int corner : corners)
                for (int vertex : quads[other]) shared += vertex == corner;
            if (shared == 4) return other;
        }
        return -1;
    }

    void add(const Quad& quad) {
        for (int vertex : quad) around[vertex].push_back(quads.size());
        quads.push_back(quad);
        alive.push_back(1);
    }

    void remove(int quad) {
        alive[quad] = 0;
        for (int vertex : quads[quad]) {
            Numbers& beside = around[vertex];
            beside.erase(std::find(beside.begin(), beside.end(), quad));
        }
    }
};

// Which quads and vertices are looked at now. Kept from one patch to the next, one for each thread.
class Marks {
  public:
    void begin(const RefillMesh& mesh) {
        quads_.resize(mesh.quads.size(), 0);
        vertices_.resize(mesh.points.size(), 0);
        following.resize(mesh.points.size(), 0);
        turn_++;
    }
    void begin(const RefillMesh& mesh, const Numbers& quads) {
        begin(mesh);
        for (int quad : quads) markQuad(quad);
    }
    // False when it is marked already.
    bool markQuad(int quad) { return std::exchange(quads_[quad], turn_) != turn_; }
    bool markVertex(int vertex) { return std::exchange(vertices_[vertex], turn_) != turn_; }
    bool hasQuad(int quad) const { return quads_[quad] == turn_; }
    bool hasVertex(int vertex) const { return vertices_[vertex] == turn_; }

    // The vertex after each one of an outline.
    Numbers following;

  private:
    Numbers quads_, vertices_;
    int turn_ = 0;
};

// Whether a marked quad lies across the side of this quad that runs from one vertex to another.
inline bool goesOn(const RefillMesh& mesh, const Marks& marks, int quad, int from, int to) {
    for (int other : mesh.around[from])
        if (other != quad && marks.hasQuad(other) && hasSide(mesh.quads[other], to, from))
            return true;
    return false;
}

inline void sortOnce(Numbers& numbers) {
    std::sort(numbers.begin(), numbers.end());
    numbers.erase(std::unique(numbers.begin(), numbers.end()), numbers.end());
}

// A disc of quads whose outline has two to six corners. The outline starts at the first one.
struct Patch {
    Numbers quads, outline, inside;
    // The places of the corners in the outline and how many edges each side has.
    Numbers corners, lengths;
    int irregular = 0;

    // Fills the notches of these quads until they are such a disc, or gives up.
    bool enclose(const RefillMesh& mesh, Marks& marks, Numbers chosen, int most) {
        sortOnce(chosen);
        while ((int)chosen.size() <= most) {
            if (!findOutline(mesh, marks, chosen)) return false;
            Numbers uses, notches;
            for (int vertex : outline) {
                int use = 0;
                for (int quad : mesh.around[vertex]) use += marks.hasQuad(quad);
                uses.push_back(use);
                if (use <= 2) continue;
                if (mesh.rim[vertex]) return false;
                for (int quad : mesh.around[vertex])
                    if (!marks.hasQuad(quad)) notches.push_back(quad);
            }
            if (std::none_of(uses.begin(), uses.end(), [](int use) { return use > 2; })) {
                quads = std::move(chosen);
                return isDisc(mesh, marks, uses, kMostCorners);
            }
            chosen.insert(chosen.end(), notches.begin(), notches.end());
            sortOnce(chosen);
        }
        return false;
    }

    // Adds quads until the sides are straight rows: no irregular vertex is left on the outline. The
    // outline starts at the lowest corner, so that the same area gives the same one.
    bool encloseStraight(const RefillMesh& mesh, Marks& marks, Numbers chosen, int most) {
        sortOnce(chosen);
        while (true) {
            marks.begin(mesh, chosen);
            Numbers added;
            for (int quad : chosen) {
                for (int vertex : mesh.quads[quad]) {
                    if (!marks.markVertex(vertex)) continue;
                    if (mesh.rim[vertex]) return false;
                    if (isStraightAt(mesh, marks, vertex)) continue;
                    for (int beside : mesh.around[vertex])
                        if (!marks.hasQuad(beside)) added.push_back(beside);
                }
            }
            if (added.empty()) break;
            chosen.insert(chosen.end(), added.begin(), added.end());
            sortOnce(chosen);
            if ((int)chosen.size() > most) return false;
        }
        if (!findOutline(mesh, marks, chosen)) return false;
        Numbers uses;
        for (int vertex : outline)
            uses.push_back(std::count_if(mesh.around[vertex].begin(), mesh.around[vertex].end(),
                                         [&](int quad) { return marks.hasQuad(quad); }));
        quads = std::move(chosen);
        if (!isDisc(mesh, marks, uses, outline.size())) return false;
        startAtLowest(mesh.points);
        return true;
    }

  private:
    static constexpr int kMostCorners = 6;

    // All its quads are marked, or one of four, or two of four that share an edge.
    static bool isStraightAt(const RefillMesh& mesh, const Marks& marks, int vertex) {
        const Numbers& around = mesh.around[vertex];
        Numbers own;
        for (int quad : around)
            if (marks.hasQuad(quad)) own.push_back(quad);
        if (own.size() == around.size()) return true;
        if (around.size() != 4 || own.size() == 3) return false;
        if (own.size() == 1) return true;
        int shared = 0;
        for (int one : mesh.quads[own[0]])
            for (int other : mesh.quads[own[1]]) shared += one == other;
        return shared > 1;
    }

    void startAtLowest(const Places& points) {
        auto isLower = [&](int one, int other) {
            const Vector a = points[outline[one]], b = points[outline[other]];
            return a.x != b.x ? a.x < b.x : a.y != b.y ? a.y < b.y : a.z < b.z;
        };
        const int first =
            std::min_element(corners.begin(), corners.end(), isLower) - corners.begin();
        const int place = corners[first], around = outline.size();
        std::rotate(outline.begin(), outline.begin() + place, outline.end());
        std::rotate(corners.begin(), corners.begin() + first, corners.end());
        std::rotate(lengths.begin(), lengths.begin() + first, lengths.end());
        for (int& corner : corners) corner = (corner - place + around) % around;
    }

    // One ring of vertices, the way the quads turn.
    bool findOutline(const RefillMesh& mesh, Marks& marks, const Numbers& chosen) {
        marks.begin(mesh, chosen);
        int edges = 0, first = -1;
        for (int quad : chosen) {
            for (int k = 0; k < 4; k++) {
                const int from = mesh.quads[quad][k], to = mesh.quads[quad][(k + 1) % 4];
                if (goesOn(mesh, marks, quad, from, to)) continue;
                if (!marks.markVertex(from)) return false;
                marks.following[from] = to;
                first = from;
                edges++;
            }
        }
        if (first < 0) return false;
        outline.clear();
        int vertex = first;
        do {
            outline.push_back(vertex);
            if (!marks.hasVertex(vertex)) return false;
            vertex = marks.following[vertex];
        } while (vertex != first && (int)outline.size() <= edges);
        return (int)outline.size() == edges;
    }

    bool isDisc(const RefillMesh& mesh, Marks& marks, const Numbers& uses, size_t most) {
        inside.clear();
        for (int quad : quads)
            for (int vertex : mesh.quads[quad])
                if (marks.markVertex(vertex)) inside.push_back(vertex);
        std::sort(inside.begin(), inside.end());
        const int around = outline.size(), vertices = inside.size() + around;
        const int edges = (4 * quads.size() + around) / 2;
        if (vertices - edges + (int)quads.size() != 1) return false;
        Numbers found;
        for (int i = 0; i < around; i++)
            if (uses[i] == 1) found.push_back(i);
        if (found.size() < 2 || found.size() > most) return false;
        irregular = 0;
        for (int vertex : inside) {
            if (mesh.rim[vertex]) return false;
            irregular += mesh.irregular(vertex);
        }
        const int first = found[0];
        std::rotate(outline.begin(), outline.begin() + first, outline.end());
        corners.clear();
        lengths.clear();
        for (int place : found) corners.push_back(place - first);
        for (size_t i = 0; i < corners.size(); i++)
            lengths.push_back((i + 1 < corners.size() ? corners[i + 1] : around) - corners[i]);
        return true;
    }
};

// How a patch lies to the other side.
enum class Sides {
    // Only a part of it has a twin, or it would touch its own twin.
    kMixed,
    kAlone,
    // Its twin is another patch: the same edit is made there.
    kTwo,
    // It is its own twin.
    kOwnTwin,
};

[[maybe_unused]] Sides sidesOf(const RefillMesh& mesh, const Patch& patch, bool mirrored) {
    if (!mirrored) return Sides::kAlone;
    const std::set<int> own(patch.quads.begin(), patch.quads.end());
    size_t twins = 0, within = 0;
    for (int quad : patch.quads) {
        const int twin = mesh.twin(quad);
        twins += twin >= 0;
        within += own.count(twin);
    }
    if (!twins) return Sides::kAlone;
    if (twins != patch.quads.size()) return Sides::kMixed;
    if (within == twins) return Sides::kOwnTwin;
    if (within) return Sides::kMixed;
    std::set<int> vertices(patch.inside.begin(), patch.inside.end());
    vertices.insert(patch.outline.begin(), patch.outline.end());
    for (int vertex : patch.inside)
        if (vertices.count(mesh.mates[vertex])) return Sides::kMixed;
    return Sides::kTwo;
}

}  // namespace
