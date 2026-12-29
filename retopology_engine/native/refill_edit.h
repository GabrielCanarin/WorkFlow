// An edit put into the mesh, on both sides or not at all.
#pragma once
#include <atomic>
#include <set>
#include <vector>

#include "crossing_pairs.h"
#include "refill_weave.h"

namespace {

class Editing {
  public:
    Editing(RefillMesh& mesh, const Surroundings& around, const Edit& edit)
        : mesh_(mesh), around_(around), edit_(edit), before_(mesh.points) {}

    // False, and the mesh as it was, when the twin does not fit on its side or a wall would come
    // through another.
    bool apply() {
        const Patch& patch = edit_.patch;
        gone_ = patch.quads;
        names_ = withAdded(patch.outline, false);
        for (size_t i = 0; i < patch.outline.size(); i++)
            if (mesh_.movable(patch.outline[i])) mesh_.points[patch.outline[i]] = edit_.outline[i];
        for (const Quad& quad : edit_.quads)
            quads_.push_back({names_[quad[0]], names_[quad[1]], names_[quad[2]], names_[quad[3]]});
        if ((edit_.onBothSides && !layTwin()) || crossesMore()) {
            mesh_.points = before_;
            return false;
        }
        nameVertices();
        for (int quad : gone_) mesh_.remove(quad);
        for (const Quad& quad : quads_) mesh_.add(quad);
        return true;
    }

  private:
    // Less than this as a sine is a fold, for a new quad and for one beside it.
    static constexpr double kNewFold = .15, kFoldBeside = .1;
    static constexpr double kReach = 1.2, kNearShape = .5;

    Numbers withAdded(Numbers outline, bool flipped) {
        for (Vector place : edit_.added) {
            outline.push_back(mesh_.points.size());
            mesh_.points.push_back(flipped ? around_.flipped(place) : place);
        }
        return outline;
    }

    bool layTwin() {
        const Numbers& outline = edit_.patch.outline;
        Numbers mates;
        for (int vertex : outline) mates.push_back(mesh_.mates[vertex]);
        twinNames_ = withAdded(mates, true);
        for (size_t i = 0; i < outline.size(); i++) {
            const int own = outline[i], mate = mates[i];
            if (!mesh_.movable(own) || !mesh_.movable(mate)) continue;
            const Vector move = around_.flipped(edit_.outline[i]) - around_.flipped(before_[own]);
            mesh_.points[mate] = mesh_.points[mate] + move;
        }
        std::vector<Quad> twins;
        for (const Quad& quad : edit_.quads)
            twins.push_back({twinNames_[quad[3]], twinNames_[quad[2]], twinNames_[quad[1]],
                             twinNames_[quad[0]]});
        for (int quad : edit_.patch.quads) gone_.push_back(mesh_.twin(quad));
        putOnShape(twins);
        const bool fits = lieOnShape(twins) && !isDoubled() && !foldsBeside();
        quads_.insert(quads_.end(), twins.begin(), twins.end());
        return fits;
    }

    // The new vertices of the twin.
    void putOnShape(const std::vector<Quad>& twins) {
        Places normals(mesh_.points.size(), Vector{0, 0, 0});
        for (const Quad& quad : twins) {
            const Vector across = acrossQuad(mesh_.points, quad);
            for (int vertex : quad) normals[vertex] = normals[vertex] + across;
        }
        for (size_t i = edit_.patch.outline.size(); i < twinNames_.size(); i++) {
            Vector on, &place = mesh_.points[twinNames_[i]];
            const Vector facing = direction(normals[twinNames_[i]]);
            if (around_.shape.find(place, facing, kReach * around_.quadSize, on) >= 0) place = on;
        }
    }

    bool lieOnShape(const std::vector<Quad>& twins) const {
        for (const Quad& quad : twins) {
            if (folds(mesh_.points, quad, kNewFold)) return false;
            const Vector normal = direction(acrossQuad(mesh_.points, quad));
            Vector on;
            if (around_.shape.find(middleOf(mesh_.points, quad), normal,
                                   kNearShape * around_.quadSize, on) < 0)
                return false;
        }
        return true;
    }

    static bool folds(const Places& points, const Quad& quad, double least) {
        const Vector normal = direction(acrossQuad(points, quad));
        for (int k = 0; k < 4; k++) {
            const Vector ahead = direction(points[quad[(k + 1) % 4]] - points[quad[k]]);
            const Vector behind = direction(points[quad[(k + 3) % 4]] - points[quad[k]]);
            if (dot(cross(ahead, behind), normal) < least) return true;
        }
        return false;
    }

    // An edge right across the patch may be there outside, on the other side.
    bool isDoubled() const {
        const int rim = edit_.patch.outline.size();
        for (const Quad& quad : edit_.quads) {
            for (int k = 0; k < 4; k++) {
                const int from = quad[k], to = quad[(k + 1) % 4];
                if (from >= rim || to >= rim) continue;
                const int apart = (to - from + rim) % rim;
                if (apart == 1 || apart == rim - 1) continue;
                for (int other : mesh_.around[twinNames_[from]])
                    if (hasEdge(mesh_.quads[other], twinNames_[from], twinNames_[to])) return true;
            }
        }
        return false;
    }

    bool foldsBeside() const {
        const std::set<int> gone(gone_.begin(), gone_.end());
        for (size_t i = 0; i < edit_.patch.outline.size(); i++)
            for (int quad : mesh_.around[twinNames_[i]])
                if (!gone.count(quad) && folds(mesh_.points, mesh_.quads[quad], kFoldBeside) &&
                    !folds(before_, mesh_.quads[quad], kFoldBeside))
                    return true;
        return false;
    }

    // Whether more walls go through each other round the edit than before.
    bool crossesMore() const {
        std::set<int> beside;
        for (int quad : gone_)
            for (int vertex : mesh_.quads[quad])
                beside.insert(mesh_.around[vertex].begin(), mesh_.around[vertex].end());
        const std::set<int> gone(gone_.begin(), gone_.end());
        std::vector<Quad> was, now;
        for (int quad : beside) {
            was.push_back(mesh_.quads[quad]);
            if (!gone.count(quad)) now.push_back(mesh_.quads[quad]);
        }
        now.insert(now.end(), quads_.begin(), quads_.end());
        const int crossings = countCrossings(mesh_.points, now, beside);
        return crossings && crossings > countCrossings(before_, was, beside);
    }

    struct Bounds {
        Vector low, high;

        Bounds() : low{1e300, 1e300, 1e300}, high{-1e300, -1e300, -1e300} {}
        Bounds(const Places& points, const Quad& quad) : Bounds() {
            for (int vertex : quad) add(points[vertex]);
        }
        void add(Vector p) {
            low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
            high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
        }
        bool apart(const Bounds& other) const {
            return other.low.x > high.x || other.high.x < low.x || other.low.y > high.y ||
                   other.high.y < low.y || other.low.z > high.z || other.high.z < low.z;
        }
    };

    // Pairs of quads that go through each other: two of these, or one of these and one of the mesh
    // that is not left out.
    int countCrossings(const Places& points, const std::vector<Quad>& some,
                       const std::set<int>& leftOut) const {
        std::vector<Bounds> bounds;
        Bounds all;
        for (const Quad& quad : some) {
            bounds.emplace_back(points, quad);
            all.add(bounds.back().low);
            all.add(bounds.back().high);
        }
        int count = 0;
        for (size_t i = 0; i < mesh_.quads.size(); i++) {
            if (!mesh_.alive[i] || leftOut.count(i)) continue;
            const Bounds own(points, mesh_.quads[i]);
            if (all.apart(own)) continue;
            for (size_t k = 0; k < some.size(); k++)
                count += !bounds[k].apart(own) && goThrough(points, some[k], mesh_.quads[i]);
        }
        for (size_t i = 0; i < some.size(); i++)
            for (size_t k = 0; k < i; k++)
                count += !bounds[i].apart(bounds[k]) && goThrough(points, some[i], some[k]);
        return count;
    }

    static bool goThrough(const Places& points, const Quad& one, const Quad& other) {
        for (int i = 0; i < 2; i++) {
            for (int k = 0; k < 2; k++) {
                const int a[3] = {one[0], one[1 + i], one[2 + i]};
                const int b[3] = {other[0], other[1 + k], other[2 + k]};
                if (sharesVertex(a, b)) continue;
                const Vector ofA[3] = {points[a[0]], points[a[1]], points[a[2]]};
                const Vector ofB[3] = {points[b[0]], points[b[1]], points[b[2]]};
                if (crossing(ofA, ofB)) return true;
            }
        }
        return false;
    }

    // What the mesh knows of its vertices, for the new ones.
    void nameVertices() {
        const size_t count = mesh_.points.size(), rim = edit_.patch.outline.size();
        mesh_.around.resize(count);
        mesh_.rim.resize(count, 0);
        mesh_.held.resize(count, 0);
        mesh_.mates.resize(count, -1);
        for (const auto& [from, to] : edit_.guideEdges) {
            mesh_.guideEdges.insert(edgeKey(names_[from], names_[to]));
            if (edit_.onBothSides)
                mesh_.guideEdges.insert(edgeKey(twinNames_[from], twinNames_[to]));
        }
        for (size_t i = rim; i < names_.size(); i++) {
            if (edit_.onBothSides) {
                mesh_.mates[names_[i]] = twinNames_[i];
                mesh_.mates[twinNames_[i]] = names_[i];
            } else if (edit_.mates.size()) {
                mesh_.mates[names_[i]] = names_[edit_.mates[i]];
            }
        }
        for (int vertex : edit_.held) {
            mesh_.held[names_[vertex]] = 1;
            if (edit_.onBothSides) mesh_.held[twinNames_[vertex]] = 1;
        }
    }

    RefillMesh& mesh_;
    const Surroundings& around_;
    const Edit& edit_;
    const Places before_;
    // The quads that go, and those that come.
    Numbers gone_;
    std::vector<Quad> quads_;
    // The vertices of the edit as the mesh names them, on its own side and on the other.
    Numbers names_, twinNames_;
};

// How many quads lie in a row that comes round to their own other side: a spiral.
[[maybe_unused]] int countSpirals(const RefillMesh& mesh, int threads) {
    constexpr int kChunk = 1024, kLongest = 170;
    const int count = mesh.quads.size();
    Numbers onward(4 * (size_t)count, -1);
    auto next = [](int side) { return side / 4 * 4 + (side + 1) % 4; };
    shareOutInChunks(count, kChunk, threads, [&](int i) {
        if (!mesh.alive[i]) return;
        for (int k = 0; k < 4; k++) {
            const int end = mesh.quads[i][(k + 1) % 4], after = mesh.quads[i][(k + 2) % 4];
            if (mesh.valence(end) != 4 || mesh.rim[end]) continue;
            for (int other : mesh.around[end])
                for (int m = 0; m < 4; m++)
                    if (mesh.quads[other][m] == after && mesh.quads[other][(m + 1) % 4] == end)
                        onward[4 * i + k] = next(4 * other + m);
        }
    });
    // From one side of the quad on to its other side, which runs the other way.
    auto comesRound = [&](int first) {
        const Quad& quad = mesh.quads[first / 4];
        const int from = quad[(first + 3) % 4], to = quad[(first + 2) % 4];
        int side = first;
        for (int step = 0; step < kLongest; step++) {
            side = onward[side];
            if (side < 0 || side == first) return false;
            if (mesh.quads[side / 4][side % 4] == from &&
                mesh.quads[side / 4][(side + 1) % 4] == to)
                return true;
        }
        return false;
    };
    std::atomic<int> spirals(0);
    shareOutInChunks(count, kChunk, threads, [&](int i) {
        if (!mesh.alive[i]) return;
        for (int side = 4 * i; side < 4 * i + 4; side++) {
            if (!comesRound(side)) continue;
            spirals++;
            return;
        }
    });
    return spirals;
}

}  // namespace
