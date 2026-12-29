// The patches round an irregular vertex that are worth another filling, the most promising first.
#pragma once
#include <cmath>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "refill_mesh.h"

namespace {

struct Promise {
    // The quads of the patch as one number.
    std::uint64_t name;
    // The least comes first, below `kMoves` when irregular vertices can go away and not only move.
    double rank;
    Patch patch;
};

// A patch that no other filling can make better.
constexpr double kHopeless = 1e9;
constexpr double kMoves = -1.0001;

[[maybe_unused]] std::uint64_t nameOf(const Numbers& quads) {
    std::uint64_t name = 1469598103934665603ull;
    for (int quad : quads) {
        name ^= quad;
        name *= 1099511628211ull;
        name ^= name >> 29;
    }
    return name;
}

class PatchSearch {
  public:
    struct Reach {
        // How many edges away other irregular vertices are looked for, and the most quads.
        int edges, quads;
        bool far;
    };

    PatchSearch(const RefillMesh& mesh, double quadSize, bool mirrored, Reach reach, Marks& marks)
        : mesh_(mesh), size_(quadSize), mirrored_(mirrored), reach_(reach), marks_(marks) {}

    std::vector<Promise> round(int vertex) {
        const Numbers near = irregularNear(vertex);
        std::vector<Patch> growing;
        for (const Numbers& group : reach_.far ? clusters(vertex, near) : groups(vertex, near)) {
            Numbers quads;
            for (int member : group)
                for (int step = member; step >= 0; step = from_[step]) addAround(step, quads);
            Patch patch;
            if (!patch.enclose(mesh_, marks_, quads, reach_.quads)) continue;
            see(patch);
            if (group.size() <= kFewVertices || reach_.far) growing.push_back(std::move(patch));
        }
        for (size_t i = 0; i < growing.size() && i < kMostGrown; i++) grow(growing, i);
        return std::move(found_);
    }

  private:
    static constexpr size_t kNearest = 9, kNearestWhenFar = 18;
    static constexpr size_t kFewVertices = 3, kMostGrown = 30, kGrownAgain = 8, kMostGrowing = 60;

    // By edges, the nearest first, with the way back to the start in `from_`.
    Numbers irregularNear(int start) {
        const size_t most = reach_.far ? kNearestWhenFar : kNearest;
        Numbers near;
        std::unordered_map<int, int> away{{start, 0}};
        std::queue<int> waiting({start});
        from_ = {{start, -1}};
        while (!waiting.empty()) {
            const int vertex = waiting.front();
            waiting.pop();
            if (vertex != start && mesh_.irregular(vertex)) {
                near.push_back(vertex);
                if (near.size() >= most) break;
            }
            if (away[vertex] >= reach_.edges || mesh_.rim[vertex]) continue;
            for (int number : mesh_.around[vertex]) {
                const Quad& quad = mesh_.quads[number];
                const int own = std::find(quad.begin(), quad.end(), vertex) - quad.begin();
                for (int other : {quad[(own + 1) % 4], quad[(own + 3) % 4]}) {
                    if (!from_.emplace(other, vertex).second) continue;
                    away[other] = away[vertex] + 1;
                    waiting.push(other);
                }
            }
        }
        return near;
    }

    // The vertex with one, two or three of those near it, and with ever more of them.
    static std::vector<Numbers> groups(int vertex, const Numbers& near) {
        const int count = near.size();
        std::vector<Numbers> groups{{vertex}};
        for (int a = 0; a < count; a++) groups.push_back({vertex, near[a]});
        for (int a = 0; a < std::min(count, 7); a++)
            for (int b = a + 1; b < std::min(count, 7); b++)
                groups.push_back({vertex, near[a], near[b]});
        for (int a = 0; a < std::min(count, 5); a++)
            for (int b = a + 1; b < std::min(count, 6); b++)
                for (int c = b + 1; c < std::min(count, 6); c++)
                    groups.push_back({vertex, near[a], near[b], near[c]});
        for (int most = 5; most <= count; most++) {
            Numbers group{vertex};
            group.insert(group.end(), near.begin(), near.begin() + most);
            groups.push_back(group);
        }
        return groups;
    }

    // Irregular vertices that lie together go together: the first cluster alone, with another one
    // and with two others.
    std::vector<Numbers> clusters(int vertex, const Numbers& near) const {
        constexpr double kTogether = 3;
        constexpr size_t kMostSecond = 8;
        Numbers all{vertex};
        all.insert(all.end(), near.begin(), near.end());
        std::vector<char> taken(all.size(), 0);
        std::vector<Numbers> clusters;
        for (size_t first = 0; first < all.size(); first++) {
            if (taken[first]) continue;
            taken[first] = 1;
            Numbers cluster{all[first]};
            for (size_t next = 0; next < cluster.size(); next++) {
                const Vector place = mesh_.points[cluster[next]];
                for (size_t i = 0; i < all.size(); i++) {
                    if (taken[i] || length(place - mesh_.points[all[i]]) >= kTogether * size_)
                        continue;
                    taken[i] = 1;
                    cluster.push_back(all[i]);
                }
            }
            clusters.push_back(cluster);
        }
        auto joined = [](Numbers one, const Numbers& other) {
            one.insert(one.end(), other.begin(), other.end());
            return one;
        };
        std::vector<Numbers> groups{clusters[0]};
        for (size_t a = 1; a < clusters.size(); a++) {
            groups.push_back(joined(clusters[0], clusters[a]));
            const Numbers two = groups.back();
            for (size_t b = a + 1; b < clusters.size() && b < kMostSecond; b++)
                groups.push_back(joined(two, clusters[b]));
        }
        return groups;
    }

    void addAround(int vertex, Numbers& quads) const {
        quads.insert(quads.end(), mesh_.around[vertex].begin(), mesh_.around[vertex].end());
    }

    // A row of quads more on one side, on two opposite sides, or all round.
    void grow(std::vector<Patch>& growing, size_t number) {
        const Patch patch = growing[number];
        const int sides = patch.corners.size();
        for (int side = 0; side < sides; side++) {
            for (bool both : {false, true}) {
                Numbers quads = patch.quads;
                if (!addRow(patch, side, quads)) continue;
                if (both && !addRow(patch, (side + sides / 2) % sides, quads)) continue;
                Patch wider;
                if (!wider.enclose(mesh_, marks_, quads, reach_.quads)) continue;
                see(wider);
                if (number < kGrownAgain && !both && growing.size() < kMostGrowing)
                    growing.push_back(std::move(wider));
            }
        }
        Numbers quads = patch.quads;
        for (int vertex : patch.outline)
            if (!mesh_.rim[vertex]) addAround(vertex, quads);
        Patch wider;
        if (wider.enclose(mesh_, marks_, quads, reach_.quads)) see(wider);
    }

    // False when the side lies on a guide or on an open border.
    bool addRow(const Patch& patch, int side, Numbers& quads) const {
        const int first = patch.corners[side], around = patch.outline.size();
        for (int i = 0; i < patch.lengths[side]; i++) {
            const int from = patch.outline[first + i];
            const int to = patch.outline[(first + i + 1) % around];
            if (mesh_.guideEdges.count(edgeKey(from, to))) return false;
            bool any = false;
            for (int quad : mesh_.around[from]) {
                if (!hasSide(mesh_.quads[quad], to, from)) continue;
                quads.push_back(quad);
                any = true;
            }
            if (!any) return false;
        }
        return true;
    }

    // The patch, and with its twin when the two lie together.
    void see(const Patch& patch) {
        note(patch);
        if (!mirrored_) return;
        Numbers quads = patch.quads;
        size_t within = 0;
        for (int quad : patch.quads) {
            const int twin = mesh_.twin(quad);
            if (twin < 0) return;
            quads.push_back(twin);
            within += std::binary_search(patch.quads.begin(), patch.quads.end(), twin);
        }
        if (within == patch.quads.size()) return;
        bool together = within > 0;
        for (int vertex : patch.outline) together |= mesh_.mates[vertex] == vertex;
        Patch both;
        if (together && both.enclose(mesh_, marks_, quads, reach_.quads * 3 / 2)) note(both);
    }

    void note(const Patch& patch) {
        const std::uint64_t name = nameOf(patch.quads);
        if (!seen_.insert(name).second) return;
        const Numbers& lengths = patch.lengths;
        const int sides = lengths.size();
        const bool star = sides == 3 || sides == 5;
        const bool grid = sides == 4 && lengths[0] == lengths[2] && lengths[1] == lengths[3];
        // The fewest irregular vertices that a patch with these sides can have.
        const int spare = patch.irregular - (grid ? 0 : star ? 1 : 2);
        if (spare < 0 || (spare == 0 && star)) {
            found_.push_back({name, kHopeless, Patch()});
            return;
        }
        const double size = patch.quads.size();
        const double rank = spare > 0 ? spare * 10 / std::pow(size, .35) : 1 / std::pow(size, .3);
        found_.push_back({name, -rank, patch});
    }

    const RefillMesh& mesh_;
    const double size_;
    const bool mirrored_;
    const Reach reach_;
    Marks& marks_;
    std::unordered_map<int, int> from_;
    std::unordered_set<std::uint64_t> seen_;
    std::vector<Promise> found_;
};

}  // namespace
