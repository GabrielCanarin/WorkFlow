// Which areas there are round the irregular vertices.
#pragma once
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "parallel.h"
#include "refill_mesh.h"

namespace {

struct FoundArea {
    // The irregular vertex that it was found from, and the area that it grew out of, or -1.
    int seed, from;
    Patch patch;
};

class AreaFinder {
  public:
    AreaFinder(const RefillMesh& mesh, int most_quads) : mesh_(mesh), most_(most_quads) {}

    // From one vertex: round it, round it and one or more of those near it, and each of these with
    // a row more on one side.
    std::vector<FoundArea> from(int seed, Marks& marks) const {
        std::vector<FoundArea> found;
        for (const Numbers& group : groups(seed)) {
            Numbers quads;
            for (size_t i = 0; i < group.size(); i++) {
                if (i) addWay(seed, group[i], quads);
                const Numbers& around = mesh_.around[group[i]];
                quads.insert(quads.end(), around.begin(), around.end());
            }
            Patch patch;
            if (!patch.encloseStraight(mesh_, marks, quads, most_)) continue;
            if (patch.corners.size() < kFewestCorners) continue;
            const int number = found.size();
            found.push_back({seed, -1, patch});
            for (size_t side = 0; side < patch.corners.size(); side++) {
                Patch wider;
                if (widened(patch, side, marks, wider) && wider.corners.size() >= kFewestCorners)
                    found.push_back({seed, number, wider});
            }
        }
        return found;
    }

  private:
    static constexpr size_t kFewestCorners = 3;
    // How many rings of quads away others are looked for, and how many.
    static constexpr int kRings = 22;
    static constexpr size_t kMostNear = 7;

    const RefillMesh& mesh_;
    const int most_;

    std::vector<Numbers> groups(int seed) const {
        const Numbers near = irregularNear(seed);
        std::vector<Numbers> groups{{seed}};
        for (int other : near) groups.push_back({seed, other});
        for (size_t most : {2, 3, 4, 5}) {
            Numbers group{seed};
            group.insert(group.end(), near.begin(), near.begin() + std::min(most, near.size()));
            groups.push_back(group);
        }
        return groups;
    }

    // The quad behind the side from one corner to the next, or -1.
    int behind(int quad, int corner) const {
        const int from = mesh_.quads[quad][corner], to = mesh_.quads[quad][(corner + 1) % 4];
        for (int other : mesh_.around[from])
            if (hasSide(mesh_.quads[other], to, from)) return other;
        return -1;
    }

    Numbers irregularNear(int seed) const {
        std::unordered_set<int> seen(mesh_.around[seed].begin(), mesh_.around[seed].end());
        std::unordered_set<int> met{seed};
        Numbers near, front = mesh_.around[seed];
        for (int ring = 0; ring < kRings && front.size() && near.size() < kMostNear; ring++) {
            Numbers next;
            for (int quad : front) {
                for (int vertex : mesh_.quads[quad])
                    if (mesh_.irregular(vertex) && met.insert(vertex).second)
                        near.push_back(vertex);
                for (int k = 0; k < 4; k++) {
                    const int other = behind(quad, k);
                    if (other >= 0 && seen.insert(other).second) next.push_back(other);
                }
            }
            front = next;
        }
        near.resize(std::min(near.size(), kMostNear));
        return near;
    }

    // The quads of a shortest way from one vertex to another.
    void addWay(int from, int to, Numbers& quads) const {
        std::unordered_map<int, int> before;
        Numbers waiting = mesh_.around[from];
        for (int quad : waiting) before[quad] = -1;
        for (size_t next = 0; next < waiting.size(); next++) {
            int quad = waiting[next];
            const Quad& corners = mesh_.quads[quad];
            if (std::find(corners.begin(), corners.end(), to) != corners.end()) {
                for (; quad >= 0; quad = before[quad]) quads.push_back(quad);
                return;
            }
            for (int k = 0; k < 4; k++) {
                const int other = behind(quad, k);
                if (other >= 0 && before.emplace(other, quad).second) waiting.push_back(other);
            }
        }
    }

    bool widened(const Patch& patch, size_t side, Marks& marks, Patch& wider) const {
        const int around = patch.outline.size();
        Numbers quads = patch.quads;
        for (int i = 0; i < patch.lengths[side]; i++) {
            const int from = patch.outline[(patch.corners[side] + i) % around];
            const int to = patch.outline[(patch.corners[side] + i + 1) % around];
            for (int quad : mesh_.around[from])
                if (hasSide(mesh_.quads[quad], to, from)) quads.push_back(quad);
        }
        return wider.encloseStraight(mesh_, marks, quads, most_);
    }
};

// From every irregular vertex, each area once: with the vertex that found it first.
[[maybe_unused]] std::vector<FoundArea> areasRound(const RefillMesh& mesh, const Numbers& seeds,
                                                   int most_quads, int threads) {
    const AreaFinder finder(mesh, most_quads);
    std::vector<std::vector<FoundArea>> found(seeds.size());
    std::vector<Marks> marks(std::max(threads, 1));
    shareOutAmong(seeds.size(), threads,
                  [&](int i, int thread) { found[i] = finder.from(seeds[i], marks[thread]); });
    std::vector<FoundArea> areas;
    std::set<Numbers> known;
    for (std::vector<FoundArea>& own : found) {
        std::vector<char> kept(own.size(), 0);
        for (size_t i = 0; i < own.size(); i++) {
            if (own[i].from >= 0 && !kept[own[i].from]) continue;
            if (!known.insert(own[i].patch.quads).second) continue;
            kept[i] = 1;
            areas.push_back(std::move(own[i]));
        }
    }
    return areas;
}

}  // namespace
