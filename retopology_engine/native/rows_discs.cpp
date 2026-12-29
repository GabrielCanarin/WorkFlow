// Discs of quads that grow round each vertex of an area: tongues, which stand out and have much
// more surface than a flat disc with the same rim, and pits, hollows whose mouth is narrow.
#include <cmath>
#include <map>
#include <memory>

#include "api.h"
#include "parallel.h"
#include "vector.h"

namespace {

using Numbers = std::vector<int>;

struct DiscLimits {
    int rounds, mostQuads, longestRim, fewestInRim, mostInRim;
    // Lengths and areas are in quads. `surplus`: how many times a flat disc of that rim it is.
    double quad, surplus;
    // Only for pits: the widest mouth, and the share of the wall that looks at another one.
    double widestMouth, wallShare;
};

struct Disc {
    double rank, surplus, area, around, openness;
    Numbers rim, quads;
};

struct DiscMesh {
    int quadCount;
    const int* quads;
    const Vector *points, *normals;
    // For each vertex whether it is in the area, and for each quad whether it looks at another
    // wall close by. No `walls` when it is tongues that are looked for.
    const char *inside, *walls;
    DiscLimits limits;
    std::vector<Numbers> around;
    std::vector<double> areas;

    bool tongues() const { return !walls; }

    void measure(int count) {
        around.resize(count);
        areas.resize(quadCount);
        for (int i = 0; i < quadCount; i++) {
            const int* quad = quads + 4 * i;
            Vector across =
                cross(points[quad[2]] - points[quad[0]], points[quad[3]] - points[quad[1]]);
            areas[i] = .5 * length(across) / (limits.quad * limits.quad);
            for (int k = 0; k < 4; k++) around[quad[k]].push_back(i);
        }
    }

    // Whether a chosen quad has this side, run through the other way.
    template <class Chosen>
    bool sideBeside(int one, int other, Chosen chosen) const {
        for (int j : around[other]) {
            if (!chosen(j)) continue;
            const int* quad = quads + 4 * j;
            for (int k = 0; k < 4; k++)
                if (quad[k] == other && quad[(k + 1) & 3] == one) return true;
        }
        return false;
    }
};

inline void sortOnce(Numbers& numbers) {
    std::sort(numbers.begin(), numbers.end());
    numbers.erase(std::unique(numbers.begin(), numbers.end()), numbers.end());
}

class DiscSearch {
  public:
    explicit DiscSearch(const DiscMesh& mesh) : mesh(mesh), marked(mesh.quadCount, 0) {}

    void grow(int seed, std::vector<Disc>& found) {
        const DiscLimits& limits = mesh.limits;
        Numbers quads = mesh.around[seed], rim;
        for (int round = 0; round < limits.rounds; round++) {
            if (!close(quads, rim)) return;
            if ((int)quads.size() > limits.mostQuads || (int)rim.size() > limits.longestRim) return;
            for (int vertex : rim)
                if (!mesh.inside[vertex]) return;
            if (round) look(quads, rim, found);
            quads.clear();
            for (int vertex : rim) add(quads, vertex);
            sortOnce(quads);
        }
    }

  private:
    const DiscMesh& mesh;
    Numbers marked;
    int looked = 0;
    std::map<int, int> next;

    void add(Numbers& quads, int vertex) const {
        quads.insert(quads.end(), mesh.around[vertex].begin(), mesh.around[vertex].end());
    }

    // The rim of the quads, which take on whatever fills a notch of it. False when it is not one
    // closed line.
    bool close(Numbers& quads, Numbers& rim) {
        while (true) {
            looked++;
            for (int i : quads) marked[i] = looked;
            if (!findRim(quads, rim)) return false;
            bool notch = false;
            for (int vertex : rim) {
                int inside = 0;
                const Numbers& own = mesh.around[vertex];
                for (int j : own) inside += marked[j] == looked;
                if ((int)own.size() - inside == 1 && inside > 2) {
                    notch = true;
                    add(quads, vertex);
                }
            }
            if (!notch) return true;
            sortOnce(quads);
        }
    }

    bool findRim(const Numbers& quads, Numbers& rim) {
        next.clear();
        for (int i : quads) {
            for (int k = 0; k < 4; k++) {
                int one = mesh.quads[4 * i + k], other = mesh.quads[4 * i + ((k + 1) & 3)];
                if (mesh.sideBeside(one, other, [&](int j) { return marked[j] == looked; }))
                    continue;
                if (!next.emplace(one, other).second) return false;
            }
        }
        if (next.empty()) return false;
        rim = {next.begin()->first};
        while (rim.size() <= next.size()) {
            auto after = next.find(rim.back());
            if (after == next.end()) return false;
            if (after->second == rim[0]) break;
            rim.push_back(after->second);
        }
        return rim.size() == next.size();
    }

    void look(const Numbers& quads, const Numbers& rim, std::vector<Disc>& found) const {
        constexpr double kCircle = 12.6;  // four times pi: the squared rim of a disc by its area
        constexpr double kOutwards = -.4, kInwards = .3, kMostWorth = 4;
        const DiscLimits& limits = mesh.limits;
        Vector middle{0, 0, 0};
        double around = 0;
        const int count = rim.size();
        for (int i = 0; i < count; i++) {
            middle = middle + (1. / count) * mesh.points[rim[i]];
            around += length(mesh.points[rim[(i + 1) % count]] - mesh.points[rim[i]]);
        }
        around /= limits.quad;
        if (count < limits.fewestInRim || count > limits.mostInRim) return;
        if (!mesh.tongues() && around >= limits.widestMouth) return;
        double openness = 0, area = 0, wall = 0;
        for (int vertex : rim) {
            Vector inwards = middle - mesh.points[vertex];
            openness += dot((1 / (length(inwards) + 1e-12)) * inwards, mesh.normals[vertex]);
        }
        openness /= count;
        for (int i : quads) {
            area += mesh.areas[i];
            if (mesh.walls && mesh.walls[i]) wall += mesh.areas[i];
        }
        const double surplus = area / (around * around / kCircle);
        if (surplus <= limits.surplus) return;
        if (mesh.tongues()) {
            if (openness < kOutwards)
                found.push_back({area * std::min(1., surplus / kMostWorth), surplus, area, around,
                                 openness, rim, quads});
        } else if (openness > kInwards && wall / area > limits.wallShare) {
            found.push_back({surplus * openness, surplus, area, around, openness, rim, quads});
        }
    }
};

struct FoundDiscs {
    std::vector<Disc> discs;
};

// The best first. Of tongues, none that shares a quad with a better one.
void rankDiscs(std::vector<Disc>& discs, bool apart, int quadCount) {
    std::stable_sort(discs.begin(), discs.end(),
                     [](const Disc& a, const Disc& b) { return a.rank > b.rank; });
    if (!apart) return;
    std::vector<char> taken(quadCount, 0);
    std::vector<Disc> kept;
    for (Disc& disc : discs) {
        bool shared = false;
        for (int i : disc.quads) shared |= taken[i];
        if (shared) continue;
        for (int i : disc.quads) taken[i] = 1;
        kept.push_back(std::move(disc));
    }
    discs.swap(kept);
}

}  // namespace

// `walls` is null for tongues. `limits` and `measures` are those of `DiscLimits`, in its order.
API void* discs_new(int count, const double* points, const double* normals, int quadCount,
                    const int* quads, const char* inside, const char* walls, const int* limits,
                    const double* measures, int threads) {
    constexpr int kSeeds = 32;
    DiscMesh mesh{quadCount,
                  quads,
                  vectors(points),
                  vectors(normals),
                  inside,
                  walls,
                  {limits[0], limits[1], limits[2], limits[3], limits[4], measures[0], measures[1],
                   measures[2], measures[3]},
                  {},
                  {}};
    mesh.measure(count);
    Numbers seeds;
    for (int i = 0; i < count; i++)
        if (inside[i] && mesh.around[i].size()) seeds.push_back(i);
    std::vector<std::vector<Disc>> parts((seeds.size() + kSeeds - 1) / kSeeds);
    shareOut(parts.size(), threads, [&](int part) {
        DiscSearch search(mesh);
        const size_t end = std::min(seeds.size(), size_t(part + 1) * kSeeds);
        for (size_t i = size_t(part) * kSeeds; i < end; i++) search.grow(seeds[i], parts[part]);
    });
    auto found = std::make_unique<FoundDiscs>();
    for (auto& part : parts)
        for (Disc& disc : part) found->discs.push_back(std::move(disc));
    rankDiscs(found->discs, mesh.tongues(), quadCount);
    return found.release();
}

API int discs_count(const void* found) {
    return static_cast<const FoundDiscs*>(found)->discs.size();
}

// How many vertices the rim has and how many quads the disc.
API void disc_size(const void* found, int number, int* sizes) {
    const Disc& disc = static_cast<const FoundDiscs*>(found)->discs[number];
    sizes[0] = disc.rim.size();
    sizes[1] = disc.quads.size();
}

API void disc_copy(const void* found, int number, double* measures, int* rim, int* quads) {
    const Disc& disc = static_cast<const FoundDiscs*>(found)->discs[number];
    measures[0] = disc.surplus;
    measures[1] = disc.area;
    measures[2] = disc.around;
    measures[3] = disc.openness;
    std::copy(disc.rim.begin(), disc.rim.end(), rim);
    std::copy(disc.quads.begin(), disc.quads.end(), quads);
}

API void discs_free(void* found) {
    delete static_cast<FoundDiscs*>(found);
}
