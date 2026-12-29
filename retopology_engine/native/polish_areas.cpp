// Areas that hold more irregular vertices than they need are laid again with fewer, the best ones
// first, and the same on the other side of the mirror.
#include <map>
#include <optional>
#include <vector>

#include "api.h"
#include "made_mesh.h"
#include "polish_choice.h"
#include "polish_search.h"

namespace {

// The most quads of an area, and how many areas each irregular vertex may offer.
constexpr int kMostQuads = 420;
constexpr size_t kAreasEach = 4;
// What an area has to win, and what its other side has to when both are laid.
constexpr double kLeastGain = 3, kLeastTwinGain = 1;
constexpr size_t kMostLaid = 12;

struct Pick {
    Patch patch;
    Filling filling;
};

class Polish {
  public:
    Polish(const PolishWorld& world, GuidedMesh mesh, std::optional<double> mirror,
           const Places& unlike, int threads)
        : world_(world),
          whole_(std::move(mesh)),
          mirror_(mirror),
          unlike_(unlike.data(), unlike.size()),
          anyUnlike_(!unlike.empty()),
          threads_(threads) {
        whole_.findGuides(world_);
        for (const Quad& quad : whole_.mesh.quads)
            middles_.push_back(middleOf(whole_.mesh.points, quad));
    }

    // Returns whether anything was laid.
    bool run() {
        bool any = false;
        for (const Pick& pick : picks()) any |= lay(pick);
        return any;
    }

    const RefillMesh& mesh() const { return whole_.mesh; }

  private:
    const PolishWorld& world_;
    GuidedMesh whole_;
    const std::optional<double> mirror_;
    const SinglePoints unlike_;
    const bool anyUnlike_;
    const int threads_;
    Places middles_;
    Marks marks_;

    std::vector<Pick> picks() {
        std::vector<Pick> picks;
        std::vector<char> used(whole_.mesh.quads.size(), 0);
        const SinglePoints near(middles_.data(), middles_.size());
        for (const Better& better : betterOnes()) {
            if (picks.size() >= kMostLaid) break;
            if (isUsed(better.patch, used)) continue;
            const std::optional<Patch> twin = mirrored(near, better.patch);
            if (!twin) {
                if (!isAlone(better.patch)) continue;
                picks.push_back({better.patch, better.filling});
                use(better.patch, used);
                continue;
            }
            if (isUsed(*twin, used)) continue;
            const std::optional<Better> other = value(*twin, marks_);
            const bool both = other && other->gain > kLeastTwinGain;
            const int here = better.patch.irregular, there = twin->irregular;
            // One side alone only where the other one does not have the fault.
            if (!both && !(there < here && better.irregular < here)) continue;
            const Numbers& lengths = twin->lengths;
            const bool same = std::equal(lengths.rbegin(), lengths.rend(),
                                         better.patch.lengths.begin(), better.patch.lengths.end());
            if (both && other->irregular != better.irregular && !same && here == there) continue;
            picks.push_back({better.patch, better.filling});
            use(better.patch, used);
            if (!both) continue;
            picks.push_back({*twin, other->filling});
            use(*twin, used);
        }
        return picks;
    }

    std::vector<Better> betterOnes() {
        const std::vector<Patch> patches = promising();
        std::vector<std::optional<Better>> found(patches.size());
        std::vector<Marks> marks(std::max(threads_, 1));
        shareOutAmong(patches.size(), threads_,
                      [&](int i, int thread) { found[i] = value(patches[i], marks[thread]); });
        std::vector<Better> better;
        for (const auto& one : found)
            if (one && one->gain > kLeastGain) better.push_back(*one);
        std::stable_sort(better.begin(), better.end(), [](const Better& one, const Better& other) {
            return one.gain > other.gain;
        });
        return better;
    }

    // The areas with more irregular vertices than they need, those with most to win and fewest
    // quads for each irregular vertex.
    std::vector<Patch> promising() const {
        constexpr double kSpare = 5, kEachQuad = .02;
        Numbers seeds;
        for (size_t i = 0; i < whole_.mesh.points.size(); i++)
            if (whole_.mesh.irregular(i)) seeds.push_back(i);
        struct Offer {
            double rank;
            const Patch* patch;
        };
        const std::vector<FoundArea> found = areasRound(whole_.mesh, seeds, kMostQuads, threads_);
        std::map<int, std::vector<Offer>> offers;
        std::map<Numbers, int> needed;
        for (const FoundArea& area : found) {
            const Numbers& lengths = area.patch.lengths;
            auto [known, is_new] = needed.emplace(lengths, 0);
            if (is_new) known->second = fewestIrregular(lengths);
            const int spare = area.patch.irregular - known->second;
            if (known->second < 0 || spare <= 0) continue;
            offers[area.seed].push_back(
                {spare * kSpare - kEachQuad * area.patch.quads.size(), &area.patch});
        }
        std::vector<Patch> patches;
        for (auto& [seed, own] : offers) {
            std::stable_sort(own.begin(), own.end(), [](const Offer& one, const Offer& other) {
                return one.rank > other.rank;
            });
            for (size_t i = 0; i < std::min(own.size(), kAreasEach); i++)
                patches.push_back(*own[i].patch);
        }
        return patches;
    }

    // Below zero when there is no filling.
    static int fewestIrregular(const Numbers& lengths) {
        const std::vector<Filling> fillings = fillingsOf(lengths);
        return fillings.empty() ? -1 : fillings[0].irregular;
    }

    std::optional<Better> value(const Patch& patch, Marks& marks) const {
        const size_t sides = patch.lengths.size();
        if (sides < 3 || sides > 6 || !patch.irregular) return std::nullopt;
        const std::vector<Filling> fillings = fillingsOf(patch.lengths);
        if (fillings.empty() || fillings[0].irregular > patch.irregular) return std::nullopt;
        const Area area(whole_, marks, patch);
        if (area.holdsRing) return std::nullopt;
        return AreaChoice(world_, area).best();
    }

    // Most of the area is where the two sides of the shape differ: there is nothing to match.
    bool isAlone(const Patch& patch) const {
        constexpr double kNear = 1, kMost = .6;
        if (!mirror_) return true;
        if (!anyUnlike_) return false;
        size_t near = 0;
        int last = -1;
        double away;
        for (int quad : patch.quads) {
            unlike_.nearest(single(middles_[quad]), last, away);
            near += away < kNear * world_.quad;
        }
        return double(near) / patch.quads.size() > kMost;
    }

    // The area on the other side whose quads lie where the mirrored ones would.
    std::optional<Patch> mirrored(const SinglePoints& near, const Patch& patch) {
        if (!mirror_) return std::nullopt;
        Numbers quads;
        int last = -1;
        double away;
        for (int quad : patch.quads) {
            Vector middle = middles_[quad];
            middle.x = 2 * *mirror_ - middle.x;
            quads.push_back(near.nearest(single(middle), last, away));
        }
        Patch twin;
        const int most = int(1.4 * patch.quads.size()) + 40;
        if (!twin.encloseStraight(whole_.mesh, marks_, quads, most)) return std::nullopt;
        Numbers shared;
        std::set_intersection(twin.quads.begin(), twin.quads.end(), patch.quads.begin(),
                              patch.quads.end(), std::back_inserter(shared));
        if (shared.size()) return std::nullopt;
        return twin;
    }

    template <class Visit>
    void visitNear(const Patch& patch, Visit visit) const {
        for (const Numbers& vertices : {patch.outline, patch.inside})
            for (int vertex : vertices)
                for (int quad : whole_.mesh.around[vertex]) visit(quad);
    }
    bool isUsed(const Patch& patch, const std::vector<char>& used) const {
        bool any = false;
        visitNear(patch, [&](int quad) { any |= used[quad]; });
        return any;
    }
    void use(const Patch& patch, std::vector<char>& used) const {
        visitNear(patch, [&](int quad) { used[quad] = 1; });
    }

    // One after the other: each one sees what was laid beside it before.
    bool lay(const Pick& pick) {
        const Area area(whole_, marks_, pick.patch);
        std::optional<LaidArea> laid = laidAs(world_, area, pick.filling);
        if (!laid) return false;
        AreaEasing(world_, laid->mesh).run(kManyRounds);
        RefillMesh& mesh = whole_.mesh;
        const Places& points = laid->mesh.points;
        Numbers names = pick.patch.outline;
        for (int i = area.around; i < laid->mesh.endFree; i++) {
            names.push_back(mesh.points.size());
            mesh.points.push_back(points[i]);
            mesh.around.emplace_back();
            mesh.rim.push_back(0);
        }
        std::vector<Quad> quads(laid->mesh.quads.begin(),
                                laid->mesh.quads.begin() + laid->quadCount);
        for (Quad& quad : quads)
            for (int& vertex : quad) vertex = names[vertex];
        if (!fits(quads, pick.patch)) return false;
        for (int quad : pick.patch.quads) mesh.remove(quad);
        for (const Quad& quad : quads) mesh.add(quad);
        whole_.findGuides(world_);
        return true;
    }

    // Every edge has two quads that run along it in opposite ways.
    bool fits(const std::vector<Quad>& quads, const Patch& patch) const {
        std::set<VertexPair> sides;
        for (const Quad& quad : quads)
            for (int k = 0; k < 4; k++)
                if (!sides.insert({quad[k], quad[(k + 1) % 4]}).second) return false;
        const int around = patch.outline.size();
        for (int i = 0; i < around; i++)
            sides.insert({patch.outline[(i + 1) % around], patch.outline[i]});
        return std::all_of(sides.begin(), sides.end(), [&](const VertexPair& side) {
            return sides.count({side.second, side.first});
        });
    }
};

GuidedMesh meshOf(const double* points, int count, const int* quads, int quad_count) {
    GuidedMesh whole;
    RefillMesh& mesh = whole.mesh;
    mesh.points.assign(vectors(points), vectors(points) + count);
    mesh.around.resize(count);
    mesh.rim.assign(count, 0);
    std::vector<VertexPair> sides;
    for (int i = 0; i < quad_count; i++) {
        const int* corners = quads + 4 * i;
        mesh.add({corners[0], corners[1], corners[2], corners[3]});
        for (int k = 0; k < 4; k++) sides.push_back({corners[k], corners[(k + 1) % 4]});
    }
    // An edge without two quads that run along it in opposite ways is as good as a border: what
    // lies beside it stays as it is.
    std::sort(sides.begin(), sides.end());
    for (const VertexPair& side : sides) {
        const auto own = std::equal_range(sides.begin(), sides.end(), side);
        const auto other =
            std::equal_range(sides.begin(), sides.end(), VertexPair(side.second, side.first));
        if (own.second - own.first == 1 && other.second - other.first == 1) continue;
        mesh.rim[side.first] = mesh.rim[side.second] = 1;
    }
    return whole;
}

MadeMesh* handedOver(const RefillMesh& mesh) {
    auto* made = new MadeMesh{mesh.points, {}};
    for (size_t i = 0; i < mesh.quads.size(); i++)
        if (mesh.alive[i])
            made->quads.insert(made->quads.end(), mesh.quads[i].begin(), mesh.quads[i].end());
    return made;
}

}  // namespace

struct PolishTask {
    double quad;
    int triangle_count;
    const double* points;
    const int* triangles;
    int guide_count;
    const double *guide_places, *guide_ways;
    const int* guide_owners;
    // Not a number when the two sides are not alike.
    double mirror;
    int unlike_count;
    const double* unlike;
};

// Nothing when no area is worth it.
API void* polished_mesh(const PolishTask* task, int count, const double* points, int quad_count,
                        const int* quads, int threads) {
    const PolishWorld world(
        task->points, task->triangles, task->triangle_count,
        {task->guide_count, task->guide_places, task->guide_ways, task->guide_owners}, task->quad);
    std::optional<double> mirror;
    if (!std::isnan(task->mirror)) mirror = task->mirror;
    const Places unlike(vectors(task->unlike), vectors(task->unlike) + task->unlike_count);
    Polish polish(world, meshOf(points, count, quads, quad_count), mirror, unlike, threads);
    return polish.run() ? handedOver(polish.mesh()) : nullptr;
}
