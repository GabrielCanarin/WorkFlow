// Fewer irregular vertices, or quieter ones: the quads round them are laid again inside the same
// outline. Rows on a guide stay, and both sides get the same edit.
#include <memory>
#include <unordered_map>
#include <unordered_set>

#include "api.h"
#include "made_mesh.h"
#include "refill_edit.h"
#include "refill_patches.h"

namespace {

class Refill {
  public:
    Refill(RefillMesh mesh, const Surroundings& around, int threads)
        : mesh_(std::move(mesh)),
          around_(around),
          size_(around.quadSize),
          threads_(std::max(threads, 1)),
          benches_(threads_) {}

    const RefillMesh& mesh() const { return mesh_; }

    void run() {
        spirals_ = countSpirals(mesh_, threads_);
        double total = 0;
        bool far = false;
        for (int round = 0; round < kRounds && work_ < kMostWork; round++) {
            const Won won = lookAtAll({far ? 24 : 10, far ? 2 * kMostQuads : kMostQuads, far});
            total += won.gain;
            if ((far && !won.edits) || (round > 2 && won.gain < .1 * total)) break;
            far = !far && (won.edits < 4 || round > 0);
        }
    }

  private:
    static constexpr int kRounds = 6, kMostQuads = 120;
    // Patches that are looked at: the search is limited by work, never by the clock.
    static constexpr long kMostWork = 60000;
    // For one vertex: how many patches that could lose irregular vertices, and how many where they
    // only move.
    static constexpr size_t kMostLosing = 24, kMostMoving = 10;
    static constexpr size_t kMostTried = 12;
    // How often one vertex is looked at again after an edit.
    static constexpr int kMostAgain = 4;
    // What one more quad in a spiral counts.
    static constexpr double kSpiral = .56;

    struct Won {
        int edits = 0;
        double gain = 0;
    };

    // One irregular vertex. An edit is rare, so many vertices are looked at at once, and what is
    // found out before an edit still holds where it did not reach.
    struct Turn {
        size_t place;
        std::vector<Promise> promises;
        // The names that this turn refused to the later ones.
        std::vector<std::uint64_t> refused;
        std::vector<const Patch*> losing, moving;
        std::vector<Edit> edits;
    };

    // What was found out for a patch, and the ball round all that this depended on.
    struct Known {
        std::vector<Edit> edits;
        Vector middle;
        double radius;
    };

    Won lookAtAll(PatchSearch::Reach reach) {
        const Numbers seeds = findSeeds();
        const int mostAtOnce = 16 * threads_;
        known_.clear();
        Won won;
        int again = 0, atOnce = threads_;
        for (size_t next = 0; next < seeds.size() && work_ < kMostWork;) {
            std::vector<Turn> turns;
            size_t end = next;
            for (; end < seeds.size() && (int)turns.size() < atOnce; end++) {
                if (!mesh_.irregular(seeds[end])) continue;
                turns.emplace_back();
                turns.back().place = end;
            }
            if (turns.empty()) break;
            if (turns[0].place != next) again = 0;
            const size_t before = next;
            const int edited = lookAt(turns, seeds, reach, won);
            atOnce = edited >= 0 ? threads_ : std::min(2 * atOnce, mostAtOnce);
            if (edited < 0) {
                next = end;
                again = 0;
                continue;
            }
            next = turns[edited].place;
            if (next != before) again = 0;
            if (++again < kMostAgain && mesh_.irregular(seeds[next])) continue;
            next++;
            again = 0;
        }
        return won;
    }

    // Those close to an opposite one first: the two may go away together. Of two mates only one.
    Numbers findSeeds() const {
        const Numbers irregular = allIrregular();
        std::vector<std::pair<double, int>> seeds;
        for (int vertex : irregular) {
            if (mesh_.mates[vertex] >= 0 && mesh_.mates[vertex] < vertex) continue;
            double nearest = 9 * size_;
            for (int other : irregular)
                if ((mesh_.valence(other) - 4) * (mesh_.valence(vertex) - 4) < 0)
                    nearest = std::min(nearest, length(mesh_.points[other] - mesh_.points[vertex]));
            if (mesh_.valence(vertex) > 5) nearest = std::min(nearest, 2.5 * size_);
            seeds.push_back({nearest, vertex});
        }
        std::sort(seeds.begin(), seeds.end());
        Numbers vertices;
        for (const auto& seed : seeds) vertices.push_back(seed.second);
        return vertices;
    }

    Numbers allIrregular() const {
        Numbers irregular;
        for (size_t i = 0; i < mesh_.points.size(); i++)
            if (mesh_.irregular(i)) irregular.push_back(i);
        return irregular;
    }

    // The number of the turn that made an edit, or -1.
    int lookAt(std::vector<Turn>& turns, const Numbers& seeds, PatchSearch::Reach reach, Won& won) {
        shareOutAmong(turns.size(), threads_, [&](int i, int thread) {
            PatchSearch search(mesh_, size_, around_.mirrored, reach, benches_[thread].marks);
            turns[i].promises = search.round(seeds[turns[i].place]);
        });
        for (Turn& turn : turns) choose(turn);
        irregular_ = allIrregular();
        const size_t count = turns.size();
        weigh(turns, 0, count, &Turn::losing);
        size_t weighed = 0;
        for (size_t i = 0; i < count && work_ < kMostWork; i++) {
            if (i >= weighed) {
                // Up to the next one that has something: only an edit there makes what follows
                // different.
                weighed = i;
                while (weighed < count && turns[weighed].edits.empty()) weighed++;
                weighed = std::min(weighed + 1, count);
                weigh(turns, i, weighed, &Turn::moving);
            }
            work_ += turns[i].losing.size();
            if (nothingToLose(turns[i])) work_ += turns[i].moving.size();
            if (!edit(turns[i].edits, won)) continue;
            // The later turns are made anew.
            for (size_t later = i + 1; later < count; later++)
                for (std::uint64_t name : turns[later].refused) refused_.erase(name);
            return i;
        }
        return -1;
    }

    // The patches of a turn that no turn before it has seen, the most promising first.
    void choose(Turn& turn) {
        std::vector<const Promise*> hopeful;
        for (const Promise& promise : turn.promises) {
            if (!refused_.insert(promise.name).second) continue;
            turn.refused.push_back(promise.name);
            if (promise.rank < kHopeless) hopeful.push_back(&promise);
        }
        std::sort(hopeful.begin(), hopeful.end(),
                  [](const Promise* a, const Promise* b) { return a->rank < b->rank; });
        for (const Promise* promise : hopeful) {
            const bool loses = promise->rank <= kMoves;
            auto& chosen = loses ? turn.losing : turn.moving;
            if (chosen.size() < (loses ? kMostLosing : kMostMoving))
                chosen.push_back(&promise->patch);
        }
    }

    bool nothingToLose(const Turn& turn) const {
        return std::all_of(turn.losing.begin(), turn.losing.end(), [&](const Patch* patch) {
            return known_.at(nameOf(patch->quads)).edits.empty();
        });
    }

    // Finds the edits of these patches, each patch once, whichever thread is first. Patches that
    // only move vertices are for turns that have nothing better.
    void weigh(std::vector<Turn>& turns, size_t begin, size_t end,
               std::vector<const Patch*> Turn::*patches) {
        std::vector<Turn*> asking;
        for (size_t i = begin; i < end; i++)
            if (patches == &Turn::losing || turns[i].edits.empty()) asking.push_back(&turns[i]);
        std::vector<const Patch*> unknown;
        for (Turn* turn : asking)
            for (const Patch* patch : turn->*patches)
                if (known_.emplace(nameOf(patch->quads), Known()).second) unknown.push_back(patch);
        std::vector<Known*> found;
        for (const Patch* patch : unknown) found.push_back(&known_.at(nameOf(patch->quads)));
        shareOutAmong(unknown.size(), threads_, [&](int i, int thread) {
            const Patch& patch = *unknown[i];
            found[i]->edits =
                Reweaving(mesh_, around_, irregular_, fillings_, patch, benches_[thread]).edits();
            findBall(patch, *found[i]);
        });
        for (Turn* turn : asking) {
            for (const Patch* patch : turn->*patches) {
                const auto& edits = known_.at(nameOf(patch->quads)).edits;
                turn->edits.insert(turn->edits.end(), edits.begin(), edits.end());
            }
        }
    }

    void findBall(const Patch& patch, Known& known) const {
        known.middle = {0, 0, 0};
        for (int vertex : patch.outline) known.middle = known.middle + mesh_.points[vertex];
        known.middle = (1. / patch.outline.size()) * known.middle;
        known.radius = 0;
        for (int vertex : patch.outline)
            for (int quad : mesh_.around[vertex])
                for (int beside : mesh_.quads[quad])
                    for (int other : mesh_.around[beside])
                        for (int far : mesh_.quads[other])
                            known.radius =
                                std::max(known.radius, length(mesh_.points[far] - known.middle));
    }

    // Makes the edit that wins most, unless it does not fit or makes a longer spiral.
    bool edit(std::vector<Edit>& edits, Won& won) {
        std::stable_sort(edits.begin(), edits.end(),
                         [](const Edit& a, const Edit& b) { return a.gain > b.gain; });
        for (size_t i = 0; i < edits.size() && i < kMostTried; i++) {
            const Edit& edit = edits[i];
            const RefillMesh before = mesh_;
            if (!Editing(mesh_, around_, edit).apply()) continue;
            const int spirals = countSpirals(mesh_, threads_);
            const double gain = edit.gain * (edit.onBothSides ? 2 : 1);
            if ((spirals - spirals_) * kSpiral > gain) {
                mesh_ = before;
                continue;
            }
            spirals_ = spirals;
            won.edits++;
            won.gain += gain;
            forget(edit.patch, before);
            return true;
        }
        return false;
    }

    // What was found out near a place that changed holds no longer.
    void forget(const Patch& patch, const RefillMesh& before) {
        Places changed;
        for (const Numbers* vertices : {&patch.outline, &patch.inside}) {
            for (int vertex : *vertices) {
                changed.push_back(before.points[vertex]);
                const int mate = before.mates[vertex];
                if (mate >= 0) changed.push_back(before.points[mate]);
            }
        }
        for (size_t i = 0; i < mesh_.points.size(); i++)
            if (i >= before.points.size() || length(mesh_.points[i] - before.points[i]) > 0)
                changed.push_back(mesh_.points[i]);
        for (auto known = known_.begin(); known != known_.end();) {
            const Vector middle = known->second.middle, twin = around_.flipped(middle);
            const double reach = known->second.radius + 4 * size_;
            const bool touched = std::any_of(changed.begin(), changed.end(), [&](Vector place) {
                return length(place - middle) <= reach ||
                       (around_.mirrored && length(place - twin) <= reach);
            });
            known = touched ? known_.erase(known) : std::next(known);
        }
    }

    RefillMesh mesh_;
    const Surroundings& around_;
    const double size_;
    const int threads_;
    std::vector<Bench> benches_;
    RankedFillings fillings_;
    Numbers irregular_;
    std::unordered_set<std::uint64_t> refused_;
    std::unordered_map<std::uint64_t, Known> known_;
    int spirals_ = 0;
    long work_ = 0;
};

Places placesFrom(int count, const double* numbers) {
    return Places(vectors(numbers), vectors(numbers) + count);
}

}  // namespace

// The shape and its guides. `hubs`: the middle and the radius of small closed guides. `mirror`:
// where the two sides meet, NaN when they are not alike.
API void* refill_shape_new(const double* places, int triangles, const int* corners, double quadSize,
                           double mirror) {
    const bool mirrored = !std::isnan(mirror);
    return new Surroundings{quadSize, mirrored ? mirror : 0, mirrored, Guides(),
                            FacingTree(vectors(places), triangles, corners)};
}

API void refill_shape_free(void* shape) {
    delete static_cast<Surroundings*>(shape);
}

API void refill_set_guides(void* shape, int count, const double* places, const double* ways,
                           int corners, const double* cornerPlaces, int hubs,
                           const double* hubPlaces) {
    Guides& guides = static_cast<Surroundings*>(shape)->guides;
    guides.places = placesFrom(count, places);
    guides.ways = placesFrom(count, ways);
    guides.corners = placesFrom(corners, cornerPlaces);
    guides.hubs.clear();
    for (int i = 0; i < hubs; i++)
        guides.hubs.push_back({vectors(hubPlaces + 4 * i)[0], hubPlaces[4 * i + 3]});
}

// `held`: the vertices that stay on a guide or on the seam, and `edges`: the edges that do.
API void* refilled_mesh(const void* shape, int points, const double* places, int quads,
                        const int* corners, const int* mates, const std::int8_t* held, int edges,
                        const int* ends, int threads) {
    RefillMesh mesh;
    mesh.points = placesFrom(points, places);
    mesh.around.resize(points);
    mesh.mates.assign(mates, mates + points);
    mesh.held.assign(held, held + points);
    mesh.rim.assign(points, 0);
    std::unordered_map<std::uint64_t, int> uses;
    for (int i = 0; i < quads; i++) {
        const int* quad = corners + 4 * (size_t)i;
        mesh.add({quad[0], quad[1], quad[2], quad[3]});
        for (int k = 0; k < 4; k++) uses[edgeKey(quad[k], quad[(k + 1) % 4])]++;
    }
    for (const auto& [edge, count] : uses)
        if (count != 2) mesh.rim[edge >> 32] = mesh.rim[edge & 0xffffffff] = 1;
    for (int i = 0; i < edges; i++) mesh.guideEdges.insert(edgeKey(ends[2 * i], ends[2 * i + 1]));
    Refill refill(std::move(mesh), *static_cast<const Surroundings*>(shape), threads);
    refill.run();
    auto made = std::make_unique<MadeMesh>();
    made->points = refill.mesh().points;
    for (size_t i = 0; i < refill.mesh().quads.size(); i++)
        if (refill.mesh().alive[i])
            made->quads.insert(made->quads.end(), refill.mesh().quads[i].begin(),
                               refill.mesh().quads[i].end());
    return made.release();
}
