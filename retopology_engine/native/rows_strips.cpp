// Breaks the strip that winds through all of a mesh: small patches round irregular vertices are
// filled again so that the rows join otherwise. Each time the edit that takes most away.
#include <memory>
#include <numeric>
#include <queue>

#include "api.h"
#include "made_mesh.h"
#include "quad_cloth.h"
#include "strip_links.h"

namespace {

// The worth of an edit is the share of the squared strip lengths that it takes away.
constexpr double kLeastWorth = .004, kWorthOfIrregular = .06;
constexpr int kLargestPatch = 50, kMostIrregular = 6, kMostCorners = 6;
// After so many edits in a row that did not turn out well, the rest is not tried.
constexpr int kMostFailures = 1500;
// The part of its quads that a mesh may win or lose.
constexpr double kMostChange = .03;
// An edit that is worth less than this part of the next one waits.
constexpr double kStillBest = .7;
// An edge follows a guide that runs its way and as near as this, in quads.
constexpr double kOnGuide = .22, kNewOnGuide = .3, kSameWay = .92;

struct Guides {
    Places places, ways;
};

struct KnownFilling {
    Filling filling;
    std::vector<Passage> passages;
    int quads = 0;
};

// A patch, its twin on the other side when there is one, and the ways to fill both.
struct Offer {
    QuadPatch patch, twin;
    bool both = false;
    Numbers sides;
    std::vector<const KnownFilling*> fillings;
};

struct Change {
    long long squares = 0;
    int irregular = 0, quads = 0;
};

class Loom : public Cloth {
  public:
    // `mates`: the vertex on the other side of `mirror`, below zero for none.
    Loom(const WideTree& real, int count, const double* places, int quadCount, const int* corners,
         const int* mates, double mirror, Guides guides)
        : Cloth(real, count, places, quadCount, corners, nullptr, kLargestPatch),
          mates(mates, mates + count),
          mirror(mirror),
          guides(std::move(guides)),
          mostChange(kMostChange * quadCount),
          strips(readStrips()) {
        sum = strips.length() * strips.length();
        share = strips.share();
    }

    void run() {
        collect(irregularOnes());
        int edits = 0, editsBefore = -1, failures = 0;
        while (failures < kMostFailures) {
            if (waiting.empty()) {
                // What did not pay before may pay now that the strips are others.
                if (edits == editsBefore) break;
                editsBefore = edits;
                for (size_t i = 0; i < offers.size(); i++)
                    if (isThere(offers[i].patch)) rate(i);
                if (waiting.empty()) break;
            }
            const Choice choice = waiting.top();
            waiting.pop();
            Change change;
            if (!stillBest(choice, change)) continue;
            WovenPatch woven, twin;
            const Offer& offer = offers[choice.offer];
            if (!drawn(offer, choice.filling, woven) ||
                (offer.both && !drawnOnOtherSide(offer, woven, twin)) ||
                !pays(offer, woven, twin, change)) {
                refused.insert({choice.offer, choice.filling});
                failures++;
                continue;
            }
            failures = 0;
            edits++;
            irregularWon += change.irregular;
            quadsWon += change.quads;
            apply(Offer(offer), woven, twin);
        }
    }

  private:
    struct Choice {
        double worth;
        int offer, irregular, quads, filling;
        // The greatest worth first, then the smallest numbers.
        bool operator<(const Choice& other) const {
            auto key = [](const Choice& one) {
                return std::make_tuple(-one.worth, one.offer, one.irregular, one.quads,
                                       one.filling);
            };
            return key(*this) > key(other);
        }
    };

    Numbers mates;
    const double mirror;
    const Guides guides;
    const double mostChange;
    // The living quads in the order in which the strips know them.
    Numbers living;
    Strips strips;
    double sum = 0, share = 0;
    int irregularWon = 0, quadsWon = 0;
    std::map<Numbers, std::vector<KnownFilling>> known;
    std::set<Numbers> seen;
    std::vector<Offer> offers;
    std::priority_queue<Choice> waiting;
    std::set<std::pair<int, int>> refused;

    Strips readStrips() {
        living.clear();
        std::vector<Quad> now;
        for (size_t i = 0; i < quads.size(); i++) {
            if (!alive[i]) continue;
            living.push_back(i);
            now.push_back(quads[i]);
        }
        return Strips(points.size(), now);
    }

    const std::vector<KnownFilling>& fillings(const Numbers& sides) {
        const auto [place, isNew] = known.try_emplace(sides);
        if (!isNew) return place->second;
        const int outline = std::accumulate(sides.begin(), sides.end(), 0);
        for (const Filling& filling : fillingsOf(sides)) {
            const Weaver weaver(sides, filling);
            place->second.push_back(
                {filling, passagesOf(weaver, outline), (int)weaver.quads.size()});
        }
        return place->second;
    }

    // The offers round these vertices.
    void collect(const Numbers& vertices) {
        const size_t before = offers.size();
        for (int vertex : vertices) {
            visitPatches(vertex, [&](const QuadPatch& patch) {
                const int corners = patch.corners.size();
                if (!seen.insert(patch.quads).second || patch.irregular < 1 ||
                    patch.irregular > kMostIrregular || corners < 2 || corners > kMostCorners)
                    return false;
                Offer offer;
                offer.sides = patch.sides();
                for (const KnownFilling& one : fillings(offer.sides))
                    if (one.filling.irregular <= patch.irregular) offer.fillings.push_back(&one);
                if (offer.fillings.empty() || !findTwin(patch, offer)) return false;
                offer.patch = patch;
                offers.push_back(std::move(offer));
                return false;
            });
        }
        for (size_t i = before; i < offers.size(); i++) rate(i);
    }

    // The same patch on the other side. False where the sides differ or the two would overlap:
    // no edit is allowed there.
    bool findTwin(const QuadPatch& patch, Offer& offer) const {
        Numbers there;
        for (int i : patch.quads) {
            const int mate = mateOf(quads[i]);
            if (mate >= 0) there.push_back(mate);
        }
        offer.both = !there.empty();
        if (!offer.both) return true;
        if (there.size() != patch.quads.size()) return false;
        sortOnce(there);
        for (int i : there)
            if (holds(patch.quads, i)) return false;
        offer.twin = patch;
        offer.twin.quads = there;
        for (int& vertex : offer.twin.outline) vertex = mates[vertex];
        for (int& vertex : offer.twin.inside) vertex = mates[vertex];
        return true;
    }

    int mateOf(const Quad& quad) const {
        Quad there;
        for (int k = 0; k < 4; k++) {
            there[k] = mates[quad[k]];
            if (there[k] < 0) return -1;
        }
        int found = -1;
        for (int i : around[there[0]]) {
            const Quad& other = quads[i];
            if (std::all_of(there.begin() + 1, there.end(), [&](int vertex) {
                    return std::find(other.begin(), other.end(), vertex) != other.end();
                }))
                found = std::max(found, i);
        }
        return found;
    }

    StripLinks linksOf(const Offer& offer) const {
        std::vector<const Numbers*> outlines{&offer.patch.outline};
        if (offer.both) outlines.push_back(&offer.twin.outline);
        return StripLinks(strips, outlines,
                          [&](int side) { return isIn(offer, living[side >> 2]); });
    }

    static bool isIn(const Offer& offer, int quad) {
        return holds(offer.patch.quads, quad) || (offer.both && holds(offer.twin.quads, quad));
    }

    static Change changeOf(const Offer& offer, int filling, StripLinks& links) {
        const KnownFilling& one = *offer.fillings[filling];
        const int patches = offer.both ? 2 : 1;
        return {links.change(one.passages),
                (one.filling.irregular - offer.patch.irregular) * patches,
                (one.quads - (int)offer.patch.quads.size()) * patches};
    }

    double worthOf(const Change& change) const {
        return -(double)change.squares / sum / share - kWorthOfIrregular * change.irregular;
    }

    // An edit that adds irregular vertices is paid for by those that went before.
    bool isAllowed(const Change& change) const {
        return (change.irregular <= 0 || irregularWon + change.irregular <= -2) &&
               std::abs(quadsWon + change.quads) < mostChange;
    }

    void rate(int number) {
        const Offer& offer = offers[number];
        StripLinks links = linksOf(offer);
        for (size_t i = 0; i < offer.fillings.size(); i++) {
            const Change change = changeOf(offer, i, links);
            const double worth = worthOf(change);
            if (worth > kLeastWorth && isAllowed(change))
                waiting.push({worth, number, change.irregular, change.quads, (int)i});
        }
    }

    bool isThere(const QuadPatch& patch) const {
        return std::all_of(patch.quads.begin(), patch.quads.end(), [&](int i) { return alive[i]; });
    }

    // Rates the choice again for the strips of now. One that fell behind goes back to wait.
    bool stillBest(const Choice& choice, Change& change) {
        const Offer& offer = offers[choice.offer];
        if (refused.count({choice.offer, choice.filling}) || !isThere(offer.patch) ||
            (offer.both && !isThere(offer.twin)))
            return false;
        StripLinks links = linksOf(offer);
        change = changeOf(offer, choice.filling, links);
        const double worth = worthOf(change);
        if (worth <= kLeastWorth) return false;
        if (!waiting.empty() && worth < kStillBest * waiting.top().worth) {
            waiting.push({worth, choice.offer, change.irregular, change.quads, choice.filling});
            return false;
        }
        return isAllowed(change);
    }

    // How many places of guides have an edge that follows them.
    int followed(const Places& places, const std::vector<Quad>& patch, double near) const {
        Vector middle{0, 0, 0};
        for (Vector place : places) middle = middle + place;
        middle = (1. / places.size()) * middle;
        double radius = 0;
        for (Vector place : places) radius = std::max(radius, length(place - middle));
        const std::vector<VertexPair> edges = edgesOf(patch);
        int count = 0;
        for (size_t i = 0; i < guides.places.size(); i++) {
            const Vector place = guides.places[i], away = place - middle;
            if (dot(away, away) > radius * radius) continue;
            count += std::any_of(edges.begin(), edges.end(), [&](VertexPair edge) {
                const Vector start = places[edge.first], way = places[edge.second] - start;
                const Vector from = place - start;
                const double squared = dot(way, way);
                const double along = std::min(1., std::max(0., dot(from, way) / squared));
                return length(from - along * way) < near &&
                       std::fabs(dot(guides.ways[i], way)) / std::sqrt(squared) > kSameWay;
            });
        }
        return count;
    }

    struct Before {
        Places places;
        std::vector<Quad> quads;
    };

    Before before(const QuadPatch& patch) const {
        Before old;
        ownTerms(patch, old.places, old.quads);
        return old;
    }

    bool isGood(const WovenPatch& woven, const Before& old) const {
        const PatchShape now(woven.points, woven.quads), was(old.places, old.quads);
        return !worse(now, was) &&
               followed(old.places, old.quads, kOnGuide) <=
                   followed(woven.points, woven.quads, kNewOnGuide) + 1 &&
               stays(woven.points, woven.quads, now, old.places, old.quads, was);
    }

    bool drawn(const Offer& offer, int filling, WovenPatch& woven) const {
        const Weaver weaver(offer.sides, offer.fillings[filling]->filling);
        const int outline = offer.patch.outline.size();
        if (hasTwice(offer.patch.outline, weaver.quads)) return false;
        const Before old = before(offer.patch);
        const auto flat = flattened(old.places, outline, old.quads, old.places.size());
        woven.patch = offer.patch;
        woven.quads = weaver.quads;
        woven.points = Cloth::drawn(old.places, outline, old.quads, flat, weaver);
        return isGood(woven, old);
    }

    bool drawnOnOtherSide(const Offer& offer, const WovenPatch& woven, WovenPatch& twin) const {
        const Numbers& outline = offer.twin.outline;
        twin.patch = offer.twin;
        twin.quads = woven.quads;
        for (Quad& quad : twin.quads) std::reverse(quad.begin(), quad.end());
        if (hasTwice(outline, twin.quads)) return false;
        for (int vertex : outline) twin.points.push_back(points[vertex]);
        for (size_t i = outline.size(); i < woven.points.size(); i++) {
            Vector place = woven.points[i], at, normal;
            place.x = -place.x + 2 * mirror;
            onSurface(place, at, normal);
            twin.points.push_back(at);
        }
        return isGood(twin, before(offer.twin));
    }

    // What was foretold is wrong where a strip passes an edge of three quads, and two edits could
    // undo each other for ever. So the strips are read before the change is made.
    bool pays(const Offer& offer, const WovenPatch& woven, const WovenPatch& twin,
              const Change& change) const {
        std::vector<Quad> after;
        for (int i : living)
            if (!isIn(offer, i)) after.push_back(quads[i]);
        int vertices = points.size();
        for (const WovenPatch* one : {&woven, &twin}) {
            const Numbers& outline = one->patch.outline;
            for (Quad quad : one->quads) {
                for (int& vertex : quad)
                    vertex = vertex < (int)outline.size() ? outline[vertex] : vertices + vertex;
                after.push_back(quad);
            }
            vertices += one->points.size();
        }
        const double won = (share - Strips(vertices, after).share()) / share;
        return won - kWorthOfIrregular * change.irregular > kLeastWorth;
    }

    void apply(const Offer& offer, const WovenPatch& woven, const WovenPatch& twin) {
        const int first = points.size();
        replace(woven);
        const int firstOfTwin = points.size();
        if (offer.both) replace(twin);
        mates.resize(points.size(), -1);
        if (offer.both) {
            for (int i = first; i < firstOfTwin; i++) {
                mates[i] = i - first + firstOfTwin;
                mates[i - first + firstOfTwin] = i;
            }
        }
        for (const QuadPatch* patch : {&offer.patch, &offer.twin})
            for (int vertex : patch->inside) mates[vertex] = -1;
        strips = readStrips();
        sum = strips.length() * strips.length();
        share = strips.share();
        collect(irregularNear(offer, first));
    }

    // The irregular vertices at most two edges away from what was filled again.
    Numbers irregularNear(const Offer& offer, int first) const {
        Numbers near = offer.patch.outline, next;
        near.insert(near.end(), offer.twin.outline.begin(), offer.twin.outline.end());
        for (size_t i = first; i < points.size(); i++) near.push_back(i);
        for (int step = 0; step < 2; step++) {
            sortOnce(near);
            for (size_t i = 0, count = near.size(); i < count; i++) {
                beside(near[i], next);
                near.insert(near.end(), next.begin(), next.end());
            }
        }
        sortOnce(near);
        Numbers found;
        for (int vertex : near)
            if (irregular(vertex)) found.push_back(vertex);
        return found;
    }
};

}  // namespace

// Everything in quads. `mates`: the vertex on the other side of `mirror`, below zero for none.
API void* rejoined_mesh(const void* shape, int count, const double* places, int quadCount,
                        const int* quads, const int* mates, double mirror, int guideCount,
                        const double* guides, const double* ways) {
    Loom loom(*static_cast<const WideTree*>(shape), count, places, quadCount, quads, mates, mirror,
              {{vectors(guides), vectors(guides) + guideCount},
               {vectors(ways), vectors(ways) + guideCount}});
    loom.run();
    auto made = std::make_unique<MadeMesh>();
    made->points = loom.points;
    for (size_t i = 0; i < loom.quads.size(); i++)
        if (loom.alive[i])
            made->quads.insert(made->quads.end(), loom.quads[i].begin(), loom.quads[i].end());
    return made.release();
}
