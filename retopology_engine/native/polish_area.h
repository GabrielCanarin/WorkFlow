// An area with straight rows as its sides, and how it is laid again.
#pragma once
#include <cmath>
#include <map>
#include <optional>
#include <queue>
#include <set>
#include <vector>

#include "flat_patch.h"
#include "polish_easing.h"
#include "polish_world.h"

namespace {

// The mesh with the guide that each vertex lies on, or -1. An edge on a guide is in `guideEdges`.
struct GuidedMesh {
    RefillMesh mesh;
    Numbers guides;

    void findGuides(const PolishWorld& world) {
        constexpr double kNear = .3, kAlong = .9;
        const double near = kNear * world.quad;
        guides.assign(mesh.points.size(), -1);
        mesh.guideEdges.clear();
        int last = -1;
        double away;
        std::vector<int> nearest(mesh.points.size(), -1);
        for (size_t i = 0; i < mesh.points.size(); i++) {
            if (!mesh.valence(i)) continue;
            const int place = world.nearGuides.nearest(single(mesh.points[i]), last, away);
            if (place >= 0 && away < near) nearest[i] = world.guideAt(place);
        }
        std::vector<Quad> alive;
        for (size_t i = 0; i < mesh.quads.size(); i++)
            if (mesh.alive[i]) alive.push_back(mesh.quads[i]);
        for (auto [one, other] : edgesOf(alive)) {
            if (nearest[one] < 0 || nearest[one] != nearest[other]) continue;
            const Vector a = mesh.points[one], b = mesh.points[other];
            const Vector sum = a + b, middle{sum.x / 2, sum.y / 2, sum.z / 2};
            const int place = world.nearGuides.nearest(single(middle), last, away);
            if (away >= near || std::fabs(dot(world.guideWays[place], direct(b - a))) <= kAlong)
                continue;
            mesh.guideEdges.insert(edgeKey(one, other));
            guides[one] = guides[other] = nearest[one];
        }
    }
};

// A guide that runs through an area: where it comes in, and where it goes out, or -1 for one that
// ends inside, near `end`.
struct GuideWay {
    int guide, from, to;
    Vector end;
};

// An area with the two rings of quads round it. Its outline comes first, then the vertices inside,
// then those beyond.
struct Area {
    Patch patch;
    EasyMesh mesh;
    // How many vertices the outline has, and quads the area.
    int around, quadCount;
    // How many edges of the whole mesh each vertex of the outline has.
    Numbers valences;
    std::vector<GuideWay> ways;
    // The middles of the edges on guides.
    Places guideMiddles;
    // A guide that closes inside is a cap or a rim, and is not to be flattened.
    bool holdsRing = false;
    std::vector<Flat> flat;

    Area(const GuidedMesh& whole, Marks& marks, const Patch& patch)
        : patch(patch), around(patch.outline.size()), quadCount(patch.quads.size()) {
        const RefillMesh& all = whole.mesh;
        vertices_ = patch.outline;
        vertices_.insert(vertices_.end(), patch.inside.begin(), patch.inside.end());
        const Numbers beyond = quadsBeyond(all, marks);
        Numbers others;
        for (int quad : beyond)
            others.insert(others.end(), all.quads[quad].begin(), all.quads[quad].end());
        sortOnce(others);
        for (int i = 0; i < around; i++) valences.push_back(all.valence(vertices_[i]));
        mesh.firstFree = around;
        mesh.endFree = vertices_.size();
        for (size_t i = 0; i < vertices_.size(); i++) names_[vertices_[i]] = i;
        for (int vertex : others) {
            if (!names_.emplace(vertex, vertices_.size()).second) continue;
            vertices_.push_back(vertex);
        }
        for (int vertex : vertices_) {
            mesh.points.push_back(all.points[vertex]);
            mesh.guides.push_back(whole.guides[vertex]);
        }
        for (const Numbers& quads : {patch.quads, beyond})
            for (int number : quads) mesh.quads.push_back(named(all.quads[number]));
        flat = outlineFlat();
        flat.resize(mesh.endFree);
        placeInside(flat, around, own());
        findWays(whole);
    }

    std::vector<Quad> own() const { return {mesh.quads.begin(), mesh.quads.begin() + quadCount}; }

    // The outline as a polygon with as many corners as the area has.
    std::vector<Flat> outlineFlat() const {
        std::vector<Flat> places;
        const int sides = patch.corners.size();
        for (int side = 0; side < sides; side++) {
            std::vector<double> along{0};
            for (int i = 0; i < patch.lengths[side]; i++) {
                const int from = patch.corners[side] + i;
                const Vector step = mesh.points[(from + 1) % around] - mesh.points[from % around];
                along.push_back(along.back() + length(step));
            }
            const double begin = 2 * kPi * side / sides, end = 2 * kPi * (side + 1) / sides;
            const Flat a{std::cos(begin), std::sin(begin)}, b{std::cos(end), std::sin(end)};
            for (int i = 0; i < patch.lengths[side]; i++) {
                const double share =
                    along.back() > 0 ? along[i] / along.back() : i / (double)patch.lengths[side];
                places.push_back({a.x + (b.x - a.x) * share, a.y + (b.y - a.y) * share});
            }
        }
        return places;
    }

  private:
    Numbers vertices_;
    std::map<int, int> names_;

    Quad named(const Quad& quad) const {
        Quad own;
        for (int k = 0; k < 4; k++) own[k] = names_.at(quad[k]);
        return own;
    }

    Numbers quadsBeyond(const RefillMesh& all, Marks& marks) const {
        constexpr int kRings = 2;
        marks.begin(all, patch.quads);
        Numbers beyond, front = patch.quads;
        for (int ring = 0; ring < kRings; ring++) {
            Numbers next;
            for (int quad : front)
                for (int vertex : all.quads[quad])
                    for (int beside : all.around[vertex])
                        if (marks.markQuad(beside)) next.push_back(beside);
            beyond.insert(beyond.end(), next.begin(), next.end());
            front = next;
        }
        std::sort(beyond.begin(), beyond.end());
        return beyond;
    }

    void findWays(const GuidedMesh& whole) {
        // By the numbers of the whole mesh: the order of the edges is theirs.
        std::set<std::uint64_t> edges;
        const Numbers& outline = patch.outline;
        const std::set<int> border(outline.begin(), outline.end());
        for (int i = 0; i < mesh.endFree; i++) {
            const int vertex = vertices_[i];
            for (int number : whole.mesh.around[vertex]) {
                const Quad& quad = whole.mesh.quads[number];
                for (int k = 0; k < 4; k++) {
                    const int one = quad[k], other = quad[(k + 1) % 4];
                    if (one != vertex && other != vertex) continue;
                    const int there = names_.at(one == vertex ? other : one);
                    if (there < mesh.endFree && whole.mesh.guideEdges.count(edgeKey(one, other)))
                        edges.insert(edgeKey(one, other));
                }
            }
        }
        std::set<std::uint64_t> ring;
        for (int i = 0; i < around; i++)
            ring.insert(edgeKey(outline[i], outline[(i + 1) % around]));
        std::map<int, Numbers> beside;
        Numbers starts;
        for (std::uint64_t edge : edges) {
            const int one = edge >> 32, other = edge & 0xffffffff;
            const Vector sum = whole.mesh.points[one] + whole.mesh.points[other];
            guideMiddles.push_back({sum.x / 2, sum.y / 2, sum.z / 2});
            if (ring.count(edge)) continue;
            for (int vertex : {one, other})
                if (!beside.count(vertex)) starts.push_back(vertex);
            beside[one].push_back(other);
            beside[other].push_back(one);
        }
        std::set<int> seen;
        for (int start : starts)
            if (seen.insert(start).second) addWay(whole, beside, border, seen, start);
    }

    void addWay(const GuidedMesh& whole, std::map<int, Numbers>& beside,
                const std::set<int>& border, std::set<int>& seen, int start) {
        constexpr size_t kFewest = 3, kFewestInRing = 6;
        Numbers waiting{start}, met, ends;
        while (waiting.size()) {
            const int vertex = waiting.back();
            waiting.pop_back();
            met.push_back(vertex);
            for (int other : beside[vertex]) {
                if (border.count(other)) {
                    if (!std::count(met.begin(), met.end(), other)) met.push_back(other);
                } else if (seen.insert(other).second) {
                    waiting.push_back(other);
                }
            }
        }
        if (met.size() < kFewest) return;
        for (int vertex : met)
            if (border.count(vertex)) ends.push_back(vertex);
        if (ends.empty()) {
            holdsRing |= met.size() >= kFewestInRing &&
                         std::all_of(met.begin(), met.end(),
                                     [&](int vertex) { return beside[vertex].size() > 1; });
            return;
        }
        const Places& points = whole.mesh.points;
        const Vector from = points[ends[0]];
        const int farthest = *std::max_element(met.begin(), met.end(), [&](int one, int other) {
            return length(points[one] - from) < length(points[other] - from);
        });
        ways.push_back({whole.guides[start], names_.at(ends[0]),
                        ends.size() > 1 ? names_.at(ends[1]) : -1, points[farthest]});
    }
};

// The cheapest way for a guide through quads that were laid anew.
class GuideRoute {
  public:
    GuideRoute(const PolishWorld& world, const EasyMesh& mesh)
        : world_(world), mesh_(mesh), beside_(mesh.points.size()) {
        for (auto [one, other] : edgesOf(mesh.quads)) {
            beside_[one].push_back(other);
            beside_[other].push_back(one);
        }
    }

    // The vertices from the end back to the start. Empty when there is no way inside.
    Numbers find(const GuideWay& way) const {
        const int to = way.to < 0 ? nearest(way.end) : way.to;
        std::map<int, double> cost{{way.from, 0}}, off;
        std::map<int, int> before;
        using Step = std::pair<double, int>;
        std::priority_queue<Step, std::vector<Step>, std::greater<Step>> waiting;
        waiting.push({0, way.from});
        while (!waiting.empty()) {
            const auto [so_far, vertex] = waiting.top();
            waiting.pop();
            if (vertex == to) break;
            if (so_far > cost[vertex]) continue;
            for (int next : beside_[vertex]) {
                if (next >= mesh_.endFree || (next < mesh_.firstFree && next != to)) continue;
                if (!off.count(next)) off[next] = offGuide(way.guide, next);
                const double there = so_far + 1 + kAside * (off[next] * off[next]);
                const auto known = cost.find(next);
                if (known != cost.end() && there >= known->second) continue;
                cost[next] = there;
                before[next] = vertex;
                waiting.push({there, next});
            }
        }
        if (!cost.count(to)) return {};
        Numbers route{to};
        while (route.back() != way.from) route.push_back(before[route.back()]);
        return route;
    }

  private:
    // What a vertex costs beside its edge, by the square of its distance from the guide in quads,
    // how far that is looked for, and what counts beyond.
    static constexpr double kAside = 3, kFar = 4, kBeyond = 9;

    const PolishWorld& world_;
    const EasyMesh& mesh_;
    std::vector<Numbers> beside_;

    double offGuide(int guide, int vertex) const {
        double away;
        const int found = world_.onGuide(guide, mesh_.points[vertex], kFar * world_.quad, &away);
        return (found < 0 ? kBeyond * world_.quad : away) / world_.quad;
    }

    int nearest(Vector place) const {
        int found = 0;
        for (int i = 1; i < mesh_.endFree; i++)
            if (length(mesh_.points[i] - place) < length(mesh_.points[found] - place)) found = i;
        return found;
    }
};

// The area with another filling, not yet eased. Nothing when a guide has no way through it.
struct LaidArea {
    EasyMesh mesh;
    int quadCount;
};

[[maybe_unused]] std::optional<LaidArea> laidAs(const PolishWorld& world, const Area& area,
                                                const Filling& filling) {
    const int around = area.around, was = area.mesh.endFree;
    const Weaver weaver(area.patch.lengths, filling);
    LaidArea laid{{}, (int)weaver.quads.size()};
    EasyMesh& mesh = laid.mesh;
    std::vector<Flat> flat = area.outlineFlat();
    flat.resize(weaver.vertices);
    placeInside(flat, around, weaver.quads);
    mesh.points.assign(area.mesh.points.begin(), area.mesh.points.begin() + around);
    lift({flat.begin() + around, flat.end()}, area.flat, area.own(), area.mesh.points, mesh.points);
    mesh.points.insert(mesh.points.end(), area.mesh.points.begin() + was, area.mesh.points.end());
    mesh.firstFree = around;
    mesh.endFree = weaver.vertices;
    mesh.guides.assign(mesh.points.size(), -1);
    std::copy(area.mesh.guides.begin(), area.mesh.guides.begin() + around, mesh.guides.begin());
    mesh.quads = weaver.quads;
    for (size_t i = area.quadCount; i < area.mesh.quads.size(); i++) {
        Quad quad = area.mesh.quads[i];
        for (int& vertex : quad)
            if (vertex >= around) vertex += weaver.vertices - was;
        mesh.quads.push_back(quad);
    }
    if (area.ways.empty()) return laid;
    const GuideRoute route(world, mesh);
    for (const GuideWay& way : area.ways) {
        const Numbers found = route.find(way);
        if (found.empty()) return std::nullopt;
        for (int vertex : found)
            if (vertex >= around) mesh.guides[vertex] = way.guide;
    }
    return laid;
}

}  // namespace
