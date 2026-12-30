// What an area looks like with the quads round it: the less the better. A filling is only of use
// when it is better than what there is, and every part of the mark only adds to it, so it is given
// up as soon as it is worse.
#pragma once
#include <array>
#include <cmath>
#include <vector>

#include "polish_area.h"

namespace {

struct AreaMark {
    double score = 0;
    // How far the area goes away from where it was, in quads and in hundredths of one.
    double away = 0;
    // Edges on guides that were lost, irregular vertices, and quads that fold or crease.
    int guidesLost = 0, irregular = 0, folds = 0;
};

[[maybe_unused]] inline double ramp(double x, double low, double high) {
    const double share = (x - low) / (high - low);
    return share < 0 ? 0 : share > 1 ? 1 : share;
}
[[maybe_unused]] inline double degrees(double cosine) {
    return std::acos(std::max(-1., std::min(1., cosine))) * (180 / kPi);
}

class AreaJudge {
  public:
    AreaJudge(const PolishWorld& world, const Area& area) : world_(world), area_(area) {
        inside_.assign(area.around, 0);
        for (auto [one, other] : edgesOf(area.mesh.quads))
            for (int vertex : {one, other})
                if (vertex < area.around) inside_[vertex]++;
        for (int i = 0; i < area.quadCount; i++) {
            const Vector middle = middleOf(area.mesh.points, area.mesh.quads[i]);
            middles_.push_back(single(middle));
        }
        for (const auto& row :
             edgesOf({area.mesh.quads.begin() + area.quadCount, area.mesh.quads.end()}))
            beyond_.push_back(row);
    }

    // The mark of the area as it is: the others are compared with it.
    AreaMark first(const EasyMesh& mesh, int quad_count) {
        AreaMark mark;
        creased_ = -1;
        give(mesh, quad_count, kAnything, mark);
        return mark;
    }

    // False when the filling is worse than `worst`.
    bool give(const EasyMesh& mesh, int quad_count, double worst, AreaMark& mark);

    // The least that a filling can cost: its irregular vertices, known before it is laid.
    double least(const Filling& filling) const {
        const Weaver weaver(area_.patch.lengths, filling);
        Numbers valences(weaver.vertices, 0);
        for (auto [one, other] : edgesOf(weaver.quads)) {
            valences[one]++;
            valences[other]++;
        }
        for (auto [one, other] : beyond_) {
            if (other < area_.around && isOutline(one, other)) continue;
            for (int vertex : {one, other})
                if (vertex < area_.around) valences[vertex]++;
        }
        double extra = 0;
        for (int i = 0; i < weaver.vertices; i++) extra += std::abs(inWhole(i, valences[i]) - 4);
        return kIrregular * extra;
    }

    static constexpr double kAnything = 1e300;
    // What a comparison of two sums may be off by.
    static constexpr double kRounding = 1e-6;

  private:
    // What an irregular vertex costs for each edge too many or too few, a quad that folds, one off
    // the shape, a place of the old area that is not covered and a guide edge that is lost.
    static constexpr double kIrregular = 5, kFold = 8, kOffShape = 3, kUncovered = 6, kLost = 2.5;
    // Creases: the angle from which an edge is one, how many quads of them more are free, and what
    // the others cost, with a fine that leaves such a filling no chance.
    static constexpr double kCrease = 50, kFreeCrease = 1, kCreased = 4, kCreaseFine = 20;
    static constexpr int kCreaseFolds = 50;

    const PolishWorld& world_;
    const Area& area_;
    // Of the edges of each vertex of the outline, how many run in the area or right round it.
    Numbers inside_;
    std::vector<Single> middles_;
    std::vector<VertexPair> beyond_;
    double creased_ = -1;
    // The nearest guide place of the quads beyond, which stay where they are.
    struct NearGuide {
        int place;
        double away;
    };
    std::vector<NearGuide> guidesBeyond_;

    bool isOutline(int one, int other) const {
        const int around = area_.around;
        return (one + 1) % around == other || (other + 1) % around == one;
    }
    // The edges that a vertex would have in the whole mesh.
    int inWhole(int vertex, int valence) const {
        if (vertex >= area_.around) return valence;
        return area_.valences[vertex] + valence - inside_[vertex];
    }

    double irregularCost(const EasyMesh& mesh, const Numbers& valences, int& count) const;
    double coveredCost(const EasyMesh& mesh, AreaMark& mark) const;
    double lostCost(const EasyMesh& mesh, const std::vector<VertexPair>& edges, int& lost) const;
    double creases(const EasyMesh& mesh) const;
    NearGuide nearGuide(const EasyMesh& mesh, size_t number, size_t own, int& last);
};

// How the sides of a few quads go on in each other.
struct SideLinks {
    std::vector<VertexPair> edges;
    Numbers valences;
    std::vector<char> rim;
    // The side that goes straight on past the end of each one, or -1. Side 4 * quad + corner.
    Numbers onward;

    explicit SideLinks(const EasyMesh& mesh)
        : valences(mesh.points.size(), 0), rim(mesh.points.size(), 0) {
        const int count = 4 * mesh.quads.size();
        std::vector<std::pair<std::uint64_t, int>> sides(count);
        for (int side = 0; side < count; side++)
            sides[side] = {edgeKey(start(mesh, side), end(mesh, side)), side};
        std::sort(sides.begin(), sides.end());
        Numbers across(count, -1);
        for (int i = 0; i < count;) {
            int next = i + 1;
            for (; next < count && sides[next].first == sides[i].first; next++) {
                across[sides[next - 1].second] = sides[next].second;
                across[sides[next].second] = sides[next - 1].second;
            }
            const VertexPair edge(sides[i].first >> 32, sides[i].first & 0xffffffff);
            edges.push_back(edge);
            for (int vertex : {edge.first, edge.second}) {
                valences[vertex]++;
                if (next == i + 1) rim[vertex] = 1;
            }
            i = next;
        }
        onward.assign(count, -1);
        for (int side = 0; side < count; side++) {
            const int at = end(mesh, side), other = across[following(side)];
            if (valences[at] == 4 && !rim[at] && other >= 0) onward[side] = following(other);
        }
    }

    static int following(int side) { return (side & ~3) | ((side + 1) & 3); }
    static int start(const EasyMesh& mesh, int side) { return mesh.quads[side / 4][side % 4]; }
    static int end(const EasyMesh& mesh, int side) { return start(mesh, following(side)); }
};

// How uneven the rows are at each quad: how much longer one edge is than the next, as a logarithm,
// and how much a row bends, in degrees.
struct RowFlaws {
    std::vector<double> jumps, bends;

    RowFlaws(const EasyMesh& mesh, const SideLinks& links)
        : jumps(mesh.quads.size(), 0.), bends(mesh.quads.size(), 0.) {
        const Places& points = mesh.points;
        Places normals(points.size(), Vector{0, 0, 0});
        for (const Quad& quad : mesh.quads) {
            const Vector across = acrossQuad(points, quad);
            for (int vertex : quad) normals[vertex] = normals[vertex] + across;
        }
        for (Vector& normal : normals) normal = direct(normal);
        for (int side = 0; side < (int)links.onward.size(); side++) {
            const int next = links.onward[side];
            if (next < 0) continue;
            const int at = SideLinks::end(mesh, side);
            const Vector one = points[at] - points[SideLinks::start(mesh, side)];
            const Vector other =
                points[SideLinks::end(mesh, next)] - points[SideLinks::start(mesh, next)];
            const Vector normal = normals[at];
            const double jump = std::fabs(std::log(length(one) / length(other)));
            const double bend = degrees(dot(direct(one - dot(one, normal) * normal),
                                            direct(other - dot(other, normal) * normal)));
            for (int quad : {side / 4, next / 4}) {
                jumps[quad] = std::max(jumps[quad], jump);
                bends[quad] = std::max(bends[quad], bend);
            }
        }
    }
};

// What a quad costs by its own shape and its place in the rows. `way`: of the guide that runs near
// it, or null.
[[maybe_unused]] double quadCost(const Places& points, const Quad& quad, double jump, double bend,
                                 const Vector* way) {
    double lengths[4], crooked = 0;
    for (int k = 0; k < 4; k++) lengths[k] = length(points[quad[(k + 1) % 4]] - points[quad[k]]);
    for (int k = 0; k < 4; k++) {
        const Vector after = points[quad[(k + 1) % 4]] - points[quad[k]];
        const Vector before = points[quad[(k + 3) % 4]] - points[quad[k]];
        const double cosine = dot(after, before) / (lengths[k] * lengths[(k + 3) % 4] + 1e-12);
        crooked = std::max(crooked, std::fabs(degrees(cosine) - 90));
    }
    const double taper = std::exp(std::max(std::fabs(std::log(lengths[0] / lengths[2])),
                                           std::fabs(std::log(lengths[1] / lengths[3]))));
    double aslant = 0;
    if (way) {
        const Vector normal = facingOf(points, quad);
        const Vector along = direct(*way - dot(*way, normal) * normal);
        const Vector row =
            direct(points[quad[1]] - points[quad[0]] + points[quad[2]] - points[quad[3]]);
        const double angle = degrees(std::fabs(dot(row, along)));
        aslant = std::min(angle, 90 - angle);
    }
    const double cost = ramp(crooked, 15, 60) + .7 * ramp(std::exp(jump), 1.2, 2.4) +
                        .6 * ramp(bend, 8, 40) + .5 * ramp(taper, 1.2, 2.4) +
                        .8 * ramp(aslant, 8, 35);
    // A side without length.
    return std::isnan(cost) ? 3 : cost;
}

inline bool AreaJudge::give(const EasyMesh& mesh, int quad_count, double worst, AreaMark& mark) {
    constexpr double kGuideReach = 3;
    const double most = worst + kRounding;
    const size_t own = quad_count, count = mesh.quads.size();
    const SideLinks links(mesh);
    mark = AreaMark();
    const double irregular = irregularCost(mesh, links.valences, mark.irregular);
    if (irregular > most) return false;
    const RowFlaws rows(mesh, links);
    std::vector<double> costs(count);
    double sum = irregular;
    int last = -1;
    // The quads beyond first: they need no search.
    for (size_t i = 0; i < count; i++) {
        const size_t quad = (own + i) % count;
        const NearGuide near = nearGuide(mesh, quad, own, last);
        const bool reached = near.place >= 0 && near.away / world_.quad < kGuideReach;
        costs[quad] = quadCost(mesh.points, mesh.quads[quad], rows.jumps[quad], rows.bends[quad],
                               reached ? &world_.guideWays[near.place] : nullptr);
        sum += costs[quad];
        if (sum > most) return false;
    }
    double score = 0;
    for (double cost : costs) score += cost;
    score += irregular;
    double off = 0;
    int last_triangle = -1;
    for (size_t i = 0; i < own; i++) {
        const Quad& quad = mesh.quads[i];
        const Vector across = acrossQuad(mesh.points, quad);
        bool folds = false;
        for (int k = 0; k < 4; k++) {
            const Vector place = mesh.points[quad[k]];
            const Vector turn = cross(mesh.points[quad[(k + 1) % 4]] - place,
                                      mesh.points[quad[(k + 3) % 4]] - place);
            folds |= dot(turn, across) <= 0;
        }
        mark.folds += folds;
        const auto hit = world_.surface.nearest(single(middleOf(mesh.points, quad)), last_triangle);
        off += ramp(double(std::sqrt(hit.squared)) / world_.quad, .25, .8);
    }
    score = score + kFold * mark.folds + kOffShape * off;
    if (score > most) return false;
    const double lost = kLost * lostCost(mesh, links.edges, mark.guidesLost);
    if (score + lost > most) return false;
    mark.score = score + kUncovered * coveredCost(mesh, mark) + lost;
    const double creased = creases(mesh);
    if (creased_ < 0) {
        creased_ = creased;
    } else if (creased - creased_ > kFreeCrease) {
        mark.score += kCreased * (creased - creased_) + kCreaseFine;
        mark.folds += kCreaseFolds;
    }
    return true;
}

inline double AreaJudge::irregularCost(const EasyMesh& mesh, const Numbers& valences,
                                       int& count) const {
    // In quads: two nearer to each other than this count for more.
    constexpr double kClose = 2.5;
    Numbers found, extra;
    for (int i = 0; i < mesh.endFree; i++) {
        const int valence = inWhole(i, valences[i]);
        if (valence == 4) continue;
        found.push_back(i);
        extra.push_back(std::abs(valence - 4));
    }
    count = found.size();
    double cost = 0;
    for (size_t i = 0; i < found.size(); i++) {
        double nearest = 1e300;
        for (size_t k = 0; k < found.size(); k++)
            if (k != i)
                nearest = std::min(nearest, length(mesh.points[found[i]] - mesh.points[found[k]]));
        const bool close = found.size() > 1 && nearest / world_.quad < kClose;
        const bool on_guide = found[i] >= area_.around && mesh.guides[found[i]] >= 0;
        cost += kIrregular * extra[i] * (1. + .5 * close + .5 * on_guide);
    }
    return cost;
}

inline AreaJudge::NearGuide AreaJudge::nearGuide(const EasyMesh& mesh, size_t number, size_t own,
                                                 int& last) {
    if (number >= own && number - own < guidesBeyond_.size()) return guidesBeyond_[number - own];
    NearGuide near;
    const Vector middle = middleOf(mesh.points, mesh.quads[number]);
    near.place = world_.nearGuides.nearest(single(middle), last, near.away);
    if (number >= own) guidesBeyond_.push_back(near);
    return near;
}

// The guide edges there were and are no more: none of the vertices and middles of edges is near.
inline double AreaJudge::lostCost(const EasyMesh& mesh, const std::vector<VertexPair>& edges,
                                  int& lost) const {
    constexpr double kNear = .35;
    if (area_.guideMiddles.empty()) return 0;
    Places places = mesh.points;
    for (auto [one, other] : edges) {
        const Vector sum = mesh.points[one] + mesh.points[other];
        places.push_back({sum.x / 2, sum.y / 2, sum.z / 2});
    }
    double cost = 0;
    for (Vector middle : area_.guideMiddles) {
        const Single from = single(middle);
        float least = INFINITY;
        for (Vector place : places) {
            const Single way = single(place) - from;
            least = std::min(least, dot(way, way));
        }
        const double away = double(std::sqrt(least)) / world_.quad;
        cost += ramp(away, .3, .45);
        lost += away > kNear;
    }
    return cost;
}

// The quads there were, seen from the mesh as it is now.
inline double AreaJudge::coveredCost(const EasyMesh& mesh, AreaMark& mark) const {
    Numbers corners;
    for (const Quad& quad : mesh.quads) {
        bool sharp[4];
        const Vector across = acrossQuad(mesh.points, quad);
        for (int k = 0; k < 4; k++) {
            const Vector place = mesh.points[quad[k]];
            const Vector turn = cross(mesh.points[quad[(k + 1) % 4]] - place,
                                      mesh.points[quad[(k + 3) % 4]] - place);
            sharp[k] = dot(turn, across) > 0;
        }
        // Blender cuts a quad from its second corner to its fourth, but not where that would leave
        // it.
        const bool from_first = sharp[1] && (!sharp[0] || (!sharp[2] && sharp[3]));
        const std::array<int, 6> cut = from_first ? std::array<int, 6>{0, 1, 2, 0, 2, 3}
                                                  : std::array<int, 6>{3, 0, 1, 1, 2, 3};
        for (int k : cut) corners.push_back(quad[k]);
    }
    const SingleTree tree(mesh.points.data(), corners.data(), corners.size() / 3);
    double cost = 0, most = 0;
    int last = -1;
    for (Single middle : middles_) {
        const double away = double(std::sqrt(tree.nearest(middle, last).squared)) / world_.quad;
        cost += ramp(away, .25, .8);
        most = std::max(most, away);
    }
    mark.away = std::round(most * 100) / 100;
    return cost;
}

// The length of the edges at which the mesh bends sharply, twice where it turns back.
inline double AreaJudge::creases(const EasyMesh& mesh) const {
    const double sharp = std::cos(kCrease * kPi / 180);
    SideTable quads;
    quads.open(4 * mesh.quads.size());
    Places normals;
    for (size_t i = 0; i < mesh.quads.size(); i++) {
        normals.push_back(facingOf(mesh.points, mesh.quads[i]));
        for (int k = 0; k < 4; k++) quads.at(mesh.quads[i][k], mesh.quads[i][(k + 1) % 4]) = i + 1;
    }
    double total = 0;
    for (size_t i = 0; i < mesh.quads.size(); i++) {
        for (int k = 0; k < 4; k++) {
            const int from = mesh.quads[i][k], to = mesh.quads[i][(k + 1) % 4];
            if (from >= to) continue;
            const int other = quads.get(to, from, 0) - 1;
            if (other < 0) continue;
            const double cosine = dot(normals[i], normals[other]);
            if (cosine < sharp)
                total +=
                    length(mesh.points[from] - mesh.points[to]) / world_.quad * (1 + (cosine < 0));
        }
    }
    return total;
}

}  // namespace
