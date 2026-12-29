// Eases a piece of mesh: rows run on without a bend, quads get square corners, widths change
// little by little, what lies along a guide goes onto it, and all of it stays on the shape.
#pragma once
#include <map>
#include <memory>
#include <set>

#include "line_world.h"
#include "piece_pulls.h"
#include "quad_folds.h"

namespace {

using Places = std::vector<Vector>;

// A vertex that follows a guide.
struct Follower {
    int vertex, guide;
};

struct Piece {
    std::shared_ptr<const PieceNet> net;
    std::shared_ptr<const PullPlan> plan;
    Places points;
    std::vector<char> isFree;
    // How many edges each vertex has in the whole mesh. Four at an open border: nothing is wrong
    // with a vertex there.
    Numbers valence;
    // Vertices one after the other that were laid along a guide, and which one.
    Numbers cut;
    int guide = -1;
    std::vector<Follower> followers;

    double cost = 0;
    int folds = 0;

    bool isIrregular(int vertex) const { return valence[vertex] != 4 && valence[vertex] > 0; }
};

[[maybe_unused]] int foldsOf(const PieceNet& net, const Places& points) {
    int count = 0;
    for (const Quad& quad : net.quads) count += folded(quad.data(), points.data());
    return count;
}

[[maybe_unused]] Places normalsOf(const PieceNet& net, const Places& points) {
    Places normals(points.size(), Vector{0, 0, 0});
    for (const Quad& quad : net.quads) {
        const Vector normal =
            unit(cross(points[quad[2]] - points[quad[0]], points[quad[3]] - points[quad[1]]));
        for (int vertex : quad) normals[vertex] = normals[vertex] + normal;
    }
    for (Vector& normal : normals) normal = unit(normal);
    return normals;
}

// The edges of a piece side by side, to look through all of them quickly.
class EdgeTable {
  public:
    std::vector<double> length;

    // `more`: added to the length before the direction is divided by it.
    EdgeTable(const PieceNet& net, const Places& points, double more)
        : length(net.edges.size()), reached(length.size()) {
        for (auto* own : {&x, &y, &z, &alongX, &alongY, &alongZ}) own->resize(length.size());
        for (size_t i = 0; i < length.size(); i++) {
            const Vector start = points[net.edges[i][0]], way = points[net.edges[i][1]] - start;
            length[i] = ::length(way) + more;
            const Vector along = more > 0 ? (1 / length[i]) * way : unit(way);
            x[i] = start.x;
            y[i] = start.y;
            z[i] = start.z;
            alongX[i] = along.x;
            alongY[i] = along.y;
            alongZ[i] = along.z;
        }
    }

    // Every edge that runs along `way`, by the cosine between them, and that may be nearer to the
    // place than `far`.
    template <class Visit>
    void along(Vector place, Vector way, double cosine, double far, Visit visit) {
        const int count = length.size();
        for (int i = 0; i < count; i++) {
            const double a = place.x - x[i], b = place.y - y[i], c = place.z - z[i];
            const double reach = far + length[i];
            const double turn = way.x * alongX[i] + way.y * alongY[i] + way.z * alongZ[i];
            const double beyond = a * a + b * b + c * c - reach * reach;
            reached[i] = turn * turn > cosine * cosine && beyond <= 0 ? 0. : 1.;
        }
        for (int i = 0; i < count; i++)
            if (reached[i] == 0) visit(i);
    }

  private:
    std::vector<double> x, y, z, alongX, alongY, alongZ;
    // Zero for an edge in reach: a number as wide as the others, so that eight go at a time.
    std::vector<double> reached;
};

class Easing {
  public:
    // `places`: the places of guides near the piece. `reach`: in quads, how near an edge follows a
    // guide.
    Easing(const LineWorld& world, Piece& piece, const Numbers& places, double reach)
        : world(world),
          piece(piece),
          net(*piece.net),
          places(places),
          reach(reach),
          points(piece.points) {}

    // With the followers that are given, or with those that are found.
    void run(int turns, const std::vector<Follower>* given) {
        if (!piece.plan) piece.plan = std::make_shared<PullPlan>(net, piece.isFree);
        if (given)
            piece.followers = *given;
        else
            findFollowers();
        findOwnPlaces();
        findWidths();
        found.assign(points.size(), Vector{1e30, 1e30, 1e30});
        for (int turn = 0;; turn++) {
            normals = normalsOf(net, points);
            findFeet(turn > 0);
            if (turn == turns) break;
            pullToGuides(turn);
            // At the end the shape holds more than anything else.
            step(turn < turns - 3 ? 1. : 3.);
        }
        if (foldsOf(net, feet) <= foldsOf(net, points)) points = feet;
        piece.points = points;
    }

  private:
    struct GuidePull {
        int vertex;
        Vector place, way;
        double weight;
    };
    // A follower that is free, and the places of its guide.
    struct Drawn {
        int vertex;
        Numbers places;
    };

    const LineWorld& world;
    Piece& piece;
    const PieceNet& net;
    const Numbers& places;
    const double reach;
    Places points, normals, feet, found;
    std::vector<Drawn> drawn;
    std::vector<GuidePull> guidePulls;
    std::vector<double> widths;

    // The vertices of the edges that have places of a guide on nearly half of their length.
    void findFollowers() {
        constexpr double kAlong = .82, kFarForCut = 2, kOnCut = 1.1, kShare = .45;
        EdgeTable table(net, points, 0);
        const std::vector<char> isCut = cutEdges();
        std::map<std::pair<int, int>, int> count;
        for (int number : places) {
            const Vector place = world.places[number];
            const int guide = world.guideOf[number];
            const bool own = !isCut.empty() && guide == piece.guide;
            double nearest = 1e9, nearestCut = 1e9;
            int edge = -1, cutEdge = -1;
            table.along(place, world.ways[number], kAlong, (own ? kFarForCut : reach) * world.quad,
                        [&](int i) {
                            const auto [start, end] = net.edges[i];
                            const double away =
                                toSegment(place, points[start], points[end]) / world.quad;
                            if (away < nearest) {
                                nearest = away;
                                edge = i;
                            }
                            if (own && isCut[i] && away < nearestCut) {
                                nearestCut = away;
                                cutEdge = i;
                            }
                        });
            // The new edges along this guide count for more than others that lie nearer.
            if (own && nearestCut < kOnCut) {
                nearest = nearestCut * .5;
                edge = cutEdge;
            }
            if (nearest < reach) count[{edge, guide}]++;
        }
        piece.followers.clear();
        std::set<std::pair<int, int>> seen;
        for (const auto& [which, times] : count) {
            const auto [edge, guide] = which;
            if (times * world.step <= kShare * table.length[edge]) continue;
            for (int vertex : net.edges[edge])
                if (seen.insert({vertex, guide}).second) piece.followers.push_back({vertex, guide});
        }
    }

    // Marks the edges between one vertex of the cut and the next.
    std::vector<char> cutEdges() const {
        if (piece.cut.size() < 2) return {};
        std::vector<char> marked(net.edges.size(), 0);
        for (size_t i = 0; i + 1 < piece.cut.size(); i++) {
            const auto [low, high] = std::minmax(piece.cut[i], piece.cut[i + 1]);
            for (size_t k = 0; k < marked.size(); k++)
                if (net.edges[k][0] == low && net.edges[k][1] == high) marked[k] = 1;
        }
        return marked;
    }

    void findOwnPlaces() {
        for (const Follower& follower : piece.followers) {
            if (!piece.isFree[follower.vertex]) continue;
            Drawn one{follower.vertex, {}};
            for (int number : places)
                if (world.guideOf[number] == follower.guide) one.places.push_back(number);
            drawn.push_back(one);
        }
    }

    // The width that each edge should have: evened along the rows and across them.
    void findWidths() {
        constexpr int kRounds = 20;
        constexpr double kNarrowest = .12, kStays = .4;
        std::vector<std::pair<int, int>> beside;
        for (int side = 0; side < net.sides(); side++)
            if (net.onward[side] >= 0)
                beside.push_back({net.edgeOf[side], net.edgeOf[net.onward[side]]});
        for (int quad = 0; quad < (int)net.quads.size(); quad++)
            for (int k = 0; k < 2; k++)
                beside.push_back({net.edgeOf[4 * quad + k], net.edgeOf[4 * quad + k + 2]});
        const int count = net.edges.size();
        std::vector<double> sum(count), neighbours(count, 0.);
        widths.resize(count);
        std::vector<char> stays(count);
        for (int i = 0; i < count; i++) {
            const auto [start, end] = net.edges[i];
            widths[i] =
                std::log(std::max(length(points[start] - points[end]), kNarrowest * world.quad));
            stays[i] = !piece.isFree[start] && !piece.isFree[end];
        }
        for (const auto& [one, other] : beside) {
            neighbours[one]++;
            neighbours[other]++;
        }
        for (int round = 0; round < kRounds; round++) {
            std::fill(sum.begin(), sum.end(), 0.);
            for (const auto& [one, other] : beside) {
                sum[one] += widths[other];
                sum[other] += widths[one];
            }
            for (int i = 0; i < count; i++)
                if (!stays[i])
                    widths[i] = kStays * widths[i] + .6 * sum[i] / std::max(neighbours[i], 1.);
        }
        for (double& width : widths) width = std::exp(width);
    }

    // The nearest place of the shape for each free vertex. The one found before bounds the search.
    void findFeet(bool again) {
        constexpr double kFar = .64, kFacing = .2;
        feet = points;
        for (size_t i = 0; i < points.size(); i++) {
            if (!piece.isFree[i]) continue;
            double within = kFar * world.quad * world.quad, squared;
            if (again) {
                const Vector way = points[i] - found[i];
                within = std::min(within, dot(way, way) * (1 + 1e-9) + 1e-18);
            }
            Vector place;
            const int triangle = world.shape.nearest(points[i], place, squared, within);
            if (triangle < 0) continue;
            found[i] = place;
            if (dot(world.shape.normals[triangle], normals[i]) > kFacing) feet[i] = place;
        }
    }

    // Every follower goes to the nearest place of its guide, or where that is far, less.
    void pullToGuides(int turn) {
        constexpr double kStrength = 5, kHalfAt = .8;
        guidePulls.clear();
        for (const Drawn& one : drawn) {
            double nearest = 1e300;
            int number = -1;
            for (int i : one.places) {
                const Vector way = world.places[i] - points[one.vertex];
                const double squared = dot(way, way);
                if (squared < nearest) {
                    nearest = squared;
                    number = i;
                }
            }
            if (number < 0) {
                guidePulls.push_back({one.vertex, points[one.vertex], {1, 0, 0}, 0});
                continue;
            }
            const double away = std::sqrt(nearest) / world.quad / kHalfAt;
            guidePulls.push_back(
                {one.vertex, world.places[number], world.ways[number],
                 kStrength * std::min(1., .4 + turn / 5.) / (1 + std::pow(away, 4))});
        }
    }

    void step(double onShape) {
        constexpr int kSolverTurns = 24;
        PullSystem system(*piece.plan);
        for (const auto& bend : piece.plan->bends) pullStraight(system, bend);
        for (const auto& square : piece.plan->squares) pullSquare(system, square);
        for (const auto& length : piece.plan->lengths) pullToWidth(system, length);
        for (const auto& pull : guidePulls) pullAcrossGuide(system, pull);
        for (int vertex : piece.plan->free) {
            const Vector normal = normals[vertex];
            double weight = 6 * onShape / world.quad;
            weight *= weight;
            system.add(system.ownSlot(vertex), pullAlong(normal, weight));
            system.push(vertex, (weight * dot(points[vertex] - feet[vertex], normal)) * normal);
        }
        const double holds = (.12 / world.quad) * (.12 / world.quad);
        const std::vector<Lanes> solved = system.solved(holds, kSolverTurns);
        Places ways(points.size(), Vector{0, 0, 0});
        for (size_t i = 0; i < solved.size(); i++)
            ways[piece.plan->free[i]] = {solved[i][0], solved[i][1], solved[i][2]};
        move(ways);
    }

    // A row goes on through a vertex without a bend and without a jump in width.
    void pullStraight(PullSystem& system, const PullPlan::Bend& bend) const {
        const Vector normal = normals[bend.middle], here = points[bend.middle];
        const Vector from = here - points[bend.before], to = points[bend.after] - here;
        const Vector fromFlat = unit(from - dot(from, normal) * normal);
        const Vector toFlat = unit(to - dot(to, normal) * normal);
        const double fromLength = length(from) + 1e-12, toLength = length(to) + 1e-12;
        const Vector along = unit(fromFlat + toFlat), aside = cross(normal, along);
        const double share = toLength / (fromLength + toLength), rest = 1 - share;
        const double narrow = .5 * (1 / fromLength + 1 / toLength);
        const double angle =
            std::acos(std::max(-1., std::min(1., dot(fromFlat, toFlat)))) * 57.29578;
        const double jump = std::fabs(std::log(fromLength / toLength));
        const double bent =
            2.2 * narrow * std::sqrt(1 + std::min((angle / 14) * (angle / 14), 30.));
        const double uneven = 2 * 2 / (fromLength + toLength) *
                              std::sqrt(1 + std::min((jump / .5) * (jump / .5), 8.));
        const Vector before = points[bend.before], after = points[bend.after];
        const double offLine =
            bent * bent * dot(here - share * before - (1 - share) * after, aside);
        const double offMiddle = uneven * uneven * dot(here - .5 * before - .5 * after, along);
        const Pull across = pullAlong(aside, bent * bent);
        const Pull onLine = pullAlong(along, uneven * uneven);
        const std::array<double, 6> acrossShares{
            1, -share, -rest, share * share, share * rest, rest * rest};
        const std::array<double, 6> onLineShares{1, -.5, -.5, .25, .25, .25};
        for (int i = 0; i < 6; i++) {
            Pull both;
            for (int axis = 0; axis < 3; axis++)
                both.columns[axis] =
                    acrossShares[i] * across.columns[axis] + onLineShares[i] * onLine.columns[axis];
            system.add(bend.slots[i], both);
        }
        system.push(bend.middle, offLine * aside + offMiddle * along);
        system.push(bend.before, (-share * offLine) * aside + (-.5 * offMiddle) * along);
        system.push(bend.after, (-rest * offLine) * aside + (-.5 * offMiddle) * along);
    }

    // The two middle lines of a quad stand square on each other, and its opposite sides are alike.
    void pullSquare(PullSystem& system, const PullPlan::Square& square) const {
        const Quad& quad = net.quads[square.quad];
        const Vector a = points[quad[0]], b = points[quad[1]], c = points[quad[2]],
                     d = points[quad[3]];
        const Vector along = .5 * (b - a + c - d), up = .5 * (d - a + c - b);
        const double wide = length(along) + 1e-12, high = length(up) + 1e-12;
        const Vector alongWay = (1 / wide) * along, upWay = (1 / high) * up;
        // Square on each other, both turned by the same angle.
        const Vector half = unit(alongWay + upWay), other = unit(alongWay - upWay);
        const Vector alongGoal = (wide * .70710678) * (half + other);
        const Vector upGoal = (high * .70710678) * (half - other);
        const double slant =
            std::fabs(std::asin(std::max(-1., std::min(1., dot(alongWay, upWay))))) * 57.29578;
        const double squareness = 1.6 * std::sqrt(1 + std::min((slant / 18) * (slant / 18), 20.));
        const double turnAlong = squareness / wide, turnUp = squareness / high;
        const Vector twist = a - b + c - d;
        auto evenness = [&](Vector way, double size) {
            const double taper = std::fabs(dot(twist, way)) / size;
            return std::sqrt(1 + std::min((taper / .4) * (taper / .4), 8.)) / size;
        };
        const double evenAlong = evenness(alongWay, wide), evenUp = evenness(upWay, high);
        const double twistAlong = evenAlong * evenAlong, twistUp = evenUp * evenUp;
        addSquare(system, square, pullAlong(alongWay, 1), pullAlong(upWay, 1),
                  {.25 * turnAlong * turnAlong, .25 * turnUp * turnUp, twistAlong, twistUp});
        const Vector tilt = (.5 * turnAlong * turnAlong * dot(along - alongGoal, upWay)) * upWay;
        const Vector lean = (.5 * turnUp * turnUp * dot(up - upGoal, alongWay)) * alongWay;
        const Vector uneven =
            (twistAlong * dot(twist, alongWay)) * alongWay + (twistUp * dot(twist, upWay)) * upWay;
        system.push(quad[0], uneven - tilt - lean);
        system.push(quad[1], tilt - lean - uneven);
        system.push(quad[2], tilt + lean + uneven);
        system.push(quad[3], lean - tilt - uneven);
    }

    struct SquareWeights {
        double turnAlong, turnUp, twistAlong, twistUp;
    };

    // The ten pairs of corners have only four different pulls among them.
    static void addSquare(PullSystem& system, const PullPlan::Square& square, const Pull& along,
                          const Pull& up, SquareWeights weights) {
        Pull same, first, across, second;
        for (int axis = 0; axis < 3; axis++) {
            const Lanes tilt = weights.turnAlong * up.columns[axis];
            const Lanes lean = weights.turnUp * along.columns[axis];
            const Lanes twist =
                weights.twistAlong * along.columns[axis] + weights.twistUp * up.columns[axis];
            same.columns[axis] = tilt + lean + twist;
            first.columns[axis] = lean - tilt - twist;
            across.columns[axis] = twist - tilt - lean;
            second.columns[axis] = tilt - lean - twist;
        }
        const std::array<const Pull*, 10> pulls{&same,   &first,  &across, &second, &same,
                                                &second, &across, &same,   &first,  &same};
        for (int i = 0; i < 10; i++) system.add(square.slots[i], *pulls[i]);
    }

    void pullToWidth(PullSystem& system, const PullPlan::Length& own) const {
        const auto [start, end] = net.edges[own.edge];
        const Vector along = points[end] - points[start];
        const double size = length(along), width = widths[own.edge];
        const Vector way = unit(along);
        double weight = 1.2 / width;
        weight *= weight;
        const Pull pull = pullAlong(way, weight);
        system.add(own.slots[0], pull);
        system.add(own.slots[1], pull, -1);
        system.add(own.slots[2], pull);
        system.push(end, (weight * (size - width)) * way);
        system.push(start, (-weight * (size - width)) * way);
    }

    // Along its guide a follower may go where it likes.
    void pullAcrossGuide(PullSystem& system, const GuidePull& pull) const {
        const int slot = system.ownSlot(pull.vertex);
        if (slot < 0) return;
        const Vector way = pull.way;
        const Vector other = std::fabs(way.x) < .7 ? Vector{1, 0, 0} : Vector{0, 1, 0};
        const Vector aside = unit(cross(way, other)), up = cross(way, aside);
        double weight = pull.weight / world.quad;
        weight *= weight;
        const Vector away = points[pull.vertex] - pull.place;
        for (Vector across : {aside, up}) system.add(slot, pullAlong(across, weight));
        for (Vector across : {aside, up})
            system.push(pull.vertex, (weight * dot(away, across)) * across);
    }

    // At most half a quad at once. Where a quad would fold its vertices go less far, and then
    // not at all.
    void move(Places& ways) {
        constexpr int kTries = 12, kShorterTries = 5;
        const int count = points.size();
        const Quads quads{(int)net.quads.size(), net.quads.data()->data()};
        std::vector<char> before(count), after(count);
        markFolded(quads, points.data(), before);
        for (Vector& way : ways) {
            const double size = length(way);
            if (size > .5 * world.quad) way = (.5 * world.quad / size) * way;
        }
        Places moved(count);
        auto go = [&] {
            for (int i = 0; i < count; i++) moved[i] = points[i] + ways[i];
        };
        for (int tries = 0; tries < kTries; tries++) {
            go();
            markFolded(quads, moved.data(), after);
            bool isNew = false;
            for (int i = 0; i < count; i++) {
                if (!after[i] || before[i]) continue;
                isNew = true;
                ways[i] = (tries < kShorterTries ? .4 : 0.) * ways[i];
            }
            if (!isNew) break;
        }
        go();
        points.swap(moved);
    }
};

}  // namespace
