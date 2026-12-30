// What the eye finds wrong with a piece of mesh: irregular vertices first, then slanted and uneven
// quads, rows that wave or run aslant to the guides, and what leaves the shape.
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "refill_piece.h"

namespace {

// How much each flaw counts.
constexpr double kIrregular = 10, kGuideLost = 1.5;
constexpr double kSlanted = 1.4, kWaving = .94, kUneven = .87, kAslant = .56, kOffShape = .75,
                 kCrushed = .6;

// The least sine of a corner, unless there was a sharper one before.
constexpr double kSharpest = .15;

constexpr double kNoLimit = 1e300;
constexpr double kRefused = 1e9;

// From 0 at `from` to 1 at `to`.
inline double ramp(double value, double from, double to) {
    return std::min(1., std::max(0., (value - from) / (to - from)));
}

struct Score {
    // `kRefused` when it was more than the limit.
    double total = kRefused;
    // The length of guides without a row, in places of the guides.
    double lost = 0;
    double sharpest = 1;
    // In quads: how far from the shape nearly all of the patch is, and all of it.
    double away = 0, farthest = 0;
    // Not sharper and not farther from the shape than may be.
    bool sound = true;
};

// What was there before, for the patch that takes its place.
struct Before {
    double sharpest = 0, away = 9;
};

class Judge {
  public:
    Judge(const RefillMesh& mesh, const Guides& guides, const FacingTree& shape, double quadSize)
        : mesh_(mesh), guides_(guides), shape_(shape), size_(quadSize) {}

    // `limit`: a total over this is of no use, so the look ends as soon as that is sure: each part
    // of the total only adds. With `onShape` the distance to the shape counts too.
    Score operator()(const Piece& piece, const NearGuides& near, Before before, bool onShape,
                     double limit = kNoLimit) const;

  private:
    struct Look;

    const RefillMesh& mesh_;
    const Guides& guides_;
    const FacingTree& shape_;
    double size_;
};

struct Judge::Look {
    const Judge& judge;
    const Piece& piece;
    const NearGuides& near;
    const Places& points;
    const double size;
    const int scoredSides, sides;
    std::vector<Vector> normals;
    // For each side its length and how much the row turns at its end, or NaN.
    std::vector<double> lengths, bends;
    std::vector<double> jump, wave;
    double meanEdge = 0;
    std::vector<double> gaps;

    Look(const Judge& judge, const Piece& piece, const NearGuides& near)
        : judge(judge),
          piece(piece),
          near(near),
          points(piece.points),
          size(judge.size_),
          scoredSides(4 * piece.scored),
          sides(4 * piece.quads.size()),
          normals(piece.facing()),
          lengths(sides),
          bends(sides, std::numeric_limits<double>::quiet_NaN()),
          jump(piece.quads.size(), 1.),
          wave(piece.quads.size(), 0.) {
        for (int side = 0; side < sides; side++) lengths[side] = length(wayOf(side)) + 1e-12;
        for (int side = 0; side < scoredSides; side++) meanEdge += lengths[side];
        meanEdge /= scoredSides;
    }

    Score score(Before before, bool onShape, double limit) {
        limit += 1e-6 * (1 + std::fabs(limit));
        Score score;
        const std::vector<char> asked = askedSides();
        findJumps(asked);
        const double irregular = irregularCost() * kIrregular;
        if (irregular > limit) return score;
        findWaves(asked);
        double own = 0, ring = 0;
        for (int i = 0; i < piece.scored; i++) {
            (i < piece.own ? own : ring) += quadCost(i, onShape, score);
            if (irregular + own + ring > limit) return score;
        }
        if (onShape) weighGaps(before, score);
        score.lost = lostGuides();
        score.total = irregular + (ring + own + kGuideLost * score.lost);
        return score;
    }

    Vector wayOf(int side) const {
        return points[piece.start(Piece::next(side))] - points[piece.start(side)];
    }

    // The sides that go on from a side that counts, or into one.
    std::vector<char> askedSides() const {
        std::vector<char> asked(sides, 0);
        for (int side = 0; side < sides; side++) {
            const int on = piece.straightOn[side];
            if (on >= 0 && (side < scoredSides || on < scoredSides)) asked[on] = 1;
        }
        return asked;
    }
    bool counts(int side, const std::vector<char>& asked) const {
        const int on = piece.straightOn[side];
        return on >= 0 && (side < scoredSides || on < scoredSides || asked[side]);
    }

    void findJumps(const std::vector<char>& asked) {
        for (int side = 0; side < sides; side++) {
            if (!counts(side, asked)) continue;
            const int on = piece.straightOn[side];
            const double more = std::max(lengths[side] / lengths[on], lengths[on] / lengths[side]);
            for (int quad : {side / 4, on / 4}) jump[quad] = std::max(jump[quad], more);
        }
    }

    void findWaves(const std::vector<char>& asked) {
        for (int side = 0; side < sides; side++) {
            if (!counts(side, asked)) continue;
            const Vector normal = normals[piece.start(Piece::next(side))];
            Vector to = wayOf(side), on = wayOf(piece.straightOn[side]);
            to = to - dot(to, normal) * normal;
            on = on - dot(on, normal) * normal;
            bends[side] = std::atan2(dot(cross(to, on), normal), dot(to, on)) * kDegrees;
        }
        // A row that keeps turning is a curve; one that turns to and fro waves.
        for (int side = 0; side < sides; side++) {
            const int on = piece.straightOn[side];
            if (on < 0 || (side >= scoredSides && on >= scoredSides)) continue;
            const double here = bends[side], there = bends[on];
            const double wavy = std::isnan(there)
                                    ? std::fabs(here) * .7
                                    : std::max(std::fabs(here - there) * .7, std::fabs(here) * .3);
            for (int quad : {side / 4, on / 4}) wave[quad] = std::max(wave[quad], wavy);
        }
    }

    double irregularCost() const {
        std::vector<Vector> places;
        std::vector<double> weights;
        for (size_t i = 0; i < points.size(); i++) {
            if (!piece.irregular[i]) continue;
            places.push_back(points[i]);
            weights.push_back(irregularWeight(i));
        }
        const size_t own = places.size();
        for (int vertex : near.irregular) places.push_back(judge.mesh_.points[vertex]);
        double cost = 0;
        for (size_t i = 0; i < places.size(); i++) {
            double nearest = 9 * size;
            for (size_t k = 0; k < places.size(); k++)
                if (k != i) nearest = std::min(nearest, length(places[i] - places[k]));
            const double crowded = 1 + .6 * (1 - ramp(nearest / meanEdge, 2.7, 3.7));
            cost += i < own ? weights[i] * crowded : .6 * crowded;
        }
        return cost;
    }

    // Less where few see it: in even surroundings, beside a guide, inside a hub.
    double irregularWeight(int vertex) const {
        const Vector place = points[vertex];
        const double toGuide =
            std::min(9 * size, std::sqrt(near.squaredTo(place, 2.6 * size))) / size;
        double rough = 0;
        for (int i = 0; i < piece.scored; i++) {
            const Quad& quad = piece.quads[i];
            if (std::find(quad.begin(), quad.end(), vertex) == quad.end()) continue;
            rough = std::max({rough, ramp(jump[i], 1.25, 1.8), ramp(slantInDegrees(quad), 35, 55)});
        }
        double weight = (toGuide > 1.3 ? 1. : .7) * ((toGuide > 2.5 ? .8 : .4) + .8 * rough);
        if (piece.valence[vertex] > 5 || piece.valence[vertex] < 3) weight *= 1.8;
        const Guides& guides = judge.guides_;
        for (int corner : near.corners) {
            if (length(guides.corners[corner] - place) >= 2 * size) continue;
            weight *= 1.3;
            break;
        }
        for (const Hub& hub : guides.hubs)
            if (length(hub.middle - place) < 1.5 * hub.radius) weight *= .3;
        return weight;
    }

    double slantInDegrees(const Quad& quad) const {
        double most = 0;
        for (int k = 0; k < 4; k++) {
            const Vector ahead = points[quad[(k + 1) % 4]] - points[quad[k]];
            const Vector behind = points[quad[(k + 3) % 4]] - points[quad[k]];
            const double cosine = dot(ahead, behind) / (length(ahead) * length(behind) + 1e-20);
            const double angle = std::acos(std::max(-1., std::min(1., cosine))) * kDegrees;
            most = std::max(most, std::fabs(angle - 90));
        }
        return most;
    }

    double quadCost(int i, bool onShape, Score& score) {
        const Quad& quad = piece.quads[i];
        const Vector normal = direction(acrossQuad(points, quad));
        const double* side = &lengths[4 * (size_t)i];
        double cosine = 0;
        for (int k = 0; k < 4; k++) {
            const Vector ahead = points[quad[(k + 1) % 4]] - points[quad[k]];
            const Vector behind = points[quad[(k + 3) % 4]] - points[quad[k]];
            const double both = side[k] * side[(k + 3) % 4];
            cosine = std::max(cosine, std::fabs(dot(ahead, behind) / both));
            if (i < piece.own)
                score.sharpest = std::min(score.sharpest, dot(cross(ahead, behind), normal) / both);
        }
        const double slant = std::asin(std::min(1., cosine)) * kDegrees;
        const double taper = std::max(std::max(side[0] / side[2], side[2] / side[0]),
                                      std::max(side[1] / side[3], side[3] / side[1]));
        const double wide = side[0] + side[2], high = side[1] + side[3];
        const bool crushed =
            std::max(wide / high, high / wide) > 3 || std::min(wide, high) < 1. * meanEdge;
        double cost = kSlanted * (ramp(slant, 25, 60) + .15 * ramp(slant, 5, 25)) +
                      kWaving * (ramp(wave[i], 9, 35) + .1 * ramp(wave[i], 0, 9)) +
                      kUneven * (std::max(ramp(jump[i], 1.5, 2.8), ramp(taper, 1.45, 2.6)) +
                                 .1 * ramp(std::max(jump[i], taper), 1, 1.5)) +
                      kCrushed * crushed;
        const Vector middle = middleOf(points, quad);
        cost += aslantCost(quad, middle, normal);
        if (onShape && i < piece.own) cost += shapeCost(quad, middle, normal);
        return cost;
    }

    double aslantCost(const Quad& quad, Vector middle, Vector normal) const {
        const double squared = near.squaredTo(middle, 3.6 * size);
        if (squared >= kNowhere || std::sqrt(squared) >= 3.5 * size) return 0;
        const int number = near.firstWithin(middle, squared);
        if (number < 0) return 0;
        const Vector along =
            direction(points[quad[1]] - points[quad[0]] + points[quad[2]] - points[quad[3]]);
        Vector way = judge.guides_.ways[number];
        way = direction(way - dot(way, normal) * normal);
        const double angle = std::acos(std::min(1., std::fabs(dot(along, way)))) * kDegrees;
        return kAslant * ramp(std::min(angle, 90 - angle), 10, 35);
    }

    // The middle of the quad and of its edges against the shape.
    double shapeCost(const Quad& quad, Vector middle, Vector normal) {
        constexpr double kReach = 1.5;
        Vector on;
        int hint = piece.onShape.size() ? piece.onShape[quad[0]] : -1;
        const int triangle = judge.shape_.find(middle, normal, kReach * size, on, hint);
        double gap = kReach, turned = 90;
        if (triangle >= 0) {
            gap = length(on - middle) / size;
            const double cosine = std::fabs(dot(judge.shape_.normals[triangle], normal));
            turned = std::acos(std::min(1., cosine)) * kDegrees;
        }
        gaps.push_back(gap);
        for (int k = 0; k < 4; k++) {
            const Vector half = .5 * (points[quad[k]] + points[quad[(k + 1) % 4]]);
            int from = triangle;
            const int found = judge.shape_.find(half, normal, kReach * size, on, from);
            gaps.push_back(found < 0 ? kReach : length(on - half) / size);
        }
        return kOffShape * std::max(ramp(gap, .12, .4), .5 * ramp(turned, 25, 60));
    }

    void weighGaps(Before before, Score& score) {
        const auto nearly = gaps.begin() + gaps.size() * 95 / 100;
        std::nth_element(gaps.begin(), nearly, gaps.end());
        score.away = *nearly;
        score.farthest = *std::max_element(nearly, gaps.end());
        if (score.sharpest < std::min(kSharpest, before.sharpest) ||
            score.away > std::max(.25, 1.3 * std::min(before.away, 1.)) ||
            (score.farthest > .5 && before.away < 9))
            score.sound = false;
    }

    double lostGuides() const {
        constexpr double kFound = .22, kAlong = .94;
        const double reach = .9 * size, most = 9 * size * size;
        QuadBalls balls(piece);
        double lost = 0;
        for (int number : near.places) {
            const Vector place = judge.guides_.places[number], way = judge.guides_.ways[number];
            double nearest = 9;
            bool close = false;
            if (!balls.lookFrom(place, reach)) continue;
            for (int i = 0; i < piece.scored && nearest > kFound * size; i++) {
                if (!balls.within(i, reach, most)) continue;
                const Quad& quad = piece.quads[i];
                for (int k = 0; k < 4; k++) {
                    const Vector from = points[quad[k]], away = from - place;
                    if (dot(away, away) > most) break;
                    const Vector edge = points[quad[(k + 1) % 4]] - from;
                    const double squared = dot(edge, edge);
                    const double at = std::max(0., std::min(1., dot(place - from, edge) / squared));
                    const double gap = length(from + at * edge - place);
                    if (gap < reach) close = true;
                    if (gap < nearest && std::fabs(dot(edge, way)) > kAlong * std::sqrt(squared))
                        nearest = gap;
                }
            }
            if (close) lost += ramp(nearest / size, .15, .35);
        }
        return lost;
    }
};

inline Score Judge::operator()(const Piece& piece, const NearGuides& near, Before before,
                               bool onShape, double limit) const {
    return Look(*this, piece, near).score(before, onShape, limit);
}

}  // namespace
