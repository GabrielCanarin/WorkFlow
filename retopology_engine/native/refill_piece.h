// A patch and two rings round it as a small mesh of its own, where another filling is drawn even.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

#include "refill_guides.h"
#include "refill_mesh.h"
#include "side_table.h"

namespace {

constexpr double kDegrees = 57.29578;

struct Piece {
    Places points;
    // Those of the patch first, then the first ring, then the second.
    std::vector<Quad> quads;
    int own = 0, scored = 0;
    // How many edges a vertex has, -1 on an open border.
    Numbers valence;
    std::vector<char> movable, irregular;
    // The side that goes straight on past the end of each side, or -1. Side 4 * quad + corner
    // leaves that corner for the next one.
    Numbers straightOn;
    // The triangle of the shape that was found last for each vertex.
    Numbers onShape;

    void link(SideTable& sides) {
        const int count = 4 * quads.size();
        sides.open(count);
        for (int side = 0; side < count; side++) sides.at(start(side), start(next(side))) = side;
        straightOn.assign(count, -1);
        for (int side = 0; side < count; side++) {
            const int end = start(next(side));
            if (valence[end] != 4) continue;
            const int beside = sides.get(start(next(next(side))), end, -1);
            if (beside >= 0) straightOn[side] = next(beside);
        }
    }

    int start(int side) const { return quads[side / 4][side % 4]; }
    static int next(int side) { return side / 4 * 4 + (side + 1) % 4; }

    std::vector<Vector> facing() const {
        std::vector<Vector> normals(points.size(), Vector{0, 0, 0});
        for (const Quad& quad : quads) {
            const Vector across = acrossQuad(points, quad);
            for (int vertex : quad) normals[vertex] = normals[vertex] + across;
        }
        for (Vector& normal : normals) normal = direction(normal);
        return normals;
    }
};

// Each quad as a ball round its first corner, to leave out at once what lies far from a place.
class QuadBalls {
  public:
    explicit QuadBalls(const Piece& piece) : away_(piece.scored) {
        for (int i = 0; i < piece.scored; i++) {
            const Quad& quad = piece.quads[i];
            const Vector first = piece.points[quad[0]];
            double farthest = 0;
            for (int k = 1; k < 4; k++) {
                const Vector way = piece.points[quad[k]] - first;
                farthest = std::max(farthest, dot(way, way));
            }
            x_.push_back(first.x);
            y_.push_back(first.y);
            z_.push_back(first.z);
            radius_.push_back(std::sqrt(farthest));
            for (int vertex : quad) {
                const Vector p = piece.points[vertex];
                low_ = {std::min(low_.x, p.x), std::min(low_.y, p.y), std::min(low_.z, p.z)};
                high_ = {std::max(high_.x, p.x), std::max(high_.y, p.y), std::max(high_.z, p.z)};
            }
        }
    }

    // False when no quad lies within reach.
    bool lookFrom(Vector place, double reach) {
        if (place.x < low_.x - reach || place.y < low_.y - reach || place.z < low_.z - reach ||
            place.x > high_.x + reach || place.y > high_.y + reach || place.z > high_.z + reach)
            return false;
        for (size_t i = 0; i < away_.size(); i++) {
            const double x = x_[i] - place.x, y = y_[i] - place.y, z = z_[i] - place.z;
            away_[i] = x * x + y * y + z * z;
        }
        return true;
    }
    // `most`: squared, the farthest that a corner may be.
    bool within(int quad, double reach, double most) const {
        const double far = reach + radius_[quad];
        return away_[quad] <= most && away_[quad] <= far * far * 1.000001;
    }

  private:
    std::vector<double> x_, y_, z_, radius_, away_;
    Vector low_{1e18, 1e18, 1e18}, high_{-1e18, -1e18, -1e18};
};

// One round in which every vertex goes where the quads round it would be squares, and to the
// middle of its neighbours. With `shape` it stays on it.
[[maybe_unused]] void drawEven(Piece& piece, double quadSize, const FacingTree* shape) {
    constexpr double kSquareShare = 1, kMiddleShare = .5, kStep = .8, kReach = 1.2;
    // Half the diagonal of a square is so much of its side, split over two directions.
    constexpr double kQuarterRoot = .35355339;
    const int count = piece.points.size();
    if (shape && (int)piece.onShape.size() != count) piece.onShape.assign(count, -1);
    const std::vector<Vector> normals = piece.facing();
    const Places& points = piece.points;
    Places sum(count, Vector{0, 0, 0});
    std::vector<double> weight(count, 0.);
    for (int i = 0; i < piece.scored; i++) {
        const Quad& quad = piece.quads[i];
        const Vector a = points[quad[0]], b = points[quad[1]], c = points[quad[2]],
                     d = points[quad[3]];
        const Vector middle = middleOf(points, quad);
        Vector wide = .5 * (b - a + c - d), high = .5 * (d - a + c - b);
        const double wideLong = length(wide) + 1e-12, highLong = length(high) + 1e-12;
        const Vector one = direction((1 / wideLong) * wide + (1 / highLong) * high);
        const Vector other = direction((1 / wideLong) * wide - (1 / highLong) * high);
        wide = (wideLong * kQuarterRoot) * (one + other);
        high = (highLong * kQuarterRoot) * (one - other);
        const Vector square[4] = {middle - wide - high, middle + wide - high, middle + wide + high,
                                  middle - wide + high};
        for (int k = 0; k < 4; k++) {
            const int vertex = quad[k];
            const Vector beside = points[quad[(k + 1) % 4]] + points[quad[(k + 3) % 4]];
            sum[vertex] = sum[vertex] + square[k];
            weight[vertex] += kSquareShare;
            sum[vertex] = sum[vertex] + (kMiddleShare / 2) * beside;
            weight[vertex] += kMiddleShare;
        }
    }
    for (int i = 0; i < count; i++) {
        if (!piece.movable[i] || weight[i] <= 0) continue;
        const Vector was = piece.points[i];
        Vector move = kStep * ((1 / weight[i]) * sum[i] - was);
        Vector on;
        if (shape &&
            shape->find(was + move, normals[i], kReach * quadSize, on, piece.onShape[i]) >= 0)
            move = on - was;
        piece.points[i] = was + move;
    }
}

// The row beside a guide goes a part of the way onto it.
[[maybe_unused]] void drawToGuides(Piece& piece, const Guides& guides, const NearGuides& near,
                                   double quadSize, double share) {
    // In quads and as the square of a cosine: how near an edge must be, and how much along.
    constexpr double kReach = .8, kMostSquared = 6, kAlong = .77, kPastTheEnd = .05;
    const int count = piece.points.size();
    Places move(count, Vector{0, 0, 0});
    Numbers pulls(count, 0);
    QuadBalls balls(piece);
    const double most = kMostSquared * quadSize * quadSize;
    for (int number : near.places) {
        const Vector place = guides.places[number], way = guides.ways[number];
        double nearest = kReach * quadSize;
        int ends[2] = {-1, -1};
        if (!balls.lookFrom(place, nearest)) continue;
        for (int i = 0; i < piece.scored; i++) {
            if (!balls.within(i, nearest, most)) continue;
            const Quad& quad = piece.quads[i];
            for (int k = 0; k < 4; k++) {
                const int from = quad[k], to = quad[(k + 1) % 4];
                const Vector away = piece.points[from] - place;
                if (dot(away, away) > most) break;
                const Vector edge = piece.points[to] - piece.points[from];
                const double squared = dot(edge, edge), along = dot(edge, way);
                if (along * along < kAlong * squared) continue;
                const double at = -dot(away, edge) / squared;
                if (at < -kPastTheEnd || at > 1 + kPastTheEnd) continue;
                const Vector gap = away + at * edge;
                const double here = dot(gap, gap);
                if (here >= nearest * nearest) continue;
                nearest = std::sqrt(here);
                ends[0] = from;
                ends[1] = to;
            }
        }
        if (ends[0] < 0) continue;
        for (int vertex : ends) {
            if (!piece.movable[vertex]) continue;
            const Vector away = piece.points[vertex] - place;
            move[vertex] = move[vertex] + (dot(away, way) * way - away);
            pulls[vertex]++;
        }
    }
    for (int i = 0; i < count; i++)
        if (pulls[i]) piece.points[i] = piece.points[i] + (share / pulls[i]) * move[i];
}

}  // namespace
