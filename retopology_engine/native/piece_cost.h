// What a piece of mesh is worth: the lower the cost, the calmer its rows and the better they lie
// along the guides and on the shape.
#pragma once
#include <limits>

#include "piece_easing.h"

namespace {

class PieceCost {
  public:
    // `places`: the places of guides near the piece.
    PieceCost(const LineWorld& world, const Piece& piece, const Numbers& places)
        : world(world),
          net(*piece.net),
          piece(piece),
          places(places),
          points(piece.points),
          normals(normalsOf(net, points)),
          middles(net.quads.size()),
          toGuide(net.quads.size(), kNone),
          vertexToGuide(net.vertices, kNone) {
        for (size_t i = 0; i < middles.size(); i++) {
            const Quad& quad = net.quads[i];
            middles[i] =
                .25 * (points[quad[0]] + points[quad[1]] + points[quad[2]] + points[quad[3]]);
        }
        measureSides();
    }

    double total(int folds) {
        const double lost = lostGuides(), slanted = alongGuides(), bent = corners();
        const double longOnes = tooLong();
        findJumps();
        const double jumping = jumps(), waving = waves(), irregular = irregularOnes();
        // In this order, because the last digit of a sum depends on it.
        return lost + slanted + bent + jumping + waving + longOnes + irregular + kFold * folds +
               offShape();
    }

  private:
    static constexpr double kNone = 9, kFold = 60;

    const LineWorld& world;
    const PieceNet& net;
    const Piece& piece;
    const Numbers& places;
    const Places &points, normals;
    Places middles;
    // In quads, `kNone` where there is no guide.
    std::vector<double> toGuide, vertexToGuide;
    // Of each side, and for each quad how far its corners are from square, how much opposite sides
    // differ, and the greatest jump in width to the next quad on a row.
    std::vector<double> lengths, offSquare, taper, jump;

    void measureSides() {
        lengths.resize(net.sides());
        for (int side = 0; side < net.sides(); side++)
            lengths[side] = length(points[net.end(side)] - points[net.start(side)]) + 1e-12;
    }

    // The length of the guides that no edge follows.
    double lostGuides() const {
        constexpr double kWeight = 6, kFar = .3, kAlong = .94;
        EdgeTable table(net, points, 1e-12);
        double sum = 0;
        for (int number : places) {
            const Vector place = world.places[number];
            double nearest = kNone;
            table.along(place, world.ways[number], kAlong, kFar * world.quad, [&](int i) {
                const auto [start, end] = net.edges[i];
                nearest =
                    std::min(nearest, toSegment(place, points[start], points[end]) / world.quad);
            });
            sum += ramp(nearest, .12, .3);
        }
        return kWeight * sum * world.step / world.quad;
    }

    // Quads near a guide that stand aslant to it.
    double alongGuides() {
        constexpr double kWeight = 2, kNear = 3.5;
        if (places.empty()) return 0;
        const GuidePlaces near(world, places);
        double sum = 0;
        for (size_t i = 0; i < middles.size(); i++) {
            toGuide[i] = std::sqrt(near.squaredTo(middles[i])) / world.quad;
            if (toGuide[i] >= kNear) continue;
            const Quad& quad = net.quads[i];
            const Vector a = points[quad[0]], b = points[quad[1]], c = points[quad[2]],
                         d = points[quad[3]];
            const Vector normal = unit(cross(c - a, d - b)), along = unit(b - a + c - d);
            Vector way = world.ways[near.nearest(middles[i])];
            way = unit(way - dot(way, normal) * normal);
            const double angle = std::acos(std::min(1., std::fabs(dot(along, way)))) * kDegrees;
            sum += kWeight * ramp(std::min(angle, 90 - angle), 10, 35);
        }
        for (int i = 0; i < net.vertices; i++)
            if (piece.isIrregular(i))
                vertexToGuide[i] = std::sqrt(near.squaredTo(points[i])) / world.quad;
        return sum;
    }

    double corners() {
        constexpr double kWeight = 2.75;
        double sum = 0;
        offSquare.resize(middles.size());
        for (size_t i = 0; i < middles.size(); i++) {
            const Quad& quad = net.quads[i];
            double worst = 0;
            for (int k = 0; k < 4; k++) {
                const Vector here = points[quad[k]];
                const int before = (k + 3) & 3;
                const double cosine =
                    dot(points[quad[(k + 1) & 3]] - here, points[quad[before]] - here) /
                    (lengths[4 * i + k] * lengths[4 * i + before]);
                const double angle = std::acos(std::max(-1., std::min(1., cosine))) * kDegrees;
                worst = std::max(worst, std::fabs(angle - 90));
            }
            offSquare[i] = worst;
            sum += kWeight * ramp(worst, 25, 60);
        }
        return sum;
    }

    double tooLong() {
        constexpr double kWeight = 1.75, kLong = 3, kFarLonger = 6, kBesideGuide = 1.1;
        double sum = 0;
        taper.resize(middles.size());
        for (size_t i = 0; i < middles.size(); i++) {
            const double* own = &lengths[4 * i];
            taper[i] = std::exp(std::max(std::fabs(std::log(own[0] / own[2])),
                                         std::fabs(std::log(own[1] / own[3]))));
            const double longer =
                std::exp(std::fabs(std::log((own[0] + own[2]) / (own[1] + own[3]))));
            // Beside a guide narrow rows are right.
            if ((longer > kLong && toGuide[i] > kBesideGuide) || longer > kFarLonger)
                sum += kWeight;
        }
        return sum;
    }

    void findJumps() {
        jump.assign(middles.size(), 0.);
        for (int side = 0; side < net.sides(); side++) {
            const int next = net.onward[side];
            if (next < 0) continue;
            const Vector here = points[net.end(side)];
            const Vector before = here - points[net.start(side)];
            const Vector after = points[net.end(next)] - here;
            const double own =
                std::fabs(std::log(length(before) / (length(after) + 1e-12) + 1e-12));
            jump[side / 4] = std::max(jump[side / 4], own);
            jump[next / 4] = std::max(jump[next / 4], own);
        }
        for (double& own : jump) own = std::exp(own);
    }

    double jumps() const {
        constexpr double kWeight = 1.75;
        double sum = 0;
        for (size_t i = 0; i < jump.size(); i++)
            sum += kWeight * std::max(ramp(jump[i], 1.5, 2.8), ramp(taper[i], 1.45, 2.6));
        return sum;
    }

    // Rows that turn one way and then the other.
    double waves() const {
        constexpr double kWeight = 1.9, kShare = .7;
        const std::vector<double> turns = turnsOf();
        std::vector<double> wave(middles.size(), 0.);
        for (int side = 0; side < net.sides(); side++) {
            const int next = net.onward[side];
            if (next < 0) continue;
            double change =
                std::fabs(std::isnan(turns[next]) ? turns[side] : turns[side] - turns[next]) *
                kShare;
            if (std::isnan(change)) change = 0;
            wave[side / 4] = std::max(wave[side / 4], change);
            wave[next / 4] = std::max(wave[next / 4], change);
        }
        double sum = 0;
        for (double own : wave) sum += kWeight * ramp(own, 9, 35);
        return sum;
    }

    // By how many degrees the row turns on the shape where each side ends.
    std::vector<double> turnsOf() const {
        std::vector<double> turns(net.sides(), std::numeric_limits<double>::quiet_NaN());
        for (int side = 0; side < net.sides(); side++) {
            const int next = net.onward[side];
            if (next < 0) continue;
            const Vector normal = normals[net.end(side)];
            Vector from = points[net.end(side)] - points[net.start(side)];
            Vector to = points[net.end(next)] - points[net.start(next)];
            from = from - dot(from, normal) * normal;
            to = to - dot(to, normal) * normal;
            turns[side] = std::atan2(dot(cross(from, to), normal), dot(from, to)) * kDegrees;
        }
        return turns;
    }

    // Vertices of three, five or more edges. One costs more away from guides, among skewed quads
    // and beside another one.
    double irregularOnes() const {
        constexpr double kWeight = 16, kBeside = 3.2, kFewest = 3, kMost = 5;
        Numbers irregular;
        for (int i = 0; i < net.vertices; i++)
            if (piece.isIrregular(i)) irregular.push_back(i);
        if (irregular.empty()) return 0;
        std::vector<double> skewed(net.vertices, 0.);
        for (size_t i = 0; i < middles.size(); i++) {
            const double own = std::max(ramp(jump[i], 1.25, 1.8), ramp(offSquare[i], 35, 55));
            for (int vertex : net.quads[i]) skewed[vertex] = std::max(skewed[vertex], own);
        }
        double sum = 0;
        for (int i : irregular) {
            double own = vertexToGuide[i] > 1.3 ? 1. : .7;
            own *= (vertexToGuide[i] > 2.5 ? .8 : .4) + .8 * skewed[i];
            double nearest = 99;
            for (int other : irregular) {
                const double away = length(points[i] - points[other]) / world.quad;
                if (away >= 1e-9) nearest = std::min(nearest, away);
            }
            if (nearest < kBeside) own *= 1.6;
            if (piece.valence[i] > kMost || piece.valence[i] < kFewest) own *= 1.8;
            sum += kWeight * (.5 * own + .35);
        }
        return sum;
    }

    double offShape() const {
        constexpr double kFar = .35;
        const double far = kFar * world.quad;
        auto away = [&](Vector place) {
            Vector at;
            double squared;
            if (world.shape.nearest(place, at, squared, far * far) < 0) return 1.;
            return ramp(std::sqrt(squared) / world.quad, .08, kFar);
        };
        double sum = 0, onEdges = 0;
        for (Vector middle : middles) sum += away(middle);
        for (const auto& [start, end] : net.edges)
            onEdges += away(.5 * (points[start] + points[end]));
        return sum + .5 * onEdges;
    }

    // The nearest of some places, four at a time.
    class GuidePlaces {
      public:
        GuidePlaces(const LineWorld& world, const Numbers& numbers)
            : world(world), numbers(numbers), fours((numbers.size() + 3) / 4) {
            for (size_t i = 0; i < 4 * fours.size(); i++) {
                const Vector place =
                    i < numbers.size() ? world.places[numbers[i]] : Vector{1e30, 1e30, 1e30};
                fours[i / 4].x[i % 4] = place.x;
                fours[i / 4].y[i % 4] = place.y;
                fours[i / 4].z[i % 4] = place.z;
            }
        }

        double squaredTo(Vector place) const {
            Lanes least = Lanes{} + 1e300;
            for (const Four& four : fours) {
                const Lanes x = four.x - place.x, y = four.y - place.y, z = four.z - place.z;
                const Lanes squared = x * x + y * y + z * z;
                least = squared < least ? squared : least;
            }
            return std::min(std::min(least[0], least[1]), std::min(least[2], least[3]));
        }

        int nearest(Vector place) const {
            double least = 1e300;
            int found = 0;
            for (int number : numbers) {
                const Vector way = world.places[number] - place;
                const double squared = dot(way, way);
                if (squared < least) {
                    least = squared;
                    found = number;
                }
            }
            return found;
        }

      private:
        struct Four {
            Lanes x, y, z;
        };
        const LineWorld& world;
        const Numbers& numbers;
        std::vector<Four> fours;
    };
};

}  // namespace
