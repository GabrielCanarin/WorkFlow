// The evening of the quads round a small form: every quad asks for the square-cornered shape
// nearest to it, the points go to the mean of what their quads ask and back to the surface.
#include <algorithm>
#include <cmath>
#include <vector>

#include "api.h"
#include "rings_places.h"

namespace {

constexpr double kFar = 1e300;
// How far a point goes in a round of the way to where its quads want it.
constexpr double kStep = .7;
// The way a quad faces is looked up again after so many rounds.
constexpr int kLookAgain = 3;
// A quad smaller than this share of a square is flat or turned over: it gets sides of its own
// again, not shorter or longer than these shares of a quad.
constexpr double kFlat = .05, kShortest = .5, kLongest = 2;
// In quads: how far a line pulls a point in a round.
constexpr double kPull = .12;

// Points drawn to a closed line, across its way.
struct Pull {
    int count;
    const int* moving;
    int placeCount;
    const Vector *places, *ways;
    const double* hold;
    double weight;

    Vector pulled(Vector point, double share, double side) const {
        int nearest = 0;
        double least = kFar;
        for (int i = 0; i < placeCount; i++) {
            const Vector way = point - places[i];
            const double away = dot(way, way);
            if (away < least) {
                least = away;
                nearest = i;
            }
        }
        Vector off = places[nearest] - point;
        off = off - dot(off, ways[nearest]) * ways[nearest];
        off = (weight * share * hold[nearest]) * off;
        const double far = length(off);
        return point + std::min(1., kPull * side / (far + 1e-12)) * off;
    }
};

// Puts points on the surface and remembers the triangle of each.
class Surface {
  public:
    Surface(const TriangleTree& tree, int points) : tree_(tree), last_(points, -1) {}

    Vector laid(int point, Vector at) {
        double squared = kFar;
        Vector place = at;
        int& last = last_[point];
        if (last >= 0) {
            place = TriangleTree::onTriangle(at, tree_.first[last], tree_.second[last],
                                             tree_.third[last]);
            const Vector way = place - at;
            squared = dot(way, way);
        }
        Vector nearer;
        const int found = nearestWithin(tree_, at, squared, nearer);
        if (found < 0) return place;
        last = found;
        return nearer;
    }

    Vector normal(int point) const { return normalOf(tree_, last_[point]); }

  private:
    const TriangleTree& tree_;
    std::vector<int> last_;
};

// The corners of the square-cornered shape nearest to a quad, a little more even in its sides.
void squareOf(const Vector* corner, Vector facing, double side, double evenness, Vector* wanted) {
    const Vector middle = .25 * (corner[0] + corner[1] + corner[2] + corner[3]);
    const Vector across = .5 * (corner[1] + corner[2] - corner[0] - corner[3]);
    const Vector up = .5 * (corner[2] + corner[3] - corner[0] - corner[1]);
    double wide = length(across) + 1e-12, high = length(up) + 1e-12;
    const Vector sum = wayOf((1 / wide) * across + (1 / high) * up);
    const Vector difference = wayOf((1 / wide) * across - (1 / high) * up);
    Vector first = wayOf(sum + difference), second = wayOf(sum - difference);
    if (dot(cross(across, up), facing) < kFlat * side * side) {
        const Vector way = wayOf(across);
        first = wayOf(way - dot(way, facing) * facing);
        second = cross(facing, first);
        wide = std::min(kLongest * side, std::max(kShortest * side, wide));
        high = std::min(kLongest * side, std::max(kShortest * side, high));
    }
    const double shared = std::pow(std::sqrt(wide * high), evenness);
    wide = std::pow(wide, 1 - evenness) * shared;
    high = std::pow(high, 1 - evenness) * shared;
    const Vector right = (wide / 2) * first, ahead = (high / 2) * second;
    wanted[0] = middle - right - ahead;
    wanted[1] = middle + right - ahead;
    wanted[2] = middle + right + ahead;
    wanted[3] = middle - right + ahead;
}

}  // namespace

// moving: the points that may move. Each pull has its own counts and weight; what it draws, by the
// place in `moving`, and the places, ways and holds of its line follow those of the one before.
// middle: which of the moving points stay at x = mirror, or null.
API void rings_squared(const void* surface, int pointCount, double* points, int quadCount,
                       const int* quads, int movingCount, const int* moving, int rounds,
                       double side, double evenness, int pullCount, const int* pulledCounts,
                       const int* pulled, const int* placeCounts, const double* places,
                       const double* ways, const double* holds, const double* weights,
                       const signed char* middle, double mirror) {
    const auto& tree = *static_cast<const TriangleTree*>(surface);
    Vector* all = vectors(points);
    std::vector<Pull> pulls;
    for (int i = 0, drawn = 0, place = 0; i < pullCount; i++) {
        pulls.push_back({pulledCounts[i], pulled + drawn, placeCounts[i], vectors(places) + place,
                         vectors(ways) + place, holds + place, weights[i]});
        drawn += pulledCounts[i];
        place += placeCounts[i];
    }
    std::vector<double> uses(pointCount, 0.);
    for (int i = 0; i < 4 * quadCount; i++) uses[quads[i]]++;
    for (double& use : uses) use = std::max(use, 1.);
    std::vector<Vector> facing(quadCount), asked(pointCount), next(movingCount);
    Surface below(tree, quadCount), under(tree, movingCount);
    for (int round = 0; round < rounds; round++) {
        std::fill(asked.begin(), asked.end(), Vector{0, 0, 0});
        for (int quad = 0; quad < quadCount; quad++) {
            const int* corners = quads + 4 * quad;
            Vector at[4], wanted[4];
            for (int i = 0; i < 4; i++) at[i] = all[corners[i]];
            if (round % kLookAgain == 0) {
                below.laid(quad, .25 * (at[0] + at[1] + at[2] + at[3]));
                facing[quad] = below.normal(quad);
            }
            squareOf(at, facing[quad], side, evenness, wanted);
            for (int i = 0; i < 4; i++) asked[corners[i]] = asked[corners[i]] + wanted[i];
        }
        for (int i = 0; i < movingCount; i++) {
            const int point = moving[i];
            next[i] = all[point] + kStep * ((1 / uses[point]) * asked[point] - all[point]);
        }
        for (const Pull& pull : pulls)
            for (int i = 0; i < pull.count; i++) {
                Vector& point = next[pull.moving[i]];
                point = pull.pulled(point, std::min(1., (round + 1.) / rounds), side);
            }
        for (int i = 0; i < movingCount; i++) {
            const bool stays = middle && middle[i];
            if (stays) next[i].x = mirror;
            Vector laid = under.laid(i, next[i]);
            if (stays) laid.x = mirror;
            all[moving[i]] = laid;
        }
    }
}

// Flat places, each in the middle of the ones it shares an edge with. Those before `first` stay.
API void rings_middled(int count, double* flat, int first, int edgeCount, const int* edges,
                       int rounds) {
    std::vector<double> sums(2 * count), beside(count, 0.);
    for (int i = 0; i < 2 * edgeCount; i++) beside[edges[i]]++;
    for (double& number : beside) number = std::max(number, 1.);
    for (int round = 0; round < rounds; round++) {
        std::fill(sums.begin(), sums.end(), 0.);
        for (int i = 0; i < edgeCount; i++) {
            const int one = edges[2 * i], other = edges[2 * i + 1];
            for (int axis = 0; axis < 2; axis++) {
                sums[2 * one + axis] += flat[2 * other + axis];
                sums[2 * other + axis] += flat[2 * one + axis];
            }
        }
        for (int i = first; i < count; i++)
            for (int axis = 0; axis < 2; axis++)
                flat[2 * i + axis] = sums[2 * i + axis] / beside[i];
    }
}
