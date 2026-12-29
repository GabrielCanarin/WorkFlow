// The evening of a new net with all that lies round it: every quad asks for a near square of one
// size, every row to run on straight. The places come from one system whose inverse is known.
#include <algorithm>
#include <cmath>
#include <vector>

#include "api.h"
#include "rings_places.h"

namespace {

// As in rings/surroundings.py. Numbers below zero stand for points that stay.
struct Net {
    int quadCount;
    const int* quads;
    // The points that move, both ends of every side of every quad among them, and the sides.
    int count;
    const int *moving, *starts, *ends, *sides;
    // Three points one after the other in a row, and which of the moving ones they are.
    int rowCount;
    const int *rows, *rowsMoving;
    double rowWeight;
    // How much each point keeps to its home.
    const double *stay, *home;
    // The points drawn to a closed line, how much each one is, and the line with its ways.
    int ringCount;
    const int *ring, *ringMoving;
    const double* ringWeights;
    int lineCount;
    const double *line, *ways;
    // The edges that leave the middle plane, which they are to do squarely.
    int leavingCount;
    const int *leaving, *leavingFrom, *leavingTo;
    double leavingWeight;
    // The inverse for all moving points, and the one for x of those that are not on the plane.
    const double* inverse;
    int besideCount;
    const int* beside;
    const double* inverseBeside;
    int middleCount;
    const int* middle;
    const double* toMiddle;
    double mirror;
    // How much each quad keeps to a way, and that way.
    const double *kept, *lies;
};

constexpr double kFar = 1e300;
// The way the surface faces is looked up again after so many rounds: for quads, and for rows.
constexpr int kLookAgain = 2, kLookAgainRows = 6;
// How long the sides of a quad may be before they are evened, in the size that is asked for.
constexpr double kShortest = .4, kLongest = 2.2;

// The nearest triangle and the place on it. `beside` lay on the surface a moment ago, so nothing
// farther than it has to be looked at.
int nearestBeside(const TriangleTree& tree, Vector point, Vector beside, Vector& place) {
    const Vector way = beside - point;
    const int found = nearestWithin(tree, point, dot(way, way) * (1 + 1e-9) + 1e-18, place);
    return found >= 0 ? found : nearestWithin(tree, point, kFar, place);
}

Vector facingAt(const TriangleTree& tree, Vector point, Vector beside) {
    Vector place;
    return normalOf(tree, nearestBeside(tree, point, beside, place));
}

class Evening {
  public:
    Evening(const Net& net, const TriangleTree& tree, Vector* points, double size, double evenness)
        : net_(net),
          tree_(tree),
          points_(points),
          size_(size),
          evenness_(evenness),
          shared_(std::pow(size, evenness)),
          facing_(net.quadCount),
          facingRows_(net.rowCount),
          facingLeaving_(net.leavingCount),
          pulls_(net.count),
          next_(net.count),
          across_(net.count) {}

    void run(int rounds) {
        for (int round = 0; round < rounds; round++) {
            std::fill(pulls_.begin(), pulls_.end(), Vector{0, 0, 0});
            for (int quad = 0; quad < net_.quadCount; quad++) askSquare(quad, round);
            for (int row = 0; row < net_.rowCount; row++) askStraight(row, round);
            for (int i = 0; i < net_.count; i++)
                pulls_[i] = pulls_[i] + net_.stay[i] * vectors(net_.home)[i];
            for (int i = 0; i < net_.ringCount; i++) drawToLine(i);
            for (int i = 0; i < net_.count; i++) across_[i] = pulls_[i].x;
            for (int i = 0; i < net_.leavingCount; i++) askSquarely(i, round);
            solve();
            if (net_.middleCount) solveBesideMiddle();
            for (int i = 0; i < net_.count; i++) {
                Vector place;
                nearestBeside(tree_, next_[i], points_[net_.moving[i]], place);
                points_[net_.moving[i]] = place;
            }
            for (int i = 0; i < net_.middleCount; i++)
                points_[net_.moving[net_.middle[i]]].x = net_.mirror;
        }
    }

  private:
    double evened(double side) const {
        const double held = std::min(std::max(side, kShortest * size_), kLongest * size_);
        return std::pow(held, 1 - evenness_) * shared_;
    }

    void askSquare(int quad, int round) {
        const int* corners = net_.quads + 4 * quad;
        const Vector a = points_[corners[0]], b = points_[corners[1]], c = points_[corners[2]],
                     d = points_[corners[3]];
        if (round % kLookAgain == 0) facing_[quad] = facingAt(tree_, .25 * (a + b + c + d), a);
        const Vector normal = facing_[quad];
        Vector across = .5 * (b + c - a - d), up = .5 * (c + d - a - b);
        across = across - dot(across, normal) * normal;
        up = up - dot(up, normal) * normal;
        const double wide = length(across) + 1e-12, high = length(up) + 1e-12;
        Vector way = wayOf((1 / wide) * across + cross((1 / high) * up, normal));
        way = keptTo(quad, way, normal);
        const Vector right = evened(wide) * way, ahead = evened(high) * cross(normal, way);
        const Vector wanted[4] = {right, ahead, -1. * right, -1. * ahead};
        for (int i = 0; i < 4; i++) askSide(4 * quad + i, wanted[i]);
    }

    // A quad turns towards the way it is to keep, by the nearest quarter turn.
    Vector keptTo(int quad, Vector way, Vector normal) const {
        const Vector lies = vectors(net_.lies)[quad];
        const Vector first = wayOf(lies - dot(lies, normal) * normal),
                     second = cross(normal, first);
        const Vector quarters[4] = {first, second, -1. * first, -1. * second};
        int nearest = 0;
        double best = -9;
        for (int i = 0; i < 4; i++) {
            const double along = dot(quarters[i], way);
            if (along > best) {
                best = along;
                nearest = i;
            }
        }
        return wayOf((1 - net_.kept[quad]) * way + net_.kept[quad] * quarters[nearest]);
    }

    void askSide(int side, Vector wanted) {
        const int start = net_.starts[side], end = net_.ends[side];
        if (start >= 0) {
            pulls_[start] = pulls_[start] - wanted;
            if (end < 0) pulls_[start] = pulls_[start] + points_[net_.sides[2 * side + 1]];
        }
        if (end >= 0) {
            pulls_[end] = pulls_[end] + wanted;
            if (start < 0) pulls_[end] = pulls_[end] + points_[net_.sides[2 * side]];
        }
    }

    // A row may bend as the surface does, but not to a side.
    void askStraight(int row, int round) {
        static constexpr double kBend[3] = {1, -2, 1};
        const int *at = net_.rows + 3 * row, *moving = net_.rowsMoving + 3 * row;
        const Vector middle = points_[at[1]];
        const Vector bend = points_[at[0]] - 2. * middle + points_[at[2]];
        if (round % kLookAgainRows == 0) facingRows_[row] = facingAt(tree_, middle, middle);
        Vector wanted = dot(bend, facingRows_[row]) * facingRows_[row];
        for (int i = 0; i < 3; i++)
            if (moving[i] < 0) wanted = wanted - kBend[i] * points_[at[i]];
        for (int i = 0; i < 3; i++)
            if (moving[i] >= 0)
                pulls_[moving[i]] = pulls_[moving[i]] + (net_.rowWeight * kBend[i]) * wanted;
    }

    void drawToLine(int number) {
        const Vector point = points_[net_.ring[number]];
        const Vector *line = vectors(net_.line), *ways = vectors(net_.ways);
        int nearest = 0;
        double least = kFar;
        for (int i = 0; i < net_.lineCount; i++) {
            const Vector way = point - line[i];
            const double away = dot(way, way);
            if (away < least) {
                least = away;
                nearest = i;
            }
        }
        Vector off = line[nearest] - point;
        off = off - dot(off, ways[nearest]) * ways[nearest];
        Vector& pull = pulls_[net_.ringMoving[number]];
        pull = pull + net_.ringWeights[number] * (point + off);
    }

    void askSquarely(int number, int round) {
        const Vector from = points_[net_.leaving[2 * number]];
        const Vector way = points_[net_.leaving[2 * number + 1]] - from;
        Vector& normal = facingLeaving_[number];
        if (round % kLookAgainRows == 0) normal = facingAt(tree_, from, from);
        const Vector rise = dot(way, normal) * normal;
        const int start = net_.leavingFrom[number], end = net_.leavingTo[number];
        pulls_[start] = pulls_[start] - net_.leavingWeight * rise;
        if (end >= 0)
            pulls_[end] = pulls_[end] + net_.leavingWeight * rise;
        else
            pulls_[start] =
                pulls_[start] + net_.leavingWeight * points_[net_.leaving[2 * number + 1]];
    }

    void solve() {
        for (int i = 0; i < net_.count; i++) {
            const double* row = net_.inverse + static_cast<size_t>(i) * net_.count;
            double x = 0, y = 0, z = 0;
            for (int j = 0; j < net_.count; j++) {
                x += row[j] * pulls_[j].x;
                y += row[j] * pulls_[j].y;
                z += row[j] * pulls_[j].z;
            }
            next_[i] = Vector{x, y, z};
        }
    }

    // The points on the plane keep their x, and the others get theirs from a system without them.
    void solveBesideMiddle() {
        std::vector<double> left(net_.besideCount);
        for (int i = 0; i < net_.besideCount; i++) {
            double x = across_[net_.beside[i]];
            const double* row = net_.toMiddle + static_cast<size_t>(i) * net_.middleCount;
            for (int j = 0; j < net_.middleCount; j++) x -= row[j] * net_.mirror;
            left[i] = x;
        }
        for (int i = 0; i < net_.besideCount; i++) {
            const double* row = net_.inverseBeside + static_cast<size_t>(i) * net_.besideCount;
            double x = 0;
            for (int j = 0; j < net_.besideCount; j++) x += row[j] * left[j];
            next_[net_.beside[i]].x = x;
        }
        for (int i = 0; i < net_.middleCount; i++) next_[net_.middle[i]].x = net_.mirror;
    }

    const Net& net_;
    const TriangleTree& tree_;
    Vector* points_;
    double size_, evenness_, shared_;
    std::vector<Vector> facing_, facingRows_, facingLeaving_, pulls_, next_;
    std::vector<double> across_;
};

}  // namespace

API void rings_surroundings_evened(const void* surface, double* points, const Net* net, int rounds,
                                   double size, double evenness) {
    Evening(*net, *static_cast<const TriangleTree*>(surface), vectors(points), size, evenness)
        .run(rounds);
}
