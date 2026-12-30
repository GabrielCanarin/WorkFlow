// The search for thin tubes: the largest ball inside a shape at each of its points, and the lines
// along which the middles of such balls gather with walls that look away from them on all sides.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>

#include "api.h"
#include "parallel.h"
#include "tubes_cells.h"

namespace {

// Points halved again and again, to look for the nearest one within a reach.
class PointTree {
  public:
    PointTree(const Vector* points, int count) : order_(count) {
        std::iota(order_.begin(), order_.end(), 0);
        nodes_.reserve(count / 4 + 8);
        divide(points, 0, count);
        for (int point : order_) sorted_.push_back(points[point]);
    }

    // The number of the point, or -1.
    int nearest(Vector place, double reach) const {
        Found found{-1, reach * reach};
        look(0, nodes_[0].box.squaredDistance(place), place, found);
        return found.point;
    }

  private:
    static constexpr int kLeaf = 8;

    struct Node {
        Box box;
        int start, end;
        // The first half follows right behind; -1: this is a leaf.
        int secondHalf;
    };

    struct Found {
        int point;
        double squaredDistance;
    };

    int divide(const Vector* points, int start, int end) {
        const int number = static_cast<int>(nodes_.size());
        Node node{{}, start, end, -1};
        for (int i = start; i < end; i++) node.box.add(points[order_[i]]);
        nodes_.push_back(node);
        if (end - start > kLeaf) {
            const int axis = node.box.longestAxis(), middle = (start + end) / 2;
            std::nth_element(order_.begin() + start, order_.begin() + middle, order_.begin() + end,
                             [&](int one, int other) {
                                 return std::pair(part(points[one], axis), one) <
                                        std::pair(part(points[other], axis), other);
                             });
            divide(points, start, middle);
            nodes_[number].secondHalf = divide(points, middle, end);
        }
        return number;
    }

    void look(int number, double away, Vector place, Found& found) const {
        if (away >= found.squaredDistance) return;
        const Node& node = nodes_[number];
        if (node.secondHalf < 0) {
            for (int i = node.start; i < node.end; i++) {
                const Vector over = sorted_[i] - place;
                const double distance = dot(over, over);
                if (distance < found.squaredDistance) found = {order_[i], distance};
            }
            return;
        }
        int near = number + 1, far = node.secondHalf;
        double nearAway = nodes_[near].box.squaredDistance(place);
        double farAway = nodes_[far].box.squaredDistance(place);
        if (farAway < nearAway) {
            std::swap(near, far);
            std::swap(nearAway, farAway);
        }
        look(near, nearAway, place, found);
        look(far, farAway, place, found);
    }

    std::vector<int> order_;
    std::vector<Vector> sorted_;
    std::vector<Node> nodes_;
};

// The ball shrinks until no other point is inside. One that is seen from its middle right beside
// the point where it began is a bump of the surface and does not count.
double largestBall(const PointTree& tree, const Vector* points, int point, Vector outwards,
                   double most, double bumpCosine) {
    constexpr int kRounds = 30;
    constexpr double kInside = 1 - 1e-4;
    double radius = most;
    for (int round = 0; round < kRounds; round++) {
        const int other = tree.nearest(points[point] - radius * outwards, radius * kInside);
        if (other < 0 || other == point) break;
        const Vector over = points[point] - points[other];
        const double depth = dot(over, outwards);
        if (depth <= 0) break;
        const double smaller = dot(over, over) / (2 * depth);
        const Vector toStart = smaller * outwards;
        const Vector toOther = points[other] - points[point] + toStart;
        if (dot(toStart, toOther) / (smaller * smaller) > bumpCosine) break;
        if (smaller >= radius) break;
        radius = smaller;
    }
    return radius;
}

struct Axes {
    // The ways by the row, and how far the points spread along each.
    double ways[3][3], spread[3];
};

// The main axes of a symmetric matrix, by rotations that clear one of its corners after the other.
Axes mainAxes(double (&matrix)[3][3]) {
    constexpr int kRounds = 30;
    double ways[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int round = 0; round < kRounds; round++) {
        const double left =
            std::fabs(matrix[0][1]) + std::fabs(matrix[0][2]) + std::fabs(matrix[1][2]);
        if (left < 1e-15 * (matrix[0][0] + matrix[1][1] + matrix[2][2])) break;
        for (int a = 0; a < 2; a++)
            for (int b = a + 1; b < 3; b++) {
                if (matrix[a][b] == 0) continue;
                const double half = (matrix[b][b] - matrix[a][a]) / (2 * matrix[a][b]);
                const double tangent =
                    (half >= 0 ? 1 : -1) / (std::fabs(half) + std::sqrt(half * half + 1));
                const double cosine = 1 / std::sqrt(tangent * tangent + 1);
                const double sine = tangent * cosine;
                auto turn = [&](double& one, double& other) {
                    const double before = one;
                    one = cosine * before - sine * other;
                    other = sine * before + cosine * other;
                };
                for (auto& row : matrix) turn(row[a], row[b]);
                for (int k = 0; k < 3; k++) turn(matrix[a][k], matrix[b][k]);
                for (auto& row : ways) turn(row[a], row[b]);
            }
    }
    int order[3] = {0, 1, 2};
    std::sort(order, order + 3, [&](int a, int b) { return matrix[a][a] < matrix[b][b]; });
    Axes axes;
    for (int axis = 0; axis < 3; axis++) {
        axes.spread[axis] = matrix[order[axis]][order[axis]];
        for (int k = 0; k < 3; k++) axes.ways[axis][k] = ways[k][order[axis]];
    }
    return axes;
}

struct Station {
    Vector middle;
    double radius;
    // The share of the directions round the line in which there is a wall.
    double share;
};

// The middles of the balls in thin places: where they are, which way their walls look and how large
// they are. Middles near a line that was found are closed: no other line starts there.
class Cloud {
  public:
    Cloud(int count, const Vector* middles, const Vector* facing, const double* radii, double cell)
        : middles_(middles, middles + count),
          facing_(facing, facing + count),
          radii_(radii, radii + count),
          open_(count, 1),
          cells_(middles_, cell) {}

    void close(Vector place, double reach) {
        cells_.within(place, reach, [&](int middle, Vector) { open_[middle] = 0; });
    }

    // The place in the order of the next middle where a line may start. What is passed over is
    // closed with what lies round it.
    int nextStart(const int* order, int at) {
        for (; at < static_cast<int>(middles_.size()); at++) {
            const int middle = order[at];
            if (!open_[middle]) continue;
            if (startsLine(middle)) return at;
            close(middles_[middle], .45 * radii_[middle]);
            open_[middle] = 0;
        }
        return at;
    }

    // Step by step along a line. Whether it came back to its start.
    bool walk(Vector start, Vector way, double radius, int most,
              std::vector<Station>& steps) const {
        constexpr int kMostMissed = 7, kFewestInRing = 12;
        const Vector firstWay = way;
        Vector place = start;
        int missed = 0;
        while (static_cast<int>(steps.size()) < most) {
            const Vector ahead = place + radius * (.6 * way);
            Station found;
            const bool there = station(ahead, way, radius, found) && found.share >= .45;
            const Vector over = found.middle - place;
            const double distance = there ? length(over) : 0;
            if (!there || distance < .1 * radius || dot(over, way) < .2 * distance) {
                place = ahead;
                if (++missed > kMostMissed) break;
                if (!there) continue;
            } else {
                // After a gap the old way tells more than the new one.
                const double kept = missed ? .8 : .55, added = missed ? .2 : .45;
                const Vector turned = kept * way + added * divided(over, distance);
                way = divided(turned, length(turned));
                place = found.middle;
                radius = .95 * radius + .05 * found.radius;
                steps.push_back(found);
                missed = 0;
            }
            if (static_cast<int>(steps.size()) > kFewestInRing &&
                length(place - start) < .7 * radius && dot(way, firstWay) > .8)
                return true;
        }
        return false;
    }

  private:
    static constexpr int kSlices = 12;

    struct Frame {
        Vector first, second;

        // Two ways across a line.
        explicit Frame(Vector way) {
            int least = 0;
            for (int axis = 1; axis < 3; axis++)
                if (std::fabs(part(way, axis)) < std::fabs(part(way, least))) least = axis;
            const Vector side = {least == 0 ? 1. : 0., least == 1 ? 1. : 0., least == 2 ? 1. : 0.};
            first = cross(way, side);
            first = divided(first, length(first));
            second = cross(way, first);
        }

        int slice(Vector facing) const {
            const double angle = std::atan2(dot(facing, second), dot(facing, first)) + kPi;
            return static_cast<int>(angle / (2 * kPi) * kSlices) % kSlices;
        }
    };

    // The middles near this one stand in a row and the walls look across it on nearly all sides.
    bool startsLine(int start) const {
        constexpr size_t kFewest = 30;
        constexpr int kFewestSlices = 10;
        const double radius = radii_[start];
        std::vector<int> near;
        cells_.within(middles_[start], 2 * radius, [&](int middle, Vector) {
            if (radii_[middle] > .7 * radius && radii_[middle] < 1.4 * radius)
                near.push_back(middle);
        });
        if (near.size() < kFewest) return false;
        Vector mean{0, 0, 0};
        for (int middle : near) mean = mean + middles_[middle];
        mean = divided(mean, static_cast<double>(near.size()));
        double spread[3][3] = {};
        for (int middle : near) {
            const Vector over = middles_[middle] - mean;
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++) spread[a][b] += part(over, a) * part(over, b);
        }
        const Axes axes = mainAxes(spread);
        if (axes.spread[1] > .12 * axes.spread[2]) return false;
        const Vector way{axes.ways[2][0], axes.ways[2][1], axes.ways[2][2]};
        double along = 0;
        for (int middle : near) along += std::fabs(dot(facing_[middle], way));
        if (along / static_cast<double>(near.size()) > .3) return false;
        const Frame frame(way);
        bool there[kSlices] = {};
        for (int middle : near)
            if (std::fabs(dot(facing_[middle], way)) < .4)
                there[frame.slice(facing_[middle])] = true;
        return std::count(there, there + kSlices, true) >= kFewestSlices;
    }

    // The middle of a tube at a place, each direction round it counting the same.
    bool station(Vector place, Vector way, double radius, Station& found) const {
        constexpr int kFewest = 8;
        struct Wall {
            int middle, slice;
        };
        std::vector<Wall> walls;
        const Frame frame(way);
        int inSlice[kSlices] = {};
        cells_.within(place, 1.2 * radius, [&](int middle, Vector over) {
            if (std::fabs(dot(facing_[middle], way)) < .45 &&
                std::fabs(dot(over, way)) < .7 * radius && radii_[middle] > .6 * radius &&
                radii_[middle] < 1.5 * radius) {
                walls.push_back({middle, frame.slice(facing_[middle])});
                inSlice[walls.back().slice]++;
            }
        });
        found = {{0, 0, 0}, 0, 0};
        if (static_cast<int>(walls.size()) < kFewest) return false;
        double whole = 0;
        for (const Wall& wall : walls) whole += 1. / inSlice[wall.slice];
        for (const Wall& wall : walls) {
            const double share = 1. / inSlice[wall.slice] / whole;
            found.middle = found.middle + share * middles_[wall.middle];
            found.radius += share * radii_[wall.middle];
        }
        const auto empty = std::count(inSlice, inSlice + kSlices, 0);
        found.share = static_cast<double>(kSlices - empty) / kSlices;
        return true;
    }

    std::vector<Vector> middles_, facing_;
    std::vector<double> radii_;
    std::vector<char> open_;
    Cells cells_;
};

}  // namespace

// radii: for each point the largest ball that touches the surface there from inside, at most
// `most`.
API void tubes_largest_balls(int count, const double* points, const double* normals, double most,
                             double bumpCosine, double* radii, int threads) {
    constexpr int kChunk = 2000;
    const PointTree tree(vectors(points), count);
    shareOutInChunks(count, kChunk, threads, [&](int point) {
        radii[point] =
            largestBall(tree, vectors(points), point, vectors(normals)[point], most, bumpCosine);
    });
}

API void* tubes_cloud_new(int count, const double* middles, const double* facing,
                          const double* radii, double cell) {
    return new Cloud(count, vectors(middles), vectors(facing), radii, cell);
}

API void tubes_cloud_free(void* cloud) {
    delete static_cast<Cloud*>(cloud);
}

API void tubes_cloud_close(void* cloud, const double* place, double reach) {
    static_cast<Cloud*>(cloud)->close(*vectors(place), reach);
}

API int tubes_cloud_next_start(void* cloud, const int* order, int at) {
    return static_cast<Cloud*>(cloud)->nextStart(order, at);
}

// steps: room for `most` times five numbers: the middle, the radius and the share of walls. Whether
// the line came back to its start; count: how many steps.
API int tubes_cloud_walk(const void* cloud, const double* start, const double* way, double radius,
                         int most, double* steps, int* count) {
    std::vector<Station> found;
    const bool closed =
        static_cast<const Cloud*>(cloud)->walk(*vectors(start), *vectors(way), radius, most, found);
    for (const Station& at : found)
        for (double number : {at.middle.x, at.middle.y, at.middle.z, at.radius, at.share})
            *steps++ = number;
    *count = static_cast<int>(found.size());
    return closed;
}
