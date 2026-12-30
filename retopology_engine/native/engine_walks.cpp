// Walks over a surface along its directions that come back to where they began: the rings of a
// shape. As `services/surface_walks.py`, one walk after the other instead of all at once.
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "api.h"
#include "vector.h"

namespace {

// Three of each a triangle, but `normals` and `directions`: the corner a side starts at, the side,
// the way out over it and the triangle there, or -1.
struct Surface {
    const Vector *corners, *sides, *outward, *normals, *directions;
    const int64_t* beyond;
};

// Lengths in quads. A walk is back when it passes its start closer than `nearest`, and than
// `missShare` of its length, after `soonest`, in much the way it left (`alike`, a cosine).
struct Rule {
    double quad, longest, missShare, nearest, missCost, alike, soonest;
};

double between(double x, double low, double high) {
    return x < low ? low : x > high ? high : x;
}

class Walk {
  public:
    Walk(const Surface& surface, const Rule& rule, int64_t face, Vector start, Vector heading)
        : surface_(surface),
          rule_(rule),
          start_(start),
          first_(heading),
          face_(face),
          place_(start),
          heading_(heading) {}

    // At which step it is back, or -1. The places on the way go to `trail`, `room` of them.
    int64_t run(int64_t steps, Vector* trail, int64_t room) {
        for (int64_t step = 0; step < steps; step++) {
            if (step < room) trail[step] = place_;
            const int side = sideAhead();
            if (side < 0 || beyond(side) < 0) return -1;
            const Vector landed = landing(side);
            if (isBack(landed)) return step;
            enter(side, landed);
            turn();
            if (!(length_ < rule_.longest * rule_.quad)) return -1;
        }
        return -1;
    }

    double cost() const { return length_ + rule_.missCost * miss_; }

  private:
    const Surface& surface_;
    const Rule& rule_;
    Vector start_, first_;
    int64_t face_;
    int entered_ = -1;
    Vector place_, heading_;
    double length_ = 0, ahead_ = 0, miss_ = 0;

    int64_t beyond(int side) const { return surface_.beyond[3 * face_ + side]; }

    int sideAhead() {
        ahead_ = INFINITY;
        int found = -1;
        for (int side = 0; side < 3; side++) {
            const Vector out = surface_.outward[3 * face_ + side];
            const double speed = dot(out, heading_);
            if (!(speed > 1e-30) || entered_ == side) continue;
            const double away = dot(surface_.corners[3 * face_ + side] - place_, out) / speed;
            if (!(away < ahead_)) continue;
            ahead_ = away > 0 ? away : 0;
            found = side;
        }
        return found;
    }

    // Never on a corner, where there is no telling what is beyond.
    Vector landing(int side) const {
        constexpr double kFirst = 0.02, kLast = 0.98;
        const Vector corner = surface_.corners[3 * face_ + side];
        const Vector along = surface_.sides[3 * face_ + side];
        const Vector off = (place_ + ahead_ * heading_) - corner;
        const double share = between(dot(off, along) / (dot(along, along) + 1e-30), kFirst, kLast);
        return corner + share * along;
    }

    bool isBack(Vector landed) {
        const Vector moved = landed - place_, back = start_ - place_;
        const double away = length(moved) + 1e-30, share = dot(back, moved) / (away * away);
        const Vector off = back - between(share, 0, 1) * moved;
        const double miss = length(off), alike = dot(moved, first_) / away;
        const double most = std::min(rule_.missShare * length_, rule_.nearest * rule_.quad);
        if (!(miss < most && share >= 0 && share <= 1 && alike > rule_.alike &&
              length_ > rule_.soonest * rule_.quad))
            return false;
        miss_ = miss;
        return true;
    }

    void enter(int side, Vector landed) {
        const int64_t next = beyond(side);
        length_ += length(landed - place_);
        place_ = landed;
        entered_ = 0;
        for (int k = 2; k >= 0; k--)
            if (surface_.beyond[3 * next + k] == face_) entered_ = k;
        face_ = next;
    }

    // On along the direction of the triangle, or across it, whichever lies nearer.
    void turn() {
        const Vector normal = surface_.normals[face_], direction = surface_.directions[face_];
        const Vector flat = heading_ - dot(heading_, normal) * normal;
        const Vector across = cross(normal, direction);
        const double ahead = dot(flat, direction), aside = dot(flat, across);
        const bool straight = std::fabs(ahead) > std::fabs(aside);
        const double much = straight ? ahead : aside;
        const Vector way = double((much > 0) - (much < 0)) * (straight ? direction : across);
        const double size = length(way) + 1e-20;
        heading_ = {way.x / size, way.y / size, way.z / size};
    }
};

}  // namespace

// `rule`: the numbers of `Rule`. `room`: where the places of each walk start in `trail` and, one
// more, where the last ones end; null without a trail.
API void walk_rings(int64_t walks, int64_t steps, const double* corners, const double* sides,
                    const double* outward, const double* normals, const double* directions,
                    const int64_t* beyond, const int64_t* starts, const double* places,
                    const double* headings, const double* rule, int64_t* step, double* cost,
                    const int64_t* room, double* trail) {
    const Surface surface{vectors(corners), vectors(sides),      vectors(outward),
                          vectors(normals), vectors(directions), beyond};
    const Rule given{rule[0], rule[1], rule[2], rule[3], rule[4], rule[5], rule[6]};
    for (int64_t i = 0; i < walks; i++) {
        Walk walk(surface, given, starts[i], vectors(places)[i], vectors(headings)[i]);
        step[i] = trail ? walk.run(steps, vectors(trail) + room[i], room[i + 1] - room[i])
                        : walk.run(steps, nullptr, 0);
        cost[i] = step[i] < 0 ? 0 : walk.cost();
    }
}
