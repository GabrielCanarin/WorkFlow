// The skin of a solid without its tubes. A grid holds how far each of its corners is from the walls
// that stay, below zero inside; where a tube was, the field is spanned evenly from what lies round
// it, so its zero is the closed scar. Every edge of the grid that crosses zero gives one quad.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <new>
#include <vector>

#include "api.h"
#include "parallel.h"

namespace {

// About 14 bytes each at the peak: 5.6 GB.
constexpr int64_t kMostCorners = 400'000'000;
// In cells: how far from a wall the field is measured, and the room round the solid.
constexpr int kBand = 3;
constexpr double kRoom = 5.37;
// As shares of the reach round a tube: up to where the walls that stay count alone, and over what
// way the whole solid takes their place.
constexpr double kNearTube = .5, kPassage = .4;
constexpr int kSpanRounds = 150;
constexpr float kSpanPull = 1.7f;
constexpr int kPartRounds = 40;
// In cells: how far from the skin a corner is set that was on its wrong side.
constexpr double kJustBeside = 1e-3;

using Place = std::array<double, 3>;
using Corner = std::array<int64_t, 3>;

struct Triangle {
    const double *a, *b, *c;

    double low(int axis) const { return std::min({a[axis], b[axis], c[axis]}); }
    double high(int axis) const { return std::max({a[axis], b[axis], c[axis]}); }
};

struct Solid {
    const double* points;
    const int* triangles;
    int64_t count;
    // Which of the triangles take part, or none for all.
    const unsigned char* used;

    Triangle triangle(int64_t i) const {
        const int* corners = triangles + 3 * i;
        return {points + 3 * static_cast<int64_t>(corners[0]),
                points + 3 * static_cast<int64_t>(corners[1]),
                points + 3 * static_cast<int64_t>(corners[2])};
    }
};

struct Balls {
    // Four numbers each: the middle and the radius.
    const double* numbers;
    int64_t count;
};

double squaredDistance(const Place& place, const Triangle& triangle) {
    double ab[3], ac[3], ap[3];
    for (int i = 0; i < 3; i++) {
        ab[i] = triangle.b[i] - triangle.a[i];
        ac[i] = triangle.c[i] - triangle.a[i];
        ap[i] = place[i] - triangle.a[i];
    }
    auto dot = [](const double* one, const double* other) {
        return one[0] * other[0] + one[1] * other[1] + one[2] * other[2];
    };
    auto to = [&](double alongB, double alongC) {
        double sum = 0;
        for (int i = 0; i < 3; i++) {
            const double away = ap[i] - alongB * ab[i] - alongC * ac[i];
            sum += away * away;
        }
        return sum;
    };
    const double d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return to(0, 0);
    const double bb = dot(ab, ab), cc = dot(ac, ac), bc = dot(ab, ac);
    const double d3 = d1 - bb, d4 = d2 - bc;
    if (d3 >= 0 && d4 <= d3) return to(1, 0);
    const double c = d1 * d4 - d3 * d2;
    if (c <= 0 && d1 >= 0 && d3 <= 0) return to(d1 / (d1 - d3), 0);
    const double d5 = d1 - bc, d6 = d2 - cc;
    if (d6 >= 0 && d5 <= d6) return to(0, 1);
    const double b = d5 * d2 - d1 * d6;
    if (b <= 0 && d2 >= 0 && d6 <= 0) return to(0, d2 / (d2 - d6));
    const double a = d3 * d6 - d5 * d4;
    if (a <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
        const double share = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return to(1 - share, share);
    }
    const double sum = a + b + c;
    // A triangle without area.
    if (!(sum > 0)) return to(0, 0);
    return to(b / sum, c / sum);
}

struct Grid {
    double cell;
    Place low;
    // How many corners along each axis.
    Corner count;
    // From one corner to the next along each axis.
    Corner step;

    Grid(const Solid& solid, const Balls& balls, double size) : cell(size) {
        Place high;
        low.fill(1e30);
        high.fill(-1e30);
        for (int64_t i = 0; i < solid.count; i++) {
            const Triangle triangle = solid.triangle(i);
            for (int axis = 0; axis < 3; axis++) {
                low[axis] = std::min(low[axis], triangle.low(axis));
                high[axis] = std::max(high[axis], triangle.high(axis));
            }
        }
        for (int axis = 0; axis < 3; axis++) {
            double ballsLow = low[axis], ballsHigh = high[axis];
            for (int64_t i = 0; i < balls.count; i++) {
                const double* ball = balls.numbers + 4 * i;
                ballsLow = std::min(ballsLow, ball[axis] - ball[3]);
                ballsHigh = std::max(ballsHigh, ball[axis] + ball[3]);
            }
            // No corner on the border of the grid is inside a ball.
            low[axis] = std::min(low[axis] - kRoom * cell, ballsLow - kJustBeside * cell);
            count[axis] = std::max(static_cast<int64_t>((high[axis] - low[axis]) / cell) + 7,
                                   static_cast<int64_t>((ballsHigh - low[axis]) / cell) + 3);
        }
        step = {count[1] * count[2], count[2], 1};
    }

    bool fitsMemory() const {
        return static_cast<double>(count[0]) * count[1] * count[2] <= kMostCorners;
    }
    int64_t corners() const { return count[0] * count[1] * count[2]; }
    int64_t at(const Corner& c) const { return c[0] * step[0] + c[1] * step[1] + c[2]; }
    Corner corner(int64_t i) const { return {i / step[0], i / step[1] % count[1], i % step[1]}; }
    Place place(const Corner& c) const {
        return {low[0] + c[0] * cell, low[1] + c[1] * cell, low[2] + c[2] * cell};
    }
    bool inner(const Corner& c) const {
        for (int axis = 0; axis < 3; axis++)
            if (c[axis] <= 0 || c[axis] >= count[axis] - 1) return false;
        return true;
    }
    int64_t firstAbove(double place, int axis) const {
        return std::max<int64_t>(0, static_cast<int64_t>(std::ceil((place - low[axis]) / cell)));
    }
    int64_t lastBelow(double place, int axis) const {
        return std::min(count[axis] - 1,
                        static_cast<int64_t>(std::floor((place - low[axis]) / cell)));
    }
};

template <class Work>
void forEachCorner(const Corner& first, const Corner& last, Work work) {
    Corner c;
    for (c[0] = first[0]; c[0] <= last[0]; c[0]++)
        for (c[1] = first[1]; c[1] <= last[1]; c[1]++)
            for (c[2] = first[2]; c[2] <= last[2]; c[2]++) work(c);
}

using Field = std::vector<float>;

class Skin {
  public:
    Skin(const Solid& staying, const Solid& whole, const Balls& tubes, double cell, double reach,
         int threads)
        : grid_(whole, tubes, cell), reach_(reach), threads_(threads) {
        if (!grid_.fitsMemory()) throw std::bad_alloc();
        toTubes_ = awayFromTubes(tubes);
        Field near = awayFromStaying(staying);
        field_.assign(grid_.corners(), static_cast<float>(kBand * cell));
        spread(whole, field_, nullptr);
        turnInside({staying.points, staying.triangles, staying.count, nullptr}, near);
        turnInside(whole, field_);
        join(near);
        Field().swap(near);
        spanScars();
        Field().swap(toTubes_);
        partTouchingCorners();
        makeQuads();
    }

    std::vector<double> points;
    std::vector<int64_t> quads;

  private:
    enum State : unsigned char { kOpen, kDone, kNext };

    Field awayFromTubes(const Balls& tubes) const {
        Field away(grid_.corners(), static_cast<float>(reach_) * 2);
        for (int64_t i = 0; i < tubes.count; i++) {
            const double* ball = tubes.numbers + 4 * i;
            const double room = ball[3] + reach_;
            Corner first, last;
            for (int axis = 0; axis < 3; axis++) {
                first[axis] = grid_.firstAbove(ball[axis] - room, axis);
                last[axis] = grid_.lastBelow(ball[axis] + room, axis);
            }
            forEachCorner(first, last, [&](const Corner& c) {
                const Place place = grid_.place(c);
                const double x = place[0] - ball[0], y = place[1] - ball[1], z = place[2] - ball[2];
                const float distance =
                    static_cast<float>(std::sqrt(x * x + y * y + z * z) - ball[3]);
                float& least = away[grid_.at(c)];
                least = std::min(least, distance);
            });
        }
        return away;
    }

    // Writes the distance to each corner of the grid that has a triangle within the band, and
    // where it is asked for the triangle too.
    void spread(const Solid& solid, Field& field, std::vector<int>* nearest) const {
        const double band = kBand * grid_.cell;
        const int slabs = std::max(1, threads_);
        const int64_t wide = (grid_.count[0] + slabs - 1) / slabs;
        shareOut(slabs, threads_, [&](int slab) {
            for (int64_t i = 0; i < solid.count; i++) {
                if (solid.used && !solid.used[i]) continue;
                const Triangle triangle = solid.triangle(i);
                Corner first, last;
                for (int axis = 0; axis < 3; axis++) {
                    first[axis] = grid_.firstAbove(triangle.low(axis) - band, axis);
                    last[axis] = grid_.lastBelow(triangle.high(axis) + band, axis);
                }
                first[0] = std::max(first[0], slab * wide);
                last[0] = std::min(last[0], (slab + 1) * wide - 1);
                forEachCorner(first, last, [&](const Corner& c) {
                    const float distance =
                        static_cast<float>(std::sqrt(squaredDistance(grid_.place(c), triangle)));
                    const int64_t corner = grid_.at(c);
                    if (distance >= field[corner]) return;
                    field[corner] = distance;
                    if (nearest) (*nearest)[corner] = static_cast<int>(i);
                });
            }
        });
    }

    // Near the tubes the distance goes on past the band, wall by wall: a field cut short would pull
    // the scar towards the tube.
    Field awayFromStaying(const Solid& staying) const {
        Field away(grid_.corners(), static_cast<float>(kBand * grid_.cell));
        std::vector<int> nearest(grid_.corners(), -1);
        spread(staying, away, &nearest);
        std::vector<State> state(grid_.corners(), kOpen);
        std::vector<int64_t> front, following;
        const auto [x, y, z] = grid_.step;
        const int64_t beside[] = {z, -z, y, -y, x, -x};
        auto takesPart = [&](int64_t corner) {
            return toTubes_[corner] < kNearTube * reach_ && grid_.inner(grid_.corner(corner));
        };
        auto goOn = [&](int64_t corner) {
            for (int64_t step : beside)
                if (state[corner + step] == kOpen && takesPart(corner + step)) {
                    state[corner + step] = kNext;
                    following.push_back(corner + step);
                }
        };
        for (int64_t corner = 0; corner < grid_.corners(); corner++)
            if (nearest[corner] >= 0) state[corner] = kDone;
        for (int64_t corner = 0; corner < grid_.corners(); corner++)
            if (state[corner] == kDone && takesPart(corner)) goOn(corner);
        while (!following.empty()) {
            front.swap(following);
            following.clear();
            for (int64_t corner : front) {
                const auto [triangle, squared] = nearestBeside(corner, staying, nearest, state);
                if (triangle >= 0) away[corner] = static_cast<float>(std::sqrt(squared));
                nearest[corner] = triangle;
            }
            for (int64_t corner : front) state[corner] = kDone;
            for (int64_t corner : front) goOn(corner);
        }
        return away;
    }

    // Of the triangles that are the nearest ones to the corners round this one.
    std::pair<int, double> nearestBeside(int64_t corner, const Solid& staying,
                                         const std::vector<int>& nearest,
                                         const std::vector<State>& state) const {
        const Place place = grid_.place(grid_.corner(corner));
        std::array<int, 27> seen;
        auto end = seen.begin();
        std::pair<int, double> best(-1, 1e30);
        forEachCorner({-1, -1, -1}, {1, 1, 1}, [&](const Corner& over) {
            const int64_t other = corner + grid_.at(over);
            const int triangle = nearest[other];
            if (state[other] != kDone || triangle < 0) return;
            if (std::find(seen.begin(), end, triangle) != end) return;
            *end++ = triangle;
            const double squared = squaredDistance(place, staying.triangle(triangle));
            if (squared < best.second) best = {triangle, squared};
        });
        return best;
    }

    // Below zero inside the solid. Rays along the three axes vote, so that a gap in the walls does
    // no harm.
    void turnInside(const Solid& solid, Field& field) const {
        std::vector<unsigned char> votes(grid_.corners(), 0), crossed(grid_.corners());
        for (int axis = 0; axis < 3; axis++) {
            std::fill(crossed.begin(), crossed.end(), 0);
            for (int64_t i = 0; i < solid.count; i++) cross(solid.triangle(i), axis, crossed);
            const int across = (axis + 1) % 3, aside = (axis + 2) % 3;
            Corner c;
            for (c[across] = 0; c[across] < grid_.count[across]; c[across]++)
                for (c[aside] = 0; c[aside] < grid_.count[aside]; c[aside]++) {
                    unsigned char inside = 0;
                    for (c[axis] = 0; c[axis] < grid_.count[axis]; c[axis]++) {
                        const int64_t corner = grid_.at(c);
                        inside ^= crossed[corner];
                        votes[corner] += inside;
                    }
                }
        }
        for (int64_t corner = 0; corner < grid_.corners(); corner++)
            if (votes[corner] >= 2) field[corner] = -field[corner];
    }

    // Marks the first corner behind the triangle on every ray along the axis that meets it.
    void cross(const Triangle& triangle, int axis, std::vector<unsigned char>& crossed) const {
        const int across = (axis + 1) % 3, aside = (axis + 2) % 3;
        const double cell = grid_.cell;
        // The rays run a little beside the corners: none meets an edge of a triangle.
        const double shift = 1.234e-5 * cell, otherShift = 2.718e-5 * cell;
        auto first = [&](const double* p) {
            return (p[across] - grid_.low[across] - shift) / cell;
        };
        auto second = [&](const double* p) {
            return (p[aside] - grid_.low[aside] - otherShift) / cell;
        };
        const double au = first(triangle.a), av = second(triangle.a), bu = first(triangle.b),
                     bv = second(triangle.b), cu = first(triangle.c), cv = second(triangle.c);
        const double area = (bu - au) * (cv - av) - (cu - au) * (bv - av);
        if (area == 0) return;
        auto from = [](double least) {
            return std::max<int64_t>(0, static_cast<int64_t>(std::ceil(least)));
        };
        auto to = [&](double most, int side) {
            return std::min(grid_.count[side] - 1, static_cast<int64_t>(std::floor(most)));
        };
        Corner c;
        for (int64_t u = from(std::min({au, bu, cu})); u <= to(std::max({au, bu, cu}), across); u++)
            for (int64_t v = from(std::min({av, bv, cv})); v <= to(std::max({av, bv, cv}), aside);
                 v++) {
                auto side = [&](double pu, double pv, double qu, double qv) {
                    return (qu - pu) * (v - pv) - (u - pu) * (qv - pv);
                };
                const double a = side(bu, bv, cu, cv), b = side(cu, cv, au, av),
                             d = side(au, av, bu, bv);
                if (!((a >= 0 && b >= 0 && d >= 0) || (a <= 0 && b <= 0 && d <= 0))) continue;
                const double height =
                    (a * triangle.a[axis] + b * triangle.b[axis] + d * triangle.c[axis]) / area;
                c[axis] = grid_.firstAbove(height, axis);
                c[across] = u;
                c[aside] = v;
                if (c[axis] < grid_.count[axis]) crossed[grid_.at(c)] ^= 1;
            }
    }

    void join(const Field& near) {
        for (int64_t corner = 0; corner < grid_.corners(); corner++) {
            const double passed = (toTubes_[corner] - kNearTube * reach_) / (kPassage * reach_);
            const double share = std::min(1., std::max(0., passed));
            field_[corner] =
                static_cast<float>(share * field_[corner] + (1 - share) * near[corner]);
        }
    }

    // Where a tube was, every corner goes to the mean of those beside it.
    void spanScars() {
        // By turns, those whose three numbers have an even sum and the others.
        std::vector<int64_t> turns[2];
        for (int64_t corner = 0; corner < grid_.corners(); corner++)
            if (toTubes_[corner] < 0) {
                const Corner c = grid_.corner(corner);
                turns[(c[0] + c[1] + c[2]) & 1].push_back(corner);
                field_[corner] = 0;
            }
        const auto [x, y, z] = grid_.step;
        for (int round = 0; round < kSpanRounds; round++)
            for (const auto& corners : turns)
                for (int64_t i : corners) {
                    const float mean = (field_[i - z] + field_[i + z] + field_[i - y] +
                                        field_[i + y] + field_[i - x] + field_[i + x]) /
                                       6;
                    field_[i] += kSpanPull * (mean - field_[i]);
                }
    }

    bool inside(int64_t corner) const { return field_[corner] < 0; }

    void setBeside(int64_t one, int64_t other, bool isInside) {
        const int64_t corner = std::fabs(field_[one]) < std::fabs(field_[other]) ? one : other;
        const double away = kJustBeside * grid_.cell;
        field_[corner] = static_cast<float>(isInside ? -away : away);
    }

    // Corners of the solid that only touch are parted, so that every edge has two quads.
    void partTouchingCorners() {
        const auto [x, y, z] = grid_.step;
        const int64_t steps[] = {z, y, x};
        const int64_t across[4][2] = {{0, z + y + x}, {z, y + x}, {y, z + x}, {x, z + y}};
        const Corner last = {grid_.count[0] - 3, grid_.count[1] - 3, grid_.count[2] - 3};
        bool changed = true;
        for (int round = 0; changed && round < kPartRounds; round++) {
            changed = false;
            forEachCorner({1, 1, 1}, last, [&](const Corner& c) {
                const int64_t i = grid_.at(c);
                const int within = cornersInside(i);
                if (within == 0 || within == 8) return;
                for (int axis = 0; axis < 3; axis++) {
                    const int64_t u = steps[axis], v = steps[(axis + 1) % 3];
                    if (inside(i) != inside(i + u + v) || inside(i + u) != inside(i + v) ||
                        inside(i) == inside(i + u))
                        continue;
                    if (inside(i)) {
                        setBeside(i, i + u + v, false);
                    } else {
                        setBeside(i + u, i + v, false);
                    }
                    changed = true;
                }
                if (within != 2 && within != 6) return;
                for (const auto& [one, other] : across)
                    if (inside(i + one) == (within == 2) && inside(i + other) == (within == 2)) {
                        setBeside(i + one, i + other, within == 6);
                        changed = true;
                    }
            });
        }
    }

    // Of the eight corners of a cell.
    int cornersInside(int64_t i) const {
        int within = 0;
        for (int k = 0; k < 8; k++) within += inside(i + cellCorner(k));
        return within;
    }

    int64_t cellCorner(int k) const {
        return (k & 1) + (k >> 1 & 1) * grid_.step[1] + (k >> 2) * grid_.step[0];
    }

    // One point in each cell the skin goes through, in the middle of where it crosses its edges.
    void makeQuads() {
        std::vector<int> pointOf(grid_.corners(), -1);
        const Corner cells = {grid_.count[0] - 2, grid_.count[1] - 2, grid_.count[2] - 2};
        forEachCorner({0, 0, 0}, cells, [&](const Corner& c) {
            const int64_t i = grid_.at(c);
            const int within = cornersInside(i);
            if (within == 0 || within == 8) return;
            pointOf[i] = static_cast<int>(points.size() / 3);
            const Place middle = crossing(i);
            for (int axis = 0; axis < 3; axis++)
                points.push_back(grid_.low[axis] + grid_.cell * (c[axis] + middle[axis]));
        });
        forEachCorner({1, 1, 1}, cells, [&](const Corner& c) {
            const int64_t i = grid_.at(c);
            for (int axis = 0; axis < 3; axis++) {
                if (inside(i) == inside(i + grid_.step[axis])) continue;
                const int64_t u = grid_.step[(axis + 1) % 3], v = grid_.step[(axis + 2) % 3];
                std::array<int64_t, 4> quad = {pointOf[i - u - v], pointOf[i - v], pointOf[i],
                                               pointOf[i - u]};
                if (!inside(i)) std::reverse(quad.begin(), quad.end());
                quads.insert(quads.end(), quad.begin(), quad.end());
            }
        });
    }

    // In cells, from the first corner of the cell.
    Place crossing(int64_t i) const {
        Place sum = {0, 0, 0};
        int count = 0;
        for (int k = 0; k < 8; k++)
            for (int bit = 0; bit < 3; bit++) {
                if (k >> bit & 1) continue;
                const int64_t one = i + cellCorner(k), other = i + cellCorner(k | 1 << bit);
                if (inside(one) == inside(other)) continue;
                Place place = {static_cast<double>(k >> 2), static_cast<double>(k >> 1 & 1),
                               static_cast<double>(k & 1)};
                place[2 - bit] += field_[one] / static_cast<double>(field_[one] - field_[other]);
                for (int axis = 0; axis < 3; axis++) sum[axis] += place[axis];
                count++;
            }
        for (double& number : sum) number /= count;
        return sum;
    }

    Grid grid_;
    double reach_;
    int threads_;
    Field toTubes_, field_;
};

}  // namespace

// points, triangles: the solid with its tubes; used: which of the triangles stay. whole: the solid
// with its gaps closed, for all that is far from the tubes. balls: four numbers each, over the
// tubes. Nothing where there is no memory for so many cells.
API void* tubes_skin_new(const double* points, const int* triangles, int64_t count,
                         const unsigned char* used, const double* wholePoints,
                         const int* wholeTriangles, int64_t wholeCount, const double* balls,
                         int64_t ballCount, double cell, double reach, int threads,
                         int64_t* sizes) {
    try {
        auto skin = std::make_unique<Skin>(Solid{points, triangles, count, used},
                                           Solid{wholePoints, wholeTriangles, wholeCount, nullptr},
                                           Balls{balls, ballCount}, cell, reach, threads);
        sizes[0] = static_cast<int64_t>(skin->points.size() / 3);
        sizes[1] = static_cast<int64_t>(skin->quads.size() / 4);
        return skin.release();
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}

API void tubes_skin_take(const void* skin, double* points, int64_t* quads) {
    const Skin& made = *static_cast<const Skin*>(skin);
    std::copy(made.points.begin(), made.points.end(), points);
    std::copy(made.quads.begin(), made.quads.end(), quads);
}

API void tubes_skin_free(void* skin) {
    delete static_cast<Skin*>(skin);
}
