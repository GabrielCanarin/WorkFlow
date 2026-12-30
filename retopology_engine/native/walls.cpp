// The walls of a mesh of quads: which ones go through each other, moves that are taken back where
// they would make them, and walls that are pushed apart. A quad stands for its two triangles.
#include <numeric>
#include <unordered_map>
#include <unordered_set>

#include "api.h"
#include "crossing_pairs.h"
#include "quad_folds.h"
#include "triangles_apart.h"

namespace {

// More than any place can win by fewer crossings.
constexpr int kSpoiled = 1 << 20;

// Vertices that were moved together, joined place by place.
class Places {
  public:
    explicit Places(int count) : above(count) { std::iota(above.begin(), above.end(), 0); }

    int of(int vertex) {
        while (above[vertex] != vertex) vertex = above[vertex] = above[above[vertex]];
        return vertex;
    }
    void join(int one, int other) { above[of(one)] = of(other); }

  private:
    std::vector<int> above;
};

class Walls {
  public:
    std::vector<Pair> found;

    Walls(int count, const int* quads)
        : corners(quads, quads + 4 * (size_t)count),
          quads{count, corners.data()},
          pairs(halvesOf(this->quads)) {}

    // The pairs of quads, the smaller number first, in order.
    void findCrossings(const Vector* points, int threads) {
        pairs.moveTo(points, threads);
        found = asQuads(pairs.find(threads));
    }

    int keep(int count, const Vector* before, Vector* moved, const int* mates, int rounds,
             int threads);
    void keepBetter(int count, const Vector* before, Vector* moved, double quad, bool still,
                    int threads);
    int pushApart(int count, Vector* points, const double* room, double quad, double farthest,
                  int rounds, double gap, int threads);

  private:
    std::vector<int> corners;
    Quads quads;
    CrossingPairs pairs;

    bool sameQuad(Pair pair) const { return pair.first % quads.count == pair.second % quads.count; }

    Pair quadsOf(Pair pair) const {
        int one = pair.first % quads.count, other = pair.second % quads.count;
        return {std::min(one, other), std::max(one, other)};
    }

    std::vector<Pair> asQuads(const std::vector<Pair>& triangles) const {
        std::vector<Pair> named;
        for (Pair pair : triangles)
            if (!sameQuad(pair)) named.push_back(quadsOf(pair));
        std::sort(named.begin(), named.end());
        named.erase(std::unique(named.begin(), named.end()), named.end());
        return named;
    }

    void corner(int triangle, const Vector* points, Vector* out) const {
        for (int k = 0; k < 3; k++) out[k] = points[pairs[triangle][k]];
    }

    // A pair of quads that crossed before does not count, whichever of their triangles did.
    bool crossedBefore(Pair pair, const Vector* before) const {
        auto [one, other] = quadsOf(pair);
        if (one == other) return true;
        for (int i = one; i < 2 * quads.count; i += quads.count) {
            for (int k = other; k < 2 * quads.count; k += quads.count) {
                if (sharesVertex(pairs[i], pairs[k])) continue;
                Vector a[3], b[3];
                corner(i, before, a);
                corner(k, before, b);
                if (crossing(a, b)) return true;
            }
        }
        return false;
    }

    bool slideAlong(Pair pair, const Vector* before, Vector* moved, std::vector<char>& slid) const;
    std::vector<Pair> crossingsAfter(const std::vector<Pair>& old, const std::vector<char>& changed,
                                     const Vector* points, int threads);
    struct Push;
};

// Of a move that made two walls cross, only what brought them nearer is taken back.
bool Walls::slideAlong(Pair pair, const Vector* before, Vector* moved,
                       std::vector<char>& slid) const {
    constexpr double kAll = 1.001;
    Vector a[3], b[3], way{0, 0, 0};
    corner(pair.first, before, a);
    corner(pair.second, before, b);
    if (!gapBetween(a, b, way)) return false;
    for (int k = 0; k < 3; k++) {
        int one = pairs[pair.first][k], other = pairs[pair.second][k];
        double nearer = dot(moved[one] - before[one], way);
        if (nearer < 0) {
            moved[one] = moved[one] - (kAll * nearer) * way;
            slid[one] = 1;
        }
        nearer = dot(moved[other] - before[other], way);
        if (nearer > 0) {
            moved[other] = moved[other] - (kAll * nearer) * way;
            slid[other] = 1;
        }
    }
    return true;
}

// Only the triangles at a changed vertex are looked at again.
std::vector<Pair> Walls::crossingsAfter(const std::vector<Pair>& old,
                                        const std::vector<char>& changed, const Vector* points,
                                        int threads) {
    std::vector<char> marked(pairs.count());
    for (int i = 0; i < pairs.count(); i++) {
        const int* triangle = pairs[i];
        marked[i] = changed[triangle[0]] || changed[triangle[1]] || changed[triangle[2]];
    }
    pairs.moveTo(points, threads);
    std::vector<Pair> crossed;
    for (Pair pair : old)
        if (!marked[pair.first] && !marked[pair.second]) crossed.push_back(pair);
    for (Pair pair : pairs.find(threads, &marked)) crossed.push_back(pair);
    return crossed;
}

// Takes a move back round every crossing and fold it made: at first in part, then wholly, in a
// neighbourhood that widens only while it has to. Returns how many are left.
int Walls::keep(int count, const Vector* before, Vector* moved, const int* mates, int rounds,
                int threads) {
    constexpr int kSlidingRounds = 10, kPartly = 4, kRoundsForRing = 5;
    constexpr double kPart = .55;
    std::vector<char> foldedBefore(count), back(count), slid(count);
    markFolded(quads, before, foldedBefore);
    std::vector<int> times(count, 0);
    pairs.moveTo(moved, threads);
    std::vector<Pair> crossed = pairs.find(threads);
    int left = 0;
    for (int round = 0; round < rounds; round++) {
        markFolded(quads, moved, back);
        left = 0;
        std::fill(slid.begin(), slid.end(), 0);
        for (int i = 0; i < count; i++) {
            back[i] = back[i] && !foldedBefore[i];
            left += back[i];
        }
        for (Pair pair : crossed) {
            if (crossedBefore(pair, before)) continue;
            left++;
            if (round < kSlidingRounds && slideAlong(pair, before, moved, slid)) continue;
            for (int k = 0; k < 3; k++)
                back[pairs[pair.first][k]] = back[pairs[pair.second][k]] = 1;
        }
        if (!left) return 0;
        if (mates) {
            for (int i = 0; i < count; i++)
                if (back[i] && mates[i] >= 0) back[mates[i]] = 1;
        }
        for (int ring = 0; ring < round / kRoundsForRing; ring++) growOverQuads(quads, back);
        for (int i = 0; i < count; i++) {
            if (!back[i]) continue;
            times[i]++;
            moved[i] = times[i] < kPartly ? before[i] + kPart * (moved[i] - before[i]) : before[i];
        }
        for (int i = 0; i < count; i++) back[i] |= slid[i];
        crossed = crossingsAfter(crossed, back, moved, threads);
    }
    return left;
}

// Place by place, a move that did not lower the crossings there or that folds something goes back.
// With `still`, one that touches no crossing before or after stays.
void Walls::keepBetter(int count, const Vector* before, Vector* moved, double quad, bool still,
                       int threads) {
    std::vector<char> isMoved(count);
    for (int i = 0; i < count; i++) isMoved[i] = length(moved[i] - before[i]) > 1e-9 * quad;
    Places places(count);
    auto joinMoved = [&](std::initializer_list<const int*> parts, int size) {
        int first = -1;
        for (const int* part : parts) {
            for (int k = 0; k < size; k++) {
                if (!isMoved[part[k]]) continue;
                if (first < 0)
                    first = part[k];
                else
                    places.join(part[k], first);
            }
        }
        return first;
    };
    for (int i = 0; i < quads.count; i++) joinMoved({quads[i]}, 4);

    // Each pair of quads counts once, at the first pair of its triangles.
    auto once = [&](const Vector* points) {
        pairs.moveTo(points, threads);
        std::vector<int> touched;
        std::unordered_set<long long> seen;
        for (Pair pair : pairs.find(threads)) {
            if (sameQuad(pair)) continue;
            auto [one, other] = quadsOf(pair);
            if (!seen.insert((long long)one * quads.count + other).second) continue;
            int vertex = joinMoved({pairs[pair.first], pairs[pair.second]}, 3);
            if (vertex >= 0) touched.push_back(vertex);
        }
        return touched;
    };
    const std::vector<int> were = once(before), are = once(moved);
    std::vector<int> change(count, 0), near(count, 0);
    for (int vertex : were) {
        change[places.of(vertex)]--;
        near[places.of(vertex)]++;
    }
    for (int vertex : are) {
        change[places.of(vertex)]++;
        near[places.of(vertex)]++;
    }
    std::vector<char> foldedBefore(count), foldedNow(count);
    markFolded(quads, before, foldedBefore);
    markFolded(quads, moved, foldedNow);
    for (int i = 0; i < quads.count; i++) {
        bool spoiled = false;
        for (int k = 0; k < 4; k++) spoiled |= foldedNow[quads[i][k]] && !foldedBefore[quads[i][k]];
        for (int k = 0; spoiled && k < 4; k++)
            if (isMoved[quads[i][k]]) change[places.of(quads[i][k])] = kSpoiled;
    }
    for (int i = 0; i < count; i++) {
        if (!isMoved[i]) continue;
        int place = places.of(i);
        if (change[place] > 0 || (change[place] == 0 && (near[place] || !still)))
            moved[i] = before[i];
    }
}

// One run of pushing: where the vertices are, and what pushes them in this round.
struct Walls::Push {
    static constexpr double kMost = .3;  // of a quad, in one push

    const Walls& walls;
    const double quad, gap;
    std::vector<Vector> points, normals, sum;
    std::vector<double> weight;

    Push(const Walls& walls, const Vector* start, int count, double quad, double gap)
        : walls(walls),
          quad(quad),
          gap(gap),
          points(start, start + count),
          normals(count),
          sum(count),
          weight(count) {}

    void begin() {
        std::fill(normals.begin(), normals.end(), Vector{0, 0, 0});
        for (int i = 0; i < walls.quads.count; i++) {
            const int* c = walls.quads[i];
            Vector across = cross(points[c[2]] - points[c[0]], points[c[3]] - points[c[1]]);
            for (int k = 0; k < 4; k++) normals[c[k]] = normals[c[k]] + across;
        }
        for (Vector& normal : normals) normal = unit(normal);
        std::fill(sum.begin(), sum.end(), Vector{0, 0, 0});
        std::fill(weight.begin(), weight.end(), 0.);
    }

    // Each pair by the shortest way, half of it for each wall.
    void add(const std::vector<Vector>& at, Pair pair, double more) {
        const int *one = walls.pairs[pair.first], *other = walls.pairs[pair.second];
        Vector a[3], b[3];
        walls.corner(pair.first, at.data(), a);
        walls.corner(pair.second, at.data(), b);
        Separation out = shortestWayOut(a, b);
        double depth = std::min(out.depth + more, kMost * quad);
        for (int k = 0; k < 3; k++) {
            sum[one[k]] = sum[one[k]] + .5 * depth * depth * out.way;
            weight[one[k]] += depth;
            sum[other[k]] = sum[other[k]] - .5 * depth * depth * out.way;
            weight[other[k]] += depth;
        }
    }

    bool facing(Pair pair) const {
        Vector a[3], b[3];
        walls.corner(pair.first, points.data(), a);
        walls.corner(pair.second, points.data(), b);
        return dot(unit(cross(a[1] - a[0], a[2] - a[0])), unit(cross(b[1] - b[0], b[2] - b[0]))) <=
               -.5;
    }

    // The pushed vertices take those round them along. None goes farther than `farthest`.
    void move(const std::vector<Vector>& start, double farthest) {
        constexpr double kBeside = .6;
        const int count = points.size();
        std::vector<Vector> beside(count, Vector{0, 0, 0});
        std::vector<double> sides(count, 0.);
        for (int i = 0; i < count; i++)
            if (weight[i] > 0) sum[i] = (1 / weight[i]) * sum[i];
        for (int i = 0; i < walls.quads.count; i++) {
            for (int k = 0; k < 4; k++) {
                int a = walls.quads[i][k], b = walls.quads[i][(k + 1) % 4];
                beside[a] = beside[a] + sum[b];
                beside[b] = beside[b] + sum[a];
                sides[a]++;
                sides[b]++;
            }
        }
        for (int i = 0; i < count; i++) {
            Vector shift = sum[i];
            if (!(weight[i] > 0)) shift = (kBeside / std::max(sides[i], 1.)) * beside[i];
            points[i] = points[i] + shift;
            Vector way = points[i] - start[i];
            double away = length(way);
            if (away > farthest) points[i] = start[i] + (farthest / away) * way;
        }
    }

    // Folds that were not there open again: half of the way back first, then all of it.
    void unfold(const std::vector<Vector>& before, const std::vector<char>& foldedBefore) {
        constexpr int kRounds = 12, kHalf = 4, kNarrow = 5;
        const int count = points.size();
        std::vector<char> marked(count);
        for (int round = 0; round < kRounds; round++) {
            markFolded(walls.quads, points.data(), marked);
            bool any = false;
            for (int i = 0; i < count; i++) {
                marked[i] = marked[i] && !foldedBefore[i];
                any |= marked[i];
            }
            if (!any) return;
            if (round > kNarrow) growOverQuads(walls.quads, marked);
            for (int i = 0; i < count; i++)
                if (marked[i]) points[i] = round < kHalf ? .5 * (points[i] + before[i]) : before[i];
        }
    }
};

// Crossing walls are pushed apart, and those that come nearer to each other than `room` at their
// vertices. Nothing new may cross or fold. Returns how many pairs of quads still cross.
int Walls::pushApart(int count, Vector* points, const double* room, double quad, double farthest,
                     int rounds, double gap, int threads) {
    constexpr int kPatience = 12, kWorthOfCrossing = 50;
    constexpr double kNearGap = .02;
    const std::vector<Vector> start(points, points + count);
    std::vector<Vector> best = start, drawn(count);
    std::vector<char> foldedBefore(count);
    markFolded(quads, points, foldedBefore);
    const bool thin = std::any_of(room, room + count, [](double each) { return each > 0; });
    Push push(*this, points, count, quad, gap);
    size_t least = 1u << 30;
    int calm = 0;
    for (int round = 0; round < rounds; round++) {
        pairs.moveTo(push.points.data(), threads);
        std::vector<Pair> crossed = pairs.find(threads);
        crossed.erase(std::remove_if(crossed.begin(), crossed.end(),
                                     [&](Pair pair) { return sameQuad(pair); }),
                      crossed.end());
        push.begin();
        for (Pair pair : crossed) push.add(push.points, pair, gap * quad);
        size_t wanted = crossed.size();
        // Walls too near each other cross once both are drawn in, or out, by the room they need.
        for (double part : {-.5, .5}) {
            if (!thin) break;
            for (int i = 0; i < count; i++)
                drawn[i] = push.points[i] + part * room[i] * push.normals[i];
            pairs.moveTo(drawn.data(), threads);
            for (Pair pair : pairs.find(threads)) {
                if (sameQuad(pair) || std::binary_search(crossed.begin(), crossed.end(), pair) ||
                    !push.facing(pair))
                    continue;
                wanted++;
                push.add(drawn, pair, kNearGap * gap * quad);
            }
        }
        size_t cost = kWorthOfCrossing * crossed.size() + wanted;
        if (cost < least) {
            least = cost;
            best = push.points;
            calm = 0;
        } else if (++calm > kPatience) {
            break;
        }
        if (!wanted) break;
        const std::vector<Vector> before = push.points;
        push.move(start, farthest);
        push.unfold(before, foldedBefore);
    }
    keepBetter(count, start.data(), best.data(), quad, true, threads);
    std::copy(best.begin(), best.end(), points);
    findCrossings(points, threads);
    return found.size();
}

}  // namespace

API void* walls_new(int count, const int* quads) {
    return new Walls(count, quads);
}
API void walls_free(void* walls) {
    delete static_cast<Walls*>(walls);
}

API int walls_crossings(void* walls, const double* points, int threads) {
    auto& own = *static_cast<Walls*>(walls);
    own.findCrossings(vectors(points), threads);
    return own.found.size();
}

// The pairs the last call of walls_crossings counted.
API void walls_crossing_pairs(const void* walls, int* pairs) {
    for (Pair pair : static_cast<const Walls*>(walls)->found) {
        *pairs++ = pair.first;
        *pairs++ = pair.second;
    }
}

API int walls_kept(void* walls, int count, const double* before, double* moved, const int* mates,
                   int rounds, int threads) {
    return static_cast<Walls*>(walls)->keep(count, vectors(before), vectors(moved), mates, rounds,
                                            threads);
}

API void walls_better(void* walls, int count, const double* before, double* moved, double quad,
                      int threads) {
    static_cast<Walls*>(walls)->keepBetter(count, vectors(before), vectors(moved), quad, false,
                                           threads);
}

API int walls_apart(void* walls, int count, double* points, const double* room, double quad,
                    double farthest, int rounds, double gap, int threads) {
    return static_cast<Walls*>(walls)->pushApart(count, vectors(points), room, quad, farthest,
                                                 rounds, gap, threads);
}
