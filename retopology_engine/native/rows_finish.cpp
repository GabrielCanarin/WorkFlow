// One turn of the finish: rows, quads, widths, guides, surface, shape and the other side are one
// least squares, solved by conjugate gradients.
#include <array>
#include <cstdint>

#include "api.h"
#include "crew.h"
#include "quad_folds.h"

namespace {

// How much each wish weighs. A length is wished in quads, so the size of the mesh does not count.
constexpr double kEvenSteps = 2;
constexpr double kSquare = 1.6;
constexpr double kParallel = 1;
constexpr double kFlat = 0.3;
constexpr double kOnSurface = 6;
constexpr double kReachShape = 0.8;
constexpr double kStay = 0.12;

// From here on a flaw weighs more than its size, in degrees or as a share, up to a limit.
constexpr double kBend = 14, kBendMost = 30;
constexpr double kSlant = 18, kSlantMost = 20;
constexpr double kJump = 0.5, kTaper = 0.4, kUnevenMost = 8;

constexpr double kDegrees = 57.29577951308232;
constexpr double kHalfRoot = 0.7071067811865476;

constexpr int kSteps = 24;
// In quads, the farthest a vertex goes in one turn.
constexpr double kFarthest = 0.5;
// The work is always cut into as many parts: their sums do not depend on the number of threads.
constexpr int kParts = 8;

constexpr int kFoldRounds = 40;
// So often what folds goes less far, then it stays.
constexpr int kShorter = 5;
constexpr double kShorterBy = 0.4;

double stricter(double flaw, double most) {
    return std::sqrt(1 + std::min(flaw * flaw, most));
}

double angleOf(double cosine) {
    return std::acos(std::max(-1., std::min(1., cosine))) * kDegrees;
}

// A wish about up to four vertices: the sum of `ways` times their moves should be -`rest`.
struct Wish {
    int count;
    int vertices[4];
    Vector ways[4];
    double rest;
};

// A place on a triangle should go to a place of the shape.
struct Reach {
    int vertices[3];
    double shares[3];
    Vector rest;
};

struct Pair {
    int one, other;
    double weight;
    Vector rest;
};

struct GuidePlaces {
    double weight;
    const Vector *places, *ways;
};

struct SurfacePlaces {
    // 1 at first, more for the last turns.
    double strictness;
    const Vector *places, *normals;
    const std::int8_t* sure;
};

struct ShapePlaces {
    int count;
    const Vector *places, *normals;
    // For each one the triangle of the mesh that is nearest, where, its normal and how far, in
    // quads.
    const int* triangles;
    const Vector *near, *nearNormals;
    const double* away;
};

class Finish {
  public:
    Finish(int points, Quads quads, double quad, double mirror, int threads)
        : points_(points),
          quads_(quads.corners, quads.corners + 4 * (size_t)quads.count),
          triangles_(halvesOf(quads)),
          mates_(points, -1),
          guided_(points, 0),
          quad_(quad),
          mirror_(mirror),
          crew_(std::min(threads, kParts)) {}

    void setRows(int count, const int* vertices, double straight) {
        rows_.assign(vertices, vertices + 3 * (size_t)count);
        straight_ = straight;
    }
    void setEdges(int count, const int* ends, const double* lengths, const double* weights) {
        edges_.assign(ends, ends + 2 * (size_t)count);
        lengths_.assign(lengths, lengths + count);
        lengthWeights_.assign(weights, weights + count);
    }
    void setGuides(int count, const int* vertices) {
        guides_.assign(vertices, vertices + count);
        for (int vertex : guides_) guided_[vertex] = 1;
    }
    void setMates(const int* mates, int pairs, const int* ends) {
        mates_.assign(mates, mates + points_);
        pairs_.assign(ends, ends + 2 * (size_t)pairs);
    }

    void turn(Vector* points, const GuidePlaces& guides, const SurfacePlaces& surface,
              const ShapePlaces& shape, const double* pairWeights) {
        at_ = points;
        findNormals();
        chooseReached(shape);
        crew_(kParts, [&](int part) {
            Part& own = parts_[part];
            own.wishes.clear();
            own.reaches.clear();
            own.diagonal.assign(points_, 0.);
            wishRows(part, own);
            wishQuads(part, own);
            wishSurface(part, own, surface);
            wishGuides(part, own, guides);
            wishLengths(part, own);
            wishShape(part, own, shape);
        });
        gatherPairs(pairWeights);
        std::vector<Vector> moves = solved();
        for (Vector& move : moves) {
            double far = length(move);
            move = std::min(1., kFarthest * quad_ / (far + 1e-15)) * move;
        }
        withoutNewFolds(moves);
        for (int i = 0; i < points_; i++) points[i] = points[i] + moves[i];
    }

  private:
    struct Part {
        std::vector<Wish> wishes;
        std::vector<Reach> reaches;
        std::vector<double> diagonal;
        std::vector<Vector> sum;
    };
    struct Range {
        int begin, end;
    };
    static Range range(size_t count, int part) {
        return {(int)((long long)count * part / kParts),
                (int)((long long)count * (part + 1) / kParts)};
    }
    Quads quads() const { return {(int)(quads_.size() / 4), quads_.data()}; }

    void findNormals() {
        normals_.assign(points_, Vector{0, 0, 0});
        for (int i = 0; i < quads().count; i++) {
            const int* quad = quads()[i];
            Vector across = cross(at_[quad[2]] - at_[quad[0]], at_[quad[3]] - at_[quad[1]]);
            for (int k = 0; k < 4; k++) normals_[quad[k]] = normals_[quad[k]] + across;
        }
        for (Vector& normal : normals_) normal = unit(normal);
    }

    void wishRows(int part, Part& own) {
        const Range range = Finish::range(rows_.size() / 3, part);
        for (int i = range.begin; i < range.end; i++) wishRow(&rows_[3 * (size_t)i], own);
    }

    // Three vertices of a row: the middle one straight between the others, and half way.
    void wishRow(const int* row, Part& own) {
        const auto [before, middle, after] = std::array<int, 3>{row[0], row[1], row[2]};
        Vector to = at_[middle] - at_[before], on = at_[after] - at_[middle];
        Vector normal = normals_[middle];
        Vector toFlat = unit(to - dot(to, normal) * normal);
        Vector onFlat = unit(on - dot(on, normal) * normal);
        double toLong = length(to) + 1e-12, onLong = length(on) + 1e-12;
        Vector along = unit(toFlat + onFlat), side = cross(normal, along);
        double share = onLong / (toLong + onLong), shorter = .5 * (1 / toLong + 1 / onLong);
        double bend = angleOf(dot(toFlat, onFlat)), jump = std::fabs(std::log(toLong / onLong));
        double straight = straight_ * shorter * stricter(bend / kBend, kBendMost);
        double even = kEvenSteps * 2 / (toLong + onLong) * stricter(jump / kJump, kUnevenMost);
        auto& diagonal = own.diagonal;
        diagonal[middle] += .5 * (straight * straight + even * even);
        diagonal[before] += .5 * (share * straight * share * straight + .25 * even * even);
        diagonal[after] +=
            .5 * ((1 - share) * straight * (1 - share) * straight + .25 * even * even);
        own.wishes.push_back(
            {3,
             {middle, before, after, 0},
             {straight * side, (-share * straight) * side, (-(1 - share) * straight) * side, {}},
             straight * dot(at_[middle] - share * at_[before] - (1 - share) * at_[after], side)});
        own.wishes.push_back({3,
                              {middle, before, after, 0},
                              {even * along, (-.5 * even) * along, (-.5 * even) * along, {}},
                              even * dot(at_[middle] - .5 * at_[before] - .5 * at_[after], along)});
    }

    void wishQuads(int part, Part& own) {
        const Range range = Finish::range(quads().count, part);
        for (int i = range.begin; i < range.end; i++) wishQuad(quads()[i], own);
    }

    // Right angles, opposite sides alike, and flat.
    void wishQuad(const int* quad, Part& own) {
        Vector a = at_[quad[0]], b = at_[quad[1]], c = at_[quad[2]], d = at_[quad[3]];
        Vector wide = .5 * (b - a + c - d), high = .5 * (d - a + c - b);
        double wideLong = length(wide) + 1e-12, highLong = length(high) + 1e-12;
        Vector wideWay = (1 / wideLong) * wide, highWay = (1 / highLong) * high;
        // The two middle lines at a right angle, each turned by as much.
        Vector sum = unit(wideWay + highWay), difference = unit(wideWay - highWay);
        Vector wideSquare = (wideLong * kHalfRoot) * (sum + difference);
        Vector highSquare = (highLong * kHalfRoot) * (sum - difference);
        double cosine = std::max(-1., std::min(1., dot(wideWay, highWay)));
        double slant = std::fabs(std::asin(cosine)) * kDegrees;
        double square = kSquare * stricter(slant / kSlant, kSlantMost);
        double wideWeight = square / wideLong, highWeight = square / highLong;
        Vector uneven = a - b + c - d, across = unit(cross(wideWay, highWay));
        double wideTaper = std::fabs(dot(uneven, wideWay)) / wideLong;
        double highTaper = std::fabs(dot(uneven, highWay)) / highLong;
        double wideEven = kParallel * stricter(wideTaper / kTaper, kUnevenMost) / wideLong;
        double highEven = kParallel * stricter(highTaper / kTaper, kUnevenMost) / highLong;
        double flat = kFlat * kParallel / quad_;
        auto wish = [&](Vector way, const std::array<double, 4>& shares, double rest) {
            Wish made{4, {quad[0], quad[1], quad[2], quad[3]}, {}, rest};
            for (int k = 0; k < 4; k++) made.ways[k] = shares[k] * way;
            own.wishes.push_back(made);
        };
        wish(wideWeight * highWay, {-.5, .5, .5, -.5},
             wideWeight * dot(wide - wideSquare, highWay));
        wish(highWeight * wideWay, {-.5, -.5, .5, .5},
             highWeight * dot(high - highSquare, wideWay));
        wish(wideEven * wideWay, {1, -1, 1, -1}, wideEven * dot(uneven, wideWay));
        wish(highEven * highWay, {1, -1, 1, -1}, highEven * dot(uneven, highWay));
        wish(flat * across, {1, -1, 1, -1}, flat * dot(uneven, across));
        double weight = .5 * (.25 * (wideWeight * wideWeight + highWeight * highWeight) +
                              wideEven * wideEven + highEven * highEven);
        for (int k = 0; k < 4; k++) own.diagonal[quad[k]] += weight;
    }

    void wishSurface(int part, Part& own, const SurfacePlaces& surface) {
        // A vertex on a guide is held there, and less by the surface until the last turns.
        const bool last = surface.strictness >= 2;
        const Range range = Finish::range(points_, part);
        for (int i = range.begin; i < range.end; i++) {
            double weight = surface.strictness * kOnSurface / quad_ *
                            (guided_[i] && !last ? .3 : 1.) * (surface.sure[i] ? 1 : .5);
            Vector normal = surface.normals[i];
            own.wishes.push_back({1,
                                  {i, 0, 0, 0},
                                  {weight * normal, {}, {}, {}},
                                  weight * dot(at_[i] - surface.places[i], normal)});
            own.diagonal[i] += weight * weight / 2;
        }
    }

    void wishGuides(int part, Part& own, const GuidePlaces& guides) {
        const Range range = Finish::range(guides_.size(), part);
        for (int i = range.begin; i < range.end; i++) {
            int vertex = guides_[i];
            Vector away = at_[vertex] - guides.places[i];
            double weight = guides.weight / quad_ / (1 + std::pow(length(away) / quad_ / .8, 4));
            Vector along = guides.ways[i];
            Vector other = std::fabs(along.x) < .7 ? Vector{1, 0, 0} : Vector{0, 1, 0};
            Vector side = unit(cross(along, other)), up = unit(cross(along, side));
            for (Vector way : {side, up})
                own.wishes.push_back(
                    {1, {vertex, 0, 0, 0}, {weight * way, {}, {}, {}}, weight * dot(away, way)});
            own.diagonal[vertex] += .7 * weight * weight;
        }
    }

    void wishLengths(int part, Part& own) {
        const Range range = Finish::range(lengths_.size(), part);
        for (int i = range.begin; i < range.end; i++) {
            int from = edges_[2 * (size_t)i], to = edges_[2 * (size_t)i + 1];
            Vector way = unit(at_[to] - at_[from]);
            double weight = lengthWeights_[i];
            own.wishes.push_back({2,
                                  {to, from, 0, 0},
                                  {weight * way, (-weight) * way, {}, {}},
                                  weight * (dot(at_[to] - at_[from], way) - lengths_[i])});
            own.diagonal[from] += weight * weight / 2;
            own.diagonal[to] += weight * weight / 2;
        }
    }

    // The places of the shape that the mesh does not reach, and how many of them each quad gets.
    void chooseReached(const ShapePlaces& shape) {
        reached_.assign(shape.count, 0);
        asked_.assign(quads().count, 0);
        for (int i = 0; i < shape.count; i++) {
            double away = shape.away[i];
            if (away <= .12 || away >= 3) continue;
            bool sameWay = dot(shape.nearNormals[i], shape.normals[i]) > .2;
            Vector gap = shape.places[i] - shape.near[i];
            if (!sameWay && std::fabs(dot(gap, shape.nearNormals[i])) >= .6 * away * quad_)
                continue;
            reached_[i] = 1;
            asked_[shape.triangles[i] % quads().count]++;
        }
    }

    void wishShape(int part, Part& own, const ShapePlaces& shape) {
        const Range range = Finish::range(shape.count, part);
        for (int i = range.begin; i < range.end; i++) {
            if (!reached_[i]) continue;
            const int* corners = &triangles_[3 * (size_t)shape.triangles[i]];
            Vector a = at_[corners[0]], b = at_[corners[1]], c = at_[corners[2]];
            Vector across = cross(b - a, c - a), place = shape.near[i];
            double area = dot(across, across) + 1e-30;
            double shares[3] = {dot(cross(b - place, c - place), across) / area,
                                dot(cross(c - place, a - place), across) / area,
                                dot(cross(a - place, b - place), across) / area};
            double away = shape.away[i] / .2;
            double weight =
                kReachShape / quad_ * std::min(4., away * away) /
                std::sqrt(std::max(1., asked_[shape.triangles[i] % quads().count] / 4.));
            Reach reach;
            Vector there{0, 0, 0};
            for (int k = 0; k < 3; k++) {
                double share = std::min(1., std::max(0., shares[k]));
                reach.vertices[k] = corners[k];
                reach.shares[k] = weight * share;
                there = there + share * at_[corners[k]];
                own.diagonal[corners[k]] += weight * share * weight * share;
            }
            reach.rest = weight * (there - shape.places[i]);
            own.reaches.push_back(reach);
        }
    }

    void gatherPairs(const double* weights) {
        stay_ = kStay / quad_ * kStay / quad_;
        diagonal_.assign(points_, stay_);
        for (const Part& part : parts_)
            for (int i = 0; i < points_; i++) diagonal_[i] += part.diagonal[i];
        mirrored_.resize(pairs_.size() / 2);
        for (size_t i = 0; i < mirrored_.size(); i++) {
            int one = pairs_[2 * i], other = pairs_[2 * i + 1];
            Vector twin = at_[other];
            Vector there{2 * mirror_ - twin.x, twin.y, twin.z};
            mirrored_[i] = {one, other, weights[i], weights[i] * (at_[one] - there)};
            diagonal_[one] += weights[i] * weights[i];
            diagonal_[other] += weights[i] * weights[i];
        }
    }

    // What the wishes ask of each vertex once it has made its move. Without `moves`: before.
    void asked(const std::vector<Vector>* moves, std::vector<Vector>& out) {
        crew_(kParts, [&](int part) {
            Part& own = parts_[part];
            own.sum.assign(points_, Vector{0, 0, 0});
            askWishes(own, moves);
            askPairs(range(mirrored_.size(), part), moves, own.sum);
        });
        crew_(kParts, [&](int part) {
            const Range range = Finish::range(points_, part);
            for (int i = range.begin; i < range.end; i++) {
                Vector sum = moves ? stay_ * (*moves)[i] : Vector{0, 0, 0};
                for (const Part& each : parts_) sum = sum + each.sum[i];
                out[i] = sum;
            }
        });
    }

    static void askWishes(Part& own, const std::vector<Vector>* moves) {
        auto& sum = own.sum;
        for (const Wish& wish : own.wishes) {
            double rest = moves ? 0 : wish.rest;
            if (moves)
                for (int k = 0; k < wish.count; k++)
                    rest += dot(wish.ways[k], (*moves)[wish.vertices[k]]);
            for (int k = 0; k < wish.count; k++)
                sum[wish.vertices[k]] = sum[wish.vertices[k]] + rest * wish.ways[k];
        }
        for (const Reach& reach : own.reaches) {
            const auto [a, b, c] = reach.vertices;
            const auto [ofA, ofB, ofC] = reach.shares;
            Vector rest = reach.rest;
            if (moves) rest = ofA * (*moves)[a] + ofB * (*moves)[b] + ofC * (*moves)[c];
            for (int k = 0; k < 3; k++)
                sum[reach.vertices[k]] = sum[reach.vertices[k]] + reach.shares[k] * rest;
        }
    }

    void askPairs(Range range, const std::vector<Vector>* moves, std::vector<Vector>& sum) const {
        for (int i = range.begin; i < range.end; i++) {
            const Pair& pair = mirrored_[i];
            Vector rest = pair.rest;
            if (moves) {
                Vector twin = (*moves)[pair.other];
                rest = pair.weight * ((*moves)[pair.one] - Vector{-twin.x, twin.y, twin.z});
            }
            sum[pair.one] = sum[pair.one] + pair.weight * rest;
            sum[pair.other] = sum[pair.other] - pair.weight * Vector{-rest.x, rest.y, rest.z};
        }
    }

    std::vector<Vector> solved() {
        std::vector<Vector> moves(points_, Vector{0, 0, 0});
        std::vector<Vector> left(points_), eased(points_), way(points_), answer(points_);
        asked(nullptr, left);
        double now = 0;
        for (int i = 0; i < points_; i++) {
            left[i] = -1 * left[i];
            eased[i] = (1 / diagonal_[i]) * left[i];
            way[i] = eased[i];
            now += dot(left[i], eased[i]);
        }
        for (int step = 0; step < kSteps; step++) {
            asked(&way, answer);
            double along = 0;
            for (int i = 0; i < points_; i++) along += dot(way[i], answer[i]);
            double far = now / (along + 1e-300), next = 0;
            for (int i = 0; i < points_; i++) {
                moves[i] = moves[i] + far * way[i];
                left[i] = left[i] - far * answer[i];
                eased[i] = (1 / diagonal_[i]) * left[i];
                next += dot(left[i], eased[i]);
            }
            // Nothing is left to win, and nothing to divide by.
            if (now == 0) break;
            for (int i = 0; i < points_; i++) way[i] = eased[i] + (next / now) * way[i];
            now = next;
        }
        return moves;
    }

    // Shortens the moves round every vertex that would fold and was not folded.
    void withoutNewFolds(std::vector<Vector>& moves) const {
        std::vector<char> before(points_), fold(points_), was;
        std::vector<Vector> there(points_);
        markFolded(quads(), at_, before);
        for (int round = 0; round < kFoldRounds; round++) {
            for (int i = 0; i < points_; i++) there[i] = at_[i] + moves[i];
            markFolded(quads(), there.data(), fold);
            bool any = false;
            for (int i = 0; i < points_; i++) {
                fold[i] = fold[i] && !before[i];
                any |= fold[i];
            }
            if (!any) return;
            was = fold;
            for (int i = 0; i < points_; i++)
                if (was[i] && mates_[i] >= 0) fold[mates_[i]] = 1;
            for (int ring = 0; ring < 1 + round / 8; ring++) growOverEdges(fold);
            for (int i = 0; i < points_; i++)
                if (fold[i]) moves[i] = (round < kShorter ? kShorterBy : 0.) * moves[i];
        }
    }

    void growOverEdges(std::vector<char>& marked) const {
        const std::vector<char> before = marked;
        for (size_t i = 0; i < edges_.size(); i += 2)
            if (before[edges_[i]] || before[edges_[i + 1]])
                marked[edges_[i]] = marked[edges_[i + 1]] = 1;
    }

    int points_;
    std::vector<int> quads_, triangles_, rows_, edges_, guides_, mates_, pairs_;
    std::vector<double> lengths_, lengthWeights_;
    std::vector<char> guided_;
    double quad_, mirror_, straight_ = 0, stay_ = 0;
    Crew crew_;

    // Of the turn that is made now.
    const Vector* at_ = nullptr;
    std::vector<Vector> normals_;
    std::vector<char> reached_;
    std::vector<int> asked_;
    std::array<Part, kParts> parts_;
    std::vector<Pair> mirrored_;
    std::vector<double> diagonal_;
};

}  // namespace

API void* finish_new(int points, int quads, const int* corners, double quad, double mirror,
                     int threads) {
    return new Finish(points, {quads, corners}, quad, mirror, threads);
}

API void finish_free(void* finish) {
    delete static_cast<Finish*>(finish);
}

// Three vertices for each place where a row goes straight on.
API void finish_set_rows(void* finish, int count, const int* vertices, double straight) {
    static_cast<Finish*>(finish)->setRows(count, vertices, straight);
}

API void finish_set_edges(void* finish, int count, const int* ends, const double* lengths,
                          const double* weights) {
    static_cast<Finish*>(finish)->setEdges(count, ends, lengths, weights);
}

API void finish_set_guides(void* finish, int count, const int* vertices) {
    static_cast<Finish*>(finish)->setGuides(count, vertices);
}

// The vertex on the other side of each vertex or -1, and the pairs that are held alike.
API void finish_set_mates(void* finish, const int* mates, int pairs, const int* ends) {
    static_cast<Finish*>(finish)->setMates(mates, pairs, ends);
}

API void finish_turn(void* finish, double* points, double guideWeight, const double* guidePlaces,
                     const double* guideWays, double strictness, const double* feet,
                     const double* normals, const std::int8_t* sure, int shapeCount,
                     const double* shapePlaces, const double* shapeNormals, const int* triangles,
                     const double* near, const double* nearNormals, const double* away,
                     const double* pairWeights) {
    static_cast<Finish*>(finish)->turn(vectors(points),
                                       {guideWeight, vectors(guidePlaces), vectors(guideWays)},
                                       {strictness, vectors(feet), vectors(normals), sure},
                                       {shapeCount, vectors(shapePlaces), vectors(shapeNormals),
                                        triangles, vectors(near), vectors(nearNormals), away},
                                       pairWeights);
}
