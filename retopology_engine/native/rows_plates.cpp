// The two walls of thin plates that go through each other. The same mesh is asked about again and
// again while its vertices move, as it is and with its walls a little thinner.
#include "api.h"
#include "crossing_pairs.h"
#include "quad_folds.h"

namespace {

// As a cosine: two walls face away from each other, and a fold of the same one does not.
constexpr double kAway = -.2;

struct Plates {
    CrossingPairs asTheyAre, thinner;
    std::vector<Pair> pairs;

    explicit Plates(const std::vector<int>& triangles) : asTheyAre(triangles), thinner(triangles) {}

    void find(const Vector* points, const Vector* inside, const Vector* normals, int threads) {
        auto facingAway = [&](int one, int other) {
            return dot(normals[one], normals[other]) < kAway;
        };
        asTheyAre.moveTo(points, threads);
        thinner.moveTo(inside, threads);
        pairs = asTheyAre.find(threads, nullptr, facingAway);
        const std::vector<Pair> more = thinner.find(threads, nullptr, facingAway);
        pairs.insert(pairs.end(), more.begin(), more.end());
        std::sort(pairs.begin(), pairs.end());
        pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
    }
};

}  // namespace

API void* plates_new(int quads, const int* corners) {
    return new Plates(halvesOf({quads, corners}));
}

API void plates_free(void* plates) {
    delete static_cast<Plates*>(plates);
}

// How many pairs of triangles cross, with a normal for each triangle. `inside`: the vertices once
// the plate is thinner.
API int plates_crossings(void* plates, const double* points, const double* inside,
                         const double* normals, int threads) {
    auto& own = *static_cast<Plates*>(plates);
    own.find(vectors(points), vectors(inside), vectors(normals), threads);
    return own.pairs.size();
}

API void plates_pairs(void* plates, int* pairs) {
    for (const auto& [one, other] : static_cast<Plates*>(plates)->pairs) {
        *pairs++ = one;
        *pairs++ = other;
    }
}
