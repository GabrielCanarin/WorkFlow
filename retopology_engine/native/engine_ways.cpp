// The way each edge of a quad mesh should run: what the directions of the surface say, and what the
// quads and the edges before and after it ask.
#include <cstdint>
#include <vector>

#include "api.h"
#include "numpy_sums.h"
#include "ranges.h"

namespace {

double signOf(double x) {
    return x > 0 ? 1.0 : x < 0 ? -1.0 : x;
}

struct Asked {
    int64_t count;
    const Vector *ways, *up;
    Vector *square, *straight;

    // The square that lies best in each quad. `along`: which way each side runs on its edge.
    void fromQuads(int64_t quads, const Vector* corners, const int64_t* edges,
                   const double* along) const {
        const double half = std::sqrt(2.0);
        for (int64_t i = 0; i < quads; i++) {
            const Vector *at = corners + 4 * i, a = at[0], b = at[1], c = at[2], d = at[3];
            const Vector one = normalized(b + c - a - d), other = normalized(c + d - a - b);
            const Vector between = normalized(one + other), beside = normalized(one - other);
            const Vector sum = between + beside, difference = between - beside;
            const Vector across[2] = {
                {sum.x / half, sum.y / half, sum.z / half},
                {difference.x / half, difference.y / half, difference.z / half}};
            for (int side = 0; side < 4; side++) {
                const Vector way = side < 2 ? across[side] : -1 * across[side - 2];
                square[edges[4 * i + side]] += along[4 * i + side] * way;
            }
        }
    }

    // Straight on from each neighbour, bent with the surface.
    void fromNeighbours(int64_t links, const int64_t* to, const int64_t* from,
                        const double* turn) const {
        std::vector<double> rise(count);
        for (int64_t i = 0; i < count; i++) rise[i] = dot(ways[i], up[i]);
        for (int64_t i = 0; i < links; i++) {
            const Vector here = up[to[i]], come = turn[i] * ways[from[i]];
            const double steep = rise[to[i]];
            const Vector flat = normalized(come - dot(come, here) * here);
            const double level = std::sqrt(std::max(1 - steep * steep, 0.0));
            straight[to[i]] += level * flat + steep * here;
        }
    }
};

}  // namespace

// The direction of the triangle under each edge that lies nearest to it, laid flat on the mesh.
// `clear`: whether it lies there more than `flat`, on a wall that faces like the mesh by `same`.
API void planned_ways(int64_t count, const int64_t* face, const double* directions,
                      const double* normals, const double* edges, const double* up, double flat,
                      double same, double* ways, uint8_t* clear) {
    for (int64_t i = 0; i < count; i++) {
        const Vector way = vectors(directions)[face[i]], here = vectors(up)[i];
        const Vector edge = vectors(edges)[i], laid = way - dot(way, here) * here;
        const Vector along = normalized(laid), across = cross(here, along);
        const double one = dot(edge, along), other = dot(edge, across);
        const bool first = std::fabs(one) > std::fabs(other);
        vectors(ways)[i] = signOf(first ? one : other) * (first ? along : across);
        clear[i] = length(laid) > flat && dot(vectors(normals)[face[i]], here) > same;
    }
}

API int asked_ways(int64_t count, int64_t quads, const double* corners, const int64_t* edges,
                   const double* along, int64_t links, const int64_t* to, const int64_t* from,
                   const double* turn, const double* ways, const double* up, double* square,
                   double* straight) {
    return done([&] {
        std::fill(square, square + 3 * count, 0.0);
        std::fill(straight, straight + 3 * count, 0.0);
        const Asked asked{count, vectors(ways), vectors(up), vectors(square), vectors(straight)};
        asked.fromQuads(quads, vectors(corners), edges, along);
        asked.fromNeighbours(links, to, from, turn);
    });
}
