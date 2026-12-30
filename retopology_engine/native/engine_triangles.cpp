// Searches among the triangles of a surface for many places at once, with the answers of Blender.
#include <memory>

#include "api.h"
#include "blender_ray.h"
#include "ranges.h"

namespace {

constexpr int kStretch = 2000;

struct Answers {
    Single* place;
    Single* normal;
    int32_t* triangle;
    double* away;

    void tell(int64_t i, const BlenderTree& tree, const NearestTriangle::Found& found) const {
        place[i] = found.place;
        normal[i] = found.triangle < 0 ? Single{} : tree.normal(found.triangle);
        triangle[i] = found.triangle;
        away[i] = double(std::sqrt(found.squared));
    }
};

// The nearest place, or where it does not face `way` the nearest that does, close by first.
NearestTriangle::Found nearestFacing(NearestTriangle& search, Single place, Single way,
                                     double reach, double least) {
    const auto found = search.nearest(place);
    if (found.triangle < 0 || search.faces(found.triangle, way, least)) return found;
    for (const double limit : {reach / 4, reach / 2, reach}) {
        const auto other = search.facing(place, way, limit, least);
        if (other.triangle >= 0) return other;
    }
    return found;
}

}  // namespace

API void* triangles_new(int64_t pointCount, const double* points, int64_t count,
                        const int64_t* triangles) {
    BlenderTree* tree = nullptr;
    done([&] {
        auto made = std::make_unique<BlenderTree>(pointCount, points, count, triangles);
        TreeBuilder(*made).build();
        tree = made.release();
    });
    return tree;
}

API void triangles_free(void* tree) {
    delete static_cast<BlenderTree*>(tree);
}

// `ways`: which way the surface has to face by more than `least`, or null for any.
API int triangles_nearest(const void* handle, int64_t count, const double* places,
                          const double* ways, double reach, double least, float* found,
                          float* normals, int32_t* triangles, double* away, int threads) {
    const auto& tree = *static_cast<const BlenderTree*>(handle);
    const Answers answers{singles(found), singles(normals), triangles, away};
    return done([&] {
        shareRanges(count, kStretch, threads, [&](int64_t from, int64_t to) {
            NearestTriangle search(tree);
            for (int64_t i = from; i < to; i++) {
                const Single place = single(places + 3 * i);
                answers.tell(i, tree,
                             ways ? nearestFacing(search, place, single(ways + 3 * i), reach, least)
                                  : search.nearest(place));
            }
        });
    });
}

// The first triangle each ray meets no further than `reach`; -1 where there is none.
API int triangles_cast(const void* handle, int64_t count, const double* places, const double* ways,
                       double reach, float* normals, int32_t* triangles, double* away,
                       int threads) {
    const auto& tree = *static_cast<const BlenderTree*>(handle);
    return done([&] {
        shareRanges(count, kStretch, threads, [&](int64_t from, int64_t to) {
            for (int64_t i = from; i < to; i++) {
                const Ray ray(single(places + 3 * i), single(ways + 3 * i));
                const auto hit = ray.cast(tree, float(reach));
                singles(normals)[i] = hit.triangle < 0 ? Single{} : tree.normal(hit.triangle);
                triangles[i] = hit.triangle;
                away[i] = double(hit.away);
            }
        });
    });
}
