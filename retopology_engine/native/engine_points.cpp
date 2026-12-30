// The nearest of many points for many places at once, with the answers of Blender.
#include <memory>

#include "api.h"
#include "blender_points.h"
#include "ranges.h"

API void* points_new(int64_t count, const double* places) {
    PointTree* tree = nullptr;
    done([&] { tree = std::make_unique<PointTree>(count, places).release(); });
    return tree;
}

API void points_free(void* tree) {
    delete static_cast<PointTree*>(tree);
}

API int points_nearest(const void* tree, int64_t count, const double* places, int64_t* index,
                       double* away, int threads) {
    constexpr int kStretch = 2000;
    return done([&] {
        shareRanges(count, kStretch, threads, [&](int64_t from, int64_t to) {
            PointTree::Search search(*static_cast<const PointTree*>(tree));
            for (int64_t i = from; i < to; i++) {
                const auto found = search.nearest(single(places + 3 * i));
                index[i] = found.index;
                away[i] = found.away;
            }
        });
    });
}
