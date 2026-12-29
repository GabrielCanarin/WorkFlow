// Searches on a surface of triangles for many places at once: the nearest place of it, the nearest
// one that looks the same way, and how thick the shape is there.
#include "api.h"
#include "quad_folds.h"
#include "triangle_tree.h"

namespace {

constexpr int kChunk = 256;

// The way through the shape to the wall behind, at most `within`. Nothing nearer than `skip`
// counts.
double thicknessAt(const TriangleTree& tree, Vector place, Vector normal, double within,
                   double skip) {
    constexpr double kFacing = .2, kSteepest = 1e-12;
    if (tree.boxes.empty()) return within;
    const Vector way = -1 * normal;
    const double *from = &place.x, *along = &way.x;
    double nearest = within;
    int waiting[TriangleTree::kDeepest], count = 0;
    waiting[count++] = 0;
    while (count) {
        const int at = waiting[--count];
        const auto& box = tree.boxes[at];
        double enter = 0, leave = nearest;
        for (int axis = 0; axis < 3; axis++) {
            double slope = 1 / (std::fabs(along[axis]) < kSteepest ? kSteepest : along[axis]);
            double one = (box.low[axis] - from[axis]) * slope;
            double other = (box.high[axis] - from[axis]) * slope;
            if (one > other) std::swap(one, other);
            enter = std::max(enter, one);
            leave = std::min(leave, other);
        }
        if (enter > leave) continue;
        if (box.second >= 0) {
            waiting[count++] = at + 1;
            waiting[count++] = box.second;
            continue;
        }
        for (int i = box.begin; i < box.end; i++) {
            const Vector a = tree.first[i], b = tree.second[i], c = tree.third[i];
            const Vector facing = tree.normals[tree.order[i]];
            double slant = dot(facing, way);
            if (slant < kFacing) continue;
            double away = dot(a - place, facing) / slant;
            if (away < skip || away >= nearest) continue;
            Vector hit = place + away * way;
            if (dot(cross(b - a, hit - a), facing) >= 0 &&
                dot(cross(c - b, hit - b), facing) >= 0 && dot(cross(a - c, hit - c), facing) >= 0)
                nearest = away;
        }
    }
    return nearest;
}

}  // namespace

API void* surface_new(const double* points, int count, const int* triangles, int threads) {
    auto* tree = new TriangleTree;
    tree->build(vectors(points), count, triangles, threads);
    return tree;
}

API void surface_free(void* tree) {
    delete static_cast<TriangleTree*>(tree);
}

API void surface_nearest(const void* surface, int count, const double* places, double* found,
                         double* normals, int* triangles, double* distances, int threads) {
    const auto& tree = *static_cast<const TriangleTree*>(surface);
    shareOutInChunks(count, 2 * kChunk, threads, [&](int i) {
        double squared;
        int triangle = tree.nearest(vectors(places)[i], vectors(found)[i], squared);
        triangles[i] = triangle;
        distances[i] = std::sqrt(squared);
        vectors(normals)[i] = triangle < 0 ? Vector{0, 0, 0} : tree.normals[triangle];
    });
}

// Only triangles whose normal is within `facing` (a cosine) of the one asked for, so that no place
// is drawn to the wall behind its own. The distance is -1 where there is none within `within`.
API void surface_facing(const void* surface, int count, const double* places, const double* ways,
                        double facing, double within, double* found, double* normals,
                        double* distances, int threads) {
    const auto& tree = *static_cast<const TriangleTree*>(surface);
    shareOutInChunks(count, kChunk, threads, [&](int i) {
        const Vector place = vectors(places)[i], way = vectors(ways)[i];
        Vector& at = vectors(found)[i];
        double squared = within * within;
        int triangle = -1;
        tree.search(place, squared, [&](int k) {
            if (dot(tree.normals[tree.order[k]], way) < facing) return;
            Vector on =
                TriangleTree::onTriangle(place, tree.first[k], tree.second[k], tree.third[k]);
            Vector step = on - place;
            double away = dot(step, step);
            if (away < squared) {
                squared = away;
                triangle = tree.order[k];
                at = on;
            }
        });
        if (triangle < 0) at = place;
        vectors(normals)[i] = triangle < 0 ? way : tree.normals[triangle];
        distances[i] = triangle < 0 ? -1 : std::sqrt(squared);
    });
}

API void surface_thickness(const void* surface, int count, const double* places,
                           const double* normals, double within, double skip, double* thickness,
                           int threads) {
    const auto& tree = *static_cast<const TriangleTree*>(surface);
    shareOutInChunks(count, kChunk, threads, [&](int i) {
        thickness[i] = thicknessAt(tree, vectors(places)[i], vectors(normals)[i], within, skip);
    });
}

API void folded_points(int count, int quad_count, const int* quads, const double* points,
                       char* folded) {
    std::vector<char> marked(count);
    markFolded({quad_count, quads}, vectors(points), marked);
    std::copy(marked.begin(), marked.end(), folded);
}

// The nearest of a few places for each one asked for, the first of those that are equally near.
API void nearest_index(int count, const double* places, int asked, const double* points,
                       int* nearest, int threads) {
    const Vector *all = vectors(places), *from = vectors(points);
    shareOutInChunks(asked, 4 * kChunk, threads, [&](int i) {
        double least = 1e300;
        nearest[i] = 0;
        for (int k = 0; k < count; k++) {
            Vector way = all[k] - from[i];
            double squared = dot(way, way);
            if (squared < least) {
                least = squared;
                nearest[i] = k;
            }
        }
    });
}
