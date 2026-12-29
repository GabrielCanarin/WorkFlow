// The searches of the marks: where the patches of a shape lie, which of them nobody sees, and what
// lies in each one.
#include <cmath>
#include <vector>

#include "api.h"
#include "place_cells.h"
#include "triangle_tree.h"

namespace {

// Does the way from a place meet a triangle?
bool meets(const TriangleTree& tree, Vector from, Vector way) {
    if (tree.boxes.empty()) return false;
    const double *start = &from.x, *along = &way.x;
    int waiting[TriangleTree::kDeepest], count = 0;
    waiting[count++] = 0;
    while (count) {
        const int number = waiting[--count];
        const auto& box = tree.boxes[number];
        double enter = 0, leave = 1e300;
        for (int axis = 0; axis < 3; axis++) {
            const double slope = 1 / (along[axis] == 0 ? 1e-300 : along[axis]);
            double one = (box.low[axis] - start[axis]) * slope;
            double other = (box.high[axis] - start[axis]) * slope;
            if (one > other) std::swap(one, other);
            enter = std::max(enter, one);
            leave = std::min(leave, other);
        }
        if (enter > leave) continue;
        if (box.second >= 0) {
            waiting[count++] = number + 1;
            waiting[count++] = box.second;
            continue;
        }
        for (int i = box.begin; i < box.end; i++) {
            const Vector a = tree.first[i] - from, b = tree.second[i] - from;
            const Vector c = tree.third[i] - from, normal = tree.normals[tree.order[i]];
            const double u = dot(way, cross(b, c)), v = dot(way, cross(c, a));
            const double w = dot(way, cross(a, b));
            const bool below = u < 0 || v < 0 || w < 0, above = u > 0 || v > 0 || w > 0;
            if ((below && above) || u + v + w == 0) continue;
            if (dot(normal, a) / dot(normal, way) > 0) return true;
        }
    }
    return false;
}

double squaredBetween(const double* one, const double* other, int wide) {
    double sum = 0;
    for (int k = 0; k < wide; k++) sum += (one[k] - other[k]) * (one[k] - other[k]);
    return sum;
}

std::vector<Vector> firstThree(const double* rows, int count, int wide) {
    std::vector<Vector> places(count);
    for (int i = 0; i < count; i++) places[i] = *vectors(rows + wide * i);
    return places;
}

}  // namespace

// Of the first `most` ways that lead away from the surface at a place, more than `share` meet it
// again.
API void places_hidden(const void* surface, int count, const double* places, const double* normals,
                       double off, int way_count, const double* ways, int most, double share,
                       char* hidden, int threads) {
    constexpr double kAway = .25;
    const auto& tree = *static_cast<const TriangleTree*>(surface);
    shareOut(count, threads, [&](int i) {
        const Vector normal = vectors(normals)[i], from = vectors(places)[i] + off * normal;
        int looked = 0, met = 0;
        for (int k = 0; k < way_count && looked < most; k++) {
            const Vector way = vectors(ways)[k];
            if (dot(way, normal) <= kAway) continue;
            looked++;
            met += meets(tree, from, way);
        }
        hidden[i] = looked && (double)met / looked > share;
    });
}

// From the first place always the one that is farthest from all before, until none is farther than
// `apart`. Returns how many were picked.
API int places_spread_out(int count, int wide, const double* rows, int first, double apart,
                          int* picked) {
    std::vector<double> away(count, INFINITY);
    int found = 0;
    for (int next = first; found < count;) {
        picked[found++] = next;
        for (int i = 0; i < count; i++)
            away[i] = std::min(
                away[i], std::sqrt(squaredBetween(rows + wide * i, rows + wide * next, wide)));
        next = std::max_element(away.begin(), away.end()) - away.begin();
        if (!(away[next] > apart)) break;
    }
    return found;
}

// Which rows lie within reach of each patch, in their order. Only the first three numbers of a row
// are a place. Without `members` it only counts them; `begin` says where those of a patch start.
API void places_within(int patch_count, const double* patches, int count, const double* rows,
                       int wide, double reach, int64_t* begin, int* members, int threads) {
    const PlaceCells cells(firstThree(rows, count, wide), reach);
    std::vector<std::vector<int>> inside(patch_count);
    shareOut(patch_count, threads, [&](int i) {
        const double* patch = patches + wide * i;
        cells.within(*vectors(patch), reach, [&](int k) {
            if (squaredBetween(rows + wide * k, patch, wide) < reach * reach)
                inside[i].push_back(k);
        });
        std::sort(inside[i].begin(), inside[i].end());
    });
    begin[0] = 0;
    for (int i = 0; i < patch_count; i++) begin[i + 1] = begin[i] + inside[i].size();
    if (!members) return;
    for (int i = 0; i < patch_count; i++)
        std::copy(inside[i].begin(), inside[i].end(), members + begin[i]);
}

// For each place of a guide: whether an edge runs on it, and whether one runs beside it.
API void guides_covered(int guide_count, const double* guide_places, const double* guide_ways,
                        int count, const double* edge_places, const double* edge_ways, double quad,
                        char* covered, char* beside, int threads) {
    constexpr double kReach = .85, kOn = .22, kNear = .25, kFar = .75, kAlong = .94;
    const PlaceCells cells(firstThree(edge_places, count, 3), kReach * quad);
    shareOutInChunks(guide_count, 64, threads, [&](int i) {
        const Vector place = vectors(guide_places)[i], way = vectors(guide_ways)[i];
        covered[i] = beside[i] = 0;
        cells.within(place, kReach * quad, [&](int k) {
            if (std::fabs(dot(vectors(edge_ways)[k], way)) <= kAlong) return;
            const Vector step = cells[k] - place;
            covered[i] |= length(step) < kOn * quad;
            const double aside = length(step - dot(step, way) * way);
            beside[i] |= aside > kNear * quad && aside < kFar * quad;
        });
    });
}
