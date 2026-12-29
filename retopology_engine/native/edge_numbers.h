// The edges of triangles with the numbers Blender gives them, and an order of things in memory that
// keeps neighbours beside each other.
#pragma once
#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <numeric>
#include <vector>

#include "single.h"

namespace {

// Blender lists edges by their lower vertex, on as many lists as four threads make for more than a
// few triangles, each in the order of the triangles.
struct EdgeNumbers {
    // Two vertices to an edge, the lower one first.
    std::vector<int> ends;
    // The edge from each corner to the next one.
    std::vector<int> ofCorners;

    int count() const { return int(ends.size() / 2); }

    EdgeNumbers(const int32_t* triangles, int64_t count, int64_t vertices) : ofCorners(3 * count) {
        constexpr int kLists = 4, kFewTriangles = 1000;
        const int lists = count < kFewTriangles ? 1 : kLists;
        struct Known {
            int low, high, next, place;
        };
        std::vector<Known> known;
        known.reserve(3 * count / 2);
        std::vector<int> newest(vertices, -1);
        int sizes[kLists] = {};
        for (int64_t i = 0; i < 3 * count; i++) {
            // Blender begins with the edge from the last corner to the first.
            const int64_t corner = i % 3 ? i - 1 : i + 2;
            const auto [low, high] = std::minmax(triangles[corner], triangles[i]);
            int found = newest[low];
            while (found >= 0 && known[found].high != high) found = known[found].next;
            if (found < 0) {
                found = int(known.size());
                known.push_back({low, high, newest[low], sizes[low % lists]++});
                newest[low] = found;
            }
            ofCorners[corner] = found;
        }
        int starts[kLists] = {};
        std::partial_sum(sizes, sizes + kLists - 1, starts + 1);
        ends.resize(2 * known.size());
        for (Known& edge : known) {
            edge.place += starts[edge.low % lists];
            ends[2 * edge.place] = edge.low;
            ends[2 * edge.place + 1] = edge.high;
        }
        for (int& edge : ofCorners) edge = known[edge].place;
    }
};

// Where each thing goes when they are sorted by their keys.
std::vector<int> placesBy(const std::vector<uint32_t>& keys) {
    std::vector<std::pair<uint32_t, int>> order(keys.size());
    for (size_t i = 0; i < keys.size(); i++) order[i] = {keys[i], int(i)};
    std::sort(order.begin(), order.end());
    std::vector<int> places(keys.size());
    for (size_t i = 0; i < order.size(); i++) places[order[i].second] = int(i);
    return places;
}

// Along a curve through space that turns back and forth (Morton).
std::vector<int> placesInSpace(const Single* points, int64_t count) {
    constexpr int kSteps = 1023;
    Single low = {FLT_MAX, FLT_MAX, FLT_MAX}, high = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (int64_t i = 0; i < count; i++)
        for (int axis = 0; axis < 3; axis++) {
            low[axis] = std::min(low[axis], points[i][axis]);
            high[axis] = std::max(high[axis], points[i][axis]);
        }
    const Single size = high - low;
    const float longest = std::max({size.x, size.y, size.z, FLT_MIN});
    std::vector<uint32_t> keys(count, 0);
    for (int64_t i = 0; i < count; i++)
        for (int axis = 0; axis < 3; axis++) {
            const float along = (points[i][axis] - low[axis]) * (kSteps / longest);
            uint32_t bits = along > 0.f ? uint32_t(along) & kSteps : 0;
            bits = (bits | bits << 16) & 0x030000FF;
            bits = (bits | bits << 8) & 0x0300F00F;
            bits = (bits | bits << 4) & 0x030C30C3;
            bits = (bits | bits << 2) & 0x09249249;
            keys[i] |= bits << axis;
        }
    return placesBy(keys);
}

// By the vertex that comes first in memory.
std::vector<int> placesOfGroups(const std::vector<int>& vertices, const int32_t* groups,
                                int64_t count, int size) {
    std::vector<uint32_t> keys(count, UINT32_MAX);
    for (int64_t i = 0; i < count * size; i++)
        keys[i / size] = std::min(keys[i / size], uint32_t(vertices[groups[i]]));
    return placesBy(keys);
}

}  // namespace
