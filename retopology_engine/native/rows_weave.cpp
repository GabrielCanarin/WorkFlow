// The quads round irregular vertices woven again, and the longest row of a mesh.
#include <memory>

#include "api.h"
#include "made_mesh.h"
#include "quad_cloth.h"

API void* weave_shape_new(const double* points, int count, const int* triangles) {
    auto* shape = new WideTree;
    shape->build(vectors(points), count, triangles);
    return shape;
}

API void weave_shape_free(void* shape) {
    delete static_cast<WideTree*>(shape);
}

API void* woven_mesh(const void* shape, int count, const double* points, int quadCount,
                     const int* quads, const char* barred, int largest) {
    Cloth cloth(*static_cast<const WideTree*>(shape), count, points, quadCount, quads, barred,
                largest);
    cloth.reweave();
    auto made = std::make_unique<MadeMesh>();
    made->points = cloth.points;
    for (size_t i = 0; i < cloth.quads.size(); i++)
        if (cloth.alive[i])
            made->quads.insert(made->quads.end(), cloth.quads[i].begin(), cloth.quads[i].end());
    return made.release();
}

// How many edges the longest row of quads crosses.
API int longest_row(int count, const int* quads) {
    const int sides = 4 * count;
    std::vector<std::pair<long long, int>> named(sides);
    for (int i = 0; i < sides; i++) {
        long long one = quads[i], other = quads[(i & ~3) | ((i + 1) & 3)];
        named[i] = {(std::min(one, other) << 32) | std::max(one, other), i};
    }
    std::sort(named.begin(), named.end());
    Numbers edge(sides);
    int edges = 0;
    for (int i = 0; i < sides; i++) {
        if (i && named[i].first != named[i - 1].first) edges++;
        edge[named[i].second] = edges;
    }
    edges++;
    Numbers above(edges), size(edges, 0);
    std::iota(above.begin(), above.end(), 0);
    auto rowOf = [&](int i) {
        while (above[i] != i) i = above[i] = above[above[i]];
        return i;
    };
    for (int i = 0; i < count; i++) {
        for (int k = 0; k < 2; k++) {
            int one = rowOf(edge[4 * i + k]), other = rowOf(edge[4 * i + k + 2]);
            if (one != other) above[std::max(one, other)] = std::min(one, other);
        }
    }
    int longest = 0;
    for (int i = 0; i < edges; i++) longest = std::max(longest, ++size[rowOf(i)]);
    return longest;
}
