// Fewer triangles by collapsing edges, cheapest first: what Blender's Decimate modifier does, on
// compact arrays. After bmesh_decimate_collapse.cc of Blender (SPDX-FileCopyrightText: 2023 Blender
// Authors, SPDX-License-Identifier: GPL-2.0-or-later). Every list and every sum keeps its order, so
// points and triangles come out the same, bit for bit.
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>

#include "api.h"
#include "collapsing_mesh.h"
#include "edge_heap.h"
#include "edge_numbers.h"
#include "ranges.h"

namespace {

// Each number divided by the length; `normalized` multiplies, which rounds another way.
Single dividedByLength(Single a) {
    constexpr float kShortest = 1.0e-35f;
    const float squared = dot(a, a);
    if (!(squared > kShortest)) return {0.0f, 0.0f, 0.0f};
    const float size = std::sqrt(squared);
    return {a.x / size, a.y / size, a.z / size};
}

// Blender's quick arc cosine.
float angleOf(float cosine) {
    const float size = std::fabs(cosine), near = size < 1.0f ? 1.0f - (1.0f - size) : 1.0f;
    const float angle =
        std::sqrt(1.0f - near) *
        (1.5707963267f + near * (-0.213300989f + near * (0.077980478f + near * -0.02164095f)));
    return cosine < 0.0f ? float(3.141592653589793238462643383279502884) - angle : angle;
}

Quadric planeThrough(const double* normal, Single place) {
    double plane[4] = {normal[0], normal[1], normal[2], 0};
    plane[3] =
        -(plane[0] * double(place.x) + plane[1] * double(place.y) + plane[2] * double(place.z));
    return Quadric::of(plane);
}

class Decimation {
  public:
    Decimation(Single* points, int64_t pointCount, int32_t* triangles, int64_t triangleCount,
               int threads)
        : points_(points),
          triangles_(triangles),
          pointCount_(pointCount),
          triangleCount_(triangleCount),
          threads_(threads),
          numbers_(triangles, triangleCount, pointCount),
          vertexAt_(placesInSpace(points, pointCount)),
          edgeAt_(numbers_.count()),
          triangleAt_(triangleCount),
          mesh_(pointCount, numbers_.count(), triangleCount),
          heap_(numbers_.count()) {
        shareRanges(2, 1, threads_, [&](int64_t which, int64_t) {
            if (which)
                triangleAt_ = placesOfGroups(vertexAt_, triangles, triangleCount, 3);
            else
                edgeAt_ = placesOfGroups(vertexAt_, numbers_.ends.data(), numbers_.count(), 2);
        });
        for (int64_t i = 0; i < pointCount; i++) vertex(int(i)).place = points[i];
        makeNormals();
        connect();
        measureTriangles();
        measureBorders();
        priceAll();
    }

    void run(float share) {
        const int goal = int(float(mesh_.triangleCount) * share);
        while (mesh_.triangleCount > goal && !heap_.empty() && heap_.least() != FLT_MAX) {
            const int edge = heap_.pop();
            if (!collapses(edge)) heap_.set(edge, FLT_MAX);
        }
    }

    // What is left, in the order it was given.
    void write(int64_t* sizes) {
        std::vector<int> number(pointCount_);
        int64_t points = 0, triangles = 0;
        for (int64_t i = 0; i < pointCount_; i++) {
            if (!vertex(int(i)).alive) continue;
            number[vertexAt_[i]] = int(points);
            points_[points++] = vertex(int(i)).place;
        }
        for (int64_t i = 0; i < triangleCount_; i++) {
            if (!mesh_.alive[triangleAt_[i]]) continue;
            for (int k = 0; k < 3; k++)
                triangles_[3 * triangles + k] =
                    number[mesh_.corners[3 * triangleAt_[i] + k].vertex];
            triangles++;
        }
        sizes[0] = points;
        sizes[1] = triangles;
    }

  private:
    using Vertex = CollapsingMesh::Vertex;
    static constexpr int64_t kStretch = 20000;
    Single* points_;
    int32_t* triangles_;
    int64_t pointCount_, triangleCount_;
    int threads_;
    // Where the things given lie in the mesh.
    EdgeNumbers numbers_;
    std::vector<int> vertexAt_, edgeAt_, triangleAt_;
    CollapsingMesh mesh_;
    EdgeHeap heap_;

    Vertex& vertex(int given) { return mesh_.vertices[vertexAt_[given]]; }

    // `make(i)` for so many things on all threads, and then `take(i, made)` in their order.
    template <class Made, class Make, class Take>
    void inOrder(int64_t count, const Make& make, const Take& take) const {
        std::vector<Made> made(count);
        shareRanges(count, kStretch, threads_, [&](int64_t from, int64_t to) {
            for (int64_t i = from; i < to; i++) made[i] = make(i);
        });
        for (int64_t i = 0; i < count; i++) take(i, made[i]);
    }

    void makeNormals() {
        std::vector<char> used(pointCount_, 0);
        inOrder<std::array<Single, 3>>(
            triangleCount_,
            [&](int64_t i) {
                const int32_t* corner = triangles_ + 3 * i;
                const Single at[3] = {points_[corner[0]], points_[corner[1]], points_[corner[2]]};
                const Single normal = polygonNormal(at);
                std::array<Single, 3> shares;
                for (int k = 0; k < 3; k++) {
                    const Single before = dividedByLength(at[(k + 2) % 3] - at[k]);
                    const Single after = dividedByLength(at[(k + 1) % 3] - at[k]);
                    shares[k] = normal * angleOf(dot(before, after));
                }
                return shares;
            },
            [&](int64_t i, const std::array<Single, 3>& shares) {
                for (int k = 0; k < 3; k++) {
                    const int corner = triangles_[3 * i + k];
                    Single& sum = vertex(corner).normal;
                    sum = sum + shares[k];
                    used[corner] = 1;
                }
            });
        for (int64_t i = 0; i < pointCount_; i++) {
            Vertex& at = vertex(int(i));
            at.normal = dividedByLength(used[i] ? at.normal : at.place);
        }
    }

    static Single polygonNormal(const Single* at) {
        Single sum = {0.0f, 0.0f, 0.0f};
        for (int k = 0; k < 3; k++) {
            const Single &a = at[(k + 2) % 3], &b = at[k];
            sum = sum + Single{(a.y - b.y) * (a.z + b.z), (a.z - b.z) * (a.x + b.x),
                               (a.x - b.x) * (a.y + b.y)};
        }
        const Single normal = normalized(sum);
        const bool none = normal.x == 0.0f && normal.y == 0.0f && normal.z == 0.0f;
        return none ? Single{0.0f, 0.0f, 1.0f} : normal;
    }

    void connect() {
        for (int edge = 0; edge < numbers_.count(); edge++)
            mesh_.addEdge(edgeAt_[edge], vertexAt_[numbers_.ends[2 * edge]],
                          vertexAt_[numbers_.ends[2 * edge + 1]]);
        for (int64_t i = 0; i < 3 * triangleCount_; i++)
            mesh_.addCorner(3 * triangleAt_[i / 3] + int(i % 3), vertexAt_[triangles_[i]],
                            edgeAt_[numbers_.ofCorners[i]]);
    }

    // The place of a corner of a triangle of the mesh, as it was given.
    Single place(int corner) const { return mesh_.vertices[mesh_.corners[corner].vertex].place; }

    Single normalOf(int triangle) const {
        const Single a = place(3 * triangle), b = place(3 * triangle + 1);
        return normalized(cross(a - b, b - place(3 * triangle + 2)));
    }

    void measureTriangles() {
        inOrder<Quadric>(
            triangleCount_,
            [&](int64_t i) {
                const int first = 3 * triangleAt_[i];
                const Single normal = normalOf(first / 3);
                const Single middle =
                    ((place(first) + place(first + 1)) + place(first + 2)) * (1.0f / 3.0f);
                const double way[3] = {normal.x, normal.y, normal.z};
                return planeThrough(way, middle);
            },
            [&](int64_t i, const Quadric& plane) {
                for (int k = 0; k < 3; k++)
                    mesh_.vertices[mesh_.corners[3 * triangleAt_[i] + k].vertex].quadric.add(plane);
            });
    }

    // A wall on every open edge keeps the border where it is.
    void measureBorders() {
        constexpr double kWeight = 100.0;
        for (const int edge : edgeAt_) {
            if (!mesh_.onBorder(edge)) continue;
            Vertex& one = mesh_.vertices[mesh_.edges[edge].ends[0]];
            Vertex& other = mesh_.vertices[mesh_.edges[edge].ends[1]];
            const Single wall =
                cross(other.place - one.place, normalOf(mesh_.edges[edge].corner / 3));
            double way[3] = {wall.x, wall.y, wall.z};
            const double squared = way[0] * way[0] + way[1] * way[1] + way[2] * way[2];
            const double size = std::sqrt(squared);
            if (!(squared > 1.0e-35) || !(size > double(FLT_EPSILON))) continue;
            for (double& each : way) each *= 1.0 / size;
            Quadric plane = planeThrough(way, (one.place + other.place) * 0.5f);
            plane.multiply(kWeight);
            one.quadric.add(plane);
            other.quadric.add(plane);
        }
    }

    // Where the two ends of an edge would meet.
    void meeting(int edge, double* place) const {
        const Vertex& one = mesh_.vertices[mesh_.edges[edge].ends[0]];
        const Vertex& other = mesh_.vertices[mesh_.edges[edge].ends[1]];
        Quadric sum = one.quadric;
        sum.add(other.quadric);
        if (sum.lowest(place)) return;
        for (int axis = 0; axis < 3; axis++)
            place[axis] = 0.5 * (double(one.place[axis]) + double(other.place[axis]));
    }

    void priceAll() {
        inOrder<float>(
            int64_t(edgeAt_.size()),
            [&](int64_t i) { return mesh_.simple(edgeAt_[i]) ? costOf(edgeAt_[i]) : 0; },
            [&](int64_t i, float cost) {
                if (mesh_.simple(edgeAt_[i])) heap_.set(edgeAt_[i], cost);
            });
    }

    void price(int edge) {
        if (mesh_.simple(edge))
            heap_.set(edge, costOf(edge));
        else
            heap_.remove(edge);
    }

    float costOf(int edge) const {
        constexpr float kNothing = 1e-12f;
        double place[3];
        meeting(edge, place);
        const Vertex& one = mesh_.vertices[mesh_.edges[edge].ends[0]];
        const Vertex& other = mesh_.vertices[mesh_.edges[edge].ends[1]];
        const float cost = std::fabs(float(one.quadric.at(place) + other.quadric.at(place)));
        if (!(cost < kNothing)) return cost;
        // On a flat place the longest edge between vertices that face alike stays the longest.
        const Single off = other.place - one.place;
        const float squared = std::min(-dot(off, off), -FLT_EPSILON);
        return std::fabs(dot(one.normal, other.normal)) / squared - cost;
    }

    bool collapses(int edge) {
        if (mesh_.tangles(edge)) return false;
        double meet[3];
        meeting(edge, meet);
        const Single place = single(meet);
        return !mesh_.flips(edge, place) && collapse(edge, place);
    }

    bool collapse(int edge, Single place) {
        const int kept = mesh_.edges[edge].ends[0], gone = mesh_.edges[edge].ends[1];
        // The two other edges of each triangle become one.
        int staying[2] = {-1, -1}, leaving[2] = {-1, -1}, sides = 0;
        const int first = mesh_.edges[edge].corner;
        for (int corner = first; !sides || corner != first; corner = mesh_.corners[corner].next) {
            const int before = mesh_.corners[CollapsingMesh::before(corner)].edge;
            const int after = mesh_.corners[CollapsingMesh::after(corner)].edge;
            const bool beforeLeaves = mesh_.ends(before, gone);
            leaving[sides] = beforeLeaves ? before : after;
            staying[sides++] = beforeLeaves ? after : before;
        }
        if (sides == 2 && (leaving[0] == leaving[1] || leaving[0] == staying[1] ||
                           staying[0] == leaving[1] || staying[0] == staying[1]))
            return false;
        mixNormals(kept, gone, place);
        mesh_.removeEdge(edge);
        mesh_.mergeVertices(kept, gone);
        for (int i = 0; i < sides; i++) mesh_.mergeEdges(staying[i], leaving[i]);
        mesh_.vertices[kept].place = place;
        for (int i = 0; i < sides; i++) heap_.remove(leaving[i]);
        mesh_.vertices[kept].quadric.add(mesh_.vertices[gone].quadric);
        priceAround(kept);
        return true;
    }

    void mixNormals(int kept, int gone, Single place) {
        Vertex &one = mesh_.vertices[kept], &other = mesh_.vertices[gone];
        const Single along = other.place - one.place;
        float share = 0.5f;
        if (!(std::fabs(along.x) <= FLT_EPSILON && std::fabs(along.y) <= FLT_EPSILON &&
              std::fabs(along.z) <= FLT_EPSILON)) {
            const float squared = dot(along, along);
            share = squared > 0.0f ? dot(along, place - one.place) / squared : 0.0f;
        }
        one.normal = normalized(one.normal * (1.0f - share) + other.normal * share);
    }

    // The edges at the vertex and those across from it. What one across costs is known still,
    // unless it could not collapse before.
    void priceAround(int kept) {
        const int first = mesh_.vertices[kept].edge;
        int edge = first;
        if (first >= 0) do
                price(edge);
            while ((edge = mesh_.nextAround(kept, edge)) != first);
        mesh_.eachCorner(kept, [&](int corner) {
            const int before = mesh_.corners[CollapsingMesh::before(corner)].edge;
            const int after = mesh_.corners[CollapsingMesh::after(corner)].edge;
            const int across = mesh_.ends(before, mesh_.corners[corner].vertex) ? after : before;
            if (!heap_.knows(across) || !mesh_.simple(across)) price(across);
        });
    }
};

}  // namespace

// The triangles brought down to a share of them, in place. `sizes`: how many points and triangles
// are left.
API int decimated(float* points, int64_t pointCount, int32_t* triangles, int64_t count, float share,
                  int64_t* sizes, int threads) {
    constexpr int64_t kFewest = 3;
    sizes[0] = pointCount;
    sizes[1] = count;
    if (share == 1.0f || count <= kFewest) return true;
    return done([&] {
        Decimation decimation(singles(points), pointCount, triangles, count, threads);
        decimation.run(share);
        decimation.write(sizes);
    });
}
