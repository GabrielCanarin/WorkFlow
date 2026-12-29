// A triangle mesh whose edges collapse one after the other. What lies around a vertex and around an
// edge is kept in the order Blender's BMesh keeps it, because the sums are made in that order.
#pragma once
#include <vector>

#include "quadric.h"
#include "single.h"

namespace {

class CollapsingMesh {
  public:
    struct Vertex {
        Quadric quadric;
        Single place, normal;
        // One of its edges, or -1.
        int edge = -1;
        bool marked = false, alive = true;
    };
    // The edges around each end in a ring, and one of the corners that run along it, or -1.
    struct Edge {
        int ends[2], next[2] = {-1, -1}, previous[2] = {-1, -1}, corner = -1;
    };
    // The corner of a triangle and the edge from it to the next one: three in a row are a triangle.
    // The corners along one edge are in a ring.
    struct Corner {
        int vertex, edge, next, previous;
    };
    std::vector<Vertex> vertices;
    std::vector<Edge> edges;
    std::vector<Corner> corners;
    std::vector<char> alive;
    int triangleCount;

    CollapsingMesh(int64_t vertexCount, int64_t edgeCount, int64_t triangles)
        : vertices(vertexCount),
          edges(edgeCount),
          corners(3 * triangles),
          alive(triangles, 1),
          triangleCount(int(triangles)),
          marked_(triangles, 0) {}

    static int after(int corner) { return corner % 3 == 2 ? corner - 2 : corner + 1; }
    static int before(int corner) { return corner % 3 == 0 ? corner + 2 : corner - 1; }

    void addEdge(int edge, int one, int other) {
        edges[edge] = {{one, other}};
        joinVertex(edge, one);
        joinVertex(edge, other);
    }

    void addCorner(int corner, int vertex, int edge) {
        corners[corner].vertex = vertex;
        joinEdge(corner, edge);
    }

    int nextAround(int vertex, int edge) const { return edges[edge].next[end(edge, vertex)]; }

    bool ends(int edge, int vertex) const {
        return edges[edge].ends[0] == vertex || edges[edge].ends[1] == vertex;
    }

    bool onBorder(int edge) const {
        const int corner = edges[edge].corner;
        return corner >= 0 && corners[corner].next == corner;
    }
    // One triangle or two.
    bool simple(int edge) const {
        const int corner = edges[edge].corner;
        return corner >= 0 && corners[corners[corner].next].next == corner;
    }

    // Calls `take` with every corner at a vertex.
    template <class Take>
    void eachCorner(int vertex, const Take& take) const {
        int left = cornersAt(vertex);
        if (!left) return;
        int corner = firstCorner(vertex), first = corner, edge = corners[corner].edge;
        while (left) {
            const int now = corner;
            if (--left) {
                corner = nextAlong(corner, vertex);
                if (corner == first) {
                    edge = nextWithCorner(vertex, edge);
                    first = corner = cornerAlong(edge, vertex);
                }
            }
            take(now);
        }
    }

    // Whether the mesh would no longer be a surface without this edge.
    bool tangles(int edge) {
        const int one = edges[edge].ends[0], other = edges[edge].ends[1];
        for (const int vertex : {one, other}) {
            int around = edge;
            do {
                if (!simple(around)) return true;
                mark(around, false);
            } while ((around = nextAround(vertex, around)) != edge);
        }
        int around = edge;
        do mark(around, true);
        while ((around = nextAround(one, around)) != edge);
        const int corner = edges[edge].corner;
        for (const int triangle : {corner / 3, corners[corner].next / 3}) {
            marked_[triangle] = 0;
            for (int i = 0; i < 3; i++) vertices[corners[3 * triangle + i].vertex].marked = false;
        }
        do {
            for (const int vertex : edges[around].ends)
                if (vertices[vertex].marked) return true;
            const int along = edges[around].corner;
            if (along >= 0 && (marked_[along / 3] || marked_[corners[along].next / 3])) return true;
        } while ((around = nextAround(other, around)) != edge);
        return false;
    }

    // Whether a triangle would turn over with both ends of the edge at `place`.
    bool flips(int edge, Single place) const {
        constexpr float kLeast = 0.01f;
        bool found = false;
        for (const int vertex : edges[edge].ends)
            eachCorner(vertex, [&](int corner) {
                const int last = before(corner);
                if (found || corners[corner].edge == edge || corners[last].edge == edge) return;
                const Single a = vertices[corners[last].vertex].place;
                const Single side = a - vertices[corners[after(corner)].vertex].place;
                const Single was = cross(side, a - vertices[vertex].place);
                const Single is = cross(side, a - place);
                found = dot(was, is) <= (dot(was, was) + dot(is, is)) * kLeast;
            });
        return found;
    }

    void removeEdge(int edge) {
        while (edges[edge].corner >= 0) removeTriangle(edges[edge].corner / 3);
        for (const int vertex : edges[edge].ends) leaveVertex(edge, vertex);
    }

    // All that hangs on `gone` goes to `kept`.
    void mergeVertices(int kept, int gone) {
        for (int edge; (edge = vertices[gone].edge) >= 0;) {
            if (const int first = edges[edge].corner; first >= 0) {
                int corner = first;
                do {
                    int& here = corners[corner].vertex;
                    int& there = corners[after(corner)].vertex;
                    if (here == gone)
                        here = kept;
                    else if (there == gone)
                        there = kept;
                } while ((corner = corners[corner].next) != first);
            }
            leaveVertex(edge, gone);
            edges[edge].ends[edges[edge].ends[0] == gone ? 0 : 1] = kept;
            joinVertex(edge, kept);
        }
        vertices[gone].alive = false;
    }

    void mergeEdges(int kept, int gone) {
        while (edges[gone].corner >= 0) {
            const int corner = edges[gone].corner;
            leaveEdge(corner, gone);
            joinEdge(corner, kept);
        }
        removeEdge(gone);
    }

  private:
    std::vector<char> marked_;

    int end(int edge, int vertex) const { return vertex == edges[edge].ends[1]; }

    void joinVertex(int edge, int vertex) {
        const int side = end(edge, vertex);
        const int first = vertices[vertex].edge;
        if (first < 0) {
            vertices[vertex].edge = edges[edge].next[side] = edges[edge].previous[side] = edge;
            return;
        }
        const int firstSide = end(first, vertex), last = edges[first].previous[firstSide];
        edges[edge].next[side] = first;
        edges[edge].previous[side] = last;
        edges[first].previous[firstSide] = edge;
        edges[last].next[end(last, vertex)] = edge;
    }

    void leaveVertex(int edge, int vertex) {
        const int side = end(edge, vertex);
        const int next = edges[edge].next[side], previous = edges[edge].previous[side];
        if (previous >= 0) edges[previous].next[end(previous, vertex)] = next;
        if (next >= 0) edges[next].previous[end(next, vertex)] = previous;
        if (vertices[vertex].edge == edge) vertices[vertex].edge = edge != next ? next : -1;
        edges[edge].next[side] = edges[edge].previous[side] = -1;
    }

    void joinEdge(int corner, int edge) {
        const int last = edges[edge].corner;
        Corner& joined = corners[corner];
        if (last < 0) {
            joined.next = joined.previous = corner;
        } else {
            joined.previous = last;
            joined.next = corners[last].next;
            corners[joined.next].previous = corner;
            corners[last].next = corner;
        }
        edges[edge].corner = corner;
        joined.edge = edge;
    }

    void leaveEdge(int corner, int edge) {
        Corner& left = corners[corner];
        if (edges[edge].corner == corner) edges[edge].corner = left.next != corner ? left.next : -1;
        corners[left.next].previous = left.previous;
        corners[left.previous].next = left.next;
        left.next = left.previous = left.edge = -1;
    }

    void removeTriangle(int triangle) {
        for (int corner = 3 * triangle; corner < 3 * triangle + 3; corner++)
            leaveEdge(corner, corners[corner].edge);
        alive[triangle] = 0;
        triangleCount--;
    }

    void mark(int edge, bool on) {
        for (const int vertex : edges[edge].ends) vertices[vertex].marked = on;
        if (const int corner = edges[edge].corner; corner >= 0)
            marked_[corner / 3] = marked_[corners[corner].next / 3] = on;
    }

    // The next corner of the same ring that is at the vertex.
    int nextAlong(int corner, int vertex) const {
        int next = corners[corner].next;
        while (next != corner && corners[next].vertex != vertex) next = corners[next].next;
        return next;
    }

    // A corner along the edge that is at the vertex, or -1.
    int cornerAlong(int edge, int vertex) const {
        const int first = edges[edge].corner;
        if (first < 0) return -1;
        if (corners[first].vertex == vertex) return first;
        const int found = nextAlong(first, vertex);
        return found == first ? -1 : found;
    }

    int nextWithCorner(int vertex, int edge) const {
        int next = nextAround(vertex, edge);
        while (next != edge && cornerAlong(next, vertex) < 0) next = nextAround(vertex, next);
        return next;
    }

    int cornersAt(int vertex) const {
        const int start = vertices[vertex].edge;
        int count = 0, edge = start;
        if (start < 0) return 0;
        do {
            const int first = edges[edge].corner;
            int corner = first;
            if (first >= 0) do
                    count += corners[corner].vertex == vertex;
                while ((corner = corners[corner].next) != first);
        } while ((edge = nextAround(vertex, edge)) != start);
        return count;
    }

    int firstCorner(int vertex) const {
        int edge = vertices[vertex].edge;
        while (edges[edge].corner < 0) edge = nextAround(vertex, edge);
        const int corner = edges[edge].corner;
        return corners[corner].vertex == vertex ? corner : after(corner);
    }
};

}  // namespace
