// The pairs of triangles of one mesh that go through each other and share no vertex. The same
// triangles are asked about again and again, moved a little: the tree stays, its boxes follow.
#pragma once
#include <emmintrin.h>

#include <utility>
#include <vector>

#include "triangle_tree.h"

namespace {

using Pair = std::pair<int, int>;

// Whether the way from `from` to `to` goes through the triangle.
inline bool pierces(Vector from, Vector to, Vector a, Vector b, Vector c) {
    Vector normal = cross(b - a, c - a);
    double before = dot(from - a, normal), after = dot(to - a, normal);
    if ((before > 0 && after > 0) || (before < 0 && after < 0) || before == after) return false;
    Vector at = from + (before / (before - after)) * (to - from);
    return dot(cross(b - a, at - a), normal) >= 0 && dot(cross(c - b, at - b), normal) >= 0 &&
           dot(cross(a - c, at - c), normal) >= 0;
}

inline bool crossing(const Vector* one, const Vector* other) {
    for (int k = 0; k < 3; k++) {
        if (pierces(one[k], one[(k + 1) % 3], other[0], other[1], other[2]) ||
            pierces(other[k], other[(k + 1) % 3], one[0], one[1], one[2]))
            return true;
    }
    return false;
}

inline bool sharesVertex(const int* one, const int* other) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            if (one[i] == other[j]) return true;
    return false;
}

class CrossingPairs {
  public:
    explicit CrossingPairs(std::vector<int> corners) : triangles(std::move(corners)) {}

    const int* operator[](int triangle) const { return &triangles[3 * triangle]; }
    int count() const { return triangles.size() / 3; }

    void moveTo(const Vector* points, int threads) {
        if (tree.boxes.empty()) {
            tree.build(points, count(), triangles.data(), threads);
            for (size_t i = 0; i < tree.boxes.size(); i++)
                if (tree.boxes[i].second < 0) leaves.push_back(i);
        } else {
            for (int i = 0; i < count(); i++) {
                const int* triangle = (*this)[tree.order[i]];
                tree.first[i] = points[triangle[0]];
                tree.second[i] = points[triangle[1]];
                tree.third[i] = points[triangle[2]];
            }
        }
        measure();
    }

    std::vector<Pair> find(int threads, const std::vector<char>* marked = nullptr) const {
        return find(threads, marked, [](int, int) { return true; });
    }

    // Every pair once, the smaller number first, in order. With `marked`, only the pairs with a
    // marked triangle. `counts` says whether a pair is worth the costly look.
    template <class Counts>
    std::vector<Pair> find(int threads, const std::vector<char>* marked, Counts counts) const {
        std::vector<std::vector<Pair>> found((leaves.size() + kLeaves - 1) / kLeaves);
        shareOut(found.size(), threads, [&](int part) {
            size_t end = std::min(leaves.size(), size_t(part + 1) * kLeaves);
            for (size_t i = size_t(part) * kLeaves; i < end; i++)
                fromLeaf(leaves[i], marked, counts, found[part]);
        });
        std::vector<Pair> pairs;
        for (auto& some : found) pairs.insert(pairs.end(), some.begin(), some.end());
        std::sort(pairs.begin(), pairs.end());
        return pairs;
    }

  private:
    static constexpr int kLeaves = 128;

    // The fourth number is only there to be loaded with the others.
    struct Bounds {
        float low[4], high[4];
    };

    std::vector<int> triangles, leaves;
    TriangleTree tree;
    std::vector<Bounds> ofBox, ofTriangle;

    static bool apart(const Bounds& a, const Bounds& b) {
        __m128 above = _mm_cmpgt_ps(_mm_loadu_ps(a.low), _mm_loadu_ps(b.high));
        __m128 below = _mm_cmplt_ps(_mm_loadu_ps(a.high), _mm_loadu_ps(b.low));
        return _mm_movemask_ps(_mm_or_ps(above, below));
    }

    static void widen(Bounds& bounds, const Bounds& other) {
        for (int axis = 0; axis < 3; axis++) {
            bounds.low[axis] = std::min(bounds.low[axis], other.low[axis]);
            bounds.high[axis] = std::max(bounds.high[axis], other.high[axis]);
        }
    }

    void measure() {
        ofTriangle.resize(count());
        for (int i = 0; i < count(); i++) {
            const double *a = &tree.first[i].x, *b = &tree.second[i].x, *c = &tree.third[i].x;
            Bounds& bounds = ofTriangle[i];
            for (int axis = 0; axis < 3; axis++) {
                bounds.low[axis] =
                    TriangleTree::roundedDown(std::min(a[axis], std::min(b[axis], c[axis])));
                bounds.high[axis] =
                    TriangleTree::roundedUp(std::max(a[axis], std::max(b[axis], c[axis])));
            }
            bounds.low[3] = bounds.high[3] = 0;
        }
        ofBox.resize(tree.boxes.size());
        for (int i = (int)tree.boxes.size() - 1; i >= 0; i--) {
            const auto& box = tree.boxes[i];
            if (box.second >= 0) {
                ofBox[i] = ofBox[i + 1];
                widen(ofBox[i], ofBox[box.second]);
            } else {
                ofBox[i] = ofTriangle[box.begin];
                for (int k = box.begin + 1; k < box.end; k++) widen(ofBox[i], ofTriangle[k]);
            }
        }
    }

    template <class Counts>
    void fromLeaf(int leaf, const std::vector<char>* marked, Counts counts,
                  std::vector<Pair>& found) const {
        const auto& own = tree.boxes[leaf];
        auto isMarked = [&](int place) { return !marked || (*marked)[tree.order[place]]; };
        bool any = false;
        for (int i = own.begin; i < own.end; i++) any |= isMarked(i) != 0;
        if (!any) return;
        int waiting[TriangleTree::kDeepest], count = 0;
        waiting[count++] = 0;
        while (count) {
            const int at = waiting[--count];
            const auto& box = tree.boxes[at];
            // Without marks a pair is found from the end that comes first in the tree.
            if (box.end <= own.begin && !marked) continue;
            if (apart(ofBox[at], ofBox[leaf])) continue;
            if (box.second >= 0) {
                waiting[count++] = at + 1;
                waiting[count++] = box.second;
                continue;
            }
            for (int i = own.begin; i < own.end; i++) {
                if (!isMarked(i) || apart(ofBox[at], ofTriangle[i])) continue;
                for (int k = box.begin; k < box.end; k++) {
                    if (k == i || (k < i && isMarked(k)) || apart(ofTriangle[i], ofTriangle[k]))
                        continue;
                    const int one = tree.order[i], other = tree.order[k];
                    if (sharesVertex((*this)[one], (*this)[other]) || !counts(one, other)) continue;
                    Vector a[3] = {tree.first[i], tree.second[i], tree.third[i]};
                    Vector b[3] = {tree.first[k], tree.second[k], tree.third[k]};
                    if (crossing(a, b))
                        found.push_back({std::min(one, other), std::max(one, other)});
                }
            }
        }
    }
};

}  // namespace
