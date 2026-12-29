// A patch of quads laid flat inside a circle, so that another filling of the same outline can be
// lifted from there to where the patch was.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

#include "quad_fillings.h"
#include "vector.h"

namespace {

using Places = std::vector<Vector>;

struct Flat {
    double x, y;
};

// How far a patch is from the best one.
struct PatchShape {
    std::vector<Vector> normals;
    // The sine of its narrowest corner and the mean cosine of all corners.
    double sharpest = 1e300, slant = 0;
    double meanEdge = 0, longestEdge = 0;

    PatchShape(const Places& points, const std::vector<Quad>& quads) {
        for (const Quad& quad : quads) {
            Vector normal =
                unit(cross(points[quad[2]] - points[quad[0]], points[quad[3]] - points[quad[1]]));
            Vector sides[4];
            for (int k = 0; k < 4; k++) {
                sides[k] = points[quad[(k + 1) & 3]] - points[quad[k]];
                double size = std::max(length(sides[k]), 1e-20);
                sides[k] = (1 / size) * sides[k];
                meanEdge += size;
                longestEdge = std::max(longestEdge, size);
            }
            for (int k = 0; k < 4; k++) {
                Vector before = sides[(k + 3) & 3];
                sharpest = std::min(sharpest, dot(cross(before, sides[k]), normal));
                slant += std::fabs(dot(before, sides[k]));
            }
            normals.push_back(normal);
        }
        meanEdge /= 4 * quads.size();
        slant /= 4 * quads.size();
    }
};

using VertexPair = std::pair<int, int>;

[[maybe_unused]] std::vector<VertexPair> edgesOf(const std::vector<Quad>& quads) {
    std::vector<VertexPair> edges;
    for (const Quad& quad : quads) {
        for (int k = 0; k < 4; k++) {
            int one = quad[k], other = quad[(k + 1) & 3];
            edges.push_back({std::min(one, other), std::max(one, other)});
        }
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    return edges;
}

// Solves a small full system in place, without looking for a pivot: the sum of a row is never less
// than what lies beside its diagonal.
[[maybe_unused]] void solveInPlace(std::vector<double>& system, std::vector<Flat>& right) {
    const int count = right.size();
    // Behind its end a row holds nothing but noughts.
    std::vector<int> ends(count, 0);
    for (int i = 0; i < count; i++)
        for (int k = 0; k < count; k++)
            if (system[i * count + k] != 0) ends[i] = k + 1;
    for (int i = 0; i < count; i++) {
        const double *own = &system[i * count], pivot = own[i];
        for (int row = i + 1; row < count; row++) {
            double *other = &system[row * count], factor = other[i] / pivot;
            if (factor == 0) continue;
            for (int k = i; k < ends[i]; k++) other[k] -= factor * own[k];
            ends[row] = std::max(ends[row], ends[i]);
            right[row].x -= factor * right[i].x;
            right[row].y -= factor * right[i].y;
        }
    }
    for (int i = count - 1; i >= 0; i--) {
        for (int k = i + 1; k < ends[i]; k++) {
            right[i].x -= system[i * count + k] * right[k].x;
            right[i].y -= system[i * count + k] * right[k].y;
        }
        right[i].x /= system[i * count + i];
        right[i].y /= system[i * count + i];
    }
}

// Puts every vertex behind the first `around` in the middle of those beside it, which never folds.
[[maybe_unused]] void placeInside(std::vector<Flat>& flat, int around,
                                  const std::vector<Quad>& quads) {
    const int inside = (int)flat.size() - around;
    if (!inside) return;
    std::vector<double> system(inside * inside, 0.);
    std::vector<Flat> right(inside, {0, 0});
    for (auto [low, high] : edgesOf(quads)) {
        const int one = low - around, other = high - around;
        if (one >= 0) system[one * inside + one]++;
        if (other >= 0) system[other * inside + other]++;
        if (one >= 0 && other >= 0) {
            system[one * inside + other] = system[other * inside + one] = -1;
        } else if (other >= 0) {
            right[other].x += flat[low].x;
            right[other].y += flat[low].y;
        } else if (one >= 0) {
            right[one].x += flat[high].x;
            right[one].y += flat[high].y;
        }
    }
    solveInPlace(system, right);
    std::copy(right.begin(), right.end(), flat.begin() + around);
}

// The first `around` points go round a circle, as far apart as they are, the others inside.
[[maybe_unused]] std::vector<Flat> flattened(const Places& points, int around,
                                             const std::vector<Quad>& quads, int count) {
    std::vector<Flat> flat(count, {0, 0});
    std::vector<double> along;
    double sum = 0;
    for (int i = 0; i < around; i++) {
        along.push_back(sum);
        sum += length(points[(i + 1) % around] - points[i]);
    }
    for (int i = 0; i < around; i++) {
        double turn = 2 * kPi * along[i] / std::max(sum, 1e-20);
        flat[i] = {std::cos(turn), std::sin(turn)};
    }
    placeInside(flat, around, quads);
    return flat;
}

// From places in the flat patch to the same places of the real one.
[[maybe_unused]] void lift(const std::vector<Flat>& places, const std::vector<Flat>& flat,
                           const std::vector<Quad>& quads, const Places& points, Places& lifted) {
    struct Half {
        int a, b, c;
        double x, y, inverse[4];
    };
    std::vector<Half> halves;
    for (int half = 0; half < 2; half++) {
        for (const Quad& quad : quads) {
            const int a = quad[0], b = quad[1 + half], c = quad[2 + half];
            double x1 = flat[b].x - flat[a].x, y1 = flat[b].y - flat[a].y;
            double x2 = flat[c].x - flat[a].x, y2 = flat[c].y - flat[a].y;
            double area = x1 * y2 - x2 * y1;
            if (std::fabs(area) > 1e-12)
                halves.push_back({a,
                                  b,
                                  c,
                                  flat[a].x,
                                  flat[a].y,
                                  {y2 / area, -x2 / area, -y1 / area, x1 / area}});
        }
    }
    for (Flat place : places) {
        // The triangle it lies in, or the one it is least outside of.
        double most = -1e300, shares[3] = {1, 0, 0};
        const Half* found = nullptr;
        for (const Half& half : halves) {
            double x = place.x - half.x, y = place.y - half.y;
            double u = half.inverse[0] * x + half.inverse[1] * y;
            double v = half.inverse[2] * x + half.inverse[3] * y;
            double w = 1 - u - v, least = std::min(w, std::min(u, v));
            if (least <= most) continue;
            most = least;
            found = &half;
            shares[0] = w;
            shares[1] = u;
            shares[2] = v;
        }
        // A patch that has shrunk to one place has no triangle.
        if (!found) {
            lifted.push_back(points.front());
            continue;
        }
        double sum = 0;
        for (double& share : shares) {
            share = std::max(share, 0.);
            sum += share;
        }
        lifted.push_back((shares[0] / sum) * points[found->a] +
                         (shares[1] / sum) * points[found->b] +
                         (shares[2] / sum) * points[found->c]);
    }
}

}  // namespace
