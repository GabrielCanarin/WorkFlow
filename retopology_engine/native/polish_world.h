// What an area is laid on: the shape, and its guides as places at even steps.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

#include "refill_mesh.h"
#include "single_points.h"
#include "single_tree.h"

namespace {

// Divided and not multiplied by one over its length: the last digits count.
[[maybe_unused]] inline Vector direct(Vector a) {
    const double size = length(a) + 1e-20;
    return {a.x / size, a.y / size, a.z / size};
}

[[maybe_unused]] inline Vector facingOf(const Places& points, const Quad& quad) {
    return direct(acrossQuad(points, quad));
}

class PolishWorld {
  public:
    // In quads.
    static constexpr double kOntoGuide = 1.5, kOntoShape = 1.2;
    // As a cosine: a wall that turns more from a vertex is not the one it lies on.
    static constexpr double kSameWay = .3;

    struct Guides {
        // Those of one guide follow each other.
        int count;
        const double *places, *ways;
        const int* owners;
    };

    const double quad;
    const SingleTree surface;
    const SinglePoints nearGuides;
    const Places guidePlaces, guideWays;

    PolishWorld(const double* points, const int* triangles, int triangle_count,
                const Guides& guides, double quad)
        : quad(quad),
          surface(vectors(points), triangles, triangle_count),
          nearGuides(vectors(guides.places), guides.count),
          guidePlaces(vectors(guides.places), vectors(guides.places) + guides.count),
          guideWays(vectors(guides.ways), vectors(guides.ways) + guides.count),
          owners_(guides.owners, guides.owners + guides.count) {
        for (int i = 0; i < guides.count; i++) {
            singles_.push_back(single(guidePlaces[i]));
            const int owner = owners_[i];
            if (owner >= (int)stretches_.size()) stretches_.resize(owner + 1);
            Stretch& own = stretches_[owner];
            if (own.begin == own.end) own.begin = i;
            own.end = i + 1;
            if (i == own.begin) continue;
            const double step = length(guidePlaces[i] - guidePlaces[i - 1]);
            own.longest = std::max(own.longest, float(step * 1.0001));
        }
    }

    int guideAt(int place) const { return owners_[place]; }

    // The nearest place of one guide that is not farther than `reach`, or -1.
    int onGuide(int guide, Vector from, double reach, double* away = nullptr) const {
        const Stretch& own = stretches_[guide];
        const Single here = single(from);
        const float step = own.longest * 1.001f + 1e-12f;
        float best = float(reach) * float(reach), bestAway = float(reach);
        int found = -1;
        for (int i = own.begin; i < own.end;) {
            const Single way = singles_[i] - here;
            const float squared = dot(way, way);
            if (found < 0 ? squared <= best : squared < best) {
                best = squared;
                bestAway = std::sqrt(squared);
                found = i++;
                continue;
            }
            // From one that is far off as many are jumped over as cannot be nearer than the best.
            const float spare = (std::sqrt(squared) * .9999f - bestAway * 1.0001f) / step;
            i += spare > 1 ? int(spare) : 1;
        }
        if (away && found >= 0) *away = std::sqrt(best);
        return found;
    }

    // The nearest place of the wall that looks the same way. `last`: the triangle that was found
    // for this vertex before, or -1.
    bool ontoShape(Vector& place, Vector normal, int& last) const {
        const Single here = single(place), facing = single(normal);
        SingleTree::Hit hit = surface.nearest(here, last);
        if (hit.triangle < 0) return false;
        if (surface.looks(hit.triangle, facing) <= kSameWay) {
            const float reach = float(kOntoShape * quad);
            hit = surface.nearestFacing(here, reach * reach, facing, kSameWay);
            if (hit.triangle < 0) return false;
        }
        place = vector(hit.at);
        return true;
    }

  private:
    struct Stretch {
        int begin = 0, end = 0;
        // The longest step from one of its places to the next.
        float longest = 0;
    };

    Numbers owners_;
    std::vector<Single> singles_;
    std::vector<Stretch> stretches_;
};

}  // namespace
