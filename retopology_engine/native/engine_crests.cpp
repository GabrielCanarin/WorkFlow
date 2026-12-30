// The crests of a bend over a surface as chains of points: where it is strongest across the
// direction it bends in. The numbers are those of `services/surface_lines.py`.
#include <memory>
#include <numeric>
#include <vector>

#include "api.h"
#include "link_chains.h"
#include "numpy_sums.h"
#include "ranges.h"

namespace {

constexpr int kStretch = 2000;

// `Real` is the precision of the points, which numpy keeps in what it makes of them.
template <class Real>
struct BentSurface {
    int64_t pointCount, triangleCount, edgeCount;
    const Real *points, *normals;
    const int64_t *triangles, *firstEnds, *secondEnds, *edgesOfTriangles;
    const double* bend;
    const Vector* directions;
};

struct Limits {
    // How strong the bend has to be at a crest and at the clear part of it, how long a crest has to
    // be and which share of it clear.
    double strength, clear, length, clearShare;
};

struct CrestLines {
    std::vector<Vector> places;
    std::vector<int64_t> ends;
};

template <class Real>
class CrestSearch {
  public:
    CrestSearch(const BentSurface<Real>& surface, const Limits& limits, int threads)
        : surface_(surface),
          limits_(limits),
          threads_(threads),
          growth_(surface.pointCount),
          places_(surface.edgeCount),
          strength_(surface.edgeCount),
          crossed_(surface.edgeCount) {}

    // `aside`: a direction that settles where nothing grows, as a share of the most growth.
    std::unique_ptr<CrestLines> found(Vector aside) {
        measureGrowth(aside);
        shareRanges(surface_.edgeCount, kStretch, threads_, [&](int64_t from, int64_t to) {
            for (int64_t edge = from; edge < to; edge++) cross(edge);
        });
        const Chains chains = LinkChains(clearLinks(), surface_.edgeCount).chained();
        auto lines = std::make_unique<CrestLines>();
        for (const int64_t place : chains.places) lines->places.push_back(places_[place]);
        lines->ends = chains.ends;
        return lines;
    }

  private:
    const BentSurface<Real>& surface_;
    const Limits& limits_;
    int threads_;
    // How the bend grows along the direction at each point; for each edge, the place where it stops
    // growing, how strong the bend is there and whether that is a crest.
    std::vector<double> growth_;
    std::vector<Vector> places_;
    std::vector<double> strength_;
    std::vector<char> crossed_;

    // How the bend grows over a triangle.
    Vector slopeOf(int64_t triangle) const {
        const int64_t* corners = surface_.triangles + 3 * triangle;
        const Real* n = surface_.normals + 3 * triangle;
        double sum[3] = {0, 0, 0};
        for (int corner = 0; corner < 3; corner++) {
            const Real* a = surface_.points + 3 * corners[(corner + 2) % 3];
            const Real* b = surface_.points + 3 * corners[(corner + 1) % 3];
            const Real side[3] = {Real(a[0] - b[0]), Real(a[1] - b[1]), Real(a[2] - b[2])};
            for (int k = 0; k < 3; k++) {
                const int next = (k + 1) % 3, last = (k + 2) % 3;
                const Real turned = Real(Real(n[next] * side[last]) - Real(n[last] * side[next]));
                sum[k] += double(turned) * surface_.bend[corners[corner]];
            }
        }
        return {sum[0] / 2, sum[1] / 2, sum[2] / 2};
    }

    void measureGrowth(Vector aside) {
        std::vector<Vector> part(surface_.triangleCount), slope(surface_.pointCount, {0, 0, 0});
        shareRanges(surface_.triangleCount, kStretch, threads_, [&](int64_t from, int64_t to) {
            for (int64_t i = from; i < to; i++) part[i] = slopeOf(i);
        });
        for (int64_t i = 0; i < 3 * surface_.triangleCount; i++)
            slope[surface_.triangles[i]] += part[i / 3];
        double most = 0.0;
        for (const Vector& each : slope)
            for (const double along : {each.x, each.y, each.z})
                most = std::max(most, std::fabs(along));
        const Vector off = most * aside;
        for (int64_t v = 0; v < surface_.pointCount; v++)
            growth_[v] = dot(slope[v] + off, surface_.directions[v]);
    }

    void cross(int64_t edge) {
        const int64_t a = surface_.firstEnds[edge], b = surface_.secondEnds[edge];
        const Real *from = surface_.points + 3 * a, *to = surface_.points + 3 * b;
        const Vector one = surface_.directions[a], other = surface_.directions[b];
        const double way = dot(one, other) < 0 ? -1.0 : 1.0;
        const double here = growth_[a], there = growth_[b] * way;
        const Vector step = {double(Real(to[0] - from[0])), double(Real(to[1] - from[1])),
                             double(Real(to[2] - from[2]))};
        const bool peak = here * dot(step, one) > 0 || -there * dot(step, way * other) > 0;
        const double share = std::fabs(here) / (std::fabs(here) + std::fabs(there) + 1e-30);
        const double bendHere = surface_.bend[a], bendThere = surface_.bend[b];
        strength_[edge] = (1 - share) * bendHere + share * bendThere;
        crossed_[edge] = here * there < 0 && peak && std::min(bendHere, bendThere) > 0 &&
                         strength_[edge] > limits_.strength;
        const Vector start = {double(from[0]), double(from[1]), double(from[2])};
        const Vector end = {double(to[0]), double(to[1]), double(to[2])};
        places_[edge] = (1 - share) * start + share * end;
    }

    // The triangles that a crest goes through, by the two edges it crosses.
    std::vector<int64_t> links() const {
        std::vector<int64_t> found;
        for (int64_t i = 0; i < surface_.triangleCount; i++) {
            const int64_t* edges = surface_.edgesOfTriangles + 3 * i;
            if (crossed_[edges[0]] + crossed_[edges[1]] + crossed_[edges[2]] != 2) continue;
            for (int k = 0; k < 3; k++)
                if (crossed_[edges[k]]) found.push_back(edges[k]);
        }
        return found;
    }

    // The links of the crests that are long and clear enough.
    std::vector<int64_t> clearLinks() const {
        const std::vector<int64_t> all = links();
        std::vector<int64_t> above(surface_.edgeCount), kept;
        std::iota(above.begin(), above.end(), 0);
        const auto top = [&](int64_t edge) {
            while (above[edge] != edge) edge = above[edge] = above[above[edge]];
            return edge;
        };
        for (size_t i = 0; i < all.size(); i += 2) {
            const int64_t one = top(all[i]), other = top(all[i + 1]);
            if (one != other) above[std::max(one, other)] = std::min(one, other);
        }
        std::vector<double> total(surface_.edgeCount, 0.0), clear(surface_.edgeCount, 0.0);
        for (size_t i = 0; i < all.size(); i += 2) {
            const double size = length(places_[all[i]] - places_[all[i + 1]]);
            const int64_t crest = top(all[i]);
            total[crest] += size;
            if ((strength_[all[i]] + strength_[all[i + 1]]) / 2 > limits_.clear)
                clear[crest] += size;
        }
        for (const int64_t edge : all) {
            const int64_t crest = top(edge);
            if (total[crest] >= limits_.length && clear[crest] >= limits_.clearShare * total[crest])
                kept.push_back(edge);
        }
        return kept;
    }
};

}  // namespace

// `single`: points and normals in single precision. `limits`: the numbers of `Limits`. `sizes`: how
// many points and lines. The lines have to be taken, and are gone then.
API void* crests_new(int single, const int64_t* counts, const void* points,
                     const int64_t* triangles, const void* normals, const double* bend,
                     const double* directions, const int64_t* firstEnds, const int64_t* secondEnds,
                     const int64_t* edges, const double* limits, const double* aside, int threads,
                     int64_t* sizes) {
    const Limits limit{limits[0], limits[1], limits[2], limits[3]};
    const auto search = [&](auto real) {
        using Real = decltype(real);
        const BentSurface<Real> surface{counts[0],
                                        counts[1],
                                        counts[2],
                                        static_cast<const Real*>(points),
                                        static_cast<const Real*>(normals),
                                        triangles,
                                        firstEnds,
                                        secondEnds,
                                        edges,
                                        bend,
                                        vectors(directions)};
        return CrestSearch<Real>(surface, limit, threads).found(*vectors(aside)).release();
    };
    CrestLines* lines = nullptr;
    done([&] { lines = single ? search(float()) : search(double()); });
    if (!lines) return nullptr;
    sizes[0] = int64_t(lines->places.size());
    sizes[1] = int64_t(lines->ends.size());
    return lines;
}

API void crests_take(void* made, double* places, int64_t* ends) {
    const std::unique_ptr<CrestLines> lines(static_cast<CrestLines*>(made));
    std::copy(lines->places.begin(), lines->places.end(), vectors(places));
    std::copy(lines->ends.begin(), lines->ends.end(), ends);
}
