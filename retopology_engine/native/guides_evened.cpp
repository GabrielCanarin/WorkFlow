// Values over a mesh evened round after round: every point goes halfway to the mean of the ones
// beside it. The sums run in the order of numpy.bincount, so the digits do not depend on the
// number of threads.
#include <algorithm>
#include <cstddef>
#include <vector>

#include "api.h"
#include "parallel.h"

namespace {

constexpr int kPiece = 4096;
constexpr int kWorthThreads = 20000;

// For every point the ones beside it over some of the edges, in the order of the edges.
struct Beside {
    std::vector<int> first, others;

    // side: which end of an edge (0 or 1) is the point itself.
    Beside(int points, int edges, const int* ends, int side) : first(points + 1, 0), others(edges) {
        for (int edge = 0; edge < edges; edge++) first[ends[2 * edge + side] + 1]++;
        for (int point = 0; point < points; point++) first[point + 1] += first[point];
        std::vector<int> next = first;
        for (int edge = 0; edge < edges; edge++)
            others[next[ends[2 * edge + side]]++] = ends[2 * edge + 1 - side];
    }

    int count(int point) const { return first[point + 1] - first[point]; }

    double sum(int point, const double* values, int width, int column) const {
        double total = 0;
        for (int at = first[point]; at < first[point + 1]; at++)
            total += values[static_cast<size_t>(others[at]) * width + column];
        return total;
    }
};

}  // namespace

// ends: every edge once, the smaller number first, in order. values: `width` of them at each point.
API void guides_evened(int points, int width, double* values, int edges, const int* ends,
                       int rounds, int threads) {
    const Beside larger(points, edges, ends, 0), smaller(points, edges, ends, 1);
    const size_t size = static_cast<size_t>(points) * width;
    std::vector<double> spare(values, values + size);
    double *from = values, *to = spare.data();
    const int pieces = (points + kPiece - 1) / kPiece;
    for (int round = 0; round < rounds; round++) {
        shareOut(pieces, points < kWorthThreads ? 1 : threads, [&](int piece) {
            const int end = std::min(points, (piece + 1) * kPiece);
            for (int point = piece * kPiece; point < end; point++) {
                const double beside = std::max(1, larger.count(point) + smaller.count(point));
                for (int column = 0; column < width; column++) {
                    const size_t at = static_cast<size_t>(point) * width + column;
                    const double total = larger.sum(point, from, width, column) +
                                         smaller.sum(point, from, width, column);
                    to[at] = .5 * from[at] + .5 * total / beside;
                }
            }
        });
        std::swap(from, to);
    }
    if (from != values) std::copy(from, from + size, values);
}
