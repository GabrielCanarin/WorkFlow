// The two long sums of `services/surface_relief.py`: the way every triangle faces once the relief
// is gone, and the points laid on those ways. Every sum has the order and the precision of numpy's.
#include <vector>

#include "api.h"
#include "near_pairs.h"
#include "numpy_sums.h"

namespace {

// The sum of normals with the weights of their distance and area and, but for the first round, of
// how little they turn away from the calm way found before.
class CalmNormals {
  public:
    // `most`: the pairs allowed for each triangle.
    CalmNormals(const NearCells& cells, std::vector<Four> middles, std::vector<Four> normals,
                const Nearness& nearness, float corner, int threads)
        : normals_(std::move(normals)),
          corner_(corner),
          threads_(threads),
          blocks_((normals_.size() + PairBlock::kSize - 1) / PairBlock::kSize),
          calm_(normals_.size()),
          found_(normals_.size()) {
        shareRanges(int64_t(blocks_.size()), 1, threads_, [&](int64_t block, int64_t) {
            blocks_[block].fill(cells, middles, normals_, nearness, int(block) * PairBlock::kSize);
        });
    }

    const std::vector<Vector>& run(int rounds) {
        constexpr int kBlocks = 4;
        for (int round = 0; round <= rounds; round++) {
            shareRanges(int64_t(blocks_.size()), kBlocks, threads_, [&](int64_t from, int64_t to) {
                for (int64_t block = from; block < to; block++) ease(int(block), round == 0);
            });
            for (size_t i = 0; i < calm_.size(); i++)
                calm_[i] = {float(found_[i].x), float(found_[i].y), float(found_[i].z), 0.0f};
        }
        return found_;
    }

  private:
    // The area of each triangle beside its normal.
    std::vector<Four> normals_;
    float corner_;
    int threads_;
    std::vector<PairBlock> blocks_;
    std::vector<Four> calm_;
    std::vector<Vector> found_;

    void ease(int number, bool first) {
        const PairBlock& block = blocks_[number];
        const int begin = number * PairBlock::kSize;
        const int count = std::min(PairBlock::kSize, int(normals_.size()) - begin);
        for (int i = 0; i < count; i++) {
            Vector sides[2];
            for (int side = 0; side < 2; side++) {
                const int from = block.ends[2 * i + side], to = block.ends[2 * i + side + 1];
                sides[side] = pulled(block.others.data() + from, block.weights.data() + from,
                                     to - from, calm_[begin + i], first);
            }
            const Four& own = normals_[begin + i];
            const Vector weighted = {double(own.more * own.x), double(own.more * own.y),
                                     double(own.more * own.z)};
            found_[begin + i] = normalized((weighted + sides[0]) + sides[1]);
        }
    }

    WITH_AVX2 Vector pulled(const int* others, const float* weights, int count, const Four& here,
                            bool first) const {
        constexpr int kLanes = 128;
        typedef double Lanes __attribute__((vector_size(32)));
        const float *normals = &normals_[0].x, *calm = &calm_[0].x;
        float share[kLanes], part[3][kLanes];
        Lanes sum = {0, 0, 0, 0};
        for (int from = 0; from < count; from += kLanes) {
            const int lanes = std::min(kLanes, count - from);
            const int* other = others + from;
            const float* weight = weights + from;
            if (first) std::copy(weight, weight + lanes, share);
            for (int k = 0; k < lanes && !first; k++) {
                const float* way = calm + 4 * other[k];
                const float x = way[0] - here.x, y = way[1] - here.y, z = way[2] - here.z;
                share[k] = weight[k] * exponential(-((x * x + y * y) + z * z) / corner_);
            }
            for (int k = 0; k < lanes; k++) {
                const float* normal = normals + 4 * other[k];
                const float much = share[k] * normal[3];
                for (int axis = 0; axis < 3; axis++) part[axis][k] = much * normal[axis];
            }
            for (int k = 0; k < lanes; k++) sum += Lanes{part[0][k], part[1][k], part[2][k], 0};
        }
        return {sum[0], sum[1], sum[2]};
    }
};

// The sides of triangles that start and that end at each point, in the order of the rows of numpy:
// all first sides, all second ones, all third ones.
struct SidesOfPoints {
    std::vector<int> first, others, rows;

    SidesOfPoints(int64_t points, int64_t count, const int64_t* triangles, bool ending)
        : first(points + 1, 0), others(3 * count), rows(3 * count) {
        for (int64_t i = 0; i < 3 * count; i++) first[triangles[i] + 1]++;
        for (int64_t v = 0; v < points; v++) first[v + 1] += first[v];
        std::vector<int> next(first.begin(), first.end() - 1);
        for (int corner = 0; corner < 3; corner++)
            for (int64_t i = 0; i < count; i++) {
                const int64_t from = triangles[3 * i + corner];
                const int64_t to = triangles[3 * i + (corner + 1) % 3];
                const int at = next[ending ? to : from]++;
                others[at] = int(ending ? from : to);
                rows[at] = int(corner * count + i);
            }
    }

    int count(int64_t point) const { return first[point + 1] - first[point]; }

    template <class Value>
    Vector sum(int64_t point, const Value& value) const {
        Vector total = {0, 0, 0};
        for (int i = first[point]; i < first[point + 1]; i++) total += value(i);
        return total;
    }
};

// The points whose triangles have the sides asked for, as near as they can: conjugate gradients.
class LaidPoints {
  public:
    // `hold`: how hard each point is held where it is.
    LaidPoints(int64_t points, int64_t count, const int64_t* triangles, double hold, int threads)
        : starting_(points, count, triangles, false),
          ending_(points, count, triangles, true),
          threads_(threads),
          full_(points),
          left_(points),
          eased_(points),
          way_(points),
          pushed_(points),
          products_(3 * points) {
        for (int64_t v = 0; v < points; v++)
            full_[v] = double(starting_.count(v) + ending_.count(v)) + hold;
    }

    // `held`: the places times `hold`. It stops once what is left falls to a share of `enough`.
    void run(const Vector* sides, const Vector* held, int steps, double enough, Vector* placed) {
        push(placed);
        forEach([&](int64_t v) {
            const Vector in = ending_.sum(v, [&](int i) { return sides[ending_.rows[i]]; });
            const Vector out = starting_.sum(v, [&](int i) { return sides[starting_.rows[i]]; });
            left_[v] = ((in - out) + held[v]) - pushed_[v];
            way_[v] = lessened(left_[v], full_[v]);
        });
        double size = product(left_, way_);
        const double last = enough * size;
        for (int step = 0; step < steps && !(size <= last); step++) {
            push(way_.data());
            const double amount = size / product(way_, pushed_);
            forEach([&](int64_t v) {
                placed[v] = placed[v] + amount * way_[v];
                left_[v] = left_[v] - amount * pushed_[v];
                eased_[v] = lessened(left_[v], full_[v]);
            });
            const double next = product(left_, eased_), share = next / size;
            forEach([&](int64_t v) { way_[v] = eased_[v] + share * way_[v]; });
            size = next;
        }
    }

  private:
    static constexpr int kStretch = 4096;
    SidesOfPoints starting_, ending_;
    int threads_;
    // `full_`: all that pulls at each point.
    std::vector<double> full_;
    std::vector<Vector> left_, eased_, way_, pushed_;
    std::vector<double> products_;

    static Vector lessened(Vector a, double by) { return {a.x / by, a.y / by, a.z / by}; }

    template <class Work>
    void forEach(const Work& work) const {
        shareRanges(int64_t(full_.size()), kStretch, threads_, [&](int64_t from, int64_t to) {
            for (int64_t v = from; v < to; v++) work(v);
        });
    }

    void push(const Vector* places) {
        forEach([&](int64_t v) {
            const Vector out = starting_.sum(v, [&](int i) { return places[starting_.others[i]]; });
            const Vector in = ending_.sum(v, [&](int i) { return places[ending_.others[i]]; });
            pushed_[v] = full_[v] * places[v] - (out + in);
        });
    }

    double product(const std::vector<Vector>& one, const std::vector<Vector>& other) {
        forEach([&](int64_t v) {
            vectors(products_.data())[v] = {one[v].x * other[v].x, one[v].y * other[v].y,
                                            one[v].z * other[v].z};
        });
        return pairwiseSum(products_.data(), int64_t(products_.size()));
    }
};

std::vector<Four> sorted(const std::vector<int>& order, const float* values, const float* more) {
    std::vector<Four> found;
    found.reserve(order.size());
    for (const int i : order)
        found.push_back({values[3 * i], values[3 * i + 1], values[3 * i + 2], more ? more[i] : 0});
    return found;
}

}  // namespace

// Whether this processor can run the functions below.
API int relief_ready() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

// `rule`: how far the weight of the distance falls off, the reach, the least cosine between two
// normals and how far they may turn. 0 where there are more than `most` pairs for each triangle.
API int relief_calm(int64_t count, const float* middles, const float* normals, const float* areas,
                    const double* rule, int rounds, int64_t most, double* calm, int threads) {
    const float reach = float(rule[1]), corner = float(2 * (rule[3] * rule[3]));
    const Nearness nearness{reach, float(rule[1] * rule[1]), float(rule[2]),
                            float(2 * (rule[0] * rule[0]))};
    bool few = false;
    const bool finished = done([&] {
        const NearCells cells(count, middles, reach);
        few = cells.pairCount() <= most * count;
        if (!few) return;
        const std::vector<int>& order = cells.sorted();
        CalmNormals calming(cells, sorted(order, middles, nullptr), sorted(order, normals, areas),
                            nearness, corner, threads);
        const std::vector<Vector>& found = calming.run(rounds);
        for (int64_t i = 0; i < count; i++) vectors(calm)[order[i]] = found[i];
    });
    return finished && few;
}

// `sides`: what every side of a triangle should be, all first sides before all second ones and all
// third ones. `placed`: where the points are, and where they go.
API int relief_laid(int64_t points, int64_t count, const int64_t* triangles, const double* sides,
                    const double* held, double hold, int steps, double enough, double* placed,
                    int threads) {
    return done([&] {
        LaidPoints(points, count, triangles, hold, threads)
            .run(vectors(sides), vectors(held), steps, enough, vectors(placed));
    });
}
