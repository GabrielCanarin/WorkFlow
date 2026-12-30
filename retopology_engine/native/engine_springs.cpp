// Points pulled along the edges of a mesh: sums over its edges, and the places where the pulls of
// many springs are even.
#include <vector>

#include "api.h"
#include "numpy_sums.h"
#include "ranges.h"

namespace {

struct Springs {
    int64_t points, count;
    const int64_t* pairs;
    // `goal` and `anchor`: where each point is held and how hard. `full`: all that pulls at it.
    const double *weight, *anchor, *full;
    const Vector *wanted, *goal;
};

// Conjugate gradients, every sum in the order numpy makes it.
class Settling {
  public:
    explicit Settling(const Springs& springs)
        : springs_(springs),
          in_(springs.points),
          out_(springs.points),
          left_(springs.points),
          scaled_(springs.points),
          way_(springs.points),
          pushed_(springs.points),
          products_(3 * springs.points) {}

    void run(int64_t steps, double enough, Vector* field) {
        begin(field);
        double size = product(left_, scaled_);
        const double last = enough * enough * size;
        for (int64_t step = 0; step < steps && !(size <= last); step++) {
            push(way_.data());
            const double amount = size / product(way_, pushed_);
            for (int64_t v = 0; v < springs_.points; v++) {
                field[v] = field[v] + amount * way_[v];
                left_[v] = left_[v] - amount * pushed_[v];
            }
            scale();
            const double next = product(left_, scaled_), share = next / size;
            for (int64_t v = 0; v < springs_.points; v++) way_[v] = scaled_[v] + share * way_[v];
            size = next;
        }
    }

  private:
    const Springs& springs_;
    std::vector<Vector> in_, out_, left_, scaled_, way_, pushed_;
    std::vector<double> products_;

    void begin(const Vector* field) {
        push(field);
        gather([&](int64_t i) { return springs_.wanted[i]; }, left_);
        for (int64_t v = 0; v < springs_.points; v++)
            left_[v] = left_[v] + springs_.anchor[v] * springs_.goal[v] - pushed_[v];
        scale();
        way_ = scaled_;
    }

    // What comes in at each point less what goes out, each added up on its own.
    template <class Pull>
    void gather(const Pull& pull, std::vector<Vector>& result) {
        std::fill(in_.begin(), in_.end(), Vector{0, 0, 0});
        std::fill(out_.begin(), out_.end(), Vector{0, 0, 0});
        for (int64_t i = 0; i < springs_.count; i++) {
            const Vector pulled = springs_.weight[i] * pull(i);
            in_[springs_.pairs[2 * i + 1]] += pulled;
            out_[springs_.pairs[2 * i]] += pulled;
        }
        for (int64_t v = 0; v < springs_.points; v++) result[v] = in_[v] - out_[v];
    }

    void push(const Vector* places) {
        const int64_t* pairs = springs_.pairs;
        gather([&](int64_t i) { return places[pairs[2 * i + 1]] - places[pairs[2 * i]]; }, pushed_);
        for (int64_t v = 0; v < springs_.points; v++) pushed_[v] += springs_.anchor[v] * places[v];
    }

    void scale() {
        for (int64_t v = 0; v < springs_.points; v++) {
            const double full = springs_.full[v];
            scaled_[v] = {left_[v].x / full, left_[v].y / full, left_[v].z / full};
        }
    }

    double product(const std::vector<Vector>& one, const std::vector<Vector>& other) {
        for (int64_t v = 0; v < springs_.points; v++)
            vectors(products_.data())[v] = {one[v].x * other[v].x, one[v].y * other[v].y,
                                            one[v].z * other[v].z};
        return pairwiseSum(products_.data(), int64_t(products_.size()));
    }
};

}  // namespace

// `field` changes in place.
API int settle_springs(int64_t points, int64_t count, const int64_t* pairs, const double* wanted,
                       const double* weight, const double* goal, const double* anchor,
                       const double* full, int64_t steps, double enough, double* field) {
    return done([&] {
        const Springs springs{points, count, pairs,           weight,
                              anchor, full,  vectors(wanted), vectors(goal)};
        Settling(springs).run(steps, enough, vectors(field));
    });
}

// The rows of `values`, `width` numbers each, added up where they go, in their order.
API void sum_at(int64_t count, int64_t rows, const int64_t* where, int64_t width,
                const double* values, double* total) {
    std::fill(total, total + count * width, 0.0);
    for (int64_t i = 0; i < rows; i++)
        for (int64_t k = 0; k < width; k++) total[width * where[i] + k] += values[width * i + k];
}

// Each vertex halfway between the ones beside it, where it has any.
API int mean_beside(int64_t count, int64_t rows, const int64_t* pairs, int64_t width,
                    const double* values, double* mean) {
    return done([&] {
        std::vector<double> before(count * width, 0.0);
        std::vector<int64_t> degree(count, 0);
        std::fill(mean, mean + count * width, 0.0);
        for (int64_t i = 0; i < rows; i++) {
            const int64_t a = pairs[2 * i], b = pairs[2 * i + 1];
            degree[a]++;
            degree[b]++;
            for (int64_t k = 0; k < width; k++) {
                mean[width * a + k] += values[width * b + k];
                before[width * b + k] += values[width * a + k];
            }
        }
        for (int64_t i = 0; i < count * width; i++) {
            const int64_t beside = degree[i / width];
            mean[i] = beside ? (mean[i] + before[i]) / double(beside) : values[i];
        }
    });
}
