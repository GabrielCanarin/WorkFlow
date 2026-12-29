// The shape of quads, moves that would spoil them taken back, and which quads lie side by side.
#include <vector>

#include "api.h"
#include "quad_corners.h"
#include "ranges.h"

namespace {

struct Limits {
    // No corner under `sharpest`, or under `sharper` of what it was before, less `nothing`. No quad
    // that turned further than `turn`, as a cosine.
    double sharpest, sharper, nothing, turn;
};

struct Quads {
    int64_t points, count;
    const int64_t* corners;

    const int64_t* operator[](int64_t quad) const { return corners + 4 * quad; }
};

double leastOf(const double* sines) {
    return std::min(std::min(sines[0], sines[1]), std::min(sines[2], sines[3]));
}

// Takes the corners of spoiled quads back where they were until none is left.
class Unspoiled {
  public:
    Unspoiled(const Quads& quads, const Vector* normals, const double* sines, const Limits& limits)
        : quads_(quads),
          normals_(normals),
          turn_(limits.turn),
          allowed_(quads.count),
          back_(quads.points, 0),
          changed_(quads.count, 1) {
        for (int64_t i = 0; i < quads.count; i++) {
            const double before = limits.sharper * leastOf(sines + 4 * i) - limits.nothing;
            allowed_[i] = std::min(limits.sharpest, before);
        }
    }

    void run(const Vector* before, int64_t rounds, Vector* moved, Vector* normals, double* sines) {
        for (int64_t round = 0;; round++) {
            for (int64_t i = 0; i < quads_.count; i++)
                if (changed_[i]) normals[i] = Corners::of(moved, quads_[i]).shape(sines + 4 * i);
            if (round == rounds || !takeBack(normals, sines)) return;
            for (int64_t v = 0; v < quads_.points; v++)
                if (back_[v]) moved[v] = before[v];
        }
    }

  private:
    const Quads& quads_;
    const Vector* normals_;
    double turn_;
    std::vector<double> allowed_;
    std::vector<char> back_, changed_;

    bool takeBack(const Vector* normals, const double* sines) {
        const std::vector<char> known = back_;
        const auto all = [&](const int64_t* quad) {
            return known[quad[0]] && known[quad[1]] && known[quad[2]] && known[quad[3]];
        };
        bool any = false;
        for (int64_t i = 0; i < quads_.count; i++) {
            const int64_t* quad = quads_[i];
            if (all(quad)) continue;
            if (!(leastOf(sines + 4 * i) < allowed_[i]) && !(dot(normals[i], normals_[i]) < turn_))
                continue;
            any = true;
            for (int k = 0; k < 4; k++) back_[quad[k]] = 1;
        }
        for (int64_t i = 0; i < quads_.count; i++) {
            changed_[i] = 0;
            for (int k = 0; k < 4; k++)
                if (back_[quads_[i][k]] && !known[quads_[i][k]]) changed_[i] = 1;
        }
        return any;
    }
};

// Every edge once, in order, with the sides of quads that lie on it.
class EdgeList {
  public:
    EdgeList(const Quads& quads)
        : sides_(4 * quads.count), first_(quads.points + 1, 0), high_(sides_), order_(sides_) {
        std::vector<int64_t> low(sides_);
        for (int64_t i = 0; i < sides_; i++) {
            const int64_t one = quads.corners[i];
            const int64_t other = quads.corners[(i & ~int64_t(3)) + ((i + 1) & 3)];
            low[i] = std::min(one, other);
            high_[i] = std::max(one, other);
            first_[low[i] + 1]++;
        }
        for (int64_t v = 0; v < quads.points; v++) first_[v + 1] += first_[v];
        std::vector<int64_t> next(first_.begin(), first_.end() - 1);
        for (int64_t i = 0; i < sides_; i++) order_[next[low[i]]++] = i;
    }

    // `across`: the next side on the same edge, or -1.
    int64_t write(int64_t* pairs, int64_t* edge, int64_t* uses, int64_t* across) {
        std::fill(across, across + sides_, int64_t(-1));
        int64_t found = 0;
        for (size_t v = 0; v + 1 < first_.size(); v++) {
            int64_t *from = order_.data() + first_[v], *to = order_.data() + first_[v + 1];
            std::sort(from, to, [&](int64_t a, int64_t b) {
                return high_[a] != high_[b] ? high_[a] < high_[b] : a < b;
            });
            while (from < to) {
                int64_t* last = from;
                while (last < to && high_[*last] == high_[*from]) edge[*last++] = found;
                pairs[2 * found] = int64_t(v);
                pairs[2 * found + 1] = high_[*from];
                uses[found++] = last - from;
                for (int64_t* side = from; side + 1 < last; side++) across[side[0]] = side[1];
                for (int64_t* side = from; side + 1 < last; side++) across[side[1]] = side[0];
                from = last;
            }
        }
        return found;
    }

  private:
    int64_t sides_;
    std::vector<int64_t> first_, high_, order_;
};

}  // namespace

// `corners`: the four places of each quad.
API void corner_shapes(int64_t count, const double* corners, double* normals, double* sines) {
    const auto* quads = reinterpret_cast<const Corners*>(corners);
    for (int64_t i = 0; i < count; i++) vectors(normals)[i] = quads[i].shape(sines + 4 * i);
}

// `moved` changes in place; `newNormals` and `newSines` are what the quads are like then.
API int unspoiled(int64_t points, int64_t count, const int64_t* quads, const double* before,
                  const double* normals, const double* sines, const double* limits, int64_t rounds,
                  double* moved, double* newNormals, double* newSines) {
    return done([&] {
        const Quads given{points, count, quads};
        const Limits limit{limits[0], limits[1], limits[2], limits[3]};
        Unspoiled(given, vectors(normals), sines, limit)
            .run(vectors(before), rounds, vectors(moved), vectors(newNormals), newSines);
    });
}

API void quad_vertex_normals(int64_t points, int64_t count, const int64_t* quads,
                             const double* places, double* normals) {
    Vector* total = vectors(normals);
    std::fill(total, total + points, Vector{0, 0, 0});
    for (int64_t i = 0; i < 4 * count; i += 4) {
        const Vector across = Corners::of(vectors(places), quads + i).across();
        for (int k = 0; k < 4; k++) total[quads[i + k]] += across;
    }
    for (int64_t v = 0; v < points; v++) total[v] = normalized(total[v]);
}

API void folded_vertices(int64_t count, const int64_t* quads, const double* places,
                         uint8_t* folded) {
    for (int64_t i = 0; i < 4 * count; i += 4)
        if (Corners::of(vectors(places), quads + i).folded())
            for (int k = 0; k < 4; k++) folded[quads[i + k]] = 1;
}

// The two ends of every edge, the edge of each side, how many sides each edge has and the side
// across each side. How many edges there are, or -1.
API int64_t quad_edges(int64_t points, int64_t count, const int64_t* quads, int64_t* pairs,
                       int64_t* edge, int64_t* uses, int64_t* across) {
    int64_t found = -1;
    done([&] { found = EdgeList({points, count, quads}).write(pairs, edge, uses, across); });
    return found;
}

// Places that are one: `cells` holds three whole numbers for each, from 0 to 2^24. Gives how many
// there are, the first place of each, and which of them every place is; -1 without memory.
API int64_t distinct_cells(int64_t count, const int64_t* cells, int64_t* first, int64_t* same) {
    int64_t made = 0;
    const bool finished = done([&] {
        std::vector<std::pair<uint64_t, uint64_t>> key(count);
        for (int64_t i = 0; i < count; i++)
            key[i] = {uint64_t(cells[3 * i]) << 32 | uint64_t(cells[3 * i + 1]),
                      uint64_t(cells[3 * i + 2]) << 32 | uint64_t(i)};
        std::sort(key.begin(), key.end());
        for (int64_t i = 0; i < count; i++) {
            const int64_t place = int64_t(key[i].second & 0xffffffffu);
            if (!i || key[i].first != key[i - 1].first ||
                key[i].second >> 32 != key[i - 1].second >> 32)
                first[made++] = place;
            same[place] = made - 1;
        }
    });
    return finished ? made : -1;
}
