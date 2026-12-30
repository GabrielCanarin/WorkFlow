// The four corners of a quad and what they say of its shape.
#pragma once
#include <cstdint>

#include "numpy_sums.h"

namespace {

struct Corners {
    Vector at[4];

    static Corners of(const Vector* points, const int64_t* quad) {
        return {{points[quad[0]], points[quad[1]], points[quad[2]], points[quad[3]]}};
    }

    // Across the two diagonals: twice the area long.
    Vector across() const { return cross(at[2] - at[0], at[3] - at[1]); }

    // The normal, and the sine of each corner as seen from it.
    Vector shape(double* sines) const {
        const Vector normal = normalized(across());
        Vector ahead[4];
        double size[4];
        for (int i = 0; i < 4; i++) {
            ahead[i] = at[(i + 1) & 3] - at[i];
            size[i] = std::sqrt(einsumDot(ahead[i], ahead[i]));
        }
        for (int i = 0; i < 4; i++) {
            const int before = (i + 3) & 3;
            const Vector turn = cross(ahead[before], ahead[i]);
            sines[i] = einsumDot(turn, normal) / std::max(size[i] * size[before], 1e-20);
        }
        return normal;
    }

    bool folded() const {
        const Vector normal = across();
        for (int i = 0; i < 4; i++) {
            const Vector turn = cross(at[(i + 1) & 3] - at[i], at[(i + 3) & 3] - at[i]);
            if (dot(turn, normal) <= 0) return true;
        }
        return false;
    }
};

}  // namespace
