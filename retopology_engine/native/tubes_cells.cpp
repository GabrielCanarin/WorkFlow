// Searches among points in cubes: which of them lie near a place, and how far they are from the
// balls that fill a tube.
#include "tubes_cells.h"

#include "api.h"

API void* tubes_cells_new(int count, const double* points, double size) {
    return new Cells({vectors(points), vectors(points) + count}, size);
}

API void tubes_cells_free(void* cells) {
    delete static_cast<Cells*>(cells);
}

// found: room for all the points. How many there are, cube by cube.
API int tubes_cells_within(const void* cells, const double* place, double reach, int* found) {
    int count = 0;
    static_cast<const Cells*>(cells)->within(*vectors(place), reach,
                                             [&](int point, Vector) { found[count++] = point; });
    return count;
}

// balls: four numbers each, the middle and the radius. Only points within `far` of a ball are
// looked at. away: how far they are from the nearest ball; shares: from the middle of one, in its
// radii.
API void tubes_from_balls(const void* cells, int ballCount, const double* balls, double far,
                          double* away, double* shares) {
    for (const double* ball = balls; ball < balls + 4 * static_cast<size_t>(ballCount); ball += 4) {
        const double radius = ball[3];
        static_cast<const Cells*>(cells)->within(
            *vectors(ball), far + radius, [&](int point, Vector over) {
                const double distance = length(over);
                away[point] = std::min(away[point], distance - radius);
                shares[point] = std::min(shares[point], distance / radius);
            });
    }
}
