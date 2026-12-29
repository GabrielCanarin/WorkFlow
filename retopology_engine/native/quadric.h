// The sum of squared distances to planes, as Blender's BLI_quadric counts it.
#pragma once
#include <cmath>

namespace {

struct Quadric {
    double a2, b2, c2, ab, ac, bc, ad, bd, cd, d2;

    // `plane`: a normal, and how far the origin is below it.
    static Quadric of(const double* plane) {
        const double a = plane[0], b = plane[1], c = plane[2], d = plane[3];
        return {a * a, b * b, c * c, a * b, a * c, b * c, a * d, b * d, c * d, d * d};
    }

    void add(const Quadric& other) {
        const double* from = &other.a2;
        for (int i = 0; i < 10; i++) (&a2)[i] += from[i];
    }

    void multiply(double factor) {
        for (int i = 0; i < 10; i++) (&a2)[i] *= factor;
    }

    double at(const double* v) const {
        const double x = v[0], y = v[1], z = v[2];
        return (a2 * (x * x)) + (ab * 2 * (x * y)) + (ac * 2 * (x * z)) + (ad * 2 * x) +
               (b2 * (y * y)) + (bc * 2 * (y * z)) + (bd * 2 * y) + (c2 * (z * z)) + (cd * 2 * z) +
               d2;
    }

    // The place with the least sum, where there is one.
    bool lowest(double* place) const {
        constexpr double kFlat = 1e-8;
        const double determinant =
            a2 * (b2 * c2 - bc * bc) - ab * (ab * c2 - ac * bc) + ac * (ab * bc - ac * b2);
        if (!(std::fabs(determinant) > kFlat)) return false;
        const double inverse = 1.0 / determinant;
        const double rows[3][3] = {{(b2 * c2 - bc * bc) * inverse, (bc * ac - ab * c2) * inverse,
                                    (ab * bc - b2 * ac) * inverse},
                                   {(ac * bc - ab * c2) * inverse, (a2 * c2 - ac * ac) * inverse,
                                    (ab * ac - a2 * bc) * inverse},
                                   {(ab * bc - ac * b2) * inverse, (ac * ab - a2 * bc) * inverse,
                                    (a2 * b2 - ab * ab) * inverse}};
        for (int i = 0; i < 3; i++)
            place[i] = -(rows[i][0] * ad + rows[i][1] * bd + rows[i][2] * cd);
        return true;
    }
};

}  // namespace
