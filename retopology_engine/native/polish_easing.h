// Eases the free vertices of a few quads: every quad pulls towards a square as large as the ones
// round it, and what moved goes back to the shape or to its guide.
#pragma once
#include <vector>

#include "polish_world.h"
#include "side_table.h"

namespace {

struct EasyMesh {
    Places points;
    std::vector<Quad> quads;
    // The guide that a vertex lies on, or -1.
    Numbers guides;
    // Only these move.
    int firstFree, endFree;
};

class AreaEasing {
  public:
    AreaEasing(const PolishWorld& world, EasyMesh& mesh)
        : world_(world), mesh_(mesh), uses_(mesh.points.size(), 0.), last_(mesh.points.size(), -1) {
        Numbers number(mesh.quads.size(), -1);
        SideTable sides;
        sides.open(4 * mesh.quads.size());
        for (size_t i = 0; i < mesh.quads.size(); i++) {
            const Quad& quad = mesh.quads[i];
            for (int k = 0; k < 4; k++) sides.at(quad[k], quad[(k + 1) % 4]) = i + 1;
            if (std::none_of(quad.begin(), quad.end(), [&](int v) { return isFree(v); })) continue;
            number[i] = quads_.size();
            quads_.push_back(quad);
            for (int vertex : quad) uses_[vertex]++;
        }
        for (const Quad& quad : quads_) {
            Numbers beside;
            for (int k = 0; k < 4; k++) {
                const int other = sides.get(quad[(k + 1) % 4], quad[k], 0) - 1;
                if (other >= 0 && number[other] >= 0) beside.push_back(number[other]);
            }
            beside_.push_back(beside);
        }
        sizes_.resize(quads_.size());
        normals_.resize(quads_.size());
        corners_.resize(quads_.size());
    }

    void run(int rounds) {
        for (int round = 0; round < rounds; round++) {
            measure();
            for (int i = 0; i < kEvened; i++) evenSizes();
            for (size_t i = 0; i < quads_.size(); i++) corners_[i] = square(i);
            move();
        }
    }

  private:
    // How often the sizes of quads that lie side by side are brought nearer to each other, how far
    // each time, and how much of the way to its place a vertex goes in a round.
    static constexpr int kEvened = 3;
    static constexpr double kEven = .5, kGo = .8;
    static constexpr double kLeastArea = 1e-16;

    const PolishWorld& world_;
    EasyMesh& mesh_;
    std::vector<Quad> quads_;
    std::vector<Numbers> beside_;
    std::vector<double> uses_, sizes_;
    Places normals_;
    std::vector<std::array<Vector, 4>> corners_;
    // The triangle of the shape that each vertex was on.
    Numbers last_;

    bool isFree(int vertex) const { return vertex >= mesh_.firstFree && vertex < mesh_.endFree; }

    void measure() {
        for (size_t i = 0; i < quads_.size(); i++) {
            const Vector across = acrossQuad(mesh_.points, quads_[i]);
            normals_[i] = direct(across);
            sizes_[i] = std::sqrt(std::max(.5 * length(across), kLeastArea));
        }
    }

    void evenSizes() {
        std::vector<double> sums(quads_.size(), 0.);
        for (size_t i = 0; i < quads_.size(); i++)
            for (int other : beside_[i]) sums[i] += sizes_[other];
        for (size_t i = 0; i < quads_.size(); i++)
            sizes_[i] =
                (1 - kEven) * sizes_[i] + kEven * sums[i] / std::max<double>(beside_[i].size(), 1);
    }

    // The corners of the square that a quad would like to be.
    std::array<Vector, 4> square(size_t number) const {
        const Quad& quad = quads_[number];
        const Places& points = mesh_.points;
        const Vector normal = normals_[number], middle = middleOf(points, quad);
        const Vector one = points[quad[2]] - points[quad[0]];
        const Vector other = points[quad[3]] - points[quad[1]];
        const Vector x = direct(one - dot(one, normal) * normal);
        const Vector y = direct(other - dot(other, normal) * normal);
        const Vector along = direct(x + cross(y, normal)), aside = cross(normal, along);
        const double half = sizes_[number] / std::sqrt(2.);
        return {middle - half * along, middle - half * aside, middle + half * along,
                middle + half * aside};
    }

    void move() {
        const int first = mesh_.firstFree, count = mesh_.endFree - first;
        Places sums(count, Vector{0, 0, 0}), normals(count, Vector{0, 0, 0});
        for (int k = 0; k < 4; k++) {
            for (size_t i = 0; i < quads_.size(); i++) {
                const int vertex = quads_[i][k];
                if (!isFree(vertex)) continue;
                sums[vertex - first] = sums[vertex - first] + corners_[i][k];
                normals[vertex - first] = normals[vertex - first] + normals_[i];
            }
        }
        for (int i = 0; i < count; i++) {
            const int vertex = first + i, guide = mesh_.guides[vertex];
            const double uses = uses_[vertex];
            Vector& place = mesh_.points[vertex];
            const Vector goal{sums[i].x / uses, sums[i].y / uses, sums[i].z / uses};
            Vector moved = place + kGo * (goal - place);
            if (guide >= 0) {
                const int on = world_.onGuide(guide, moved, PolishWorld::kOntoGuide * world_.quad);
                if (on >= 0) place = world_.guidePlaces[on];
            } else if (world_.ontoShape(moved, direct(normals[i]), last_[vertex])) {
                place = moved;
            }
        }
    }
};

}  // namespace
