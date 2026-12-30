// Places sorted into cells, to find those near one of them.
#pragma once
#include <algorithm>
#include <vector>

#include "vector.h"

namespace {

class PlaceCells {
  public:
    // `side`: of a cell. It grows where there would be too many of them.
    PlaceCells(std::vector<Vector> all, double side) : places(std::move(all)), side(side) {
        if (places.empty()) return;
        Vector high = low = places[0];
        for (Vector place : places) {
            low = {std::min(low.x, place.x), std::min(low.y, place.y), std::min(low.z, place.z)};
            high = {std::max(high.x, place.x), std::max(high.y, place.y),
                    std::max(high.z, place.z)};
        }
        const Vector size = high - low;
        // Places in one spot have no size to tell a cell by.
        if (!(this->side > 0)) this->side = std::max({size.x, size.y, size.z, 1e-30}) / 100;
        auto cells = [&](double length) { return length / this->side + 1; };
        while (cells(size.x) * cells(size.y) * cells(size.z) > kMostCells) this->side *= 1.3;
        across = cells(size.x);
        along = cells(size.y);
        up = cells(size.z);
        std::vector<int> cellOf(places.size());
        first.assign((size_t)across * along * up + 1, 0);
        for (size_t i = 0; i < places.size(); i++) {
            const Vector place = places[i];
            cellOf[i] = (at(place.x, low.x, across) * along + at(place.y, low.y, along)) * up +
                        at(place.z, low.z, up);
            first[cellOf[i] + 1]++;
        }
        for (size_t i = 1; i < first.size(); i++) first[i] += first[i - 1];
        std::vector<int> next = first;
        numbers.resize(places.size());
        for (size_t i = 0; i < places.size(); i++) numbers[next[cellOf[i]]++] = i;
    }

    const Vector& operator[](int number) const { return places[number]; }

    template <class Visit>
    void within(Vector middle, double radius, Visit visit) const {
        if (places.empty() || isOutside(middle.x, low.x, across, radius) ||
            isOutside(middle.y, low.y, along, radius) || isOutside(middle.z, low.z, up, radius))
            return;
        const int lastX = at(middle.x + radius, low.x, across);
        const int lastY = at(middle.y + radius, low.y, along);
        const int lastZ = at(middle.z + radius, low.z, up);
        for (int x = at(middle.x - radius, low.x, across); x <= lastX; x++) {
            for (int y = at(middle.y - radius, low.y, along); y <= lastY; y++) {
                const int row = (x * along + y) * up;
                const int begin = first[row + at(middle.z - radius, low.z, up)];
                const int end = first[row + lastZ + 1];
                for (int i = begin; i < end; i++) {
                    const Vector way = places[numbers[i]] - middle;
                    if (dot(way, way) < radius * radius) visit(numbers[i]);
                }
            }
        }
    }

  private:
    static constexpr double kMostCells = 4e6;

    std::vector<Vector> places;
    double side;
    Vector low{0, 0, 0};
    int across = 0, along = 0, up = 0;
    // Where the places of each cell begin in `numbers`.
    std::vector<int> first, numbers;

    int at(double place, double from, int count) const {
        return std::min(count - 1, std::max(0, (int)((place - from) / side)));
    }

    bool isOutside(double place, double from, int count, double radius) const {
        return place < from - radius || place > from + count * side + radius;
    }
};

}  // namespace
