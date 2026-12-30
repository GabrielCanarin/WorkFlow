// The ways to fill an outline with quads, the same ones in the same order as core/quad_fillings.py.
#pragma once
#include <algorithm>
#include <array>
#include <cstdlib>
#include <map>
#include <vector>

namespace {

using Quad = std::array<int, 4>;
using Numbers = std::vector<int>;

// One star over the whole outline, or, with `one` not below zero, a cut from side `one` to side
// `other` and a star on each side of it. Nothing at all is a plain grid.
struct Filling {
    int irregular = 0;
    Numbers spokes;
    int one = -1, other = -1, alongOne = 0, alongOther = 0, cut = 0;
    Numbers inner, outer;

    bool isCut() const { return one >= 0; }
};

// How far the star reaches from each side, or false when there is no whole number for one.
inline bool spokesOf(const Numbers& sides, int cut, Numbers& spokes) {
    const int count = sides.size();
    spokes.assign(count, 0);
    for (int side = 0; side < count; side++) {
        int twice = 0;
        for (int k = 0; k < count; k++)
            twice += (k % 2 ? -1 : 1) * sides[(side + 1 + 2 * k) % count];
        if (twice % 2 || twice < (side == cut ? 0 : 2)) return false;
        spokes[side] = twice / 2;
    }
    return true;
}

inline bool isStar(int sides) {
    return sides == 3 || sides == 5;
}

// Every length of a cut between these two sides whose two parts can be filled.
inline void addCuts(const Numbers& sides, Filling filling, int most, std::vector<Filling>& found) {
    const int one = filling.one, other = filling.other;
    Numbers part{sides[one] - filling.alongOne};
    part.insert(part.end(), sides.begin() + one + 1, sides.begin() + other);
    part.push_back(filling.alongOther);
    int sum = 0;
    for (int length : part) sum += length;
    int shortest = 1 + (sum + 1) % 2, longest = most;
    if (part.size() == 2) {
        shortest = std::max(shortest, std::abs(part[0] - part[1]));
        longest = std::min(longest, sum + 1);
    }
    for (int cut = shortest; cut < longest; cut += 2) {
        Numbers rest(sides.begin(), sides.begin() + one);
        rest.insert(rest.end(), {filling.alongOne, cut, sides[other] - filling.alongOther});
        rest.insert(rest.end(), sides.begin() + other + 1, sides.end());
        Numbers closed = part;
        closed.push_back(cut);
        if (!spokesOf(closed, closed.size() - 1, filling.inner)) continue;
        if (!spokesOf(rest, one + 1, filling.outer)) continue;
        if (std::count(filling.inner.begin(), filling.inner.end(), 0) &&
            std::count(filling.outer.begin(), filling.outer.end(), 0))
            continue;
        filling.cut = cut;
        found.push_back(filling);
    }
}

[[maybe_unused]] std::vector<Filling> fillingsOf(const Numbers& sides) {
    std::vector<Filling> found;
    const int count = sides.size();
    if (count == 4 && sides[0] == sides[2] && sides[1] == sides[3]) return {Filling()};
    if (isStar(count)) {
        Filling filling;
        filling.irregular = 1;
        if (spokesOf(sides, -1, filling.spokes)) found.push_back(filling);
        return found;
    }
    if (count < 2 || count > 6) return found;
    const int most = *std::max_element(sides.begin(), sides.end()) + 2;
    for (int one = 0; one < count; one++) {
        for (int other = one + 1; other < count; other++) {
            const int part = other - one + 2;
            if (!isStar(part) || !isStar(count + 4 - part)) continue;
            Filling filling;
            filling.irregular = 2;
            filling.one = one;
            filling.other = other;
            for (filling.alongOne = 1; filling.alongOne < sides[one]; filling.alongOne++)
                for (filling.alongOther = 1; filling.alongOther < sides[other];
                     filling.alongOther++)
                    addCuts(sides, filling, most, found);
        }
    }
    return found;
}

// Lays a filling as quads. The vertices of the outline come first, then those inside.
class Weaver {
  public:
    int vertices = 0;
    std::vector<Quad> quads;

    Weaver(const Numbers& lengths, const Filling& filling) {
        int around = 0, start = 0;
        for (int length : lengths) around += length;
        vertices = around;
        std::vector<Numbers> sides;
        for (int length : lengths) {
            Numbers side;
            for (int i = 0; i <= length; i++) side.push_back((start + i) % around);
            start += length;
            sides.push_back(side);
        }
        if (filling.isCut())
            layCut(sides, filling);
        else if (filling.spokes.size())
            layStar(sides, filling.spokes);
        else
            layGrid(sides);
    }

  private:
    Numbers fresh(int count) {
        Numbers names;
        for (int i = 0; i < count; i++) names.push_back(vertices++);
        return names;
    }

    static Numbers reversed(const Numbers& names) { return Numbers(names.rbegin(), names.rend()); }
    static Numbers from(const Numbers& names, int first) {
        return Numbers(names.begin() + first, names.end());
    }
    static Numbers upTo(const Numbers& names, int last) {
        return Numbers(names.begin(), names.begin() + last + 1);
    }

    void layGrid(const std::vector<Numbers>& sides) {
        Numbers below = sides[0];
        const Numbers &right = sides[1], &top = sides[2], &left = sides[3];
        if (below.size() == 1) return;
        const int height = right.size() - 1;
        for (int row = 1; row <= height; row++) {
            Numbers above = reversed(top);
            if (row < height) {
                above = {left[height - row]};
                Numbers middle = fresh(below.size() - 2);
                above.insert(above.end(), middle.begin(), middle.end());
                above.push_back(right[row]);
            }
            for (size_t i = 0; i + 1 < below.size(); i++)
                quads.push_back({below[i], below[i + 1], above[i + 1], above[i]});
            below = above;
        }
    }

    void layStar(const std::vector<Numbers>& sides, const Numbers& spokes) {
        const int count = sides.size();
        auto before = [&](int side) { return (side + count - 1) % count; };
        auto after = [&](int side) { return (side + 1) % count; };
        // A star whose middle lies on a side has rays that run along it.
        std::map<int, Numbers> alongSide;
        int middle;
        const int flat = std::find(spokes.begin(), spokes.end(), 0) - spokes.begin();
        if (flat < count) {
            const int foot = spokes[before(flat)];
            middle = sides[flat][foot];
            alongSide[flat] = {middle};
            alongSide[before(flat)] = reversed(upTo(sides[flat], foot));
            alongSide[after(flat)] = from(sides[flat], foot);
        } else {
            middle = fresh(1)[0];
        }
        std::vector<Numbers> rays;
        for (int side = 0; side < count; side++) {
            if (alongSide.count(side)) {
                rays.push_back(alongSide[side]);
                continue;
            }
            Numbers ray{middle}, inside = fresh(spokes[side] - 1);
            ray.insert(ray.end(), inside.begin(), inside.end());
            ray.push_back(sides[side][spokes[before(side)]]);
            rays.push_back(ray);
        }
        for (int side = 0; side < count; side++) {
            const int next = after(side);
            layGrid({from(sides[side], spokes[before(side)]), upTo(sides[next], spokes[side]),
                     reversed(rays[next]), rays[side]});
        }
    }

    void layCut(const std::vector<Numbers>& sides, const Filling& filling) {
        const Numbers &one = sides[filling.one], &other = sides[filling.other];
        const Numbers inside = fresh(filling.cut - 1);
        Numbers back{other[filling.alongOther]};
        back.insert(back.end(), inside.begin(), inside.end());
        back.push_back(one[filling.alongOne]);
        std::vector<Numbers> inner{from(one, filling.alongOne)};
        inner.insert(inner.end(), sides.begin() + filling.one + 1, sides.begin() + filling.other);
        inner.push_back(upTo(other, filling.alongOther));
        inner.push_back(back);
        std::vector<Numbers> outer(sides.begin(), sides.begin() + filling.one);
        outer.push_back(upTo(one, filling.alongOne));
        outer.push_back(reversed(back));
        outer.push_back(from(other, filling.alongOther));
        outer.insert(outer.end(), sides.begin() + filling.other + 1, sides.end());
        layStar(inner, filling.inner);
        layStar(outer, filling.outer);
    }
};

}  // namespace
