// How long the longest row of a mesh is, and how long it would be with some quads for others. The
// edges keep their names from one question to the next.
#pragma once
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <vector>

#include "quad_fillings.h"

namespace {

class RowLengths {
  public:
    void add(const Quad& quad) {
        std::array<int, 4> own;
        for (int k = 0; k < 4; k++)
            own[k] = named.emplace(keyOf(quad, k), (int)named.size()).first->second;
        edges.push_back(own);
    }

    // `counts`: whether a quad that was added is there, by its number. Gives how many edges the
    // longest row crosses.
    template <class Counts>
    int longest(Counts counts, const std::vector<Quad>& others) const {
        std::unordered_map<std::uint64_t, int> more;
        std::vector<std::array<int, 4>> there;
        for (size_t i = 0; i < edges.size(); i++)
            if (counts(i)) there.push_back(edges[i]);
        for (const Quad& quad : others) {
            std::array<int, 4> own;
            for (int k = 0; k < 4; k++) {
                const auto known = named.find(keyOf(quad, k));
                own[k] = known != named.end()
                             ? known->second
                             : more.emplace(keyOf(quad, k), (int)(named.size() + more.size()))
                                   .first->second;
            }
            there.push_back(own);
        }
        Numbers above(named.size() + more.size()), size(above.size(), 0);
        std::vector<char> isThere(above.size(), 0);
        std::iota(above.begin(), above.end(), 0);
        auto rowOf = [&](int i) {
            while (above[i] != i) i = above[i] = above[above[i]];
            return i;
        };
        for (const auto& own : there) {
            for (int edge : own) isThere[edge] = 1;
            for (int k = 0; k < 2; k++) {
                const int one = rowOf(own[k]), other = rowOf(own[k + 2]);
                if (one != other) above[std::max(one, other)] = std::min(one, other);
            }
        }
        int longest = 0;
        for (size_t i = 0; i < above.size(); i++)
            if (isThere[i]) longest = std::max(longest, ++size[rowOf(i)]);
        return longest;
    }

  private:
    std::unordered_map<std::uint64_t, int> named;
    std::vector<std::array<int, 4>> edges;

    static std::uint64_t keyOf(const Quad& quad, int k) {
        const std::uint64_t one = quad[k], other = quad[(k + 1) & 3];
        return (std::min(one, other) << 32) | std::max(one, other);
    }
};

}  // namespace
