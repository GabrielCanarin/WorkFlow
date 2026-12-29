// What becomes of the strips of a mesh when patches of it are filled otherwise. Outside of the
// patches they stay, so it is enough to follow each one from outline to outline.
#pragma once
#include <tuple>

#include "strips.h"

namespace {

// How a filling joins the edges of its outline: a strip that comes in at one goes out at `to` and
// crosses `edges` between.
struct Passage {
    int to = -1, edges = 0;
};

[[maybe_unused]] std::vector<Passage> passagesOf(const Weaver& weaver, int outline) {
    const int count = weaver.vertices;
    std::vector<std::array<int, 2>> sidesOf((size_t)count * count, {-1, -1});
    auto cell = [&](int one, int other) -> std::array<int, 2>& {
        return sidesOf[(size_t)std::min(one, other) * count + std::max(one, other)];
    };
    auto ends = [&](int side) -> std::array<int, 2>& {
        const Quad& quad = weaver.quads[side >> 2];
        return cell(quad[side & 3], quad[(side + 1) & 3]);
    };
    for (int side = 0; side < 4 * (int)weaver.quads.size(); side++)
        ends(side)[ends(side)[0] < 0 ? 0 : 1] = side;
    std::vector<Passage> passages(outline);
    for (int i = 0; i < outline; i++) {
        int side = cell(i, (i + 1) % outline)[0], edges = 0;
        while (true) {
            side = (side & ~3) | ((side + 2) & 3);
            const auto& both = ends(side);
            const int beyond = both[0] == side ? both[1] : both[0];
            if (beyond < 0) break;
            side = beyond;
            edges++;
        }
        const Quad& last = weaver.quads[side >> 2];
        const int low = std::min(last[side & 3], last[(side + 1) & 3]);
        const int high = std::max(last[side & 3], last[(side + 1) & 3]);
        passages[i] = {high - low == 1 ? low : high, edges};
    }
    return passages;
}

// The strips outside of one patch, or of two with outlines of the same length. The edges of the
// second outline follow those of the first.
class StripLinks {
  public:
    // `inPatch`: whether the quad of a side lies in a patch.
    template <class InPatch>
    StripLinks(const Strips& strips, const std::vector<const Numbers*>& outlines, InPatch inPatch)
        : length(outlines[0]->size()),
          links(outlines.size() * length),
          tail(links.size(), 0),
          done(links.size()) {
        struct Crossing {
            int place, edge;
            bool operator<(const Crossing& other) const {
                return std::tie(place, edge) < std::tie(other.place, other.edge);
            }
        };
        std::vector<std::pair<int, std::vector<Crossing>>> crossed;
        for (size_t patch = 0; patch < outlines.size(); patch++) {
            const Numbers& outline = *outlines[patch];
            for (int i = 0; i < length; i++) {
                const auto [strip, place] = strips.at(outline[i], outline[(i + 1) % length]);
                auto own = std::find_if(crossed.begin(), crossed.end(),
                                        [strip = strip](auto& one) { return one.first == strip; });
                if (own == crossed.end()) own = crossed.insert(own, {strip, {}});
                own->second.push_back({place, (int)patch * length + i});
            }
        }
        for (auto& [number, crossings] : crossed) {
            std::sort(crossings.begin(), crossings.end());
            const Strip& strip = strips.all[number];
            const int count = crossings.size(), size = strip.size();
            before += (long long)size * size;
            for (int i = 0; i < count; i++) {
                const auto [place, edge] = crossings[i];
                if (i + 1 < count && crossings[i + 1].place == place) {
                    // An edge between the two patches, without anything outside.
                    link(edge, crossings[i + 1].edge, -1);
                    continue;
                }
                const bool inside = inPatch(strip.sides[place]);
                if (i && crossings[i - 1].place == place && inside) continue;
                if (!strip.closed && place == size - 1) {
                    end(edge, 0);
                } else if (!inside && i + 1 < count) {
                    link(edge, crossings[i + 1].edge, crossings[i + 1].place - place - 1);
                } else if (!inside && strip.closed) {
                    const int ahead = crossings[0].place - place - 1;
                    link(edge, crossings[0].edge, (ahead % size + size) % size);
                } else if (!inside) {
                    end(edge, size - 1 - place);
                }
            }
            if (!strip.closed && crossings[0].place > 0) end(crossings[0].edge, crossings[0].place);
        }
    }

    // How the sum of the squared lengths changes with a filling in each patch.
    long long change(const std::vector<Passage>& passages) {
        std::fill(done.begin(), done.end(), 0);
        long long sum = 0;
        for (int edge : ends) sum += squared(edge, passages);
        for (size_t edge = 0; edge < links.size(); edge++) sum += squared(edge, passages);
        return sum - before;
    }

  private:
    const int length;
    long long before = 0;
    // From an edge to the next one outside. Where a strip ends instead, the edges until there.
    std::vector<Passage> links;
    Numbers tail, ends;
    std::vector<char> done;

    void link(int one, int other, int edges) {
        links[one] = {other, edges};
        links[other] = {one, edges};
    }

    void end(int edge, int edges) {
        ends.push_back(edge);
        tail[edge] = edges;
    }

    long long squared(int edge, const std::vector<Passage>& passages) {
        if (done[edge]) return 0;
        long long size = tail[edge];
        while (true) {
            done[edge] = 1;
            const int first = edge / length * length;
            const Passage& through = passages[edge - first];
            const int out = first + through.to;
            size += 1 + through.edges;
            if (done[out]) break;
            done[out] = 1;
            size++;
            if (links[out].to < 0) {
                size += tail[out];
                break;
            }
            edge = links[out].to;
            size += links[out].edges;
            if (done[edge]) break;
        }
        return size * size;
    }
};

}  // namespace
