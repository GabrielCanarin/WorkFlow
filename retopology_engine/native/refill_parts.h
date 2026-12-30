// A patch falls into parts along the guide rows inside it. Those rows stay where they are but may
// get another number of edges, and each part is filled on its own.
#pragma once
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <unordered_map>
#include <vector>

#include "refill_flat.h"
#include "refill_mesh.h"

namespace {

// A guide row between two nodes: vertices on the outline or where such rows meet or end.
struct GuideRow {
    Numbers vertices;
    Places line;
    double length = 0;

    int edges() const { return vertices.size() - 1; }

    Vector at(double share) const {
        double left = share * length;
        for (size_t i = 0; i + 1 < line.size(); i++) {
            const Vector way = line[i + 1] - line[i];
            const double step = ::length(way);
            if (left <= step || i + 2 == line.size())
                return line[i] + std::min(1., left / (step + 1e-20)) * way;
            left -= step;
        }
        return line.back();
    }

    Vector nearest(Vector place) const {
        Vector found = place;
        double least = kNowhereOnRow;
        for (size_t i = 0; i + 1 < line.size(); i++) {
            const Vector way = line[i + 1] - line[i];
            const double at = dot(place - line[i], way) / (dot(way, way) + 1e-20);
            const Vector on = line[i] + std::max(0., std::min(1., at)) * way;
            const double away = dot(on - place, on - place);
            if (away < least) {
                least = away;
                found = on;
            }
        }
        return found;
    }

  private:
    static constexpr double kNowhereOnRow = 1e18;
};

struct Part {
    // What the outline runs over: a vertex, or the inside of a guide row, either way.
    struct Stretch {
        enum Kind { kVertex, kRow, kRowBack } kind;
        int number;
    };
    // A side from corner to corner: edges that stay, and guide rows.
    struct Side {
        int edges = 0;
        Numbers rows;
    };
    Numbers quads;
    std::vector<Stretch> ring;
    std::vector<Side> sides;
    // The part as it is, with its own numbers, and laid flat.
    std::vector<Quad> corners;
    Places points;
    FlatPlaces flat;
};

struct Split {
    std::vector<GuideRow> rows;
    std::vector<Part> parts;
    // The nodes inside the patch.
    Numbers nodes;
};

class Splitter {
  public:
    Splitter(const RefillMesh& mesh, const Patch& patch, Marks& marks)
        : mesh_(mesh), patch_(patch), marks_(marks) {}

    // Nothing when the rows do not cut the patch into parts that can be filled. Without `guided`
    // the whole patch is one part.
    std::optional<Split> split(bool guided) {
        marks_.begin(mesh_, patch_.quads);
        rim_.insert(patch_.outline.begin(), patch_.outline.end());
        if (guided) findGuideEdges();
        findNodes();
        if (!findRows()) return std::nullopt;
        findParts();
        for (Part& part : split_.parts)
            if (!describe(part)) return std::nullopt;
        return std::move(split_);
    }

  private:
    static constexpr int kMostRows = 6, kLongestRow = 60, kLongestStub = 40;

    void findGuideEdges() {
        for (int quad : patch_.quads) {
            for (int k = 0; k < 4; k++) {
                const int from = mesh_.quads[quad][k], to = mesh_.quads[quad][(k + 1) % 4];
                if (mesh_.guideEdges.count(edgeKey(from, to)) &&
                    goesOn(mesh_, marks_, quad, from, to))
                    beside_[from].push_back(to);
            }
        }
        // A row that ends inside is let go, back to where it meets another.
        for (int step = 0; step < kLongestStub; step++) {
            Numbers ends;
            for (const auto& [vertex, others] : beside_)
                if (!rim_.count(vertex) && others.size() == 1) ends.push_back(vertex);
            if (ends.empty()) return;
            for (int vertex : ends) {
                if (beside_[vertex].empty()) continue;
                const int other = beside_[vertex][0];
                beside_[vertex].clear();
                Numbers& others = beside_[other];
                others.erase(std::find(others.begin(), others.end(), vertex));
            }
        }
    }

    void findNodes() {
        for (const auto& [vertex, others] : beside_) {
            const bool onRim = rim_.count(vertex);
            if (others.empty() || (!onRim && others.size() <= 2)) continue;
            nodes_.insert(vertex);
            if (!onRim) split_.nodes.push_back(vertex);
        }
    }

    bool findRows() {
        for (int node : nodes_) {
            for (int next : beside_[node]) {
                if (used_.count(edgeKey(node, next))) continue;
                if ((int)split_.rows.size() >= kMostRows || !follow(node, next)) return false;
            }
        }
        // What is left is a ring of its own.
        for (const auto& [vertex, others] : beside_)
            for (int other : others)
                if (!used_.count(edgeKey(vertex, other))) return false;
        return true;
    }

    bool follow(int from, int to) {
        GuideRow row;
        row.vertices = {from};
        while (true) {
            used_.insert(edgeKey(from, to));
            row.vertices.push_back(to);
            if (nodes_.count(to)) break;
            const Numbers& others = beside_[to];
            if (others.size() != 2) return false;
            const int next = others[0] == from ? others[1] : others[0];
            from = to;
            to = next;
            if ((int)row.vertices.size() > kLongestRow) return false;
        }
        const int number = split_.rows.size();
        for (int vertex : row.vertices) row.line.push_back(mesh_.points[vertex]);
        for (int i = 0; i < row.edges(); i++) {
            const int one = row.vertices[i], other = row.vertices[i + 1];
            row.length += length(row.line[i + 1] - row.line[i]);
            rowOf_[{one, other}] = {Part::Stretch::kRow, number};
            rowOf_[{other, one}] = {Part::Stretch::kRowBack, number};
        }
        split_.rows.push_back(std::move(row));
        return true;
    }

    void findParts() {
        for (int first : patch_.quads) {
            if (partOf_.count(first)) continue;
            const int number = split_.parts.size();
            Part part;
            part.quads = {first};
            partOf_[first] = number;
            for (size_t next = 0; next < part.quads.size(); next++) {
                const Quad& quad = mesh_.quads[part.quads[next]];
                for (int k = 0; k < 4; k++) {
                    const int from = quad[k], to = quad[(k + 1) % 4];
                    if (used_.count(edgeKey(from, to))) continue;
                    for (int other : mesh_.around[from]) {
                        if (!marks_.hasQuad(other) || partOf_.count(other) ||
                            !hasSide(mesh_.quads[other], to, from))
                            continue;
                        partOf_[other] = number;
                        part.quads.push_back(other);
                    }
                }
            }
            split_.parts.push_back(std::move(part));
        }
    }

    bool insideRow(int vertex) const { return !rim_.count(vertex) && !nodes_.count(vertex); }

    // The outline of a part, its sides, and the part laid flat.
    bool describe(Part& part) {
        std::map<int, int> after, uses;
        if (!findAfter(part, after, uses)) return false;
        Numbers outline;
        if (!walk(after, uses, outline)) return false;
        for (size_t i = 0; i < outline.size(); i++) {
            const int from = outline[i], to = outline[(i + 1) % outline.size()];
            if (!insideRow(from)) {
                if (uses[from] == 1) part.sides.emplace_back();
                part.ring.push_back({Part::Stretch::kVertex, from});
            }
            auto row = rowOf_.find({from, to});
            if (row == rowOf_.end()) {
                part.sides.back().edges++;
            } else if (!insideRow(from)) {
                part.sides.back().rows.push_back(row->second.number);
                part.ring.push_back(row->second);
            }
        }
        if (part.sides.size() < 2 || part.sides.size() > 6) return false;
        return layOut(part, outline);
    }

    bool findAfter(const Part& part, std::map<int, int>& after, std::map<int, int>& uses) const {
        const int own = partOf_.at(part.quads[0]);
        for (int quad : part.quads) {
            for (int k = 0; k < 4; k++) {
                const int from = mesh_.quads[quad][k], to = mesh_.quads[quad][(k + 1) % 4];
                uses[from]++;
                bool inside = false;
                if (!used_.count(edgeKey(from, to)))
                    for (int other : mesh_.around[from])
                        inside |= other != quad && marks_.hasQuad(other) &&
                                  partOf_.at(other) == own && hasSide(mesh_.quads[other], to, from);
                if (!inside && !after.emplace(from, to).second) return false;
            }
        }
        return true;
    }

    // From a corner once round the part.
    bool walk(const std::map<int, int>& after, std::map<int, int>& uses, Numbers& outline) const {
        int first = -1;
        for (const auto& step : after) {
            if (insideRow(step.first)) continue;
            if (uses[step.first] > 2) return false;
            if (uses[step.first] == 1 && first < 0) first = step.first;
        }
        if (first < 0) return false;
        int vertex = first;
        do {
            outline.push_back(vertex);
            auto next = after.find(vertex);
            if (next == after.end()) return false;
            vertex = next->second;
        } while (vertex != first && outline.size() <= after.size());
        return outline.size() == after.size();
    }

    bool layOut(Part& part, const Numbers& outline) const {
        Numbers names;
        std::unordered_map<int, int> own;
        auto nameOf = [&](int vertex) {
            const auto [found, isNew] = own.emplace(vertex, names.size());
            if (isNew) names.push_back(vertex);
            return found->second;
        };
        for (int vertex : outline) nameOf(vertex);
        for (int quad : part.quads) {
            Quad corners;
            for (int k = 0; k < 4; k++) corners[k] = nameOf(mesh_.quads[quad][k]);
            part.corners.push_back(corners);
        }
        for (int vertex : names) part.points.push_back(mesh_.points[vertex]);
        return layFlat(part.points, outline.size(), part.corners, names.size(), part.flat);
    }

    const RefillMesh& mesh_;
    const Patch& patch_;
    Marks& marks_;
    Split split_;
    std::set<int> rim_, nodes_;
    // The vertices that a guide row joins to each one, and the row of each of its edges.
    std::map<int, Numbers> beside_;
    std::map<std::pair<int, int>, Part::Stretch> rowOf_;
    std::set<std::uint64_t> used_;
    std::unordered_map<int, int> partOf_;
};

// The ways to fill an outline, those with the most even star arms first.
class RankedFillings {
  public:
    using Ranked = std::pair<double, Filling>;

    const std::vector<Ranked>& of(const Numbers& sides) {
        {
            std::lock_guard<std::mutex> hold(lock_);
            auto known = known_.find(sides);
            if (known != known_.end()) return known->second;
        }
        std::vector<Ranked> ranked;
        for (const Filling& filling : fillingsOf(sides))
            ranked.push_back({unevenness(sides, filling), filling});
        std::sort(ranked.begin(), ranked.end(),
                  [](const Ranked& a, const Ranked& b) { return a.first < b.first; });
        if (ranked.size() > kMost) ranked.resize(kMost);
        std::lock_guard<std::mutex> hold(lock_);
        return known_.emplace(sides, std::move(ranked)).first->second;
    }

  private:
    static constexpr size_t kMost = 20;

    static double unevenness(const Numbers& sides, const Filling& filling) {
        constexpr double kPi = 3.14159265;
        if (!filling.isCut()) return 0;
        Numbers starts;
        int around = 0;
        for (int length : sides) {
            starts.push_back(around);
            around += length;
        }
        // On a circle: how long the cut should be for the two places it joins.
        const int from = starts[filling.one] + filling.alongOne;
        const int to = (starts[filling.other] + filling.alongOther) % around;
        const double straight = 2 * std::fabs(std::sin(kPi * (from - to) / around));
        const double edge = 2 * std::sin(kPi / around);
        double mean = 0, spread = 0;
        int count = 0;
        for (const Numbers* spokes : {&filling.inner, &filling.outer})
            for (int spoke : *spokes) {
                mean += spoke;
                count++;
            }
        mean /= count;
        for (const Numbers* spokes : {&filling.inner, &filling.outer})
            for (int spoke : *spokes) spread += (spoke - mean) * (spoke - mean);
        return std::fabs(std::log(filling.cut * edge / std::max(straight, 1e-9))) +
               .3 * std::sqrt(spread / count) / mean;
    }

    std::map<Numbers, std::vector<Ranked>> known_;
    std::mutex lock_;
};

}  // namespace
