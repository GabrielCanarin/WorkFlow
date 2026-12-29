// One patch and all the ways to lay other quads in it: the best few are drawn even on the shape
// and kept when they look better than what is there.
#pragma once
#include <algorithm>
#include <map>
#include <numeric>
#include <set>
#include <vector>

#include "refill_parts.h"
#include "refill_score.h"

namespace {

// An edit that pays: what takes the place of a patch. New vertices are numbered on from the
// outline.
struct Edit {
    Patch patch;
    std::vector<Quad> quads;
    Places added;
    // Where the outline goes.
    Places outline;
    // New edges on a guide, new vertices that stay on one, and, for a patch that is its own twin,
    // the mate of each vertex.
    std::vector<std::array<int, 2>> guideEdges;
    Numbers held, mates;
    double gain = 0;
    bool onBothSides = false;
};

struct Surroundings {
    double quadSize;
    // The place on x where the two sides meet, if they are alike.
    double mirror;
    bool mirrored;
    Guides guides;
    FacingTree shape;

    Vector flipped(Vector place) const { return {2 * mirror - place.x, place.y, place.z}; }
};

// What a thread keeps from one patch to the next.
struct Bench {
    Marks marks;
    SideTable table;
};

class Reweaving {
  public:
    // `irregular`: all irregular vertices of the mesh.
    Reweaving(const RefillMesh& mesh, const Surroundings& around, const Numbers& irregular,
              RankedFillings& fillings, const Patch& patch, Bench& bench)
        : mesh_(mesh),
          around_(around),
          irregular_(irregular),
          fillings_(fillings),
          patch_(patch),
          bench_(bench),
          judge_(mesh, around.guides, around.shape, around.quadSize),
          rim_(patch.outline.size()) {}

    std::vector<Edit> edits() {
        const Sides sides = sidesOf(mesh_, patch_, around_.mirrored);
        if (sides == Sides::kMixed) return {};
        twoSided_ = sides == Sides::kTwo;
        ownTwin_ = sides == Sides::kOwnTwin;
        if (!findSplit() || (ownTwin_ && !findTwins())) return {};
        std::vector<Plan> plans = findPlans();
        if (plans.empty()) return {};
        gather();
        const Score now = judge_(old_, near_, Before(), true);
        std::vector<Candidate> candidates = tryPlans(plans, now);
        if (candidates.empty()) return {};
        return paying(candidates, now);
    }

  private:
    // How many edges each guide row gets, and how each part is filled.
    struct Plan {
        double cost = 0;
        Numbers edges;
        std::vector<const Filling*> fillings;
    };

    struct Candidate {
        double cost = 0;
        Piece piece;
        int added = 0;
        std::vector<std::array<int, 2>> guideEdges;
        Numbers held;
        // The guide row that each vertex slides on, or -1.
        Numbers row;
        // The mate of each vertex of a patch that is its own twin.
        std::map<int, int> mates;
        // The names of the nodes that lay inside the patch.
        std::map<int, int> nodes;
        std::vector<Numbers> rowNames;

        int add(Vector place, int onRow = -1) {
            piece.points.push_back(place);
            row.push_back(onRow);
            return piece.points.size() - 1;
        }
    };

    // The best ways are looked at further, and none that is so much worse than what is there.
    static constexpr int kBest = 3;
    static constexpr double kWorse = 15;
    static constexpr size_t kMostPlans = 16;
    static constexpr double kPull = .4;
    static constexpr double kLeastGain = 1, kMostLost = 5;

    bool findSplit() {
        std::optional<Split> split = Splitter(mesh_, patch_, bench_.marks).split(true);
        if (!split && !ownTwin_) split = Splitter(mesh_, patch_, bench_.marks).split(false);
        if (!split) return false;
        split_ = std::move(*split);
        const int rows = split_.rows.size(), parts = split_.parts.size();
        twinRow_.resize(rows);
        twinPart_.resize(parts);
        rowTurned_.assign(rows, 0);
        std::iota(twinRow_.begin(), twinRow_.end(), 0);
        std::iota(twinPart_.begin(), twinPart_.end(), 0);
        return true;
    }

    // In a patch that is its own twin: which row and which part is whose twin.
    bool findTwins() {
        std::map<int, int> places;
        for (int i = 0; i < rim_; i++) places[patch_.outline[i]] = i;
        for (int vertex : patch_.outline) {
            auto twin = places.find(mesh_.mates[vertex]);
            if (twin == places.end()) return false;
            twinRim_.push_back(twin->second);
        }
        const int rows = split_.rows.size(), parts = split_.parts.size();
        for (int row = 0; row < rows; row++) {
            Numbers there;
            for (int vertex : split_.rows[row].vertices) there.push_back(mesh_.mates[vertex]);
            const Numbers back(there.rbegin(), there.rend());
            int twin = -1;
            for (int other = 0; other < rows; other++) {
                const Numbers& own = split_.rows[other].vertices;
                if (own != there && own != back) continue;
                twin = other;
                rowTurned_[row] = own != there;
            }
            if (twin < 0 || (twin == row && rowTurned_[row])) return false;
            twinRow_[row] = twin;
        }
        for (int part = 0; part < parts; part++) {
            const int there = mesh_.twin(split_.parts[part].quads[0]);
            int twin = -1;
            for (int other = 0; other < parts; other++) {
                const Numbers& own = split_.parts[other].quads;
                if (std::find(own.begin(), own.end(), there) != own.end()) twin = other;
            }
            if (twin < 0 || twin == part) return false;
            twinPart_[part] = twin;
        }
        return true;
    }

    // Every number of edges for each guide row, a few more or fewer than now.
    std::vector<Plan> findPlans() {
        const int rows = split_.rows.size();
        int free = 0;
        for (int row = 0; row < rows; row++) free += twinRow_[row] >= row;
        const int span = free <= 1 ? 4 : free <= 2 ? 3 : free == 3 ? 2 : 1;
        std::vector<Plan> plans;
        Numbers more(rows, -span);
        while (true) {
            Numbers edges;
            double change = 0;
            bool possible = true;
            for (int row = 0; row < rows; row++) {
                if (twinRow_[row] < row) more[row] = more[twinRow_[row]];
                const int now = split_.rows[row].edges(), wanted = now + more[row];
                if (wanted < 1 || wanted > 2 * now + 1) possible = false;
                change += std::fabs(std::log(std::max(wanted, 1) / (double)now));
                edges.push_back(wanted);
            }
            if (possible) addPlans(edges, change, plans);
            int row = 0;
            for (; row < rows; row++) {
                if (twinRow_[row] < row) continue;
                if (++more[row] <= span) break;
                more[row] = -span;
            }
            if (row == rows) break;
        }
        std::sort(plans.begin(), plans.end(),
                  [](const Plan& a, const Plan& b) { return a.cost < b.cost; });
        if (plans.size() > kMostPlans) plans.resize(kMostPlans);
        return plans;
    }

    void addPlans(const Numbers& edges, double change, std::vector<Plan>& plans) {
        constexpr double kIrregularCost = 3, kChangeCost = 1.5;
        // How many fillings of a part are tried beside the most even ones of the others.
        const size_t most = split_.parts.size() <= (ownTwin_ ? 2 : 1) ? 16 : 4;
        int irregular = 0;
        for (int vertex : split_.nodes) irregular += mesh_.irregular(vertex);
        std::vector<const std::vector<RankedFillings::Ranked>*> ranked;
        for (const Part& part : split_.parts) {
            ranked.push_back(&fillings_.of(sideLengths(part, edges)));
            if (ranked.back()->empty()) return;
            irregular += ranked.back()->front().second.irregular;
        }
        if (irregular > patch_.irregular) return;
        Plan plan;
        plan.edges = edges;
        plan.cost = kIrregularCost * irregular + kChangeCost * change;
        for (const auto* each : ranked) {
            plan.fillings.push_back(&each->front().second);
            plan.cost += each->front().first;
        }
        plans.push_back(plan);
        for (size_t part = 0; part < ranked.size(); part++) {
            if (twinPart_[part] < (int)part) continue;
            for (size_t i = 1; i < ranked[part]->size() && i < most; i++) {
                const auto& [cost, filling] = (*ranked[part])[i];
                Plan other = plan;
                other.fillings[part] = &filling;
                other.cost += cost - ranked[part]->front().first;
                plans.push_back(other);
            }
        }
    }

    static Numbers sideLengths(const Part& part, const Numbers& edges) {
        Numbers lengths;
        for (const Part::Side& side : part.sides) {
            int length = side.edges;
            for (int row : side.rows) length += edges[row];
            lengths.push_back(length);
        }
        return lengths;
    }

    // The patch and two rings of quads round it as a piece of its own, and the guides nearby.
    void gather() {
        Marks& marks = bench_.marks;
        marks.begin(mesh_, patch_.quads);
        Numbers ring, second;
        for (int vertex : patch_.outline)
            for (int quad : mesh_.around[vertex])
                if (marks.markQuad(quad)) ring.push_back(quad);
        for (int quad : ring)
            for (int vertex : mesh_.quads[quad])
                for (int other : mesh_.around[vertex])
                    if (marks.markQuad(other)) second.push_back(other);
        Numbers names;
        auto nameOf = [&](int vertex) {
            const auto [found, isNew] = names_.emplace(vertex, names.size());
            if (isNew) names.push_back(vertex);
            return found->second;
        };
        for (int vertex : patch_.outline) nameOf(vertex);
        for (int vertex : patch_.inside) nameOf(vertex);
        for (const Numbers* quads :
             std::initializer_list<const Numbers*>{&patch_.quads, &ring, &second}) {
            for (int quad : *quads) {
                Quad own;
                for (int k = 0; k < 4; k++) own[k] = nameOf(mesh_.quads[quad][k]);
                old_.quads.push_back(own);
            }
        }
        old_.own = patch_.quads.size();
        old_.scored = old_.own + ring.size();
        for (size_t i = 0; i < names.size(); i++) {
            const int vertex = names[i];
            const bool ofPatch = i < patch_.outline.size() + patch_.inside.size();
            old_.points.push_back(mesh_.points[vertex]);
            old_.valence.push_back(mesh_.rim[vertex] ? -1 : mesh_.valence(vertex));
            old_.irregular.push_back(mesh_.irregular(vertex));
            old_.movable.push_back(ofPatch && mesh_.movable(vertex));
        }
        old_.link(bench_.table);
        gatherGuides();
    }

    void gatherGuides() {
        Vector middle{0, 0, 0};
        for (int vertex : patch_.outline) middle = middle + mesh_.points[vertex];
        middle = (1. / rim_) * middle;
        double radius = 0;
        for (Vector point : old_.points) radius = std::max(radius, length(point - middle));
        const double size = around_.quadSize;
        auto isNear = [&](Vector place, double quads) {
            return length(place - middle) < radius + quads * size;
        };
        const Guides& guides = around_.guides;
        for (size_t i = 0; i < guides.places.size(); i++)
            if (isNear(guides.places[i], 2)) near_.places.push_back(i);
        for (size_t i = 0; i < guides.corners.size(); i++)
            if (isNear(guides.corners[i], 3)) near_.corners.push_back(i);
        for (int vertex : irregular_)
            if (isNear(mesh_.points[vertex], 4) && !names_.count(vertex))
                near_.irregular.push_back(vertex);
        near_.prepare(guides);
    }

    std::vector<Candidate> tryPlans(const std::vector<Plan>& plans, const Score& now) {
        constexpr int kRounds = 5;
        std::vector<Candidate> found;
        std::array<double, kBest> best;
        best.fill(now.total + kWorse);
        for (const Plan& plan : plans) {
            Candidate candidate;
            if (!lay(plan, candidate) || !fits(candidate.piece)) continue;
            surround(candidate);
            for (int round = 0; round < kRounds; round++) even(candidate, nullptr);
            candidate.cost = judge_(candidate.piece, near_, Before(), false, best.back()).total;
            if (candidate.cost > best.back()) continue;
            best.back() = candidate.cost;
            std::sort(best.begin(), best.end());
            found.push_back(std::move(candidate));
        }
        std::sort(found.begin(), found.end(),
                  [](const Candidate& a, const Candidate& b) { return a.cost < b.cost; });
        return found;
    }

    void even(Candidate& candidate, const FacingTree* shape) const {
        drawEven(candidate.piece, around_.quadSize, shape);
        Places& points = candidate.piece.points;
        for (size_t i = rim_; i < candidate.row.size(); i++)
            if (candidate.row[i] >= 0) points[i] = split_.rows[candidate.row[i]].nearest(points[i]);
    }

    // The quads of the patch as the plan wants them. False when it cannot be laid.
    bool lay(const Plan& plan, Candidate& candidate) const {
        for (int i = 0; i < rim_; i++) candidate.add(old_.points[i]);
        layRows(plan, candidate);
        if (ownTwin_) pairRows(candidate);
        for (size_t part = 0; part < split_.parts.size(); part++) {
            if (twinPart_[part] < (int)part) continue;
            if (!layPart(split_.parts[part], plan, *plan.fillings[part], candidate)) return false;
        }
        candidate.piece.own = candidate.piece.quads.size();
        return true;
    }

    int nameOf(int vertex, Candidate& candidate) const {
        const int own = names_.at(vertex);
        if (own < rim_) return own;
        const auto [node, isNew] = candidate.nodes.emplace(vertex, 0);
        if (isNew) {
            node->second = candidate.add(mesh_.points[vertex]);
            candidate.held.push_back(node->second);
        }
        return node->second;
    }

    void layRows(const Plan& plan, Candidate& candidate) const {
        for (int node : split_.nodes) nameOf(node, candidate);
        for (size_t number = 0; number < split_.rows.size(); number++) {
            const GuideRow& row = split_.rows[number];
            const int edges = plan.edges[number];
            Numbers names{nameOf(row.vertices.front(), candidate)};
            for (int i = 1; i < edges; i++) {
                names.push_back(candidate.add(row.at(i / (double)edges), number));
                candidate.held.push_back(names.back());
            }
            names.push_back(nameOf(row.vertices.back(), candidate));
            for (int i = 0; i < edges; i++)
                candidate.guideEdges.push_back({names[i], names[i + 1]});
            candidate.rowNames.push_back(std::move(names));
        }
    }

    void pairRows(Candidate& candidate) const {
        for (int i = 0; i < rim_; i++) candidate.mates[i] = twinRim_[i];
        for (int node : split_.nodes)
            candidate.mates[nameOf(node, candidate)] = nameOf(mesh_.mates[node], candidate);
        for (size_t row = 0; row < split_.rows.size(); row++) {
            const Numbers &own = candidate.rowNames[row], &twin = candidate.rowNames[twinRow_[row]];
            for (size_t i = 0; i < own.size(); i++)
                candidate.mates[own[i]] = twin[rowTurned_[row] ? twin.size() - 1 - i : i];
        }
    }

    bool layPart(const Part& part, const Plan& plan, const Filling& filling,
                 Candidate& candidate) const {
        Numbers names;
        for (const Part::Stretch& stretch : part.ring) {
            if (stretch.kind == Part::Stretch::kVertex) {
                names.push_back(nameOf(stretch.number, candidate));
                continue;
            }
            const Numbers& row = candidate.rowNames[stretch.number];
            if (stretch.kind == Part::Stretch::kRow)
                names.insert(names.end(), row.begin() + 1, row.end() - 1);
            else
                names.insert(names.end(), row.rbegin() + 1, row.rend() - 1);
        }
        const Numbers lengths = sideLengths(part, plan.edges);
        const int around = names.size();
        if (std::accumulate(lengths.begin(), lengths.end(), 0) != around) return false;
        const Weaver woven(lengths, filling);
        Places& points = candidate.piece.points;
        Places outline;
        for (int name : names) outline.push_back(points[name]);
        FlatPlaces flat;
        if (!layFlat(outline, around, woven.quads, woven.vertices, flat)) return false;
        for (int i = around; i < woven.vertices; i++)
            names.push_back(candidate.add(lifted(flat[i], part.flat, part.corners, part.points)));
        for (const Quad& quad : woven.quads)
            candidate.piece.quads.push_back(
                {names[quad[0]], names[quad[1]], names[quad[2]], names[quad[3]]});
        if (ownTwin_) layTwin(woven, names, around, candidate);
        return true;
    }

    // The part that is the twin of this one, `around`: how many vertices its outline has.
    void layTwin(const Weaver& woven, const Numbers& names, int around,
                 Candidate& candidate) const {
        auto& mates = candidate.mates;
        for (size_t i = around; i < names.size(); i++) {
            const int twin = candidate.add(around_.flipped(candidate.piece.points[names[i]]));
            mates[names[i]] = twin;
            mates[twin] = names[i];
        }
        for (const Quad& quad : woven.quads)
            candidate.piece.quads.push_back({mates[names[quad[3]]], mates[names[quad[2]]],
                                             mates[names[quad[1]]], mates[names[quad[0]]]});
    }

    // Not many more or fewer quads than before, and no edge that is there already.
    bool fits(const Piece& piece) const {
        constexpr double kMore = 1.7;
        const int before = patch_.quads.size();
        if (piece.own > kMore * before + 2 || piece.own * kMore + 2 < before) return false;
        SideTable& uses = bench_.table;
        uses.open(4 * piece.quads.size());
        for (const Quad& quad : piece.quads) {
            for (int k = 0; k < 4; k++) {
                const auto [low, high] = std::minmax({quad[k], quad[(k + 1) % 4]});
                if (++uses.at(low, high) > 2) return false;
            }
        }
        for (const Quad& quad : piece.quads)
            for (int k = 0; k < 4; k++)
                if (isDoubled(quad[k], quad[(k + 1) % 4])) return false;
        return true;
    }

    // Whether an edge right across the patch is there outside too.
    bool isDoubled(int from, int to) const {
        if (from >= rim_ || to >= rim_) return false;
        const int apart = (to - from + rim_) % rim_;
        if (apart == 1 || apart == rim_ - 1) return false;
        const int one = patch_.outline[from], other = patch_.outline[to];
        for (int quad : mesh_.around[one])
            if (hasEdge(mesh_.quads[quad], one, other) &&
                std::find(patch_.quads.begin(), patch_.quads.end(), quad) == patch_.quads.end())
                return true;
        return false;
    }

    // The two rings of quads round the patch, and what the score asks of each vertex.
    void surround(Candidate& candidate) const {
        Piece& piece = candidate.piece;
        const int laid = piece.points.size(), before = rim_ + (int)patch_.inside.size();
        const int moved = laid - before;
        candidate.added = laid - rim_;
        piece.points.insert(piece.points.end(), old_.points.begin() + before, old_.points.end());
        for (size_t i = old_.own; i < old_.quads.size(); i++) {
            Quad quad = old_.quads[i];
            for (int& vertex : quad)
                if (vertex >= rim_) vertex += moved;
            piece.quads.push_back(quad);
        }
        piece.scored = piece.own + old_.scored - old_.own;
        piece.valence.assign(piece.points.size(), 0);
        piece.movable.assign(piece.points.size(), 0);
        piece.irregular.assign(piece.points.size(), 0);
        for (int i = 0; i < piece.own; i++)
            for (int vertex : piece.quads[i]) piece.valence[vertex]++;
        for (int i = 0; i < rim_; i++) {
            piece.valence[i] = old_.valence[i];
            piece.movable[i] = old_.movable[i];
            piece.irregular[i] = old_.irregular[i];
        }
        for (int i = rim_; i < laid; i++) {
            piece.movable[i] = 1;
            piece.irregular[i] = piece.valence[i] != 4;
        }
        for (const auto& node : candidate.nodes) piece.movable[node.second] = 0;
        for (size_t i = before; i < old_.points.size(); i++) {
            piece.valence[i + moved] = old_.valence[i];
            piece.irregular[i + moved] = old_.irregular[i];
        }
        piece.link(bench_.table);
    }

    // What is there now counts as it is or drawn even, whichever is better.
    double costNow(const Score& now) const {
        constexpr int kRounds = 8;
        Piece even = old_;
        for (int round = 0; round < kRounds; round++) {
            drawToGuides(even, around_.guides, near_, around_.quadSize, kPull);
            drawEven(even, around_.quadSize, &around_.shape);
        }
        return std::min(now.total, judge_(even, near_, Before(), true, now.total).total);
    }

    std::vector<Edit> paying(std::vector<Candidate>& candidates, const Score& now) const {
        const double cost = costNow(now);
        const Before before{now.sharpest, std::max(now.away, now.farthest > .5 ? 9. : 0.)};
        std::vector<Edit> edits;
        for (size_t i = 0; i < candidates.size() && i < kBest; i++) {
            Candidate& candidate = candidates[i];
            if (candidate.cost > cost + kWorse) break;
            if (!settled(candidate, cost)) continue;
            const Score score = judge_(candidate.piece, near_, before, true, cost - kLeastGain);
            const double gain = cost - score.total;
            if (gain <= kLeastGain || score.lost > now.lost + kMostLost || !score.sound) continue;
            if (ownTwin_) mirror(candidate);
            if (cutsAway(candidate.piece)) continue;
            edits.push_back(asEdit(candidate, gain));
        }
        return edits;
    }

    // Drawn even on the shape, with the rows beside guides on them. False when it is so far from
    // paying half way that it never does.
    bool settled(Candidate& candidate, double cost) const {
        constexpr int kRounds = 14, kFirstLook = 4, kSecondLook = 7;
        constexpr double kFirstHope = 8, kSecondHope = 5;
        for (int round = 0; round < kRounds; round++) {
            if (round == kFirstLook || round == kSecondLook) {
                const double most = cost + (round == kFirstLook ? kFirstHope : kSecondHope);
                if (judge_(candidate.piece, near_, Before(), false, most).total > most)
                    return false;
            }
            if (round > 1)
                drawToGuides(candidate.piece, around_.guides, near_, around_.quadSize, kPull);
            even(candidate, &around_.shape);
        }
        return true;
    }

    void mirror(Candidate& candidate) const {
        Places& points = candidate.piece.points;
        for (const auto& [one, other] : candidate.mates) {
            if (one > other || !candidate.piece.movable[one]) continue;
            if (one == other) {
                points[one].x = around_.mirror;
                continue;
            }
            points[one] = .5 * (points[one] + around_.flipped(points[other]));
            points[other] = around_.flipped(points[one]);
        }
    }

    // Whether a vertex that was there is far from all that takes its place.
    bool cutsAway(const Piece& piece) const {
        const double most = .45 * around_.quadSize;
        for (int i = 0; i < rim_ + (int)patch_.inside.size(); i++) {
            const Vector was = old_.points[i];
            double away = 9e9;
            for (int quad = 0; quad < piece.own && away > most; quad++) {
                const Quad& corners = piece.quads[quad];
                for (int half = 0; half < 2; half++) {
                    const Vector on = TriangleTree::onTriangle(was, piece.points[corners[0]],
                                                               piece.points[corners[1 + half]],
                                                               piece.points[corners[2 + half]]);
                    away = std::min(away, length(on - was));
                }
            }
            if (away > most) return true;
        }
        return false;
    }

    Edit asEdit(const Candidate& candidate, double gain) const {
        const Piece& piece = candidate.piece;
        const auto rim = piece.points.begin() + rim_;
        Edit edit;
        edit.patch = patch_;
        edit.quads.assign(piece.quads.begin(), piece.quads.begin() + piece.own);
        edit.outline.assign(piece.points.begin(), rim);
        edit.added.assign(rim, rim + candidate.added);
        edit.guideEdges = candidate.guideEdges;
        edit.held = candidate.held;
        edit.gain = gain;
        edit.onBothSides = twoSided_;
        if (ownTwin_) {
            edit.mates.assign(rim_ + candidate.added, -1);
            for (const auto& [one, other] : candidate.mates) edit.mates[one] = other;
        }
        return edit;
    }

    const RefillMesh& mesh_;
    const Surroundings& around_;
    const Numbers& irregular_;
    RankedFillings& fillings_;
    const Patch& patch_;
    Bench& bench_;
    const Judge judge_;
    // How many vertices the outline has: they come first in every numbering here.
    const int rim_;
    bool twoSided_ = false, ownTwin_ = false;

    Split split_;
    Numbers twinRim_, twinRow_, twinPart_;
    std::vector<char> rowTurned_;

    // The patch as it is with what lies round it, and the number of each vertex in it.
    Piece old_;
    std::unordered_map<int, int> names_;
    NearGuides near_;
};

}  // namespace
