// The ways to lay a disc of quads again so that a row runs along a guide: the disc is cut in two
// along the guide, and each half is filled on its own.
#pragma once
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <set>

#include "line_mesh.h"
#include "line_world.h"

namespace {

// A stretch of a guide from its place `first` to `last`, and the wider one round it that shows
// which quads belong to it.
struct GuideStretch {
    int first, last, widerFirst, widerLast, guide;
};

struct RowFilling {
    std::vector<Quad> quads;
    // The outline of the disc first, then the new vertices.
    Places points;
    // The new row, from one vertex of the outline to another.
    Numbers cut;
};

class LineFillings {
  public:
    // `begins`: where each guide begins among the places, and where the last one ends.
    LineFillings(const LineWorld& world, Numbers begins, std::vector<char> closed)
        : world(world), begins(std::move(begins)), closed(std::move(closed)) {}

    // The most promising ones first. Many threads may ask at once.
    std::vector<RowFilling> operator()(const LineMesh& mesh, const Disc& disc,
                                       const GuideStretch& stretch) {
        const Cutting cutting(world, mesh, disc, guideRound(stretch), stretch.last - stretch.first,
                              margin());
        std::vector<Choice> choices = choicesOf(cutting);
        std::sort(choices.begin(), choices.end(), [](const Choice& one, const Choice& other) {
            return std::tie(one.cost, one.plan, one.number) <
                   std::tie(other.cost, other.plan, other.number);
        });
        if (choices.size() > kMost) choices.resize(kMost);
        std::vector<RowFilling> found;
        for (const Choice& choice : choices) {
            RowFilling filling;
            if (laid(cutting, choice, filling)) found.push_back(std::move(filling));
        }
        return found;
    }

  private:
    static constexpr size_t kMost = 7;
    // In quads: how far the guide is followed beyond both ends of the stretch.
    static constexpr double kMargin = 5;

    // One half of a disc: its outline by the numbers of a filling, and the lengths of its sides.
    struct Half {
        Numbers names, sides;
    };

    // A cut from one vertex of the outline to another, by so many edges.
    struct Plan {
        double cost;
        int edges, from, to;
    };

    struct Choice {
        double cost;
        int plan, number;
        std::shared_ptr<const Half> left, right;
        std::shared_ptr<const Places> onCut;
        int from, to;
        const Filling *leftFilling, *rightFilling;
    };

    // A disc and the guide that goes through it.
    class Cutting {
      public:
        Places outline;

        Cutting(const LineWorld& world, const LineMesh& mesh, const Disc& disc, Places given,
                int length, int margin)
            : world(world),
              mesh(mesh),
              disc(disc),
              line(std::move(given)),
              nearest(disc.outline.size()),
              away(disc.outline.size()),
              begin(margin),
              end(margin + length) {
            for (int vertex : disc.outline) outline.push_back(mesh.points[vertex]);
            for (size_t i = 0; i < outline.size(); i++) {
                double least = 1e300;
                for (size_t k = 0; k < line.size(); k++) {
                    const Vector way = outline[i] - line[k];
                    const double squared = dot(way, way);
                    if (squared < least) {
                        least = squared;
                        nearest[i] = k;
                    }
                }
                away[i] = std::sqrt(least) / world.quad;
            }
        }

        // The least that a plan can cost is known before the ways to fill its halves are.
        std::vector<Plan> plans() const {
            std::vector<Plan> found;
            const auto [starts, ends] = endsOfCuts();
            for (int from : starts)
                for (int to : ends)
                    if (from != to && nearest[to] - nearest[from] >= 2) addPlans(from, to, found);
            std::stable_sort(found.begin(), found.end(), [](const Plan& one, const Plan& other) {
                return one.cost < other.cost;
            });
            return found;
        }

        // The places of the vertices inside the cut, at even steps on the guide.
        Places onCut(const Plan& plan) const {
            const int steps = nearest[plan.to] - nearest[plan.from];
            Places places;
            for (int i = 1; i < plan.edges; i++)
                places.push_back(line[nearest[plan.from] +
                                      (int)std::nearbyint(i * (steps / (double)plan.edges))]);
            return places;
        }

        // The part of the outline that begins at `from`, closed by the cut. The vertices of the
        // cut come after those of the outline.
        Half half(int from, int length, int cut, bool back) const {
            const int count = outline.size();
            Half own;
            for (int i = 0; i <= length; i++) own.names.push_back((from + i) % count);
            for (int i = 0; i < cut - 1; i++)
                own.names.push_back(back ? count + cut - 2 - i : count + i);
            int corner = 0;
            for (int i = 1; i <= length; i++) {
                if (i < length && disc.used[(from + i) % count] != 1) continue;
                own.sides.push_back(i - corner);
                corner = i;
            }
            own.sides.push_back((int)own.names.size() - corner);
            return own;
        }

      private:
        const LineWorld& world;
        const LineMesh& mesh;
        const Disc& disc;
        const Places line;
        // For each vertex of the outline the nearest place of the guide, and how far that is in
        // quads.
        Numbers nearest;
        std::vector<double> away;
        // The stretch among the places of the guide.
        const int begin, end;

        // Two places of the outline where a cut may begin, and two where it may end.
        std::pair<Numbers, Numbers> endsOfCuts() const {
            constexpr double kFar = .8, kFartherIsBetter = .02;
            std::vector<std::pair<double, int>> starts, ends;
            for (int i = 0; i < (int)outline.size(); i++) {
                const int at = nearest[i];
                if (disc.used[i] != 2 || away[i] >= kFar || at < 1 || at >= (int)line.size() - 1)
                    continue;
                if (at <= begin + 1) starts.push_back({away[i] - kFartherIsBetter * at, i});
                if (at >= end - 1) ends.push_back({away[i] + kFartherIsBetter * at, i});
            }
            return {bestTwo(starts), bestTwo(ends)};
        }

        static Numbers bestTwo(std::vector<std::pair<double, int>>& rated) {
            std::sort(rated.begin(), rated.end());
            Numbers best;
            for (size_t i = 0; i < rated.size() && i < 2; i++) best.push_back(rated[i].second);
            return best;
        }

        void addPlans(int from, int to, std::vector<Plan>& found) const {
            constexpr double kLength = 14, kAway = 4, kFewest = .7, kMostEdges = 1.4;
            double length = 0;
            for (int i = nearest[from]; i < nearest[to]; i++)
                length += ::length(line[i + 1] - line[i]);
            const double wanted = length / world.quad;
            const int count = outline.size(), left = ((to - from) % count + count) % count;
            const int right = count - left;
            for (int edges = std::max(1, (int)(wanted * kFewest));
                 edges < (int)(wanted * kMostEdges) + 2; edges++) {
                if ((left + edges) % 2 || (right + edges) % 2) continue;
                if (edges == 1 && isEdgeOutside(disc.outline[from], disc.outline[to])) continue;
                found.push_back({kLength * std::fabs(std::log(edges / wanted)) +
                                     kAway * (away[from] + away[to]),
                                 edges, from, to});
            }
        }

        // Whether the mesh has this edge, but no quad of the disc has both of its ends.
        bool isEdgeOutside(int one, int other) const {
            bool isEdge = false, isInDisc = false;
            for (int i : mesh.around[one]) {
                const Quad& quad = mesh.quads[i];
                const auto at = std::find(quad.begin(), quad.end(), other);
                if (at == quad.end()) continue;
                const int apart = at - std::find(quad.begin(), quad.end(), one);
                isEdge |= std::abs(apart) != 2;
                isInDisc |= std::binary_search(disc.quads.begin(), disc.quads.end(), i);
            }
            return isEdge && !isInDisc;
        }
    };

    const LineWorld& world;
    const Numbers begins;
    const std::vector<char> closed;
    std::map<Numbers, std::vector<Filling>> known;
    std::mutex guard;

    int margin() const { return kMargin * world.quad / world.step; }

    // The guide well beyond both ends of the stretch: round again where it is closed, and straight
    // on where it stops.
    Places guideRound(const GuideStretch& stretch) const {
        const int begin = begins[stretch.guide], end = begins[stretch.guide + 1];
        Places line;
        for (int i = stretch.first - margin(); i <= stretch.last + margin(); i++) {
            if (closed[stretch.guide]) {
                const int round = end - begin - 1;
                line.push_back(world.places[begin + ((i - begin) % round + round) % round]);
            } else if (i < begin) {
                line.push_back(world.places[begin] +
                               ((i - begin) * world.step) * world.ways[begin]);
            } else if (i >= end) {
                line.push_back(world.places[end - 1] +
                               ((i - end + 1) * world.step) * world.ways[end - 1]);
            } else {
                line.push_back(world.places[i]);
            }
        }
        return line;
    }

    // Once enough ways are better than the least that the next plan can cost, the rest is not
    // looked at.
    std::vector<Choice> choicesOf(const Cutting& cutting) {
        constexpr double kIrregular = 7;
        std::vector<Choice> choices;
        std::multiset<double> costs;
        int number = 0;
        for (const Plan& plan : cutting.plans()) {
            if (costs.size() >= kMost && plan.cost > *std::next(costs.begin(), kMost - 1)) break;
            const int count = cutting.outline.size();
            const int length = ((plan.to - plan.from) % count + count) % count;
            const auto left =
                std::make_shared<Half>(cutting.half(plan.from, length, plan.edges, true));
            const auto right =
                std::make_shared<Half>(cutting.half(plan.to, count - length, plan.edges, false));
            const auto onCut = std::make_shared<Places>(cutting.onCut(plan));
            Places points = cutting.outline;
            points.insert(points.end(), onCut->begin(), onCut->end());
            const auto leftFillings = bestTwo(*left, points);
            const auto rightFillings = bestTwo(*right, points);
            int within = 0;
            for (const Filling* one : leftFillings) {
                for (const Filling* other : rightFillings) {
                    const double cost =
                        kIrregular * (one->irregular + other->irregular) + plan.cost;
                    costs.insert(cost);
                    choices.push_back({cost, number, within++, left, right, onCut, plan.from,
                                       plan.to, one, other});
                }
            }
            number++;
        }
        return choices;
    }

    const std::vector<Filling>& fillings(const Numbers& sides) {
        const std::lock_guard<std::mutex> lock(guard);
        const auto [place, isNew] = known.try_emplace(sides);
        if (isNew) place->second = fillingsOf(sides);
        return place->second;
    }

    // The two that suit these places best: a cut as long as its ends are apart, and spokes of
    // like lengths.
    std::vector<const Filling*> bestTwo(const Half& half, const Places& points) {
        constexpr int kLongestSide = 14, kMostSides = 6;
        const Numbers& sides = half.sides;
        if (sides.size() > kMostSides || sides.size() < 2 ||
            *std::max_element(sides.begin(), sides.end()) > kLongestSide)
            return {};
        const std::vector<Filling>& all = fillings(sides);
        std::vector<const Filling*> best;
        if (all.size() <= 1) {
            for (const Filling& one : all) best.push_back(&one);
            return best;
        }
        const Numbers& names = half.names;
        const int count = names.size();
        double edge = 0;
        for (int i = 0; i < count; i++)
            edge += length(points[names[i]] - points[names[(i + 1) % count]]);
        edge /= count;
        Numbers corners{0};
        for (int side : sides) corners.push_back(corners.back() + side);
        std::vector<std::pair<double, int>> rated;
        for (size_t i = 0; i < all.size(); i++) {
            const Filling& one = all[i];
            const Vector from = points[names[corners[one.one] + one.alongOne]];
            const Vector to = points[names[(corners[one.other] + one.alongOther) % count]];
            const double wrong =
                std::fabs(std::log(one.cut * edge / std::max(length(from - to), 1e-9)));
            rated.push_back({wrong + unevenness(one), (int)i});
        }
        std::partial_sort(rated.begin(), rated.begin() + 2, rated.end());
        return {&all[rated[0].second], &all[rated[1].second]};
    }

    static double unevenness(const Filling& filling) {
        double mean = 0, squares = 0;
        for (const Numbers* spokes : {&filling.inner, &filling.outer})
            for (int length : *spokes) mean += length;
        const int count = filling.inner.size() + filling.outer.size();
        mean /= count;
        for (const Numbers* spokes : {&filling.inner, &filling.outer})
            for (int length : *spokes) squares += (length - mean) * (length - mean);
        return .3 * std::sqrt(squares / count) / mean;
    }

    static bool laid(const Cutting& cutting, const Choice& choice, RowFilling& filling) {
        filling.points = cutting.outline;
        filling.points.insert(filling.points.end(), choice.onCut->begin(), choice.onCut->end());
        int vertices = filling.points.size();
        for (bool isRight : {false, true}) {
            const Half& half = isRight ? *choice.right : *choice.left;
            const Weaver weaver(half.sides, isRight ? *choice.rightFilling : *choice.leftFilling);
            const int outline = half.names.size();
            for (const Quad& own : weaver.quads) {
                Quad quad;
                for (int k = 0; k < 4; k++)
                    quad[k] = own[k] < outline ? half.names[own[k]] : vertices + own[k] - outline;
                for (int one = 0; one < 4; one++)
                    for (int other = 0; other < one; other++)
                        if (quad[one] == quad[other]) return false;
                filling.quads.push_back(quad);
            }
            vertices += weaver.vertices - outline;
        }
        if (!addMiddles(filling, vertices)) return false;
        filling.cut.push_back(choice.from);
        for (size_t i = 0; i < choice.onCut->size(); i++)
            filling.cut.push_back(cutting.outline.size() + i);
        filling.cut.push_back(choice.to);
        return true;
    }

    // Every vertex that has no place yet begins in the middle of those beside it.
    static bool addMiddles(RowFilling& filling, int vertices) {
        const int placed = filling.points.size(), count = vertices - placed;
        std::set<std::array<int, 2>> edges;
        for (const Quad& quad : filling.quads) {
            for (int k = 0; k < 4; k++) {
                const auto [low, high] = std::minmax(quad[k], quad[(k + 1) & 3]);
                if (high >= placed) edges.insert({low, high});
            }
        }
        std::vector<double> system(count * count, 0.);
        Places right(count, Vector{0, 0, 0});
        for (const auto& [low, high] : edges) {
            const int one = low - placed, other = high - placed;
            system[other * count + other]++;
            if (one >= 0) {
                system[one * count + one]++;
                system[one * count + other] = system[other * count + one] = -1;
            } else {
                right[other] = right[other] + filling.points[low];
            }
        }
        for (int i = 0; i < count; i++) {
            const double pivot = system[i * count + i];
            if (pivot < 1e-12) return false;
            for (int row = i + 1; row < count; row++) {
                const double factor = system[row * count + i] / pivot;
                if (factor == 0) continue;
                for (int k = i; k < count; k++)
                    system[row * count + k] -= factor * system[i * count + k];
                right[row] = right[row] - factor * right[i];
            }
        }
        for (int i = count - 1; i >= 0; i--) {
            for (int k = i + 1; k < count; k++)
                right[i] = right[i] - system[i * count + k] * right[k];
            right[i] = (1 / system[i * count + i]) * right[i];
        }
        filling.points.insert(filling.points.end(), right.begin(), right.end());
        return true;
    }
};

}  // namespace
