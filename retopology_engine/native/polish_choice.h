// The best filling of an area: every one is laid and eased a little, the best ones a good deal.
#pragma once
#include <optional>
#include <vector>

#include "polish_judge.h"

namespace {

// How many fillings of an area are tried.
constexpr size_t kMostFillings = 40;
// How many are eased a little, and how many of these a good deal.
constexpr int kFewRounds = 8, kManyRounds = 25;
constexpr size_t kBest = 5;
// How much worse than the area as it is a filling may look when it is eased a little.
constexpr double kHopeful = 4;
// How far a filling may leave the shape of the area, in quads: so much, or a little more than now.
constexpr double kMostAway = .3, kMoreAway = .02;
struct Better {
    double gain;
    int irregular;
    Filling filling;
    Patch patch;
};

// The fillings of an outline, evenly picked when there are too many.
std::vector<Filling> someFillings(const Numbers& lengths) {
    std::vector<Filling> all = fillingsOf(lengths), some;
    if (all.size() <= kMostFillings) return all;
    const double step = (all.size() - 1) / double(kMostFillings - 1);
    for (size_t i = 0; i + 1 < kMostFillings; i++) some.push_back(all[int(i * step)]);
    some.push_back(all.back());
    return some;
}

class AreaChoice {
  public:
    AreaChoice(const PolishWorld& world, const Area& area)
        : world_(world),
          area_(area),
          judge_(world, area),
          fillings_(someFillings(area.patch.lengths)) {}

    std::optional<Better> best() {
        Numbers hopeful = hopefulOnes();
        if (hopeful.empty()) return std::nullopt;
        const AreaMark now = asItIs(kManyRounds);
        std::vector<Tried> tried;
        for (int number : hopeful)
            if (const auto mark = marked(number, kManyRounds, AreaJudge::kAnything))
                tried.push_back({number, *mark});
        inOrder(tried);
        for (const Tried& one : tried) {
            const AreaMark& mark = one.mark;
            // Nothing that the shape or the guides had may be lost.
            if (mark.guidesLost > now.guidesLost || mark.folds > now.folds ||
                mark.away > std::max(kMostAway, now.away + kMoreAway) ||
                mark.irregular >= now.irregular)
                continue;
            return Better{now.score - mark.score, mark.irregular, fillings_[one.number],
                          area_.patch};
        }
        return std::nullopt;
    }

  private:
    struct Tried {
        int number;
        AreaMark mark;
    };

    const PolishWorld& world_;
    const Area& area_;
    AreaJudge judge_;
    const std::vector<Filling> fillings_;

    static void inOrder(std::vector<Tried>& tried) {
        std::stable_sort(tried.begin(), tried.end(), [](const Tried& one, const Tried& other) {
            return one.mark.score < other.mark.score;
        });
    }

    AreaMark asItIs(int rounds) {
        EasyMesh mesh = area_.mesh;
        AreaEasing(world_, mesh).run(rounds);
        return judge_.first(mesh, area_.quadCount);
    }

    std::optional<AreaMark> marked(int number, int rounds, double worst) {
        std::optional<LaidArea> laid = laidAs(world_, area_, fillings_[number]);
        AreaMark mark;
        if (!laid) return std::nullopt;
        AreaEasing(world_, laid->mesh).run(rounds);
        if (!judge_.give(laid->mesh, laid->quadCount, worst, mark)) return std::nullopt;
        return mark;
    }

    // The best ones after a little easing, the best first. Those that can cost least are tried
    // first, so that the others can be left out before they are laid.
    Numbers hopefulOnes() {
        const double enough = asItIs(kFewRounds).score + kHopeful;
        std::vector<double> least;
        Numbers order;
        for (size_t i = 0; i < fillings_.size(); i++) {
            least.push_back(judge_.least(fillings_[i]));
            order.push_back(i);
        }
        std::stable_sort(order.begin(), order.end(),
                         [&](int one, int other) { return least[one] < least[other]; });
        std::vector<Tried> tried;
        Numbers left_out;
        for (int number : order) {
            const double worst = std::min(enough, worstOfBest(tried));
            if (least[number] <= worst + AreaJudge::kRounding) {
                if (const auto mark = marked(number, kFewRounds, worst)) {
                    tried.push_back({number, *mark});
                    continue;
                }
            }
            left_out.push_back(number);
        }
        if (tried.empty()) return {};
        // Where one is good enough the best ones are taken, the others among them.
        if (tried.size() < kBest) {
            for (int number : left_out) {
                const double worst = worstOfBest(tried);
                if (least[number] > worst + AreaJudge::kRounding) continue;
                if (const auto mark = marked(number, kFewRounds, worst))
                    tried.push_back({number, *mark});
            }
        }
        std::sort(tried.begin(), tried.end(),
                  [](const Tried& one, const Tried& other) { return one.number < other.number; });
        inOrder(tried);
        if (tried[0].mark.score > enough) return {};
        Numbers best;
        for (size_t i = 0; i < std::min(tried.size(), kBest); i++) best.push_back(tried[i].number);
        return best;
    }

    static double worstOfBest(const std::vector<Tried>& tried) {
        if (tried.size() < kBest) return AreaJudge::kAnything;
        std::vector<double> scores;
        for (const Tried& one : tried) scores.push_back(one.mark.score);
        std::nth_element(scores.begin(), scores.begin() + kBest - 1, scores.end());
        return scores[kBest - 1];
    }
};

}  // namespace
