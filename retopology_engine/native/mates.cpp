// The search of mates.py. The quads of one side are laid over the other from many beginnings; the
// coverings that fit best say which quad, and then which vertex, is whose equal.
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "api.h"
#include "quad_folds.h"

namespace {

// In quads: how near a quad must lie to its mirror image to begin with, how far off a pair may be
// to count for a covering, and from where on it counts against it.
constexpr double kBegin = .35, kFits = .5, kMisfits = .7;

struct Mirror {
    const Vector *points, *mirrored;
    // For each quad the one nearest to its mirror image and how far it is, in quads, and the quads
    // by that, the nearest first.
    const int* nearest;
    const double* away;
    const int* order;
    const char* barred;
    double quad;
    // In quads, the farthest that two mates may be apart.
    double reach;
    int tries;
};

struct Covering {
    struct Match {
        int quad, mate, turn;
    };
    std::vector<Match> matches;
    int worth = 0;
};

class Coverings {
  public:
    Coverings(Quads quads, const Mirror& mirror)
        : quads_(quads),
          mirror_(mirror),
          middles_(middles(mirror.points)),
          mirroredMiddles_(middles(mirror.mirrored)),
          across_(4 * (size_t)quads.count, -1),
          mate_(quads.count, -1),
          mateOf_(quads.count, -1),
          turn_(quads.count) {
        findAcross();
    }

    std::vector<Covering> best() {
        std::vector<Covering> found;
        std::vector<char> done(quads_.count, 0);
        for (int i = 0; i < quads_.count && (int)found.size() < mirror_.tries; i++) {
            const int first = mirror_.order[i];
            if (mirror_.away[first] > kBegin) break;
            if (done[first]) continue;
            found.push_back(from(first));
            for (const auto& match : found.back().matches)
                if (misfit(match) < kFits) done[match.quad] = 1;
        }
        std::stable_sort(found.begin(), found.end(),
                         [](const Covering& a, const Covering& b) { return a.worth > b.worth; });
        return found;
    }

  private:
    std::vector<Vector> middles(const Vector* points) const {
        std::vector<Vector> middles(quads_.count);
        for (int i = 0; i < quads_.count; i++) {
            const int* quad = quads_[i];
            Vector sum = points[quad[0]] + points[quad[1]] + points[quad[2]] + points[quad[3]];
            middles[i] = {sum.x / 4, sum.y / 4, sum.z / 4};
        }
        return middles;
    }

    // The side of another quad that runs along each side the other way: the last that does.
    void findAcross() {
        auto key = [](int from, int to) { return ((std::uint64_t)from << 32) | (std::uint32_t)to; };
        std::unordered_map<std::uint64_t, int> sides;
        sides.reserve(across_.size());
        for (int i = 0; i < quads_.count; i++)
            for (int k = 0; k < 4 && !mirror_.barred[i]; k++)
                sides[key(quads_[i][k], quads_[i][(k + 1) % 4])] = 4 * i + k;
        for (int i = 0; i < quads_.count; i++) {
            for (int k = 0; k < 4; k++) {
                auto found = sides.find(key(quads_[i][(k + 1) % 4], quads_[i][k]));
                if (found != sides.end()) across_[4 * i + k] = found->second;
            }
        }
    }

    double misfit(const Covering::Match& match) const {
        return length(mirroredMiddles_[match.quad] - middles_[match.mate]) / mirror_.quad;
    }

    // Which corner of the mate lies on the first corner of the quad.
    int bestTurn(int quad, int mate) const {
        double least = 1e300;
        int best = 0;
        for (int turn = 0; turn < 4; turn++) {
            double sum = 0;
            for (int k = 0; k < 4; k++)
                sum += length(mirror_.mirrored[quads_[quad][k]] -
                              mirror_.points[quads_[mate][(turn - k) & 3]]);
            if (sum < least) {
                least = sum;
                best = turn;
            }
        }
        return best;
    }

    Covering from(int first) {
        Covering covering;
        std::vector<int> waiting;
        auto match = [&](int quad, int mate, int turn) {
            mate_[quad] = mate;
            turn_[quad] = turn;
            mateOf_[mate] = quad;
            waiting.push_back(quad);
        };
        match(first, mirror_.nearest[first], bestTurn(first, mirror_.nearest[first]));
        for (size_t next = 0; next < waiting.size(); next++) {
            const int quad = waiting[next], mate = mate_[quad], turn = turn_[quad];
            for (int k = 0; k < 4; k++) {
                int side = across_[4 * quad + k], other = across_[4 * mate + ((turn - k - 1) & 3)];
                if (side < 0 || other < 0 || mate_[side / 4] >= 0 || mateOf_[other / 4] >= 0)
                    continue;
                Vector gap = mirroredMiddles_[side / 4] - middles_[other / 4];
                if (length(gap) > mirror_.reach * mirror_.quad) continue;
                match(side / 4, other / 4, ((side & 3) + (other & 3) + 1) & 3);
            }
        }
        for (int quad : waiting) {
            covering.matches.push_back({quad, mate_[quad], turn_[quad]});
            double away = misfit(covering.matches.back());
            covering.worth += (away < kFits) - (away > kMisfits);
        }
        for (int quad : waiting) {
            mateOf_[mate_[quad]] = -1;
            mate_[quad] = -1;
        }
        return covering;
    }

    Quads quads_;
    const Mirror& mirror_;
    std::vector<Vector> middles_, mirroredMiddles_;
    std::vector<int> across_, mate_, mateOf_, turn_;
};

// What the quads round a vertex say about its mate. The first one named wins when they are even.
struct Votes {
    std::vector<std::pair<int, int>> named;

    void add(int mate) {
        for (auto& [vertex, count] : named) {
            if (vertex == mate) {
                count++;
                return;
            }
        }
        named.push_back({mate, 1});
    }
    int winner() const {
        int most = 0, winner = -1;
        for (const auto& [vertex, count] : named) {
            if (count > most) {
                most = count;
                winner = vertex;
            }
        }
        return winner;
    }
};

}  // namespace

// The mate of every vertex, or -1. `barred`: the quads that have none.
API void mates_of(int points, const double* places, const double* mirrored, int quads,
                  const int* corners, const char* barred, const int* nearest, const double* away,
                  const int* order, double quad, double reach, int tries, int* mates) {
    const Quads all{quads, corners};
    const Mirror mirror{
        vectors(places), vectors(mirrored), nearest, away, order, barred, quad, reach, tries};
    std::vector<char> counted(quads, 0);
    std::vector<Votes> votes(points);
    for (const Covering& covering : Coverings(all, mirror).best()) {
        for (const auto& match : covering.matches) {
            if (counted[match.quad]) continue;
            counted[match.quad] = 1;
            for (int k = 0; k < 4; k++)
                votes[all[match.quad][k]].add(all[match.mate][(match.turn - k) & 3]);
        }
    }
    std::vector<int> winners(points);
    for (int i = 0; i < points; i++) winners[i] = votes[i].winner();
    for (int i = 0; i < points; i++)
        mates[i] = winners[i] >= 0 && winners[winners[i]] == i ? winners[i] : -1;
}
