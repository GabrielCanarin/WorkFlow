// Looks for a better way to lay the quads round one stretch of a guide. Every way is laid as a
// piece of its own, eased and judged; nothing of the mesh changes here.
#pragma once
#include <memory>

#include "line_fillings.h"
#include "piece_cost.h"
#include "place_cells.h"
#include "shared_trials.h"
#include "triangle_tree.h"

namespace {

// How many of the last quads of a piece take the place of the ones that were chosen. The vertices
// of the region come first in the piece, then the new ones.
struct Change {
    Numbers quads, inside;
    Region region;
    Piece piece;
    int added = 0;
};

struct LineEdit {
    double gain = 0;
    Change change;
    Numbers outline;
    // The new quads by the numbers of the outline.
    std::vector<Quad> filling;
    // The places of guides near the region.
    Numbers places;
    bool onBothSides = false;
    Change twin;
};

// A disc for a stretch that gave nothing. It would give nothing again as long as the same quads
// lie round it in the same places.
struct Refusal {
    Numbers quads;
    GuideStretch stretch;
    Numbers region;
    int when = 0;

    bool operator<(const Refusal& other) const {
        return std::tie(stretch.first, stretch.last, stretch.guide, quads) <
               std::tie(other.stretch.first, other.stretch.last, other.stretch.guide, other.quads);
    }
};

// What came of one stretch.
struct Attempt {
    GuideStretch stretch;
    Vector middle;
    // Every vertex that was looked at: a change there makes the answer void.
    Numbers seen;
    std::vector<Refusal> refusals;
    std::vector<LineEdit> edits;
    size_t next = 0;
    std::unique_ptr<LineEdit> ready;
    // The number of the last edit laid before it, below zero when it is still to be made.
    int since = -1;
};

// The quads as they were when a pass began.
struct QuadMiddles {
    PlaceCells middles;
    Numbers quads;
};

class LineTrials {
  public:
    LineTrials(const LineWorld& world, const LineMesh& mesh, LineFillings& fillings,
               SharedTrials& shared, Places shapePlaces)
        : world(world),
          mesh(mesh),
          fillings(fillings),
          shared(shared),
          guidePlaces(world.places, 2 * world.quad),
          shapePlaces(std::move(shapePlaces), 2 * world.quad) {}

    // Fills in the edits that pay, the best first. `lastMoved`: when each vertex last moved.
    void look(Attempt& attempt, const QuadMiddles& now, const std::vector<double>& radii,
              const std::set<Refusal>& refused, const Numbers& lastMoved, int clock, Desk& desk) {
        std::vector<Trial> trials;
        const auto near = quadsNear(attempt, now, radii);
        std::vector<Numbers> seen;
        for (double radius : radii) {
            Numbers chosen;
            for (const auto& [quad, away] : near)
                if (away <= radius * world.quad) chosen.push_back(quad);
            Trial trial;
            if (chosen.empty() ||
                !mesh.findDisc(chosen, kMostQuads, trial.disc, desk, attempt.seen) ||
                std::find(seen.begin(), seen.end(), trial.disc.quads) != seen.end())
                continue;
            seen.push_back(trial.disc.quads);
            if (!prepare(trial, attempt, desk)) continue;
            trial.refusal = {trial.disc.quads, attempt.stretch, trial.region.quads, clock};
            if (isRefused(trial, refused, lastMoved)) continue;
            lay(trial, attempt.stretch, desk);
            trials.push_back(std::move(trial));
        }
        runAll(trials);
        for (Trial& trial : trials)
            if (trial.isSound[0] && !choose(trial, attempt))
                attempt.refusals.push_back(std::move(trial.refusal));
        std::stable_sort(
            attempt.edits.begin(), attempt.edits.end(),
            [](const LineEdit& one, const LineEdit& other) { return one.gain > other.gain; });
    }

    // Goes on to the next edit that also fits on the other side.
    void makeReady(Attempt& attempt, Desk& desk) {
        attempt.ready.reset();
        while (attempt.next < attempt.edits.size() && !attempt.ready) {
            auto edit = std::make_unique<LineEdit>(std::move(attempt.edits[attempt.next++]));
            if (!edit->onBothSides || fitsOnOtherSide(*edit, attempt, desk))
                attempt.ready = std::move(edit);
        }
    }

  private:
    // An edit has to win so much on each side.
    static constexpr double kLeastGain = 2;
    static constexpr int kMostQuads = 90;
    static constexpr int kFirstTurns = 4, kTurns = 12;
    // In quads: how near a guide an edge follows it, for the quads that are there and for new ones.
    static constexpr double kReach = .6, kNewReach = .45, kLastReach = .4;

    // One disc and the ways to lay it. The first two are the quads that are there, as they are and
    // eased.
    struct Trial {
        Disc disc;
        bool onBothSides = false;
        Numbers twins;
        Region region;
        Numbers places;
        Refusal refusal;
        std::vector<RowFilling> fillings;
        std::vector<Piece> pieces;
        std::vector<char> isSound;
        Numbers best;
    };

    const LineWorld& world;
    const LineMesh& mesh;
    LineFillings& fillings;
    SharedTrials& shared;
    const PlaceCells guidePlaces, shapePlaces;

    // The quads near the stretch that face the way the shape does there, and how far they are.
    std::map<int, double> quadsNear(Attempt& attempt, const QuadMiddles& now,
                                    const std::vector<double>& radii) const {
        constexpr double kFacing = .1;
        const GuideStretch& stretch = attempt.stretch;
        const double farthest = *std::max_element(radii.begin(), radii.end()) * world.quad;
        std::map<int, double> near;
        for (int i = stretch.widerFirst; i <= stretch.widerLast; i += 2) {
            now.middles.within(world.places[i], farthest, [&](int number) {
                const double away = length(now.middles[number] - world.places[i]);
                const auto [place, isNew] = near.emplace(now.quads[number], away);
                if (!isNew && away < place->second) place->second = away;
            });
        }
        const Vector facing = shapeNormal(stretch);
        for (auto one = near.begin(); one != near.end();) {
            const int number = one->first;
            bool isGood = mesh.alive[number];
            if (isGood) {
                const Quad& quad = mesh.quads[number];
                attempt.seen.insert(attempt.seen.end(), quad.begin(), quad.end());
                const Vector normal = cross(mesh.points[quad[2]] - mesh.points[quad[0]],
                                            mesh.points[quad[3]] - mesh.points[quad[1]]);
                isGood = dot(normal, facing) > kFacing * length(normal);
            }
            one = isGood ? std::next(one) : near.erase(one);
        }
        return near;
    }

    Vector shapeNormal(const GuideStretch& stretch) const {
        Vector sum{0, 0, 0};
        double count = 0;
        for (int i = stretch.widerFirst; i <= stretch.widerLast; i += 3) {
            Vector place;
            double squared;
            sum = sum + world.shape.normals[world.shape.nearest(world.places[i], place, squared)];
            count++;
        }
        return (1 / count) * sum;
    }

    // Finds the twin of a disc and what lies round it. False when the disc is not to be tried: the
    // two sides would not be alike any more, or the disc runs into its own twin.
    bool prepare(Trial& trial, Attempt& attempt, Desk& desk) {
        const Numbers& quads = trial.disc.quads;
        trial.onBothSides = mesh.findTwins(quads, trial.twins, attempt.seen);
        if (trial.onBothSides) {
            const Region there = mesh.regionOf(trial.twins, 2, desk);
            attempt.seen.insert(attempt.seen.end(), there.vertices.begin(), there.vertices.end());
            const Region here = mesh.regionOf(quads, 2, desk);
            Numbers both;
            std::set_intersection(there.quads.begin(), there.quads.end(), here.quads.begin(),
                                  here.quads.end(), std::back_inserter(both));
            if (!both.empty()) {
                easeWithTwin(trial, attempt, desk);
                return false;
            }
        } else {
            for (int i : quads)
                for (int vertex : mesh.quads[i])
                    if (mesh.mates[vertex] >= 0) return false;
        }
        trial.region = mesh.regionOf(quads, 2, desk);
        attempt.seen.insert(attempt.seen.end(), trial.region.vertices.begin(),
                            trial.region.vertices.end());
        return true;
    }

    static bool isRefused(const Trial& trial, const std::set<Refusal>& refused,
                          const Numbers& lastMoved) {
        const auto before = refused.find(trial.refusal);
        return before != refused.end() && before->region == trial.region.quads &&
               std::all_of(trial.region.vertices.begin(), trial.region.vertices.end(),
                           [&](int vertex) { return lastMoved[vertex] <= before->when; });
    }

    void lay(Trial& trial, const GuideStretch& stretch, Desk& desk) {
        trial.places = placesNear(trial.region);
        trial.fillings = fillings(mesh, trial.disc, stretch);
        const int count = 2 + trial.fillings.size();
        trial.pieces.resize(count);
        trial.isSound.assign(count, 0);
        for (int i = 0; i < count; i++) {
            const RowFilling* filling = i < 2 ? nullptr : &trial.fillings[i - 2];
            trial.isSound[i] = makePiece(trial.disc.quads, trial.disc.outline, trial.disc.inside,
                                         filling, trial.region, desk, trial.pieces[i]);
            if (filling) trial.pieces[i].guide = stretch.guide;
        }
    }

    // The discs do not depend on each other: all their trials go out together, and then the best
    // two of each go on.
    void runAll(std::vector<Trial>& trials) {
        std::vector<std::pair<Trial*, int>> all;
        for (Trial& trial : trials)
            for (size_t i = 0; i < trial.pieces.size(); i++)
                if (trial.isSound[i]) all.push_back({&trial, i});
        shared.trials(all.size(), [&](int k) {
            const auto [trial, i] = all[k];
            Piece& piece = trial->pieces[i];
            const int turns = i == 0 ? 0 : i == 1 ? kTurns : kFirstTurns;
            trial->isSound[i] = run(piece, trial->places, turns, i < 2 ? kReach : kNewReach);
        });
        all.clear();
        for (Trial& trial : trials) {
            for (size_t i = 2; i < trial.pieces.size(); i++)
                if (trial.isSound[i]) trial.best.push_back(i);
            sortByCost(trial, trial.best);
            if (trial.best.size() > 2) trial.best.resize(2);
            if (!trial.isSound[0]) continue;
            for (int i : trial.best) all.push_back({&trial, i});
        }
        shared.trials(all.size(), [&](int k) {
            const auto [trial, i] = all[k];
            run(trial->pieces[i], trial->places, kTurns - kFirstTurns, kLastReach);
        });
    }

    static void sortByCost(const Trial& trial, Numbers& ways) {
        std::stable_sort(ways.begin(), ways.end(), [&](int one, int other) {
            return trial.pieces[one].cost < trial.pieces[other].cost;
        });
    }

    // Takes the cheapest way that keeps the shape. False when none wins enough.
    bool choose(Trial& trial, Attempt& attempt) const {
        const Piece& old = trial.pieces[0];
        Numbers ways;
        if (trial.isSound[1] && trial.pieces[1].folds <= old.folds) ways.push_back(1);
        for (int i : trial.best)
            if (trial.pieces[i].folds <= old.folds) ways.push_back(i);
        sortByCost(trial, ways);
        for (int i : ways) {
            Piece& piece = trial.pieces[i];
            const double gain = old.cost - piece.cost;
            if (gain < kLeastGain) return false;
            const int added = i < 2 ? 0 : trial.fillings[i - 2].quads.size();
            Change change{trial.disc.quads, trial.disc.inside, trial.region, piece, added};
            if ((added && !isNearShape(change)) || !keepsShape(old, old.points, piece)) continue;
            LineEdit edit;
            edit.gain = gain;
            edit.change = std::move(change);
            edit.outline = trial.disc.outline;
            if (added) edit.filling = trial.fillings[i - 2].quads;
            edit.places = std::move(trial.places);
            edit.onBothSides = trial.onBothSides;
            edit.twin.quads = std::move(trial.twins);
            attempt.edits.push_back(std::move(edit));
            return true;
        }
        return false;
    }

    // A disc that runs into its twin: both are eased as one, with the same quads.
    void easeWithTwin(const Trial& trial, Attempt& attempt, Desk& desk) const {
        Numbers both = trial.disc.quads;
        both.insert(both.end(), trial.twins.begin(), trial.twins.end());
        std::sort(both.begin(), both.end());
        both.erase(std::unique(both.begin(), both.end()), both.end());
        LineEdit edit;
        Change& change = edit.change;
        change.quads = both;
        change.region = mesh.regionOf(both, 2, desk);
        const Region& region = change.region;
        attempt.seen.insert(attempt.seen.end(), region.vertices.begin(), region.vertices.end());
        edit.places = placesNear(region);
        Piece& piece = change.piece;
        makePiece(both, {}, {}, nullptr, region, desk, piece);
        if (!run(piece, edit.places, 0, kReach)) return;
        const double cost = piece.cost;
        const int folds = piece.folds, count = region.vertices.size();
        Numbers mates(count);
        for (int i = 0; i < count; i++) {
            const int mate = mesh.mates[region.vertices[i]];
            mates[i] = mate < 0 ? -1 : region.placeOf(mate);
        }
        const std::vector<char> isFree = piece.isFree;
        for (int i = 0; i < count; i++)
            piece.isFree[i] =
                mates[i] >= 0 && isFree[i] && isFree[mates[i]] && mates[mates[i]] >= 0;
        Easing(world, piece, edit.places, kReach).run(kTurns, nullptr);
        const Places normals = normalsOf(*piece.net, piece.points), eased = piece.points;
        for (int i = 0; i < count; i++)
            if (piece.isFree[i])
                piece.points[i] =
                    onShape(.5 * (eased[i] + mesh.mirrored(eased[mates[i]])), normals[i]);
        judge(piece, edit.places);
        const double gain = cost - piece.cost;
        if (piece.folds > folds || gain < 2 * kLeastGain ||
            !keepsShape(piece, region.points, piece))
            return;
        edit.gain = gain / 2;
        attempt.edits.push_back(std::move(edit));
    }

    // Lays the edit on the other side too and looks which way it is best there. It looks no
    // farther than the edit itself does.
    bool fitsOnOtherSide(LineEdit& edit, Attempt& attempt, Desk& desk) {
        constexpr double kMostLost = .25, kLostAnyway = 1;
        Change& twin = edit.twin;
        const Change& change = edit.change;
        Numbers outline;
        for (int vertex : edit.outline) outline.push_back(mesh.mates[vertex]);
        for (int vertex : change.inside) twin.inside.push_back(mesh.mates[vertex]);
        std::sort(twin.inside.begin(), twin.inside.end());
        twin.region = mesh.regionOf(twin.quads, 2, desk);
        twin.added = change.added;
        attempt.seen.insert(attempt.seen.end(), twin.region.vertices.begin(),
                            twin.region.vertices.end());
        const Numbers places = placesNear(twin.region);
        Piece old;
        makePiece(twin.quads, outline, twin.inside, nullptr, twin.region, desk, old);
        const bool isSound = run(old, places, 0, kReach);
        RowFilling filling = mirroredFilling(edit, outline);
        if (!isSound ||
            !makePiece(twin.quads, outline, twin.inside, change.added ? &filling : nullptr,
                       twin.region, desk, twin.piece) ||
            !run(twin.piece, places, 0, kLastReach))
            return false;
        const Numbers there = placesOnTwin(edit);
        mirrorPoints(edit, there);
        const double before =
            differences(change.region.points, twin.region.points, there, change.region);
        const std::vector<Follower> followers = mirroredFollowers(edit, there, places);
        std::vector<Piece> ways = easedWays(twin, places, followers);
        double least = 1e300;
        const Piece* best = nullptr;
        for (const Piece& way : ways) {
            const double cost = way.cost +
                                differences(change.piece.points, way.points, there, change.region) -
                                before;
            if (cost >= least) continue;
            least = cost;
            best = &way;
        }
        const double gain = old.cost - least;
        if (!best || best->folds > old.folds || edit.gain + gain < 2 * kLeastGain ||
            gain < -kMostLost * edit.gain - kLostAnyway)
            return false;
        twin.piece.points = best->points;
        return (!change.added || isNearShape(twin)) &&
               keepsShape(old, twin.region.points, twin.piece);
    }

    RowFilling mirroredFilling(const LineEdit& edit, const Numbers& outline) const {
        RowFilling filling;
        for (const Quad& quad : edit.filling)
            filling.quads.push_back({quad[3], quad[2], quad[1], quad[0]});
        for (int vertex : outline) filling.points.push_back(mesh.points[vertex]);
        const Places& points = edit.change.piece.points;
        for (size_t i = edit.change.region.vertices.size(); i < points.size(); i++)
            filling.points.push_back(mesh.mirrored(points[i]));
        return filling;
    }

    // For each vertex of the piece its equal in the piece on the other side, below zero for none.
    Numbers placesOnTwin(const LineEdit& edit) const {
        const Region &here = edit.change.region, &there = edit.twin.region;
        const int count = here.vertices.size();
        Numbers places(edit.change.piece.points.size(), -1);
        for (int i = 0; i < (int)places.size(); i++) {
            if (i >= count)
                places[i] = there.vertices.size() + i - count;
            else if (mesh.mates[here.vertices[i]] >= 0)
                places[i] = there.placeOf(mesh.mates[here.vertices[i]]);
        }
        return places;
    }

    // The twin begins where the edit went, but on the shape of its own side.
    void mirrorPoints(LineEdit& edit, const Numbers& there) const {
        const Piece& piece = edit.change.piece;
        Piece& twin = edit.twin.piece;
        for (size_t i = 0; i < edit.change.region.vertices.size(); i++)
            if (piece.isFree[i] && there[i] >= 0 && twin.isFree[there[i]])
                twin.points[there[i]] = mesh.mirrored(piece.points[i]);
        const Places normals = normalsOf(*twin.net, twin.points);
        for (size_t i = 0; i < twin.points.size(); i++)
            if (twin.isFree[i]) twin.points[i] = onShape(twin.points[i], normals[i]);
    }

    // What follows a guide on this side follows its twin on the other.
    std::vector<Follower> mirroredFollowers(const LineEdit& edit, const Numbers& there,
                                            const Numbers& places) const {
        constexpr double kAlong = .8, kFar = .9;
        std::vector<Follower> followers;
        if (places.empty()) return followers;
        for (const Follower& follower : edit.change.piece.followers) {
            const int vertex = there[follower.vertex];
            if (vertex < 0) continue;
            const Vector here = edit.change.piece.points[follower.vertex];
            const int own = nearestPlace(edit.places, here, follower.guide);
            if (own < 0) continue;
            const Vector place = mesh.mirrored(world.places[own]);
            Vector way = world.ways[own];
            way.x = -way.x;
            double nearest = 9;
            int guide = -1;
            for (int number : places) {
                if (std::fabs(dot(world.ways[number], way)) < kAlong) continue;
                const double away = length(world.places[number] - place) / world.quad;
                if (away >= nearest) continue;
                nearest = away;
                guide = world.guideOf[number];
            }
            const bool isThere = std::any_of(
                followers.begin(), followers.end(),
                [&](const Follower& one) { return one.vertex == vertex && one.guide == guide; });
            if (guide >= 0 && nearest < kFar && !isThere) followers.push_back({vertex, guide});
        }
        return followers;
    }

    int nearestPlace(const Numbers& places, Vector here, int guide) const {
        double least = 1e300;
        int found = -1;
        for (int number : places) {
            if (world.guideOf[number] != guide) continue;
            const Vector way = world.places[number] - here;
            const double squared = dot(way, way);
            if (squared >= least) continue;
            least = squared;
            found = number;
        }
        return found;
    }

    // The twin as it was mirrored, eased with the guides of the other side and with its own, and
    // for quads that were there before also from where they were.
    std::vector<Piece> easedWays(const Change& twin, const Numbers& places,
                                 const std::vector<Follower>& followers) const {
        const int count = twin.added ? 3 : 5;
        std::vector<Piece> ways(count, twin.piece);
        const auto plan = std::make_shared<PullPlan>(*twin.piece.net, twin.piece.isFree);
        for (int i = 0; i < count; i++) {
            ways[i].plan = plan;
            if (i >= 3) ways[i].points = twin.region.points;
        }
        shared.trials(count, [&](int i) {
            if (i)
                Easing(world, ways[i], places, kNewReach).run(kTurns, i % 2 ? &followers : nullptr);
            judge(ways[i], places);
        });
        return ways;
    }

    // What it costs that the two sides are not alike.
    double differences(const Places& here, const Places& there, const Numbers& onTwin,
                       const Region& region) const {
        constexpr double kWeight = 1.2;
        double sum = 0;
        for (size_t i = 0; i < region.vertices.size(); i++)
            if (onTwin[i] >= 0)
                sum +=
                    ramp(length(here[i] - mesh.mirrored(there[onTwin[i]])) / world.quad, .12, .5);
        return kWeight * sum;
    }

    // The places of guides near the middles of the quads.
    Numbers placesNear(const Region& region) const {
        constexpr double kNear = 1.44;
        Places middles;
        Vector middle{0, 0, 0};
        for (int i : region.quads) {
            middles.push_back(mesh.middleOf(i));
            middle = middle + (1. / region.quads.size()) * middles.back();
        }
        double radius = 0;
        for (Vector place : middles) radius = std::max(radius, length(place - middle));
        const double near = kNear * world.quad * world.quad;
        Numbers found;
        guidePlaces.within(middle, radius + world.quad, [&](int number) {
            for (Vector place : middles) {
                const Vector way = world.places[number] - place;
                if (dot(way, way) >= near) continue;
                found.push_back(number);
                break;
            }
        });
        std::sort(found.begin(), found.end());
        return found;
    }

    // The region with a filling in place of the chosen quads, or as it is. Only what is chosen and
    // one ring round it may move. False when a vertex would be left with two edges.
    bool makePiece(const Numbers& chosen, const Numbers& outline, const Numbers& inside,
                   const RowFilling* filling, const Region& region, Desk& desk,
                   Piece& piece) const {
        const int count = region.vertices.size();
        piece = Piece();
        piece.points = region.points;
        piece.isFree.assign(count, 0);
        for (int vertex : mesh.regionOf(chosen, 1, desk).vertices)
            if (!mesh.border[vertex]) piece.isFree[region.placeOf(vertex)] = 1;
        for (int vertex : region.vertices) piece.valence.push_back(mesh.around[vertex].size());
        std::vector<Quad> quads;
        for (int i : region.quads) {
            Quad quad;
            for (int k = 0; k < 4; k++) quad[k] = region.placeOf(mesh.quads[i][k]);
            if (filling && std::binary_search(chosen.begin(), chosen.end(), i))
                for (int place : quad) piece.valence[place]--;
            else
                quads.push_back(quad);
        }
        if (filling) addFilling(*filling, outline, inside, region, quads, piece);
        for (int i = 0; i < count; i++)
            if (mesh.border[region.vertices[i]]) piece.valence[i] = 4;
        bool isSound = true;
        for (size_t i = quads.size() - (filling ? filling->quads.size() : 0); i < quads.size(); i++)
            for (int place : quads[i]) isSound &= piece.valence[place] >= 3;
        piece.net = std::make_shared<PieceNet>(piece.points.size(), std::move(quads));
        return isSound;
    }

    static void addFilling(const RowFilling& filling, const Numbers& outline, const Numbers& inside,
                           const Region& region, std::vector<Quad>& quads, Piece& piece) {
        const int around = outline.size(), count = region.vertices.size();
        Numbers places;
        for (int vertex : outline) places.push_back(region.placeOf(vertex));
        for (size_t i = around; i < filling.points.size(); i++)
            places.push_back(count + i - around);
        piece.points.insert(piece.points.end(), filling.points.begin() + around,
                            filling.points.end());
        piece.isFree.resize(piece.points.size(), 1);
        piece.valence.resize(piece.points.size(), 0);
        for (int vertex : inside) piece.isFree[region.placeOf(vertex)] = 0;
        for (const Quad& own : filling.quads) {
            Quad quad;
            for (int k = 0; k < 4; k++) {
                quad[k] = places[own[k]];
                piece.valence[quad[k]]++;
            }
            quads.push_back(quad);
        }
        for (int place : filling.cut) piece.cut.push_back(places[place]);
    }

    bool run(Piece& piece, const Numbers& places, int turns, double reach) const {
        if (!piece.net->sound) return false;
        if (turns > 0) Easing(world, piece, places, reach).run(turns, nullptr);
        judge(piece, places);
        return true;
    }

    void judge(Piece& piece, const Numbers& places) const {
        piece.folds = foldsOf(*piece.net, piece.points);
        piece.cost = PieceCost(world, piece, places).total(piece.folds);
    }

    // The place of the shape, or the same one where the shape is far or faces another way.
    Vector onShape(Vector place, Vector normal) const {
        constexpr double kFacing = .2, kFar = .8;
        Vector at;
        double squared;
        const int triangle = world.shape.nearest(place, at, squared);
        return triangle >= 0 && dot(world.shape.normals[triangle], normal) > kFacing &&
                       std::sqrt(squared) < kFar * world.quad
                   ? at
                   : place;
    }

    // How far a quad is from the shape in its middle and in those of its sides.
    double offShape(const std::array<Vector, 4>& corners) const {
        auto away = [&](Vector place) {
            Vector at;
            double squared;
            world.shape.nearest(place, at, squared);
            return std::sqrt(squared);
        };
        double most = away(.25 * (corners[0] + corners[1] + corners[2] + corners[3]));
        for (int k = 0; k < 4; k++)
            most = std::max(most, away(.5 * (corners[k] + corners[(k + 1) & 3])));
        return most;
    }

    // Whether the new quads lie on the shape about as well as the old ones, and the old ones on
    // them: what is cut off is near nothing of what is left.
    bool isNearShape(const Change& change) const {
        constexpr double kFar = .25, kFarther = 1.2, kCutOff = .45;
        Places old;
        double before = 0, now = 0;
        for (int i : change.quads) {
            std::array<Vector, 4> corners;
            for (int k = 0; k < 4; k++)
                corners[k] = change.region.points[change.region.placeOf(mesh.quads[i][k])];
            old.insert(old.end(), corners.begin(), corners.end());
            old.push_back(.25 * (corners[0] + corners[1] + corners[2] + corners[3]));
            before = std::max(before, offShape(corners));
        }
        const std::vector<Quad>& quads = change.piece.net->quads;
        const std::vector<Quad> added(quads.end() - change.added, quads.end());
        for (const Quad& quad : added) {
            std::array<Vector, 4> corners;
            for (int k = 0; k < 4; k++) corners[k] = change.piece.points[quad[k]];
            now = std::max(now, offShape(corners));
        }
        if (now > std::max(kFar * world.quad, kFarther * before)) return false;
        const TriangleTree tree = treeOf(added, change.piece.points);
        const double within = kCutOff * world.quad * kCutOff * world.quad * (1 + 1e-12);
        return std::all_of(old.begin(), old.end(), [&](Vector place) {
            Vector at;
            double squared;
            return tree.nearest(place, at, squared, within) >= 0;
        });
    }

    static TriangleTree treeOf(const std::vector<Quad>& quads, const Places& points) {
        Numbers triangles;
        for (const Quad& quad : quads)
            for (int half = 0; half < 2; half++)
                triangles.insert(triangles.end(), {quad[0], quad[1 + half], quad[2 + half]});
        TriangleTree tree;
        tree.build(points.data(), triangles.size() / 3, triangles.data());
        return tree;
    }

    // No place of the shape may lose its quads: every one near the old ones is as near to the new
    // ones.
    bool keepsShape(const Piece& old, const Places& oldPoints, const Piece& now) const {
        constexpr double kNear = .36, kStill = .4, kFarther = .2;
        Vector middle{0, 0, 0};
        for (Vector place : oldPoints) middle = middle + (1. / oldPoints.size()) * place;
        double radius = 0;
        for (Vector place : oldPoints) radius = std::max(radius, length(place - middle));
        const TriangleTree before = treeOf(old.net->quads, oldPoints);
        const TriangleTree after = treeOf(now.net->quads, now.points);
        const double quad = world.quad;
        bool keeps = true;
        shapePlaces.within(middle, radius, [&](int number) {
            Vector at;
            double squared;
            const Vector place = shapePlaces[number];
            if (!keeps || before.nearest(place, at, squared, kNear * quad * quad) < 0) return;
            const double far = std::max(kStill * quad, std::sqrt(squared) + kFarther * quad);
            keeps = after.nearest(place, at, squared, far * far) >= 0;
        });
        return keeps;
    }
};

}  // namespace
