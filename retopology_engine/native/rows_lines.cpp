// Puts a row of quads on every guide that has none: a stretch of the guide gets a disc of quads
// round it, cut in two along the guide, and both halves are filled again. The cheapest way stays.
#include "api.h"
#include "line_trials.h"
#include "made_mesh.h"
#include "quad_crossings.h"
#include "row_lengths.h"

namespace {

class Lines {
  public:
    LineWorld world;
    LineMesh mesh;

    // `shapePlaces`: places of the shape that must not lose their quads.
    Lines(LineWorld given, LineMesh givenMesh, Places shapePlaces, Numbers begins,
          std::vector<char> closed)
        : world(std::move(given)),
          mesh(std::move(givenMesh)),
          fillings(world, std::move(begins), std::move(closed)),
          trials(world, mesh, fillings, shared, std::move(shapePlaces)),
          lastMoved(mesh.points.size(), 0),
          lastEdit(mesh.points.size(), 0) {
        for (const Quad& quad : mesh.quads) rows.add(quad);
        longestRow = rows.longest([](int) { return true; }, {});
    }

    // Many stretches are looked at at once, each by one thread, and laid one after the other. What
    // an edit has changed is looked at again, so the result is that of one thread that looks at
    // each only in its turn. Gives how many edits were laid.
    int pass(const std::vector<GuideStretch>& stretches, const std::vector<double>& radii,
             int threads) {
        constexpr size_t kAtOnce = 160;
        const QuadMiddles now = middlesNow();
        desks.resize(std::max((int)desks.size(), threads));
        std::vector<std::unique_ptr<Attempt>> open;
        size_t next = 0;
        int laid = 0;
        while (true) {
            for (; open.size() < kAtOnce && next < stretches.size(); next++) {
                auto attempt = std::make_unique<Attempt>();
                attempt->stretch = stretches[next];
                attempt->middle = world.places[(stretches[next].first + stretches[next].last) / 2];
                open.push_back(std::move(attempt));
            }
            if (open.empty()) return laid;
            const std::vector<Attempt*> chosen = withoutNeighbours(open);
            shared.stretches(chosen.size(), threads, [&](int i, int thread) {
                Attempt& attempt = *chosen[i];
                attempt.seen.clear();
                attempt.refusals.clear();
                attempt.edits.clear();
                attempt.next = 0;
                trials.look(attempt, now, radii, refused, lastMoved, moves, desks[thread]);
                trials.makeReady(attempt, desks[thread]);
                attempt.since = edits;
            });
            size_t done = 0;
            while (done < open.size() && open[done]->since >= 0 && stillHolds(*open[done]))
                laid += finish(*open[done++]);
            open.erase(open.begin(), open.begin() + done);
            for (auto& attempt : open)
                if (attempt->since >= 0 && !stillHolds(*attempt)) attempt->since = -1;
        }
    }

  private:
    LineFillings fillings;
    SharedTrials shared;
    LineTrials trials;
    std::vector<Desk> desks{1};
    std::set<Refusal> refused;
    RowLengths rows;
    int longestRow = 0;
    // For each vertex when it last moved, and the last edit that moved it or put other quads round
    // it.
    Numbers lastMoved, lastEdit;
    int moves = 0, edits = 0;

    QuadMiddles middlesNow() const {
        Places middles;
        Numbers numbers;
        for (size_t i = 0; i < mesh.quads.size(); i++) {
            if (!mesh.alive[i]) continue;
            middles.push_back(mesh.middleOf(i));
            numbers.push_back(i);
        }
        return {PlaceCells(std::move(middles), world.quad), std::move(numbers)};
    }

    // The ones to look at now. One that lies near another before it waits for that one: what it
    // saw would hold no longer.
    std::vector<Attempt*> withoutNeighbours(
        const std::vector<std::unique_ptr<Attempt>>& open) const {
        constexpr double kRoom = 12;
        const double room = kRoom * world.quad;
        std::vector<Attempt*> chosen;
        Places waiting;
        for (const auto& attempt : open) {
            const bool isNew = attempt->since < 0;
            if (isNew && std::none_of(waiting.begin(), waiting.end(), [&](Vector place) {
                    return length(place - attempt->middle) < room ||
                           length(mesh.mirrored(place) - attempt->middle) < room;
                }))
                chosen.push_back(attempt.get());
            if (isNew || attempt->ready) waiting.push_back(attempt->middle);
        }
        return chosen;
    }

    bool stillHolds(const Attempt& attempt) const {
        return attempt.since == edits ||
               std::all_of(attempt.seen.begin(), attempt.seen.end(),
                           [&](int vertex) { return lastEdit[vertex] <= attempt.since; });
    }

    // Lays the best edit that the whole mesh allows.
    bool finish(Attempt& attempt) {
        for (Refusal& refusal : attempt.refusals) {
            refused.erase(refusal);
            refused.insert(std::move(refusal));
        }
        while (attempt.ready) {
            if (lay(*attempt.ready)) return true;
            trials.makeReady(attempt, desks[0]);
        }
        return false;
    }

    static std::vector<const Change*> changesOf(const LineEdit& edit) {
        if (edit.onBothSides) return {&edit.change, &edit.twin};
        return {&edit.change};
    }

    bool lay(const LineEdit& edit) {
        constexpr double kLonger = 1.02;
        const auto changes = changesOf(edit);
        Marks gone;
        gone.clear(mesh.quads.size());
        std::vector<Quad> added;
        int vertices = mesh.points.size();
        for (const Change* change : changes) {
            if (!change->added) continue;
            for (int i : change->quads) gone.add(i);
            for (const Quad& quad : newQuads(*change, vertices)) added.push_back(quad);
            vertices += change->piece.points.size() - change->region.vertices.size();
        }
        int longest = longestRow;
        if (!added.empty()) {
            longest = rows.longest([&](int i) { return mesh.alive[i] && !gone.has(i); }, added);
            if (longest > kLonger * longestRow) return false;
        }
        longestRow = std::min(longestRow, longest);
        if (makesWallsCross(changes, gone, added)) return false;
        edits++;
        std::vector<Numbers> names;
        for (const Change* change : changes) names.push_back(apply(*change));
        if (names.size() == 2) {
            for (size_t i = 0; i < names[0].size(); i++) {
                mesh.mates[names[0][i]] = names[1][i];
                mesh.mates[names[1][i]] = names[0][i];
            }
        }
        return true;
    }

    // The quads that a change adds, with its new vertices numbered on from `first`.
    static std::vector<Quad> newQuads(const Change& change, int first) {
        const Numbers& names = change.region.vertices;
        const int count = names.size();
        const std::vector<Quad>& quads = change.piece.net->quads;
        std::vector<Quad> added(quads.end() - change.added, quads.end());
        for (Quad& quad : added)
            for (int& vertex : quad)
                vertex = vertex < count ? names[vertex] : first + vertex - count;
        return added;
    }

    // Whether more quads go through each other because of the edit.
    bool makesWallsCross(const std::vector<const Change*>& changes, const Marks& gone,
                         const std::vector<Quad>& added) const {
        Places moved = mesh.points;
        std::vector<char> isMoved(moved.size(), 0);
        for (const Change* change : changes) {
            const Numbers& names = change->region.vertices;
            const Places& points = change->piece.points;
            for (size_t i = 0; i < names.size(); i++) {
                if (!change->piece.isFree[i]) continue;
                moved[names[i]] = points[i];
                isMoved[names[i]] = 1;
            }
            moved.insert(moved.end(), points.begin() + names.size(), points.end());
        }
        std::vector<Quad> before, after;
        std::vector<char> markedBefore, markedAfter;
        for (size_t i = 0; i < mesh.quads.size(); i++) {
            if (!mesh.alive[i]) continue;
            const Quad& quad = mesh.quads[i];
            const bool isGone = gone.has(i);
            const bool isMarked = isGone || std::any_of(quad.begin(), quad.end(), [&](int vertex) {
                                      return isMoved[vertex];
                                  });
            before.push_back(quad);
            markedBefore.push_back(isMarked);
            if (isGone) continue;
            after.push_back(quad);
            markedAfter.push_back(isMarked);
        }
        after.insert(after.end(), added.begin(), added.end());
        markedAfter.resize(after.size(), 1);
        const int now = crossingsOf(after, markedAfter, moved);
        return now && now > crossingsOf(before, markedBefore, mesh.points);
    }

    // Gives the names of the new vertices.
    Numbers apply(const Change& change) {
        moves++;
        const Numbers& vertices = change.region.vertices;
        const Piece& piece = change.piece;
        for (size_t i = 0; i < vertices.size(); i++) {
            if (!piece.isFree[i]) continue;
            mesh.points[vertices[i]] = piece.points[i];
            lastMoved[vertices[i]] = moves;
            lastEdit[vertices[i]] = edits;
        }
        if (!change.added) return {};
        const std::vector<Quad> added = newQuads(change, mesh.points.size());
        for (int i : change.quads) {
            mesh.remove(i);
            for (int vertex : mesh.quads[i]) lastEdit[vertex] = edits;
        }
        for (int vertex : change.inside) mesh.mates[vertex] = -1;
        Numbers names;
        for (size_t i = vertices.size(); i < piece.points.size(); i++)
            names.push_back(mesh.addVertex(piece.points[i]));
        lastMoved.resize(mesh.points.size(), 0);
        lastEdit.resize(mesh.points.size(), edits);
        for (const Quad& quad : added) {
            mesh.add(quad);
            rows.add(quad);
        }
        return names;
    }
};

// For each place of a guide whether an edge lies on it, and how much the quads round it stand
// aslant, from 0 to 1.
class GuideCover {
  public:
    GuideCover(const LineWorld& world, const LineMesh& mesh) : world(world) {
        std::set<std::array<int, 2>> pairs;
        Places middles;
        for (size_t i = 0; i < mesh.quads.size(); i++) {
            if (!mesh.alive[i]) continue;
            const Quad& quad = mesh.quads[i];
            Vector corners[4];
            for (int k = 0; k < 4; k++) {
                corners[k] = mesh.points[quad[k]];
                pairs.insert(
                    {std::min(quad[k], quad[(k + 1) & 3]), std::max(quad[k], quad[(k + 1) & 3])});
            }
            middles.push_back(mesh.middleOf(i));
            along.push_back(unit(corners[1] - corners[0] + corners[2] - corners[3]));
            normals.push_back(unit(cross(corners[2] - corners[0], corners[3] - corners[1])));
        }
        Places onEdges;
        for (const auto& [low, high] : pairs) {
            const Vector start = mesh.points[low], end = mesh.points[high];
            edges.push_back({start, end, unit(end - start)});
            for (int k = 0; k < kPerEdge; k++)
                onEdges.push_back((1 - k / 4.) * start + (k / 4.) * end);
        }
        edgePlaces = std::make_unique<PlaceCells>(std::move(onEdges), .4 * world.quad);
        quadMiddles = std::make_unique<PlaceCells>(std::move(middles), .8 * world.quad);
    }

    bool isOnEdge(int number) const {
        const Vector place = world.places[number], way = world.ways[number];
        bool found = false;
        edgePlaces->within(place, .4 * world.quad, [&](int i) {
            const Edge& edge = edges[i / kPerEdge];
            found = found || (std::fabs(dot(edge.way, way)) > .94 &&
                              toSegment(place, edge.start, edge.end) < .2 * world.quad);
        });
        return found;
    }

    double slant(int number) const {
        const Vector way = world.ways[number];
        double sum = 0;
        int count = 0;
        quadMiddles->within(world.places[number], 1.6 * world.quad, [&](int i) {
            const Vector flat = way - dot(way, normals[i]) * normals[i];
            const double cosine = std::fabs(dot(along[i], flat)) / (length(flat) + 1e-9);
            const double angle = std::acos(std::min(1., cosine)) * kDegrees;
            sum += std::min(1., std::max(0., (std::min(angle, 90 - angle) - 10) / 25));
            count++;
        });
        return count ? sum / count : 0;
    }

  private:
    static constexpr int kPerEdge = 5;

    struct Edge {
        Vector start, end, way;
    };
    const LineWorld& world;
    std::vector<Edge> edges;
    Places along, normals;
    std::unique_ptr<PlaceCells> edgePlaces, quadMiddles;
};

LineMesh lineMeshOf(int count, const double* points, int quadCount, const int* quads,
                    const int* mates, const std::int8_t* border, double mirror) {
    LineMesh mesh;
    mesh.points.assign(vectors(points), vectors(points) + count);
    mesh.mates.assign(mates, mates + count);
    mesh.border.assign(border, border + count);
    mesh.mirror = mirror;
    mesh.around.resize(count);
    for (int i = 0; i < quadCount; i++) {
        const int* quad = quads + 4 * (size_t)i;
        mesh.add({quad[0], quad[1], quad[2], quad[3]});
    }
    return mesh;
}

}  // namespace

// The shape and its guides, as places at even steps with the way each guide runs there.
API void* line_world_new(const double* shapePoints, int triangleCount, const int* triangles,
                         int count, const double* places, const double* ways, const int* guideOf,
                         double quad, double step) {
    auto world = std::make_unique<LineWorld>();
    world->shape.build(vectors(shapePoints), triangleCount, triangles);
    world->places.assign(vectors(places), vectors(places) + count);
    world->ways.assign(vectors(ways), vectors(ways) + count);
    world->guideOf.assign(guideOf, guideOf + count);
    world->quad = quad;
    world->step = step;
    return world.release();
}

// Takes the world over. `begins`: where each guide begins, and where the last one ends.
API void* lines_new(void* world, int count, const double* points, int quadCount, const int* quads,
                    const int* mates, const std::int8_t* border, double mirror, int shapeCount,
                    const double* shapePlaces, int guides, const int* begins,
                    const std::int8_t* closed) {
    const std::unique_ptr<LineWorld> given(static_cast<LineWorld*>(world));
    return new Lines(
        std::move(*given), lineMeshOf(count, points, quadCount, quads, mates, border, mirror),
        Places(vectors(shapePlaces), vectors(shapePlaces) + shapeCount),
        Numbers(begins, begins + guides + 1), std::vector<char>(closed, closed + guides));
}

API void lines_free(void* lines) {
    delete static_cast<Lines*>(lines);
}

API void lines_cover(const void* given, std::int8_t* on, double* slant, int threads) {
    const auto& lines = *static_cast<const Lines*>(given);
    const GuideCover cover(lines.world, lines.mesh);
    shareOutInChunks(lines.world.places.size(), 64, threads, [&](int i) {
        on[i] = cover.isOnEdge(i);
        slant[i] = cover.slant(i);
    });
}

// `stretches`: five numbers each, see GuideStretch. `radii`: of the discs, in quads. Gives how many
// edits were laid.
API int lines_pass(void* lines, int count, const int* stretches, int radiusCount,
                   const double* radii, int threads) {
    std::vector<GuideStretch> all;
    for (int i = 0; i < count; i++) {
        const int* own = stretches + 5 * (size_t)i;
        all.push_back({own[0], own[1], own[2], own[3], own[4]});
    }
    return static_cast<Lines*>(lines)->pass(all, {radii, radii + radiusCount}, threads);
}

API void* lines_mesh(const void* lines) {
    const LineMesh mesh = static_cast<const Lines*>(lines)->mesh.tidied();
    auto made = std::make_unique<MadeMesh>();
    made->points = mesh.points;
    for (const Quad& quad : mesh.quads)
        made->quads.insert(made->quads.end(), quad.begin(), quad.end());
    return made.release();
}

// For each vertex of `lines_mesh`.
API void lines_mates(const void* lines, int* mates) {
    const LineMesh mesh = static_cast<const Lines*>(lines)->mesh.tidied();
    std::copy(mesh.mates.begin(), mesh.mates.end(), mates);
}
